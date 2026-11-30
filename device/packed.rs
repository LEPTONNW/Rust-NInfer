// (16 output rows, 16 input channels) in the operand order of m16n8k16.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn pack_nvfp4(
    raw: *const u8,
    scales: *const u8,
    packed: *mut u32,
    tile_scales: *mut u8,
    n: u32,
    k: u32,
) {
    let i = index();
    if i >= n as usize * k as usize / 8 {
        return;
    }
    let lane = i % 32;
    let tile = i / 32;
    let kt = (k as usize / 16).max(1);
    let row = tile / kt * 16 + lane / 4;
    let col = tile % kt * 16 + (lane % 4) * 2;
    let a = raw.add((row * k as usize + col) / 2);
    let b = a.add(4 * k as usize);
    let group = tile / 32 * 8 + tile % 8;
    let sub = tile % 32 / 8;
    *packed.add((group * 32 + lane) * 4 + sub) = u32::from_le_bytes([*a, *b, *a.add(4), *b.add(4)]);
    if lane < 16 {
        let r = tile / kt * 16 + lane;
        *tile_scales.add((group * 16 + lane) * 4 + sub) =
            *scales.add(scale_index(r, tile % kt * 16, k as usize));
    }
}
#[inline(always)]
unsafe fn scaled_pair(byte: u8, sc: u16) -> u32 {
    let values: u32;
    let scale = sc as u32 | ((sc as u32) << 16);
    asm!("{{.reg .b8 lo,hi; .reg .b32 v; mov.b16 {{lo,hi}},{1}; cvt.rn.bf16x2.e2m1x2 v,lo; mul.rn.bf16x2 {0},v,{2};}}",out(reg32)values,in(reg16)u16::from(byte),in(reg32)scale,options(nostack,nomem,pure));
    values
}
#[inline(always)]
unsafe fn fragment(code: u32, scales: u16) -> [u32; 4] {
    let code = code.to_le_bytes();
    let halves: u32;
    asm!("cvt.rn.bf16x2.e4m3x2 {}, {};",out(reg32)halves,in(reg16)scales,options(nostack,nomem,pure));
    [
        scaled_pair(code[0], halves as u16),
        scaled_pair(code[1], (halves >> 16) as u16),
        scaled_pair(code[2], halves as u16),
        scaled_pair(code[3], (halves >> 16) as u16),
    ]
}
// Each lane reads four successive MMA fragments in a single aligned transaction.
#[inline(always)]
unsafe fn read_fragments(
    w: *const u32,
    s: *const u8,
    tile: usize,
    lane: usize,
) -> ([u32; 4], u32, u32) {
    let group = tile / 32 * 8 + tile % 8;
    let p = w.add((group * 32 + lane) * 4);
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!("ld.global.v4.u32 {{{},{},{},{}}},[{}];",out(reg32)a,out(reg32)b,out(reg32)c,out(reg32)d,in(reg64)p,options(nostack,readonly));
    let sc = s.cast::<u32>().add(group * 16 + lane / 4);
    ([a, b, c, d], *sc, *sc.add(8))
}
#[inline(always)]
fn scale_at(lo: u32, hi: u32, j: usize) -> u16 {
    ((lo >> (8 * j)) as u8 as u16) | (((hi >> (8 * j)) as u8 as u16) << 8)
}
#[inline(always)]
unsafe fn accumulate(acc: &mut [f32; 4], a: [u32; 4], b0: u32, b1: u32) {
    asm!("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{0},{1},{2},{3}}}, {{{4},{5},{6},{7}}}, {{{8},{9}}}, {{{0},{1},{2},{3}}};",
        inout(reg32)acc[0],inout(reg32)acc[1],inout(reg32)acc[2],inout(reg32)acc[3],in(reg32)a[0],in(reg32)a[1],in(reg32)a[2],in(reg32)a[3],in(reg32)b0,in(reg32)b1,options(nostack));
}
#[inline(always)]
unsafe fn store_partial(addr: u32, v: [f32; 4]) {
    asm!("st.shared.v4.f32 [{}],{{{},{},{},{}}};",in(reg32)addr,in(reg32)v[0],in(reg32)v[1],in(reg32)v[2],in(reg32)v[3],options(nostack));
}
#[inline(always)]
unsafe fn sum_partial(addr: u32, warps: usize) -> [f32; 4] {
    let mut out = [0.; 4];
    for w in 0..warps {
        let (a, b, c, d): (f32, f32, f32, f32);
        asm!("ld.shared.v4.f32 {{{},{},{},{}}},[{}];",out(reg32)a,out(reg32)b,out(reg32)c,out(reg32)d,in(reg32)(addr+w as u32*512),options(nostack,readonly));
        out[0] += a;
        out[1] += b;
        out[2] += c;
        out[3] += d;
    }
    out
}
#[inline(always)]
unsafe fn input_fragment(
    x: *const u16,
    token: usize,
    channel: usize,
    k: usize,
    t: usize,
) -> (u32, u32) {
    if token >= t {
        return (0, 0);
    }
    let p = x.add(token * k + channel).cast::<u32>();
    (*p, *p.add(4))
}

#[inline(always)]
unsafe fn packed_projection<const MODE: u32, const TOKEN_TILES: usize>(
    w: *const u32,
    s: *const u8,
    x: *const u16,
    y: *mut u16,
    first: u32,
    n: u32,
    k: u32,
    div: f32,
    t: u32,
) {
    let tid = thread();
    let lane = tid % 32;
    let warp = tid / 32;
    let warps = sreg!("ntid.x") / 32;
    let kt = (k as usize / 16).max(1);
    let tile = (first as usize / 16 + block()) * kt;
    let token_base = batch() * (8 * TOKEN_TILES);
    let mut acc = [[0.; 4]; TOKEN_TILES];
    let mut up = [[0.; 4]; TOKEN_TILES];
    let mut chunk = 0;
    while chunk < kt {
        let mut slot = warp;
        while slot < 8 {
            let base = tile + chunk + slot;
            let (codes, lo, hi) = read_fragments(w, s, base, lane);
            let (up_codes, ul, uh) = if MODE == 2 {
                read_fragments(w, s, base + n as usize / 16 * kt, lane)
            } else {
                ([0; 4], 0, 0)
            };
            for j in 0..4 {
                let kk = chunk + slot + 8 * j;
                let channel = kk * 16 + (lane % 4) * 2;
                let weights = fragment(codes[j], scale_at(lo, hi, j));
                let up_weights = if MODE == 2 {
                    fragment(up_codes[j], scale_at(ul, uh, j))
                } else {
                    [0; 4]
                };
                for i in 0..TOKEN_TILES {
                    let token = token_base + 8 * i + lane / 4;
                    let (b0, b1) = input_fragment(x, token, channel, k as usize, t as usize);
                    accumulate(&mut acc[i], weights, b0, b1);
                    if MODE == 2 {
                        accumulate(&mut up[i], up_weights, b0, b1);
                    }
                }
            }
            slot += warps;
        }
        chunk += 32;
    }
    if warps > 1 {
        let addr: u32;
        asm!("{{ .shared .align 16 .b8 sums[8192]; mov.u32 {}, sums; }}",out(reg32)addr,options(nostack));
        // Each warp contributes 512 bytes per token tile. Both launch geometries
        // keep all gate partials within the first 4096 bytes.
        let tile_stride = (warps * 512) as u32;
        for i in 0..TOKEN_TILES {
            let partial = addr + i as u32 * tile_stride + tid as u32 * 16;
            store_partial(partial, acc[i]);
            if MODE == 2 {
                store_partial(partial + 4096, up[i]);
            }
        }
        asm!("bar.sync 0;", options(nostack));
        if warp != 0 {
            return;
        }
        for i in 0..TOKEN_TILES {
            let partial = addr + i as u32 * tile_stride + lane as u32 * 16;
            acc[i] = sum_partial(partial, warps);
            if MODE == 2 {
                up[i] = sum_partial(partial + 4096, warps);
            }
        }
    }
    for i in 0..TOKEN_TILES {
        for j in 0..4 {
            let col = token_base + 8 * i + lane % 4 * 2 + j % 2;
            if col < t as usize {
                let r = block() * 16 + lane / 4 + j / 2 * 8;
                let dst = if MODE == 3 {
                    // Fused Q/K/V/Z or Q/K/gate/V with each slice contiguous across tokens.
                    let (a, b, c) = if n == 16384 {
                        (2048, 4096, 10240)
                    } else {
                        (6144, 7168, 13312)
                    };
                    let (lo, hi) = if r < a {
                        (0, a)
                    } else if r < b {
                        (a, b)
                    } else if r < c {
                        (b, c)
                    } else {
                        (c, n as usize)
                    };
                    y.add(lo * t as usize + col * (hi - lo) + r - lo)
                } else {
                    y.add(col * n as usize + r)
                };
                let mut value = acc[i][j] / div;
                if MODE == 2 {
                    value = value * sigmoid(value) * (up[i][j] / div);
                }
                if MODE == 1 {
                    value += bf(*dst);
                }
                *dst = round(value);
            }
        }
    }
}
macro_rules! packed_entry {
    ($name:ident, $mode:expr, $tiles:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            w: *const u32,
            s: *const u8,
            x: *const u16,
            y: *mut u16,
            first: u32,
            n: u32,
            k: u32,
            div: f32,
            t: u32,
        ) {
            packed_projection::<$mode, $tiles>(w, s, x, y, first, n, k, div, t);
        }
    };
}
packed_entry!(packed_linear, 0, 1);
packed_entry!(packed_add, 1, 1);
packed_entry!(packed_swiglu, 2, 1);
packed_entry!(packed_split, 3, 1);
packed_entry!(prefill_linear_2, 0, 2);
packed_entry!(prefill_add_2, 1, 2);
packed_entry!(prefill_swiglu_2, 2, 2);
packed_entry!(prefill_split_2, 3, 2);
packed_entry!(prefill_linear_4, 0, 4);
packed_entry!(prefill_add_4, 1, 4);
packed_entry!(prefill_swiglu_4, 2, 4);
packed_entry!(prefill_split_4, 3, 4);
