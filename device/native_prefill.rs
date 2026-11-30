macro_rules! native_tiles {
    ($z:ident, $count:expr, $body:block; $($n:literal),+) => { $({ let $z: usize = $n; if $z < $count $body })+ };
}
// Native SM120 operand layout: one warp-wide contiguous fragment for each
// 16x64 weight tile and 8x64 activation tile.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_prefill_weights(
    weights: *const u32,
    scales: *const u8,
    codes: *mut u8,
    scale4: *mut u8,
    first: u32,
    rows: u32,
    k: u32,
) {
    let i = index();
    let k = k as usize;
    if i >= rows as usize * k / 8 {
        return;
    }
    let lane = i % 32;
    let kt = (k / 16).max(1);
    let tile = i / 32;
    let src_tile = tile + first as usize / 16 * kt;
    let group = src_tile / 32 * 8 + src_tile % 8;
    let sub = src_tile % 32 / 8;
    let bytes = (*weights.add((group * 32 + lane) * 4 + sub)).to_le_bytes();
    let k16 = tile % kt;
    let native = tile / kt * (k / 64) + k16 / 4;
    for (j, byte) in bytes.into_iter().enumerate() {
        let col = k16 % 4 * 16 + lane % 4 * 2 + j / 2 * 8;
        let word = (lane / 4 * 4 + col % 32 / 8) * 4 + col / 32 * 2 + j % 2;
        *codes.add(native * 512 + word * 4 + col % 8 / 2) = byte;
    }
    if lane < 16 {
        *scale4.add(native * 64 + lane * 4 + k16 % 4) = *scales.add((group * 16 + lane) * 4 + sub);
    }
}

// A per-token power of two preserves the FP8 scale range for both small
// normalization outputs and the large outliers in the down projection.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_prefill_gain(x: *const u16, gain: *mut f32, k: u32) {
    let row = block();
    let tid = thread();
    let mut peak = 0f32;
    for d in (tid..k as usize).step_by(128) {
        peak = peak.max(bf(*x.add(row * k as usize + d)).abs());
    }
    for offset in [16u32, 8, 4, 2, 1] {
        peak = peak.max(quad_peer(peak, offset));
    }
    let shared: u32;
    asm!("{{.shared .align 16 .f32 gain_max[4]; mov.u32 {},gain_max;}}",out(reg32)shared,options(nostack));
    if tid % 32 == 0 {
        asm!("st.shared.f32 [{}],{};",in(reg32)(shared + (tid / 32 * 4) as u32),in(reg32)peak,options(nostack));
    }
    asm!("bar.sync 0;", options(nostack));
    if tid == 0 {
        let (a, b, c, d): (f32, f32, f32, f32);
        asm!("ld.shared.v4.f32 {{{},{},{},{}}},[{}];",out(reg32)a,out(reg32)b,out(reg32)c,out(reg32)d,in(reg32)shared,options(nostack,readonly));
        let max = a.max(b).max(c).max(d);
        *gain.add(row) = if max > 0. {
            f32::from_bits((2688. / max).clamp(1. / 65536., 65536.).to_bits() & 0x7f800000)
        } else {
            1.
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_prefill_activations(
    x: *const u16,
    codes: *mut u32,
    scales: *mut u8,
    gain: *const f32,
    k: u32,
    tokens: u32,
) {
    let i = index();
    let groups = (k as usize / 16).max(1);
    let token = i / groups;
    if token >= (tokens as usize).next_multiple_of(8) {
        return;
    }
    let group = i % groups;
    let tile = token / 8 * (groups / 4) + group / 4;
    let mut values = [0.; 16];
    let mut peak = 0f32;
    if token < tokens as usize {
        for j in 0..16 {
            values[j] = bf(*x.add(i * 16 + j));
            peak = peak.max(values[j].abs());
        }
    }
    // A power-of-two tensor scale gives small BF16 activations more FP8 range.
    let mult = if token < tokens as usize {
        *gain.add(token)
    } else {
        1.
    };
    let scale = scale8((peak * mult) / 6.0);
    let decoded = e4(scale);
    *scales.add(tile * 32 + token % 8 * 4 + group % 4) = scale;
    for half in 0..2 {
        let mut bytes = [0u8; 4];
        for j in 0..4 {
            let at = half * 8 + j * 2;
            bytes[j] = if scale == 0 {
                0
            } else {
                pack_pair(values[at] * mult / decoded, values[at + 1] * mult / decoded)
            };
        }
        let word = (token % 8 * 4 + (group % 2) * 2 + half) * 2 + group % 4 / 2;
        *codes.add(tile * 64 + word) = u32::from_le_bytes(bytes);
    }
}

#[inline(always)]
unsafe fn nvfp4_product(sum: &mut [f32; 4], a: [u32; 4], b: [u32; 2], sa: u32, sb: u32) {
    asm!("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
          {{{0},{1},{2},{3}}}, {{{4},{5},{6},{7}}}, {{{8},{9}}}, {{{0},{1},{2},{3}}}, {{{10}}}, {{{12},{12}}}, {{{11}}}, {{{12},{12}}};",
          inout(reg32)sum[0],inout(reg32)sum[1],inout(reg32)sum[2],inout(reg32)sum[3],
          in(reg32)a[0],in(reg32)a[1],in(reg32)a[2],in(reg32)a[3],
          in(reg32)b[0],in(reg32)b[1],in(reg32)sa,in(reg32)sb,in(reg16)0u16,options(nostack));
}

#[inline(always)]
unsafe fn native_w(addr: *const [u32; 4]) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!("ld.global.v4.u32 {{{},{},{},{}}},[{}];",out(reg32)a,out(reg32)b,out(reg32)c,out(reg32)d,in(reg64)addr,options(nostack,readonly));
    [a, b, c, d]
}
#[inline(always)]
unsafe fn native_x(addr: *const [u32; 2]) -> [u32; 2] {
    let (a, b): (u32, u32);
    asm!("ld.global.v2.u32 {{{},{}}},[{}];",out(reg32)a,out(reg32)b,in(reg64)addr,options(nostack,readonly));
    [a, b]
}
#[inline(always)]
unsafe fn native_projection<const MODE: u32, const TILES: usize>(
    w: *const [u32; 4],
    sw: *const u32,
    x: *const [u32; 2],
    sx: *const u32,
    gain: *const f32,
    y: *mut u16,
    n: u32,
    k: u32,
    t: u32,
    divisor: f32,
) {
    let lane = thread() % 32;
    // Process neighbouring weight blocks while their activation tiles are still in L2.
    let (row_block, token_block) = {
        let group = if MODE == 2 { 2 } else { 1 };
        let rows = sreg!("nctaid.x");
        let blocks = grid_y();
        let linear = batch() * rows + block();
        let first = linear / (group * blocks).max(1) * group;
        let count = (rows - first).min(group).max(1);
        let local = linear - first * blocks;
        (first + local % count, local / count)
    };
    let row_tile = row_block * 4 + thread() / 32;
    if row_tile * 16 >= n as usize {
        return;
    }
    let kt = k as usize / 64;
    let mut sum = [[0.; 4]; TILES];
    let mut up = [[0.; 4]; TILES];
    for s in 0..kt {
        let tile = row_tile * kt + s;
        let a = native_w(w.add(tile * 32 + lane));
        let scale_lane = lane / 4 + (lane % 2) * 8;
        let sa = *sw.add(tile * 16 + scale_lane);
        let next = tile + n as usize / 16 * kt;
        let (au, sau) = if MODE == 2 {
            (
                native_w(w.add(next * 32 + lane)),
                *sw.add(next * 16 + scale_lane),
            )
        } else {
            ([0; 4], 0)
        };
        native_tiles!(z, TILES, {
            let token_tile = token_block * TILES + z;
            if token_tile * 8 < t as usize {
                let bt = token_tile * kt + s;
                let b = native_x(x.add(bt * 32 + lane));
                let sb = *sx.add(bt * 8 + lane / 4);
                nvfp4_product(&mut sum[z], a, b, sa, sb);
                if MODE == 2 {
                    nvfp4_product(&mut up[z], au, b, sau, sb);
                }
            }
        }; 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    }
    native_tiles!(z, TILES, {
        for j in 0..4 {
            let col = (token_block * TILES + z) * 8 + lane % 4 * 2 + j % 2;
            if col >= t as usize {
                continue;
            }
            let r = row_tile * 16 + lane / 4 + j / 2 * 8;
            let dst = if MODE == 3 {
                let bounds = if n == 16384 {
                    [0, 2048, 4096, 10240, n as usize]
                } else {
                    [0, 6144, 7168, 13312, n as usize]
                };
                let s = if r < bounds[1] {
                    0
                } else if r < bounds[2] {
                    1
                } else if r < bounds[3] {
                    2
                } else {
                    3
                };
                y.add(bounds[s] * t as usize + col * (bounds[s + 1] - bounds[s]) + r - bounds[s])
            } else {
                y.add(col * n as usize + r)
            };
            let scale = 1.0 / (*gain.add(col) * divisor);
            let mut val = sum[z][j] * scale;
            if MODE == 2 {
                val = val * sigmoid(val) * (up[z][j] * scale);
            }
            if MODE == 1 {
                val += bf(*dst);
            }
            *dst = round(val);
        }
    }; 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
}
macro_rules! native_entry {
    ($name:ident,$mode:expr,$tiles:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            w: *const [u32; 4],
            sw: *const u32,
            x: *const [u32; 2],
            sx: *const u32,
            gain: *const f32,
            y: *mut u16,
            n: u32,
            k: u32,
            t: u32,
            divisor: f32,
        ) {
            native_projection::<$mode, $tiles>(w, sw, x, sx, gain, y, n, k, t, divisor);
        }
    };
}
native_entry!(native_prefill_add, 1, 4);
native_entry!(native_prefill_swiglu, 2, 12);
native_entry!(native_prefill_split, 3, 4);
