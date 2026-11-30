// Make the register indices compile-time constants. Dynamic indexing of a warp's
// fragments otherwise puts the query and output in thread-local device memory.
macro_rules! unroll_fragments {
    ($i:ident in [$($n:literal),+], $body:block) => { $({ let $i: usize = $n; $body })+ };
}
// Coalesced KV staging. A CTA transposes a whole 16-position tile before
// writing its contiguous tensor-core operands in aligned 16-byte stores.
#[inline(always)]
unsafe fn pack_kv_tile<const HEADS: usize>(
    pages: *const *mut u8,
    layer: u32,
    visible: usize,
    keys: *mut u16,
    values: *mut u16,
    first_head: usize,
) {
    let tile = block() / (2 * HEADS);
    let head = block() / 2 % HEADS;
    let side = block() % 2;
    let tid = thread();
    let lane = tid % 32;
    let shared: u32;
    asm!("{{.shared .align 16 .b8 operand[8192];mov.u32 {},operand;}}",out(reg32)shared,options(nostack));
    for row in (tid / 32..16).step_by(4) {
        let pos = tile * 16 + row;
        let fragment = if pos < visible {
            KvFragment::load(
                kv_head_addr(pages, layer, pos, side, first_head + head),
                lane,
            )
        } else {
            KvFragment {
                codes: 0,
                scales: [0; 4],
            }
        };
        for j in 0..4 {
            let (lo, hi) = decoded_kv_pair(&fragment, j, lane);
            for (sub, val) in [lo, hi].into_iter().enumerate() {
                let d = lane + (j * 2 + sub) * 32;
                // The key is the B operand of Q*K^T, the value is the B operand of P*V.
                let operand_index = if side == 0 {
                    ((d / 16 * 2 + row / 8) * 32 + row % 8 * 4 + d % 8 / 2) * 4
                        + d % 16 / 8 * 2
                        + d % 2
                } else {
                    (d / 8 * 32 + d % 8 * 4 + row % 8 / 2) * 4 + row / 8 * 2 + row % 2
                };
                asm!("st.shared.u16 [{}],{};",in(reg32)(shared+operand_index as u32*2),in(reg16)round(val),options(nostack));
            }
        }
    }
    asm!("bar.sync 0;", options(nostack));
    let dst = (if side == 0 { keys } else { values })
        .add((tile * HEADS + head) * 4096)
        .cast::<[u32; 4]>();
    for i in (tid..512).step_by(128) {
        let (a, b, c, d): (u32, u32, u32, u32);
        asm!("ld.shared.v4.b32 {{{},{},{},{}}},[{}];",out(reg32)a,out(reg32)b,out(reg32)c,out(reg32)d,in(reg32)(shared+(i*16)as u32),options(nostack,readonly));
        asm!("st.global.v4.b32 [{}],{{{},{},{},{}}};",in(reg64)dst.add(i),in(reg32)a,in(reg32)b,in(reg32)c,in(reg32)d,options(nostack));
    }
}

// The long-context variant reuses the same scratch for each KV head.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_pack_tiles(
    p: *const *mut u8,
    l: u32,
    s: *const u32,
    t: u32,
    k: *mut u16,
    v: *mut u16,
) {
    pack_kv_tile::<4>(p, l, *s as usize + t as usize, k, v, 0);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_pack_head(
    p: *const *mut u8,
    l: u32,
    s: *const u32,
    t: u32,
    k: *mut u16,
    v: *mut u16,
    head: u32,
) {
    pack_kv_tile::<1>(p, l, *s as usize + t as usize, k, v, head as usize);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_tensor_prefill(
    q: *const u16,
    k: *const [u32; 2],
    v: *const [u32; 2],
    y: *mut u16,
    s: *const u32,
    t: u32,
) {
    tensor_prefill::<4, false>(core::ptr::null_mut(), 0, 0, 0, q, k, v, y, s, t);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_tensor_head(
    q: *const u16,
    k: *const [u32; 2],
    v: *const [u32; 2],
    y: *mut u16,
    s: *const u32,
    t: u32,
    head: u32,
) {
    tensor_prefill::<1, false>(core::ptr::null_mut(), 0, 0, head as usize, q, k, v, y, s, t);
}

#[inline(always)]
unsafe fn quad_peer(v: f32, distance: u32) -> f32 {
    let other: f32;
    asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;",out(reg32)other,in(reg32)v,in(reg32)distance,options(nostack,nomem));
    other
}

// Each packed K or V tile holds 16 positions of 256 BF16 channels.
const PREFILL_OPERAND_BYTES: u32 = 16 * 256 * 2;
const PREFILL_QUERY_FRAGMENTS_IN_SHARED: usize = 7;

#[inline(always)]
unsafe fn shared_operand(shared: u32, index: usize) -> [u32; 2] {
    let (a, b): (u32, u32);
    asm!("ld.shared.v2.b32 {{{0},{1}}},[{2}];",out(reg32)a,out(reg32)b,in(reg32)(shared+(index*8) as u32),options(nostack,readonly));
    [a, b]
}

#[inline(always)]
unsafe fn stage_operands(shared: u32, k: *const [u32; 2], v: *const [u32; 2]) {
    for step in 0..4 {
        let index = thread() + step * 128;
        let offset = (index * 16) as u32;
        asm!("cp.async.cg.shared.global [{}],[{}],16;",in(reg32)(shared+offset),in(reg64)k.add(index*2),options(nostack));
        asm!("cp.async.cg.shared.global [{}],[{}],16;",in(reg32)(shared + PREFILL_OPERAND_BYTES + offset),in(reg64)v.add(index*2),options(nostack));
    }
    asm!("cp.async.commit_group;", options(nostack));
}

#[inline(always)]
unsafe fn prefill_tile<const SHARED: bool, const HEADS: usize>(
    tile: usize,
    base: usize,
    shared: u32,
    k: *const [u32; 2],
    v: *const [u32; 2],
    shared_query: u32,
    lane: usize,
    qr: usize,
    start: usize,
    tokens: u32,
    query: &[[u32; 4]; 16],
    peaks: &mut [f32; 2],
    sums: &mut [f32; 2],
    accum: &mut [[f32; 4]; 32],
) {
    let mut scores = [[0.; 4]; 2];
    unroll_fragments!(d in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15], {
        let a = if HEADS == 1 && d < PREFILL_QUERY_FRAGMENTS_IN_SHARED {
            let (q0, q1, q2, q3): (u32,u32,u32,u32);
            asm!("ld.shared.v4.b32 {{{},{},{},{}}},[{}];",out(reg32)q0,out(reg32)q1,out(reg32)q2,out(reg32)q3,in(reg32)(shared_query+((d*128+thread())*16) as u32),options(nostack,readonly));
            [q0, q1, q2, q3]
        } else { query[d] };
        for n in 0..2 {
            let slot = (d * 2 + n) * 32 + lane;
            let b = if SHARED { shared_operand(shared, slot) } else { *k.add(base + slot) };
            accumulate(&mut scores[n], a, b[0], b[1]);
        }
    });
    let mut weights = [0u32; 4];
    let mut keep = [0.; 2];
    for r in 0..2 {
        let last = start + (qr + r * 8).min(tokens as usize - 1);
        let mut high = peaks[r];
        for n in 0..2 {
            for j in 0..2 {
                let z = &mut scores[n][r * 2 + j];
                *z = if SHARED || tile * 16 + n * 8 + lane % 4 * 2 + j <= last {
                    *z * 0.0625
                } else {
                    f32::NEG_INFINITY
                };
                high = high.max(*z);
            }
        }
        high = high.max(quad_peer(high, 1));
        high = high.max(quad_peer(high, 2));
        keep[r] = exp(peaks[r] - high);
        let mut sum = 0.;
        for n in 0..2 {
            let a = exp(scores[n][r * 2] - high);
            let b = exp(scores[n][r * 2 + 1] - high);
            sum += a + b;
            weights[n * 2 + r] = u32::from(round(a)) | (u32::from(round(b)) << 16);
        }
        sum += quad_peer(sum, 1);
        sum += quad_peer(sum, 2);
        sums[r] = sums[r] * keep[r] + sum;
        peaks[r] = high;
    }
    // The running maxima usually stay fixed over long stretches of keys.
    // An unchanged row has an exact scale of one.
    if keep[0] != 1. || keep[1] != 1. {
        unroll_fragments!(d in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31], {
            for j in 0..4 { accum[d][j] *= keep[j/2]; }
        });
    }
    unroll_fragments!(d in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31], {
        let slot = d * 32 + lane;
        let b = if SHARED { shared_operand(shared + PREFILL_OPERAND_BYTES, slot) } else { *v.add(base + slot) };
        accumulate(&mut accum[d], weights, b[0], b[1]);
    });
}

#[inline(always)]
unsafe fn tensor_prefill<const HEADS: usize, const STRIPED: bool>(
    scratch: *mut [f32; 4],
    begin: usize,
    span: usize,
    first_head: usize,
    q: *const u16,
    k: *const [u32; 2],
    v: *const [u32; 2],
    y: *mut u16,
    start: *const u32,
    tokens: u32,
) {
    let warp = index() / 32;
    let h = first_head * 6 + warp % (HEADS * 6);
    let t0 = warp / (HEADS * 6) * 16;
    if t0 >= tokens as usize {
        return;
    }
    let lane = thread() % 32;
    let qr = t0 + lane / 4;
    let start = *start as usize;
    let mut query = [[0u32; 4]; 16];
    unroll_fragments!(d in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15], {
        for j in 0..4 {
            let t = qr + j % 2 * 8;
            if t < tokens as usize {
                let ch = d * 16 + lane % 4 * 2 + j / 2 * 8;
                query[d][j] = *q.add((t * 24 + h) * 256 + ch).cast::<u32>();
            }
        }
    });
    // Keep seven query fragments per lane in on-chip memory. This leaves room
    // for the asynchronous-copy addresses and the 128 FP32 accumulators.
    let mut shared_query = 0u32;
    if HEADS == 1 {
        asm!("{{.shared .align 16 .b8 query_fragments[{bytes}]; mov.u32 {},query_fragments;}}",out(reg32)shared_query, bytes=const PREFILL_QUERY_FRAGMENTS_IN_SHARED*128*16,options(nostack));
        for d in 0..PREFILL_QUERY_FRAGMENTS_IN_SHARED {
            let a = query[d];
            asm!("st.shared.v4.b32 [{}],{{{},{},{},{}}};",in(reg32)(shared_query+((d*128+thread())*16) as u32),in(reg32)a[0],in(reg32)a[1],in(reg32)a[2],in(reg32)a[3],options(nostack));
            query[d] = [0; 4];
        }
    }
    let mut accum = [[0.; 4]; 32];
    let mut peaks = [f32::NEG_INFINITY; 2];
    let mut sums = [0.; 2];
    let end = start + (t0 + 16).min(tokens as usize);
    // Each stripe resumes the identical FP32 online-softmax state. Warps that
    // reach their causal end write the final output once and skip later stripes.
    if STRIPED && begin > 0 {
        if begin >= end {
            return;
        }
        unroll_fragments!(d in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31], {
            accum[d] = *scratch.add((warp*33+d)*32+lane);
        });
        let state = *scratch.add((warp * 33 + 32) * 32 + lane);
        peaks = [state[0], state[1]];
        sums = [state[2], state[3]];
    }
    let hi = if STRIPED { end.min(begin + span) } else { end };
    let first = begin / 16;
    let mut first_direct_tile = first;
    if HEADS == 1 {
        let first_warp = block() * 4;
        let shared_end = (start + first_warp / 6 * 16).min(hi) / 16;
        let all_warps_active = (first_warp + 3) / 6 * 16 < tokens as usize;
        if all_warps_active && first < shared_end {
            let shared: u32;
            asm!("{{.shared .align 16 .b8 prefill_stage[{bytes}];mov.u32 {},prefill_stage;}}",out(reg32)shared, bytes=const 4*PREFILL_OPERAND_BYTES,options(nostack));
            // The copy and CTA barrier are uniform over this fully visible prefix.
            // A block containing an inactive warp uses the direct path.
            stage_operands(shared, k.add(first * 1024), v.add(first * 1024));
            for tile in first..shared_end {
                let index = (tile - first) % 2;
                let current = shared + index as u32 * 2 * PREFILL_OPERAND_BYTES;
                // The barrier also releases the previous slot for reuse by all warps.
                asm!("cp.async.wait_group 0; bar.sync 0;", options(nostack));
                if tile + 1 < shared_end {
                    let next = shared + (1 - index) as u32 * 2 * PREFILL_OPERAND_BYTES;
                    stage_operands(next, k.add((tile + 1) * 1024), v.add((tile + 1) * 1024));
                }
                prefill_tile::<true, HEADS>(
                    tile,
                    0,
                    current,
                    k,
                    v,
                    shared_query,
                    lane,
                    qr,
                    start,
                    tokens,
                    &query,
                    &mut peaks,
                    &mut sums,
                    &mut accum,
                );
            }
            first_direct_tile = shared_end;
        }
    }
    for tile in first_direct_tile..hi.div_ceil(16) {
        let base = (tile * HEADS + h / 6 - first_head) * 1024;
        prefill_tile::<false, HEADS>(
            tile,
            base,
            0,
            k,
            v,
            shared_query,
            lane,
            qr,
            start,
            tokens,
            &query,
            &mut peaks,
            &mut sums,
            &mut accum,
        );
    }
    if STRIPED && hi < end {
        unroll_fragments!(d in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31], {
            *scratch.add((warp*33+d)*32+lane)=accum[d];
        });
        *scratch.add((warp * 33 + 32) * 32 + lane) = [peaks[0], peaks[1], sums[0], sums[1]];
        return;
    }
    unroll_fragments!(d in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31], {
        for j in 0..4 {
            let t = qr + j/2 * 8;
            if t < tokens as usize {
                *y.add((t * 24 + h) * 256 + d * 8 + lane % 4 * 2 + j % 2) = round(accum[d][j] / sums[j/2]);
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_controls_tensor(
    x: *const u16,
    a: *const u16,
    b: *const u16,
    alog: *const f32,
    bias: *const f32,
    ctrl: *mut f32,
    tokens: u32,
) {
    let warp = index() / 32;
    let token_base = warp / 3 * 8;
    if token_base >= tokens as usize {
        return;
    }
    let lane = thread() % 32;
    let head_base = warp % 3 * 16;
    let row = head_base + lane / 4;
    let token = token_base + lane / 4;
    let mut av = [0.; 4];
    let mut bv = [0.; 4];
    for tile in 0..320 {
        let k = tile * 16 + lane % 4 * 2;
        let weights = |p: *const u16| {
            let base = p.add(row * 5120 + k).cast::<u32>();
            [
                *base,
                *base.add(8 * 2560),
                *base.add(4),
                *base.add(8 * 2560 + 4),
            ]
        };
        let (lo, hi) = input_fragment(x, token, k, 5120, tokens as usize);
        accumulate(&mut av, weights(a), lo, hi);
        accumulate(&mut bv, weights(b), lo, hi);
    }
    for j in 0..4 {
        let t = token_base + lane % 4 * 2 + j % 2;
        if t < tokens as usize {
            let h = row + j / 2 * 8;
            let u = av[j] + *bias.add(h);
            let softplus = if u > 20. {
                u
            } else if u < -15. {
                exp(u)
            } else {
                ln(1. + exp(u))
            };
            *ctrl.add((t * 48 + h) * 2) = exp(-exp(*alog.add(h)) * softplus);
            *ctrl.add((t * 48 + h) * 2 + 1) = sigmoid(bv[j]);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_stripe(
    q: *const u16,
    k: *const [u32; 2],
    v: *const [u32; 2],
    y: *mut u16,
    s: *const u32,
    t: u32,
    h: u32,
    scratch: *mut [f32; 4],
    begin: u32,
    span: u32,
) {
    tensor_prefill::<1, true>(
        scratch,
        begin as usize,
        span as usize,
        h as usize,
        q,
        k,
        v,
        y,
        s,
        t,
    );
}
