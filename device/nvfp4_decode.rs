// A B operand is an 8-column by 64-element tile: 64 code words and
// eight words of four E4M3 scales. Both QK and PV use the same MMA layout.
const FP4_B_WORDS: usize = 72;
const FP4_HEAD_WORDS: usize = 32 * FP4_B_WORDS;

#[inline(always)]
fn attention_scale(peak: f32) -> (u8, f32) {
    if peak == 0. {
        return (0, 0.);
    }
    let scale = scale8((peak / 6.).clamp(1. / 512., 448.));
    (scale, 1. / e4(scale))
}

#[inline(always)]
fn pack_eight(x: &[f32; 8], inv: f32) -> u32 {
    u32::from_le_bytes(core::array::from_fn(|j| {
        pack_pair(x[2 * j] * inv, x[2 * j + 1] * inv)
    }))
}

// Each block owns every packed word in one 64-position tile for one head and side.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn pack_decode_nvfp4(
    pages: *const *mut u8,
    layer: u32,
    keys: *mut u32,
    values: *mut u32,
) {
    let tile = block() / 8;
    let head = block() / 2 % 4;
    let tid = thread();
    let lane = tid % 32;
    let base = (tile * 4 + head) * FP4_HEAD_WORDS;
    if block() % 2 == 0 {
        // Keys already have the target scales. Only transpose their FP4 codes.
        for row in (tid / 32..64).step_by(16) {
            let raw = kv_head_addr(pages, layer, tile * 64 + row, 0, head);
            let mut word = 0;
            for i in 0..8 {
                let x = *raw.add(16).cast::<u32>().add(lane % 4 * 8 + i);
                word |= (x >> (lane / 4 * 4) & 15) << (i * 4);
            }
            let b = keys.add(base + (row / 8 * 4 + lane / 8) * FP4_B_WORDS);
            *b.add((row % 8 * 4 + lane % 4) * 2 + lane % 8 / 4) = word;
            if lane % 8 == 0 {
                *b.add(64 + row % 8) = *raw.cast::<u32>().add(lane / 8);
            }
        }
        return;
    }
    let shared: u32;
    asm!("{{.shared .align 16 .b8 vt[32768];mov.u32 {},vt;}}",out(reg32)shared,options(nostack));
    for row in (tid / 32..64).step_by(16) {
        let raw = kv_head_addr(pages, layer, tile * 64 + row, 1, head);
        let frag = KvFragment::load(raw, lane);
        for j in 0..4 {
            let pair = decoded_kv_bits(&frag, j, lane);
            let slot = (j * 64 + row) * 32 + (lane ^ (row / 16 * 8));
            asm!("st.shared.u32 [{}],{};",in(reg32)(shared+(slot*4) as u32),in(reg32)pair,options(nostack));
        }
    }
    asm!("bar.sync 0;", options(nostack));

    // Adjacent lanes cover the four time groups; XOR keeps their shared
    // reads in distinct banks when the groups address the same channel.
    let pair_index = tid / 4;
    let g = tid % 4;
    let channel = pair_index / 32 * 64 + pair_index % 32;
    let first = (pair_index / 32 * 64 + g * 16) * 32 + (pair_index % 32 ^ (g * 8));
    let mut pairs = [0u32; 16];
    let mut peaks = 0u32;
    for (row, slot) in pairs.iter_mut().enumerate() {
        let pair: u32;
        asm!("ld.shared.u32 {},[{}];",out(reg32)pair,in(reg32)(shared+((first+row*32)*4) as u32),options(nostack,readonly));
        *slot = pair;
        // Reduce both channel magnitudes with the same NaN behavior as f32::max.
        asm!("max.bf16x2 {},{},{};",out(reg32)peaks,in(reg32)peaks,in(reg32)(pair & 0x7fff7fff),options(nostack,nomem,pure));
    }
    for part in 0..2 {
        let d = channel + part * 32;
        let (scale, inv) = attention_scale(bf((peaks >> (part * 16)) as u16));
        let b = values.add(base + d / 8 * FP4_B_WORDS);
        *b.add(64).cast::<u8>().add(d % 8 * 4 + g) = scale;
        for half in 0..2 {
            let x = core::array::from_fn(|i| bf((pairs[half * 8 + i] >> (part * 16)) as u16));
            *b.add((d % 8 * 4 + g % 2 * 2 + half) * 2 + g / 2) = pack_eight(&x, inv);
        }
    }
}

#[inline(always)]
unsafe fn quad_word(v: u32, lane: usize) -> u32 {
    let other: u32;
    asm!("shfl.sync.idx.b32 {},{},{},0x1c03,0xffffffff;",out(reg32)other,in(reg32)v,in(reg32)lane as u32,options(nostack,nomem));
    other
}

#[inline(always)]
unsafe fn decode_query(
    q: *const u16,
    head: usize,
    qr: usize,
    lane: usize,
    t: usize,
    k: usize,
) -> ([u32; 4], u32) {
    let mut a = [0; 4];
    let mut scales = [0u32; 2];
    for row in 0..2 {
        let r = qr + row * 8;
        for half in 0..2 {
            let mut x = [0.; 8];
            let mut peak = 0f32;
            if r / 6 < t {
                let input = q.add(
                    ((r / 6 * 24 + head * 6 + r % 6) * 256) + k * 64 + half * 32 + lane % 4 * 8,
                );
                for j in 0..8 {
                    x[j] = bf(*input.add(j));
                    peak = peak.max(x[j].abs());
                }
            }
            let (s, inv) = attention_scale(peak.max(quad_peer(peak, 1)));
            a[half * 2 + row] = pack_eight(&x, inv);
            let left = quad_word(s as u32, 0);
            let right = quad_word(s as u32, 2);
            scales[row] |= (left | right << 8) << (half * 16);
        }
    }
    (a, scales[lane % 2])
}

#[inline(always)]
unsafe fn gather_prob_bytes(v: u32, lane: usize) -> u32 {
    let shift = lane % 4 * 8;
    let bytes = core::array::from_fn(|i| (quad_word(v, i) >> shift) as u8);
    u32::from_le_bytes(bytes)
}

#[inline(always)]
unsafe fn nvfp4_b(base: *const u32, tile: usize, lane: usize) -> ([u32; 2], u32) {
    let b = base.add(tile * FP4_B_WORDS);
    (
        native_x(b.cast::<[u32; 2]>().add(lane)),
        *b.add(64 + lane / 4),
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn tensor_decode_nvfp4(
    q: *const u16,
    keys: *const u32,
    values: *const u32,
    partial: *mut f32,
    tokens: u32,
) {
    let warp = index() / 32;
    let lane = thread() % 32;
    let t = tokens as usize;
    let groups = (t * 6).div_ceil(16).max(1);
    let head = warp / groups;
    if head >= 4 {
        return;
    }
    let qr = warp % groups * 16 + lane / 4;
    let mut query = [([0; 4], 0); 4];
    unroll_fragments!(k in [0,1,2,3], {
        query[k] = decode_query(q, head, qr, lane, t, k);
    });
    let mut accum = [[0.; 4]; 32];
    let mut peaks = [f32::NEG_INFINITY; 2];
    let mut sums = [0.; 2];
    // Probability gain is an exact power of two. It preserves small block
    // scales in E4M3, and is removed before the existing FP32 partial merge.
    const GAIN: f32 = 256.;
    for tile in batch() * 4..(batch() + 1) * 4 {
        let base = (tile * 4 + head) * FP4_HEAD_WORDS;
        let mut scores = [[0.; 4]; 8];
        unroll_fragments!(n in [0,1,2,3,4,5,6,7], {
            unroll_fragments!(k in [0,1,2,3], {
                let (operand, scale) = nvfp4_b(keys.add(base), n * 4 + k, lane);
                nvfp4_product(&mut scores[n], query[k].0, operand, query[k].1, scale);
            });
        });
        let mut a = [0u32; 4];
        let mut sa = [0u32; 2];
        let mut keep = [0.; 2];
        for r in 0..2 {
            let mut high = peaks[r];
            for score in &scores {
                high = high.max(score[2 * r].max(score[2 * r + 1]) * 0.0625);
            }
            high = high.max(quad_peer(high, 1));
            high = high.max(quad_peer(high, 2));
            keep[r] = exp(peaks[r] - high);
            peaks[r] = high;
            let mut sum = 0.;
            for half in 0..2 {
                let mut packed = 0u32;
                for pair in 0..2 {
                    let g = half * 2 + pair;
                    let mut p = [0.; 4];
                    let mut peak = 0f32;
                    for j in 0..4 {
                        let value = exp(scores[g * 2 + j / 2][2 * r + j % 2] * 0.0625 - high);
                        sum += value;
                        p[j] = value * GAIN;
                        peak = peak.max(p[j]);
                    }
                    peak = peak.max(quad_peer(peak, 1));
                    peak = peak.max(quad_peer(peak, 2));
                    let (scale, inv) = attention_scale(peak);
                    sa[r] |= u32::from(scale) << (g * 8);
                    for n in 0..2 {
                        packed |= u32::from(pack_pair(p[n * 2] * inv, p[n * 2 + 1] * inv))
                            << ((pair * 2 + n) * 8);
                    }
                }
                a[half * 2 + r] = gather_prob_bytes(packed, lane);
            }
            sum += quad_peer(sum, 1);
            sum += quad_peer(sum, 2);
            sums[r] = sums[r] * keep[r] + sum;
        }
        unroll_fragments!(d in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31], {
            for j in 0..4 {
                accum[d][j] *= keep[j / 2];
            }
            let (operand, scale) = nvfp4_b(values.add(base), d, lane);
            nvfp4_product(&mut accum[d], a, operand, sa[lane % 2], scale);
        });
    }
    unroll_fragments!(d in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31], {
        for j in 0..4 {
            let row = qr + j / 2 * 8;
            if row / 6 < t {
                let owner = (batch() * t + row / 6) * 24 + head * 6 + row % 6;
                let dst = partial.add(owner * 258);
                if d == 0 && j % 2 == 0 && lane % 4 == 0 {
                    *dst = peaks[j / 2];
                    *dst.add(1) = sums[j / 2];
                }
                *dst.add(2 + d * 8 + lane % 4 * 2 + j % 2) = accum[d][j] / GAIN;
            }
        }
    });
}
