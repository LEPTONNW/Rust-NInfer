#[inline(always)]
unsafe fn decoded_kv_bits(fragment: &KvFragment, j: usize, lane: usize) -> u32 {
    let scales = fragment.scales[j] >> (lane / 16 * 8);
    let two = (scales as u8 as u16) | (((scales >> 16) as u8 as u16) << 8);
    let codes = ((fragment.codes >> (j * 8)) as u8) as u16;
    let pair: u32;
    asm!("{{.reg .b8 lo,hi; .reg .b32 w,s; mov.b16 {{lo,hi}}, {1}; cvt.rn.bf16x2.e2m1x2 w,lo; cvt.rn.bf16x2.e4m3x2 s,{2}; mul.rn.bf16x2 {0},w,s;}}",out(reg32)pair,in(reg16)codes,in(reg16)two,options(nostack,nomem,pure));
    pair
}

#[inline(always)]
unsafe fn decoded_kv_pair(fragment: &KvFragment, j: usize, lane: usize) -> (f32, f32) {
    let pair = decoded_kv_bits(fragment, j, lane);
    (bf(pair as u16), bf((pair >> 16) as u16))
}

// Three query heads in a GQA group attend to the identical sequence of KV
// vectors. Decode each KV fragment once, preserving each head's sum order.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attend_grouped_prefill(
    q: *const u16,
    pages: *const *mut u8,
    y: *mut u16,
    layer: u32,
    start_ptr: *const u32,
    tokens: u32,
) {
    const HEADS: usize = 3;
    let group = index() / 32;
    let t = group / 8;
    if t >= tokens as usize {
        return;
    }
    let lane = thread() % 32;
    let head = group % 8 / 2;
    let row = group * HEADS * 256 + lane;
    let mut query = [[0.; 8]; HEADS];
    let mut acc = [[0.; 8]; HEADS];
    let mut peaks = [f32::NEG_INFINITY; HEADS];
    let mut sums = [0.; HEADS];
    for h in 0..HEADS {
        for j in 0..8 {
            query[h][j] = bf(*q.add(row + h * 256 + j * 32));
        }
    }
    for pos in 0..(*start_ptr as usize + t + 1) {
        let k = KvFragment::load(kv_head_addr(pages, layer, pos, 0, head), lane);
        let v = KvFragment::load(kv_head_addr(pages, layer, pos, 1, head), lane);
        let mut dots = [0.; HEADS];
        for j in 0..4 {
            let (lo, hi) = decoded_kv_pair(&k, j, lane);
            for h in 0..HEADS {
                dots[h] = fma(query[h][2 * j], lo, dots[h]);
                dots[h] = fma(query[h][2 * j + 1], hi, dots[h]);
            }
        }
        let mut old = [0.; HEADS];
        let mut new = [0.; HEADS];
        for h in 0..HEADS {
            let score = warp_sum(dots[h]) / 16.;
            let peak = peaks[h].max(score);
            old[h] = exp(peaks[h] - peak);
            new[h] = exp(score - peak);
            sums[h] = sums[h] * old[h] + new[h];
            peaks[h] = peak;
        }
        for j in 0..4 {
            let (lo, hi) = decoded_kv_pair(&v, j, lane);
            for h in 0..HEADS {
                acc[h][2 * j] = fma(new[h], lo, acc[h][2 * j] * old[h]);
                acc[h][2 * j + 1] = fma(new[h], hi, acc[h][2 * j + 1] * old[h]);
            }
        }
    }
    for h in 0..HEADS {
        for j in 0..8 {
            *y.add(row + h * 256 + j * 32) = round(acc[h][j] / sums[h]);
        }
    }
}

// Eight warps share a context tile. Each produces a stable local softmax,
// then the CTA rescales their eight partial sums against the common maximum.
#[inline(always)]
unsafe fn parallel_kv<const TREE: bool, const ROWS: usize>(
    first_tile: usize,
    q: *const u16,
    pages: *const *mut u8,
    partial: *mut f32,
    layer: u32,
    start: *const u32,
    tokens: u32,
    width: u32,
    layout: *const i32,
) {
    let owner = block() * ROWS;
    let tid = thread();
    let warp = tid / 32;
    let lane = tid % 32;
    let head = owner % 24 / 6;
    let start = *start as usize;
    let tile = first_tile + batch();
    let begin = tile * width as usize;
    let end = (begin + width as usize).min(start + owner / 24 + 1);
    if begin >= end {
        if tid == 0 {
            for h in 0..ROWS {
                let dst = partial.add((tile * tokens as usize * 24 + owner + h) * 258);
                *dst = f32::NEG_INFINITY;
                *dst.add(1) = 0.;
            }
        }
        return;
    }
    let mut query = [[0.; 8]; ROWS];
    let mut acc = [[0.; 8]; ROWS];
    let mut peaks = [f32::NEG_INFINITY; ROWS];
    let mut totals = [0.; ROWS];
    for h in 0..ROWS {
        for j in 0..8 {
            query[h][j] = bf(*q.add((owner + h) * 256 + j * 32 + lane));
        }
    }
    let mask = if TREE {
        *layout.add(8 + owner / 24) as u32
    } else {
        0
    };
    let mut pos = begin + warp;
    while pos < end {
        if TREE && pos >= start && mask & (1u32 << (pos - start)) == 0 {
            pos += 8;
            continue;
        }
        let key = KvFragment::load(kv_head_addr(pages, layer, pos, 0, head), lane);
        let mut dots = [0.; ROWS];
        for j in 0..4 {
            let (a, b) = decoded_kv_pair(&key, j, lane);
            for h in 0..ROWS {
                dots[h] = fma(query[h][j * 2], a, dots[h]);
                dots[h] = fma(query[h][j * 2 + 1], b, dots[h]);
            }
        }
        let mut old = [0.; ROWS];
        let mut weight = [0.; ROWS];
        for h in 0..ROWS {
            let score = warp_sum(dots[h]) / 16.;
            let peak = peaks[h].max(score);
            old[h] = exp(peaks[h] - peak);
            weight[h] = exp(score - peak);
            totals[h] = fma(old[h], totals[h], weight[h]);
            peaks[h] = peak;
        }
        let val = KvFragment::load(kv_head_addr(pages, layer, pos, 1, head), lane);
        for j in 0..4 {
            let (a, b) = decoded_kv_pair(&val, j, lane);
            for h in 0..ROWS {
                acc[h][j * 2] = fma(weight[h], a, old[h] * acc[h][j * 2]);
                acc[h][j * 2 + 1] = fma(weight[h], b, old[h] * acc[h][j * 2 + 1]);
            }
        }
        pos += 8;
    }
    let base: u32;
    asm!("{{.shared .align 8 .b8 scratch[8256]; mov.u32 {},scratch;}}",out(reg32)base,options(nostack));
    for h in 0..ROWS {
        let warp_addr = base + warp as u32 * 1032;
        if lane == 0 {
            asm!("st.shared.v2.f32 [{}],{{{},{}}};",in(reg32)warp_addr,in(reg32)peaks[h],in(reg32)totals[h],options(nostack));
        }
        for j in 0..8 {
            asm!("st.shared.f32 [{}],{};",in(reg32)(warp_addr+8+(lane+j*32)as u32*4),in(reg32)acc[h][j],options(nostack));
        }
        asm!("bar.sync 0;", options(nostack));
        let mut maxima = [0.; 8];
        let mut totals = [0.; 8];
        let mut global = f32::NEG_INFINITY;
        for j in 0..8 {
            asm!("ld.shared.v2.f32 {{{},{}}},[{}];",out(reg32)maxima[j],out(reg32)totals[j],in(reg32)(base+j as u32*1032),options(nostack,readonly));
            global = global.max(maxima[j]);
        }
        let mut value = 0.;
        let mut den = 0.;
        for j in 0..8 {
            if totals[j] > 0. {
                let factor = exp(maxima[j] - global);
                let v: f32;
                asm!("ld.shared.f32 {},[{}];",out(reg32)v,in(reg32)(base+j as u32*1032+8+tid as u32*4),options(nostack,readonly));
                value = fma(factor, v, value);
                den = fma(factor, totals[j], den);
            }
        }
        let dst = partial.add((tile * tokens as usize * 24 + owner + h) * 258);
        *dst.add(2 + tid) = value;
        if tid == 0 {
            *dst = global;
            *dst.add(1) = den;
        }
        if h + 1 < ROWS {
            asm!("bar.sync 0;", options(nostack));
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attend_parallel(
    q: *const u16,
    pages: *const *mut u8,
    partial: *mut f32,
    layer: u32,
    start: *const u32,
    tokens: u32,
    width: u32,
) {
    parallel_kv::<false, 1>(
        0,
        q,
        pages,
        partial,
        layer,
        start,
        tokens,
        width,
        core::ptr::null(),
    );
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn tree_parallel(
    q: *const u16,
    pages: *const *mut u8,
    partial: *mut f32,
    layer: u32,
    start: *const u32,
    tokens: u32,
    width: u32,
    layout: *const i32,
) {
    parallel_kv::<true, 1>(0, q, pages, partial, layer, start, tokens, width, layout);
}

// Two adjacent GQA heads share each decoded KV fragment. Each head keeps the
// original warp reduction order, including the DFlash2 candidate-tree mask.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attend_parallel_pair(
    q: *const u16,
    pages: *const *mut u8,
    partial: *mut f32,
    layer: u32,
    start: *const u32,
    tokens: u32,
    width: u32,
) {
    parallel_kv::<false, 2>(
        0,
        q,
        pages,
        partial,
        layer,
        start,
        tokens,
        width,
        core::ptr::null(),
    );
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn tree_parallel_pair(
    q: *const u16,
    pages: *const *mut u8,
    partial: *mut f32,
    layer: u32,
    start: *const u32,
    tokens: u32,
    width: u32,
    layout: *const i32,
) {
    parallel_kv::<true, 2>(0, q, pages, partial, layer, start, tokens, width, layout);
}

// Compute eight positions concurrently, then apply them in the original order.
// Each thread owns one output dimension; one warp prepares each position.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attend_exact_tail(
    q: *const u16,
    pages: *const *mut u8,
    out: *mut u16,
    layer: u32,
    start: *const u32,
    tokens: u32,
) {
    let owner = block();
    let row = owner / 24;
    if row >= tokens as usize {
        return;
    }
    let head = owner % 24 / 6;
    let tid = thread();
    let lane = tid % 32;
    let warp = tid / 32;
    let end = *start as usize + row + 1;
    let mut query = [0.; 8];
    for j in 0..8 {
        query[j] = bf(*q.add(owner * 256 + j * 32 + lane));
    }
    let shared: u32;
    asm!("{{.shared .align 16 .b8 tail_data[8224]; mov.u32 {},tail_data;}}",out(reg32)shared,options(nostack));
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.;
    let mut acc = 0.;
    for begin in (0..end).step_by(8) {
        let pos = begin + warp;
        if pos < end {
            let key = KvFragment::load(kv_head_addr(pages, layer, pos, 0, head), lane);
            let val = KvFragment::load(kv_head_addr(pages, layer, pos, 1, head), lane);
            let mut dot = 0.;
            for j in 0..4 {
                let (a, b) = decoded_kv_pair(&key, j, lane);
                dot = fma(query[2 * j], a, dot);
                dot = fma(query[2 * j + 1], b, dot);
                let (lo, hi) = decoded_kv_pair(&val, j, lane);
                let addr = shared + ((warp * 256 + j * 64 + lane) * 4) as u32;
                asm!("st.shared.f32 [{}],{}; st.shared.f32 [{}+128],{};",in(reg32)addr,in(reg32)lo,in(reg32)addr,in(reg32)hi,options(nostack));
            }
            let score = warp_sum(dot) / 16.;
            if lane == 0 {
                asm!("st.shared.f32 [{}],{};",in(reg32)(shared+8192+warp as u32*4),in(reg32)score,options(nostack));
            }
        }
        asm!("bar.sync 0;", options(nostack));
        for j in 0..(end - begin).min(8) {
            let score: f32;
            let value: f32;
            asm!("ld.shared.f32 {},[{}]; ld.shared.f32 {},[{}];",out(reg32)score,in(reg32)(shared+8192+j as u32*4),out(reg32)value,in(reg32)(shared+((j*256+tid)*4)as u32),options(nostack,readonly));
            let hi = max.max(score);
            let a = exp(max - hi);
            let b = exp(score - hi);
            sum = sum * a + b;
            acc = fma(b, value, acc * a);
            max = hi;
        }
        asm!("bar.sync 0;", options(nostack));
    }
    *out.add(owner * 256 + tid) = round(acc / sum);
}

// Historic tiles are handled by tensor_decode_nvfp4. Keep the tree mask and
// original FP32 reduction for the mutable suffix, starting at its first tile.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attend_packed_suffix(
    q: *const u16,
    pages: *const *mut u8,
    partial: *mut f32,
    layer: u32,
    start: *const u32,
    t: u32,
    layout: *const i32,
    first_tile: u32,
) {
    if layout.is_null() {
        parallel_kv::<false, 2>(
            first_tile as usize,
            q,
            pages,
            partial,
            layer,
            start,
            t,
            256,
            layout,
        );
    } else {
        parallel_kv::<true, 2>(
            first_tile as usize,
            q,
            pages,
            partial,
            layer,
            start,
            t,
            256,
            layout,
        );
    }
}
