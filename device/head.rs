// One warp streams a packed integer row, reusing each activation vector and group scale.
#[inline(always)]
unsafe fn quantized_vector<const BITS: usize, const ROWS: usize>(
    w: *const u8,
    sc: *const u16,
    x: *const u16,
    y: *mut u16,
    first: u32,
    n: u32,
    k: u32,
) {
    let row = index() / 32;
    if row >= n as usize {
        return;
    }
    let lane = thread() % 32;
    let width = k as usize;
    let stride = (width + 127) & !127;
    let base = (first as usize + row) * stride;
    let group = if BITS == 4 { 64 } else { 32 };
    let mut sums = [0.; ROWS];
    let mut col = lane * 8;
    while col < width {
        let codes = if BITS == 4 {
            *w.add((base + col) / 2).cast::<u32>() as u64
        } else {
            *w.add(base + col).cast::<u64>()
        };
        let scale = half(*sc.add((base + col) / group));
        let mut values = [0f32; 8];
        for j in 0..8 {
            let weight = if BITS == 4 {
                (((codes >> (j * 4)) as u8) << 4) as i8 as f32 / 16.
            } else {
                (codes >> (j * 8)) as i8 as f32
            };
            values[j] = weight * scale;
        }
        for r in 0..ROWS {
            let addr = x.add((batch() * ROWS + r) * width + col).cast::<[u32; 4]>();
            let xx = *addr;
            for j in 0..8 {
                sums[r] = fma(bf((xx[j / 2] >> (j % 2 * 16)) as u16), values[j], sums[r]);
            }
        }
        col += 256;
    }
    for r in 0..ROWS {
        let v = warp_sum(sums[r]);
        if lane == 0 {
            *y.add((batch() * ROWS + r) * n as usize + row) = round(v);
        }
    }
}
macro_rules! quant_entry {
    ($name:ident,$bits:expr,$rows:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            w: *const u8,
            s: *const u16,
            x: *const u16,
            y: *mut u16,
            first: u32,
            n: u32,
            k: u32,
            _div: f32,
        ) {
            quantized_vector::<$bits, $rows>(w, s, x, y, first, n, k);
        }
    };
}
quant_entry!(vector_q4, 4, 1);
quant_entry!(vector_q8, 8, 1);
quant_entry!(vector_q8x2, 8, 2);

quant_entry!(vector_q8x4, 8, 4);
quant_entry!(vector_q8x8, 8, 8);
// Convert a draft projection into the block-scaled FP4 layout at load time. Each
// half warp owns a group of sixteen. Source weights and all target projections stay intact.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn draft_nvfp4(
    w: *const i8,
    sc: *const u16,
    raw: *mut u8,
    scales: *mut u8,
    n: u32,
    k: u32,
) {
    let i = index();
    if k == 0 || i >= n as usize * k as usize / 2 {
        return;
    }
    let c = i * 2;
    let s = half(*sc.add(c / 32)) * 128.;
    let a = *w.add(c) as f32 * s;
    let b = *w.add(c + 1) as f32 * s;
    let mut peak = a.abs().max(b.abs());
    for off in [4u32, 2, 1] {
        let v: f32;
        asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;",out(reg32)v,in(reg32)peak,in(reg32)off,options(nostack,nomem));
        peak = peak.max(v);
    }
    let encoded: u16;
    asm!("cvt.rn.satfinite.e4m3x2.f32 {}, {}, {};",out(reg16)encoded,in(reg32)0f32,in(reg32)(peak/6.),options(nostack,nomem,pure));
    let code = encoded as u8;
    let div = e4(code);
    if i % 8 == 0 {
        *scales.add(scale_index(c / k as usize, c % k as usize, k as usize)) = code;
    }
    let pair: u16;
    asm!("{{.reg .b8 v; cvt.rn.satfinite.e2m1x2.f32 v,{1},{2}; mov.b16 {0},{{v,0}};}}",out(reg16)pair,in(reg32)(if div>0.{b/div}else{0.}),in(reg32)(if div>0.{a/div}else{0.}),options(nostack,nomem,pure));
    *raw.add(i) = pair as u8;
}

// Row-wise Cauchy-Schwarz envelope for the difference between the Q8 target
// and the temporary FP4 head. Include FP32 accumulation and reduction slack.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn head_error(
    w: *const i8,
    sc: *const u16,
    raw: *const u8,
    rs: *const u8,
    error: *mut f32,
    n: u32,
    k: u32,
) {
    let row = index() / 32;
    if row >= n as usize {
        return;
    }
    let lane = thread() % 32;
    let mut diff = 0.;
    let mut norm = 0.;
    for c in (lane..k as usize).step_by(32) {
        let i = row * k as usize + c;
        let exact = *w.add(i) as f32 * half(*sc.add(i / 32));
        let nibble = (*raw.add(i / 2) >> (4 * (i % 2))) & 15;
        let approx = e2(nibble) * e4(*rs.add(scale_index(row, c, k as usize))) / 128.;
        diff = fma(exact - approx, exact - approx, diff);
        norm = fma(exact, exact, norm);
    }
    let a = warp_sum(diff);
    let b = warp_sum(norm);
    if lane == 0 {
        *error.add(row) = 1.01 * positive_sqrt(a) + 0.01 * positive_sqrt(b) + 1e-6;
    }
}
#[inline(always)]
fn positive_sqrt(x: f32) -> f32 {
    let r: f32;
    unsafe {
        asm!("sqrt.rn.f32 {},{};",out(reg32)r,in(reg32)x,options(nostack,nomem,pure));
    }
    r
}
#[inline(always)]
unsafe fn exact_head_row(w: *const i8, s: *const u16, x: *const u16, row: usize) -> f32 {
    let lane = thread() % 32;
    let mut sum = 0.;
    for part in 0..20 {
        let col = part * 256 + lane * 8;
        let i = row * 5120 + col;
        let codes = *w.add(i).cast::<u64>();
        let scale = half(*s.add(i / 32));
        let act = *x.add(col).cast::<[u32; 4]>();
        for j in 0..8 {
            let a = bf((act[j / 2] >> (j % 2 * 16)) as u16);
            let weight = (codes >> (j * 8)) as i8 as f32 * scale;
            sum = fma(a, weight, sum);
        }
    }
    bf(round(warp_sum(sum)))
}
// One exact Q8 row supplies a lower bound on the maximum. Compute the
// activation norm in the same block, then retain every potentially tied row.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn head_cut(
    w: *const i8,
    sc: *const u16,
    h: *const u16,
    parts: *const u32,
    stats: *mut f32,
    groups: u32,
) {
    let tid = thread();
    let lane = tid % 32;
    let warp = tid / 32;
    let row = block();
    let x = h.add(row * 5120);
    let stats = stats.add(row * 2);
    let parts = parts.add(row * groups as usize * 2);
    if warp == 0 {
        let mut peak = f32::NEG_INFINITY;
        let mut id = u32::MAX;
        for i in (lane..groups as usize).step_by(32) {
            let candidate = *parts.add(i * 2 + 1);
            let score = f32::from_bits(*parts.add(i * 2));
            if better(peak, id, score, candidate) {
                peak = score;
                id = candidate;
            }
        }
        let (_, id) = warp_best(peak, id);
        let cutoff = if id < 248077 {
            exact_head_row(w, sc, x, id as usize)
        } else {
            f32::NEG_INFINITY
        };
        if lane == 0 {
            *stats = cutoff;
        }
    }
    let shared: u32;
    asm!("{{.shared .align 4 .b32 norms[8];mov.u32 {},norms;}}",out(reg32)shared,options(nostack));
    let mut dot = 0.;
    for j in 0..20 {
        let a = bf(*x.add(tid + j * 256));
        dot = fma(a, a, dot);
    }
    let ss = warp_sum(dot);
    if lane == 0 {
        asm!("st.shared.f32 [{}],{};",in(reg32)(shared+warp as u32*4),in(reg32)ss,options(nostack));
    }
    asm!("bar.sync 0;", options(nostack));
    if tid == 0 {
        let mut norm = 0.;
        for j in 0..8 {
            let v: f32;
            asm!("ld.shared.f32 {},[{}];",out(reg32)v,in(reg32)(shared+j*4),options(nostack,readonly));
            norm += v;
        }
        *stats.add(1) = positive_sqrt(norm);
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn screened_head(
    w: *const i8,
    s: *const u16,
    x: *const u16,
    approx: *const u16,
    stats: *const f32,
    error: *const f32,
    out: *mut u16,
    n: u32,
) {
    let row = index() / 32;
    if row >= n as usize {
        return;
    }
    let estimated = bf(*approx.add(row));
    let tolerance = (*stats.add(1)) * *error.add(row) + estimated.abs() * 0.01 + 0.001;
    let score = if estimated + tolerance < *stats {
        f32::NEG_INFINITY
    } else {
        exact_head_row(w, s, x, row)
    };
    if thread() % 32 == 0 {
        *out.add(row) = round(score);
    }
}
