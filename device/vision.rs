#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn bias(x: *mut u16, b: *const u16, width: u32, len: u32) {
    if width == 0 {
        return;
    }
    let i = index();
    if i < len as usize {
        *x.add(i) = round(bf(*x.add(i)) + bf(*b.add(i % width as usize)))
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn layernorm(
    x: *const u16,
    w: *const u16,
    b: *const u16,
    out: *mut u16,
    rows: u32,
) {
    let row = index() / 32;
    if row >= rows as usize {
        return;
    }
    let lane = thread() % 32;
    let mut sum = 0.;
    for c in (lane..1152).step_by(32) {
        sum += bf(*x.add(row * 1152 + c))
    }
    let mean = warp_sum(sum) / 1152.;
    let mut var = 0.;
    for c in (lane..1152).step_by(32) {
        let a = bf(*x.add(row * 1152 + c)) - mean;
        var = fma(a, a, var)
    }
    let inv = rsqrt(warp_sum(var) / 1152. + 1e-6);
    for c in (lane..1152).step_by(32) {
        *out.add(row * 1152 + c) = round(fma(
            (bf(*x.add(row * 1152 + c)) - mean) * inv,
            bf(*w.add(c)),
            bf(*b.add(c)),
        ))
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn positional(
    x: *mut u16,
    table: *const u16,
    ids: *const u32,
    coeff: *const f32,
    count: u32,
) {
    let i = index();
    if i >= count as usize * 1152 {
        return;
    }
    let row = i / 1152;
    let col = i % 1152;
    let mut a = 0.;
    for j in 0..4 {
        a = fma(
            bf(*table.add(*ids.add(row * 4 + j) as usize * 1152 + col)),
            *coeff.add(row * 4 + j),
            a,
        )
    }
    *x.add(i) = round(bf(*x.add(i)) + a);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn vision_rope(
    x: *mut u16,
    coords: *const u32,
    freq: *const f32,
    count: u32,
) {
    let i = index();
    if i >= count as usize * 16 * 36 {
        return;
    }
    let d = i % 36;
    let h = i / 36;
    let pos = *coords.add(h / 16 * 2 + d / 18);
    let angle = pos as f32 * *freq.add(d % 18);
    let (c, s): (f32, f32);
    asm!("cos.approx.f32 {}, {};",out(reg32)c,in(reg32)angle,options(nostack,nomem,pure));
    asm!("sin.approx.f32 {}, {};",out(reg32)s,in(reg32)angle,options(nostack,nomem,pure));
    let p = x.add(h * 72 + d);
    let (l, r) = (bf(*p), bf(*p.add(36)));
    *p = round(l * c - r * s);
    *p.add(36) = round(l * s + r * c);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn vision_attention(
    q: *const u16,
    k: *const u16,
    v: *const u16,
    out: *mut u16,
    count: u32,
) {
    let owner = index() / 32;
    if owner >= count as usize * 16 {
        return;
    }
    let head = owner % 16;
    let lane = thread() % 32;
    let mut top = f32::NEG_INFINITY;
    let mut den = 0.;
    let mut acc = [0.; 3];
    for j in 0..count as usize {
        let base = j * 1152 + head * 72;
        let mut dot = 0.;
        for d in (lane..72).step_by(32) {
            dot = fma(bf(*q.add(owner * 72 + d)), bf(*k.add(base + d)), dot)
        }
        let score = warp_sum(dot) * 0.1178511302;
        let n = top.max(score);
        let a = exp(top - n);
        let b = exp(score - n);
        den = den * a + b;
        top = n;
        for d in (lane..72).step_by(32) {
            acc[d / 32] = fma(b, bf(*v.add(base + d)), acc[d / 32] * a)
        }
    }
    for d in (lane..72).step_by(32) {
        *out.add(owner * 72 + d) = round(acc[d / 32] / den)
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gelu(x: *mut u16, len: u32, exact: u32) {
    let i = index();
    if i >= len as usize {
        return;
    }
    let a = bf(*x.add(i));
    let value = if exact == 0 {
        a * sigmoid(1.5957691216 * (a + 0.044715 * a * a * a))
    } else {
        // erf approximation with a maximum absolute error below 1.5e-7.
        let z = a.abs() * core::f32::consts::FRAC_1_SQRT_2;
        let t = 1. / (1. + 0.3275911 * z);
        let tail = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * exp(-z * z);
        0.5 * a * if a < 0. { tail } else { 2. - tail }
    };
    *x.add(i) = round(value);
}
