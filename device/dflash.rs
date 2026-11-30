#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn df_capture(
    x: *const u16,
    features: *mut u16,
    slot: u32,
    tokens: u32,
) {
    let i = index();
    if i < tokens as usize * 5120 {
        *features.add((i / 5120 * 5 + slot as usize) * 5120 + i % 5120) = *x.add(i);
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn df_conv(
    x: *const u16,
    delta: *const u16,
    base: *const u16,
    out: *mut u16,
    t: u32,
    side: u32,
) {
    let i = index();
    if i >= t as usize * 5120 {
        return;
    }
    let c = i % 5120;
    let row = i / 5120;
    let b = base.add(side as usize * 10240 + c);
    let d = delta.add(row * 1280 + side as usize * 640 + c / 16);
    let mut v = (bf(*b) + bf(*d)) * bf(*x.add(i));
    if row > 0 {
        v = fma(bf(*b.add(5120)) + bf(*d.add(320)), bf(*x.add(i - 5120)), v);
    }
    if side != 0 {
        v += bf(*out.add(i));
    }
    *out.add(i) = round(v);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn df_rope(
    x: *mut u16,
    freq: *const f64,
    start: *const u32,
    heads: u32,
    t: u32,
) {
    let i = index();
    if heads == 0 || i >= t as usize * heads as usize * 64 {
        return;
    }
    let c = i % 64;
    let h = i / 64;
    let pos = *start as usize + h / heads as usize;
    let angle = pos as f64 * *freq.add(c);
    let turns: f64;
    asm!("cvt.rni.f64.f64 {}, {};",out(reg64)turns,in(reg64)(angle/core::f64::consts::TAU),options(nostack,nomem,pure));
    let small = (angle - turns * core::f64::consts::TAU) as f32;
    let (cos, sin): (f32, f32);
    asm!("cos.approx.f32 {}, {};",out(reg32)cos,in(reg32)small,options(nostack,nomem,pure));
    asm!("sin.approx.f32 {}, {};",out(reg32)sin,in(reg32)small,options(nostack,nomem,pure));
    let p = x.add(h * 128 + c);
    let a = bf(*p);
    let b = bf(*p.add(64));
    *p = round(a * cos - b * sin);
    *p.add(64) = round(b * cos + a * sin);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn df_append(
    k: *const u16,
    v: *const u16,
    ring: *mut u16,
    layer: u32,
    start: *const u32,
    t: u32,
) {
    let i = index();
    if i >= t as usize * 1024 {
        return;
    }
    let slot = (*start as usize + i / 1024) % 2048;
    let j = (layer as usize * 4096 + slot) * 1024 + i % 1024;
    *ring.add(j) = *k.add(i);
    *ring.add(j + 2048 * 1024) = *v.add(i);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn df_attn(
    q: *const u16,
    k: *const u16,
    v: *const u16,
    ring: *const u16,
    parts: *mut f32,
    layer: u32,
    front: *const u32,
    t: u32,
) {
    let owner = index() / 32;
    if owner >= t as usize * 32 {
        return;
    }
    let lane = thread() % 32;
    let row = owner / 32;
    let head = owner % 32 / 4;
    let f = *front as usize;
    let base = f.saturating_sub(2047);
    let lo = (base + batch() * 32).max((f + row).saturating_sub(2047));
    let end = (base + (batch() + 1) * 32).min(f + t as usize);
    let mut sum = 0.;
    let mut max = f32::NEG_INFINITY;
    let mut acc = [0.; 4];
    let mut query = [0.; 4];
    for j in 0..4 {
        query[j] = bf(*q.add(owner * 128 + lane + 32 * j));
    }
    for pos in lo..end {
        let (key, value) = if pos < f {
            let p = ring.add((layer as usize * 4096 + pos % 2048) * 1024 + head * 128 + lane);
            (p, p.add(2048 * 1024))
        } else {
            let off = (pos - f) * 1024 + head * 128 + lane;
            (k.add(off), v.add(off))
        };
        let mut dot = 0.;
        for j in 0..4 {
            dot = fma(query[j], bf(*key.add(j * 32)), dot);
        }
        let score = warp_sum(dot) * 0.08838834765;
        let peak = max.max(score);
        let a = exp(max - peak);
        let b = exp(score - peak);
        sum = fma(sum, a, b);
        max = peak;
        for j in 0..4 {
            acc[j] = fma(b, bf(*value.add(j * 32)), a * acc[j]);
        }
    }
    let p = parts.add((batch() * t as usize * 32 + owner) * 130);
    if lane == 0 {
        *p = max;
        *p.add(1) = sum;
    }
    for j in 0..4 {
        *p.add(2 + lane + 32 * j) = acc[j];
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn df_merge(parts: *const f32, out: *mut u16, t: u32, tiles: u32) {
    let i = index();
    if i >= t as usize * 4096 {
        return;
    }
    let mut sum = 0.;
    let mut max = f32::NEG_INFINITY;
    let mut acc = 0.;
    for s in 0..tiles as usize {
        let p = parts.add((s * t as usize * 32 + i / 128) * 130);
        let den = *p.add(1);
        if den > 0. {
            let peak = max.max(*p);
            let a = exp(max - peak);
            let b = exp(*p - peak);
            sum = fma(b, den, a * sum);
            acc = fma(b, *p.add(2 + i % 128), a * acc);
            max = peak;
        }
    }
    *out.add(i) = round(acc / sum);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn df_shortlist(pairs: *const u32, out: *mut u32) {
    let pairs = pairs.add(batch() * 64);
    let out = out.add(batch() * 32);
    let i = thread();
    if i >= 16 {
        return;
    }
    let id = *pairs.add(2 * i + 1);
    *out.add(2 * i) = *pairs.add(2 * i);
    *out.add(2 * i + 1) = id;
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn df_select(
    list: *const u32,
    h: *const u16,
    pred: *const u16,
    succ: *const u16,
    anchor: *const u32,
    ids: *mut u32,
    k: u32,
) {
    let warp = thread() / 32;
    let lane = thread() % 32;
    let base: u32;
    asm!("{{.shared .align 4 .b32 scores[16];mov.u32 {},scores;}}",out(reg32)base,options(nostack));
    for i in 0..k as usize {
        let previous = if i == 0 { *anchor } else { *ids.add(i) };
        let pair = list.add(i * 32 + warp * 2);
        let candidate = *pair.add(1);
        let mut val = f32::NEG_INFINITY;
        if previous < 248077 && candidate < 248077 {
            let mut sum = 0.;
            for j in 0..8 {
                let c = j * 32 + lane;
                sum = fma(
                    bf(*pred.add(previous as usize * 256 + c)) * bf(*h.add(i * 256 + c)),
                    bf(*succ.add(candidate as usize * 256 + c)),
                    sum,
                );
            }
            val = warp_sum(sum) + f32::from_bits(*pair);
        }
        if lane == 0 {
            asm!("st.shared.f32 [{}],{};",in(reg32)(base+warp as u32*4),in(reg32)val,options(nostack));
        }
        asm!("bar.sync 0;", options(nostack));
        if thread() == 0 {
            let mut best = 0;
            let mut score = f32::NEG_INFINITY;
            for rank in 0..16 {
                let p: f32;
                asm!("ld.shared.f32 {},[{}];",out(reg32)p,in(reg32)(base+rank as u32*4),options(nostack,readonly));
                if p > score {
                    score = p;
                    best = rank;
                }
            }
            *ids.add(i + 1) = *list.add(i * 32 + best * 2 + 1);
        }
        asm!("bar.sync 0;", options(nostack));
    }
}

// Emit all conditional top-16 energies for the CPU rejection sampler. Block zero
// receives the anchor; the other positions depend only on the predecessor rank.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn df_edges(
    list: *const u32,
    h: *const u16,
    pred: *const u16,
    succ: *const u16,
    ids: *const u32,
    out: *mut f32,
) {
    let i = batch();
    let edge = index() / 32;
    let rank = edge % 16;
    let parent = edge / 16;
    if i == 0 && parent != 0 {
        return;
    }
    let previous = if i == 0 {
        *ids
    } else {
        *list.add((i - 1) * 32 + 2 * parent + 1)
    };
    let pair = list.add(i * 32 + 2 * rank);
    let token = *pair.add(1);
    let lane = thread() % 32;
    let mut val = f32::NEG_INFINITY;
    if previous < 248077 && token < 248077 {
        let mut sum = 0.;
        for j in 0..8 {
            let c = j * 32 + lane;
            sum = fma(
                bf(*pred.add(previous as usize * 256 + c)) * bf(*h.add(i * 256 + c)),
                bf(*succ.add(token as usize * 256 + c)),
                sum,
            );
        }
        val = warp_sum(sum) + f32::from_bits(*pair);
    }
    if lane == 0 {
        *out.add(i * 256 + edge) = val;
    }
}

// BF16 coefficients in native m16n8k16 A-register order, with eight warps
// splitting each narrow dynamic-convolution matrix along its input width.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn tile_bf16(
    raw: *const u16,
    packed: *mut [u32; 4],
    n: u32,
    k: u32,
) {
    let i = index();
    if k == 0 || i >= n as usize * k as usize / 8 {
        return;
    }
    let kt = (k as usize / 16).max(1);
    let tile = i / 32;
    let lane = i % 32;
    let row = tile / kt * 16 + lane / 4;
    let col = tile % kt * 16 + lane % 4 * 2;
    let p = raw.add(row * k as usize + col).cast::<u32>();
    let q = p.add(k as usize * 4);
    *packed.add(i) = [*p, *q, *p.add(4), *q.add(4)];
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn tiled_bf16(
    w: *const [u32; 4],
    x: *const u16,
    y: *mut u16,
    n: u32,
    k: u32,
    t: u32,
) {
    let tid = thread();
    let lane = tid % 32;
    let warp = tid / 32;
    let token = batch() * 8 + lane / 4;
    let kt = k as usize / 16;
    let mut acc = [0.; 4];
    for c in (warp..kt).step_by(8) {
        let a = *w.add((block() * kt + c) * 32 + lane);
        let (b0, b1) = if token < t as usize {
            let p = x
                .add(token * k as usize + c * 16 + lane % 4 * 2)
                .cast::<u32>();
            (*p, *p.add(4))
        } else {
            (0, 0)
        };
        accumulate(&mut acc, a, b0, b1);
    }
    let addr: u32;
    asm!("{{.shared .align 16 .b8 v[4096];mov.u32 {},v;}}",out(reg32)addr,options(nostack));
    store_partial(addr + tid as u32 * 16, acc);
    asm!("bar.sync 0;", options(nostack));
    if warp != 0 {
        return;
    }
    acc = sum_partial(addr + lane as u32 * 16, 8);
    for j in 0..4 {
        let row = block() * 16 + lane / 4 + j / 2 * 8;
        let token = batch() * 8 + lane % 4 * 2 + j % 2;
        if token < t as usize {
            *y.add(token * n as usize + row) = round(acc[j]);
        }
    }
}
