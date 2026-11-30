// The convolution is independent across channels. Keep the last three raw inputs across chunks.
fn better(best: f32, id: u32, other: f32, next: u32) -> bool {
    other > best || (other == best && next < id)
}
#[derive(Clone, Copy)]
struct Candidate {
    value: f32,
    id: u32,
}
impl Candidate {
    fn peer(self, offset: u32) -> Self {
        let v: f32;
        let id: u32;
        unsafe {
            asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;",out(reg32)v,in(reg32)self.value,in(reg32)offset,options(nostack,nomem));
            asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;",out(reg32)id,in(reg32)self.id,in(reg32)offset,options(nostack,nomem));
        }
        Self { value: v, id }
    }
    fn choose(self, other: Self, high: bool) -> Self {
        if better(self.value, self.id, other.value, other.id) == high {
            other
        } else {
            self
        }
    }
}
unsafe fn top32<const PAIRS: bool>(input: *const u8, output: *mut u32, count: u32) {
    let begin = index() / 32 * 256;
    let lane = thread() % 32;
    if begin >= count as usize {
        return;
    }
    let empty = Candidate {
        value: f32::NEG_INFINITY,
        id: u32::MAX,
    };
    let mut top = empty;
    for chunk in 0..8 {
        let i = begin + chunk * 32 + lane;
        let mut v = if i >= count as usize {
            empty
        } else if PAIRS {
            let p = input.cast::<u32>().add(i * 2);
            Candidate {
                value: f32::from_bits(*p),
                id: *p.add(1),
            }
        } else {
            let value = bf(*input.cast::<u16>().add(i));
            if value.is_finite() {
                Candidate {
                    value,
                    id: i as u32,
                }
            } else {
                empty
            }
        };
        if !PAIRS {
            for span in [2usize, 4, 8, 16, 32] {
                let mut step = span / 2;
                while step > 0 {
                    v = v.choose(
                        v.peer(step as u32),
                        (lane & span == 0) == (lane & step == 0),
                    );
                    step /= 2;
                }
            }
        }
        if chunk == 0 {
            top = v
        } else {
            top = top.choose(v.peer(31), true);
            for step in [16usize, 8, 4, 2, 1] {
                top = top.choose(top.peer(step as u32), lane & step == 0)
            }
        }
    }
    let out = output.add((begin / 256 * 32 + lane) * 2);
    *out = top.value.to_bits();
    *out.add(1) = top.id;
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn top_scores(x: *const u8, out: *mut u32, n: u32) {
    top32::<false>(x, out, n)
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn top_pairs(x: *const u8, out: *mut u32, n: u32) {
    top32::<true>(x, out, n)
}
fn warp_best(mut value: f32, mut id: u32) -> (f32, u32) {
    for offset in [16u32, 8, 4, 2, 1] {
        let s: f32;
        let idx: u32;
        unsafe {
            asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;",out(reg32)s,in(reg32)value,in(reg32)offset,options(nostack,nomem));
            asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;",out(reg32)idx,in(reg32)id,in(reg32)offset,options(nostack,nomem));
        }
        if better(value, id, s, idx) {
            value = s;
            id = idx
        }
    }
    (value, id)
}
#[inline(always)]
unsafe fn best_chunk(x: *const u16, parts: *mut u32, count: u32) {
    let group = index() / 32;
    let begin = group * 256;
    if begin >= count as usize {
        return;
    }
    let lane = thread() % 32;
    let mut top = f32::NEG_INFINITY;
    let mut id = u32::MAX;
    for i in (begin + lane..(begin + 256).min(count as usize)).step_by(32) {
        let v = bf(*x.add(i));
        if v.is_finite() && better(top, id, v, i as u32) {
            top = v;
            id = i as u32
        }
    }
    let (v, idx) = warp_best(top, id);
    if lane == 0 {
        *parts.add(group * 2) = v.to_bits();
        *parts.add(group * 2 + 1) = idx;
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn best_partial(x: *const u16, parts: *mut u32, count: u32) {
    best_chunk(x, parts, count);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn head_best_rows(
    x: *const u16,
    parts: *mut u32,
    count: u32,
    stride: u32,
) {
    let groups = (count as usize).div_ceil(256);
    best_chunk(
        x.add(batch() * stride as usize),
        parts.add(batch() * groups * 2),
        count,
    );
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn df_top_scores(x: *const u16, out: *mut u32, n: u32, stride: u32) {
    let groups = (n as usize).div_ceil(256);
    top32::<false>(
        x.add(batch() * stride as usize).cast(),
        out.add(batch() * groups * 64),
        n,
    );
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn df_top_pairs(x: *const u32, out: *mut u32, n: u32, _stride: u32) {
    let groups = (n as usize).div_ceil(256);
    top32::<true>(
        x.add(batch() * n as usize * 2).cast(),
        out.add(batch() * groups * 64),
        n,
    );
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn best_final(
    parts: *const u32,
    out: *mut u32,
    count: u32,
    map: *const u32,
) {
    let lane = thread();
    let mut top = f32::NEG_INFINITY;
    let mut id = u32::MAX;
    for i in (lane..count as usize).step_by(32) {
        let v = f32::from_bits(*parts.add(i * 2));
        let idx = *parts.add(i * 2 + 1);
        if better(top, id, v, idx) {
            top = v;
            id = idx
        }
    }
    let (_, idx) = warp_best(top, id);
    if lane == 0 {
        *out = if idx != u32::MAX && !map.is_null() {
            *map.add(idx as usize)
        } else {
            idx
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn conv(
    q: *const u16,
    k: *const u16,
    v: *const u16,
    w: *const u16,
    hist: *mut u16,
    y: *mut u16,
    tokens: u32,
    journal: *mut u16,
) {
    let c = index();
    if c >= 10240 {
        return;
    }
    let (src, width, offset) = if c < 2048 {
        (q, 2048, c)
    } else if c < 4096 {
        (k, 2048, c - 2048)
    } else {
        (v, 6144, c - 4096)
    };
    // Only the first time tile reads the carried history. Later tiles get
    // their three preceding samples directly from the immutable projection.
    let tiled = grid_y() > 1;
    let begin = batch() * 16;
    let end = if tiled {
        (begin + 16).min(tokens as usize)
    } else {
        tokens as usize
    };
    let (mut a, mut b, mut d) = if begin == 0 {
        (*hist.add(c), *hist.add(10240 + c), *hist.add(20480 + c))
    } else {
        (
            *src.add((begin - 3) * width + offset),
            *src.add((begin - 2) * width + offset),
            *src.add((begin - 1) * width + offset),
        )
    };
    for t in begin..end {
        let e = *src.add(t * width + offset);
        if !journal.is_null() {
            *journal.add(t * 10240 + c) = e;
        }
        let val = bf(a) * bf(*w.add(c))
            + bf(b) * bf(*w.add(10240 + c))
            + bf(d) * bf(*w.add(20480 + c))
            + bf(e) * bf(*w.add(30720 + c));
        *y.add(t * 10240 + c) = round(val * sigmoid(val));
        a = b;
        b = d;
        d = e;
    }
    if journal.is_null() && begin == 0 {
        if tiled {
            let last = tokens as usize;
            a = *src.add((last - 3) * width + offset);
            b = *src.add((last - 2) * width + offset);
            d = *src.add((last - 1) * width + offset);
        }
        *hist.add(c) = a;
        *hist.add(10240 + c) = b;
        *hist.add(20480 + c) = d;
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_controls(
    x: *const u16,
    a: *const u16,
    b: *const u16,
    alog: *const f32,
    bias: *const f32,
    ctrl: *mut f32,
    tokens: u32,
) {
    let row = block();
    if row >= tokens as usize * 48 {
        return;
    }
    let lane = thread() % 32;
    let h = row % 48;
    let t = row / 48;
    let (mut av, mut bv) = (0., 0.);
    for c in (thread()..5120).step_by(256) {
        let v = bf(*x.add(t * 5120 + c));
        av = fma(v, bf(*a.add(h * 5120 + c)), av);
        bv = fma(v, bf(*b.add(h * 5120 + c)), bv);
    }
    av = warp_sum(av);
    bv = warp_sum(bv);
    let base: u32;
    asm!("{{.shared .align 8 .b64 parts[8]; mov.u32 {},parts;}}",out(reg32)base,options(nostack));
    if lane == 0 {
        asm!("st.shared.v2.f32 [{}],{{{},{}}};",in(reg32)(base+thread() as u32/32*8),in(reg32)av,in(reg32)bv,options(nostack));
    }
    asm!("bar.sync 0;", options(nostack));
    if thread() >= 32 {
        return;
    }
    av = 0.;
    bv = 0.;
    if lane < 8 {
        asm!("ld.shared.v2.f32 {{{},{}}},[{}];",out(reg32)av,out(reg32)bv,in(reg32)(base+lane as u32*8),options(nostack,readonly));
    }
    av = warp_sum(av) + *bias.add(h);
    bv = warp_sum(bv);
    if lane == 0 {
        let sp = if av > 20. {
            av
        } else if av < -15. {
            exp(av)
        } else {
            ln(1. + exp(av))
        };
        *ctrl.add(row * 2) = exp(-exp(*alog.add(h)) * sp);
        *ctrl.add(row * 2 + 1) = sigmoid(bv);
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_qk(qkv: *const u16, out: *mut f32, tokens: u32) {
    let row = index() / 32;
    if row >= tokens as usize * 32 {
        return;
    }
    let lane = thread() % 32;
    let base = row / 32 * 10240 + row % 32 * 128;
    let mut v = [0.; 4];
    let mut sum = 0.;
    for j in 0..4 {
        v[j] = bf(*qkv.add(base + lane + 32 * j));
        sum = fma(v[j], v[j], sum);
    }
    let inv = rsqrt(warp_sum(sum) + 1e-6);
    for j in 0..4 {
        *out.add(row * 128 + lane + 32 * j) = v[j] * inv;
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn(
    qkv: *const u16,
    qk: *const f32,
    ctrl: *const f32,
    state: *mut f32,
    out: *mut u16,
    tokens: u32,
    journal: *mut f32,
) {
    let idx = index() / 32;
    if idx >= 6144 {
        return;
    }
    let lane = thread() % 32;
    let mut s = [0.; 4];
    for j in 0..4 {
        s[j] = *state.add(idx * 128 + lane + 32 * j)
    }
    for t in 0..tokens as usize {
        s = gdn_step(qkv, qk, ctrl, out, journal, t, s);
    }
    if journal.is_null() {
        for j in 0..4 {
            *state.add(idx * 128 + lane + 32 * j) = s[j];
        }
    }
}
// Two independent recurrent output channels share one packed FP32 instruction.

#[inline(always)]
fn vpair(a: f32, b: f32) -> u64 {
    u64::from(a.to_bits()) | (u64::from(b.to_bits()) << 32)
}
#[inline(always)]
fn unpair(a: u64) -> (f32, f32) {
    (f32::from_bits(a as u32), f32::from_bits((a >> 32) as u32))
}
#[inline(always)]
unsafe fn vfma(a: u64, b: u64, c: u64) -> u64 {
    let v;
    asm!("fma.rn.f32x2 {},{},{},{};",out(reg64)v,in(reg64)a,in(reg64)b,in(reg64)c,options(nostack,nomem,pure));
    v
}
#[inline(always)]
unsafe fn vmul(a: u64, b: u64) -> u64 {
    let v;
    asm!("mul.rn.f32x2 {},{},{};",out(reg64)v,in(reg64)a,in(reg64)b,options(nostack,nomem,pure));
    v
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_prefill(
    qkv: *const u16,
    qk: *const f32,
    ctrl: *const f32,
    state: *mut f32,
    out: *mut u16,
    tokens: u32,
) {
    // The four output channels share the head's controls and Q/K vectors.
    const PAIRS: usize = 2;
    let rows = PAIRS * 2;
    let first = index() / 32 * rows;
    let lane = thread() % 32;
    let head = first / 128;
    let mut values = [[0u64; 4]; PAIRS];
    for row in 0..PAIRS {
        for j in 0..4 {
            let idx = (first + row * 2) * 128 + lane + j * 32;
            values[row][j] = vpair(*state.add(idx), *state.add(idx + 128));
        }
    }
    for t in 0..tokens as usize {
        let base = t * 4096 + head / 3 * 128 + lane;
        let mut k = [0.; 4];
        let mut q = [0.; 4];
        for j in 0..4 {
            k[j] = *qk.add(base + 2048 + 32 * j);
            q[j] = *qk.add(base + 32 * j);
        }
        let alpha = *ctrl.add((t * 48 + head) * 2);
        let beta = *ctrl.add((t * 48 + head) * 2 + 1);
        for row in 0..PAIRS {
            let mut dot = 0u64;
            for j in 0..4 {
                dot = vfma(values[row][j], vpair(k[j], k[j]), dot);
            }
            let (a, b) = unpair(dot);
            let last = t * 10240 + 4096 + first + row * 2;
            let delta = vpair(
                beta * (bf(*qkv.add(last)) - alpha * warp_sum(a)),
                beta * (bf(*qkv.add(last + 1)) - alpha * warp_sum(b)),
            );
            let mut result = 0u64;
            for j in 0..4 {
                let val = vfma(
                    vpair(k[j], k[j]),
                    delta,
                    vmul(vpair(alpha, alpha), values[row][j]),
                );
                values[row][j] = val;
                result = vfma(vpair(q[j], q[j]), val, result);
            }
            let (a, b) = unpair(result);
            let a = warp_sum(a) * 0.08838834764831845;
            let b = warp_sum(b) * 0.08838834764831845;
            if lane == 0 {
                let dst = out.add(t * 6144 + first + row * 2);
                *dst = round(a);
                *dst.add(1) = round(b);
            }
        }
    }
    for row in 0..PAIRS {
        for j in 0..4 {
            let idx = (first + row * 2) * 128 + lane + j * 32;
            let (a, b) = unpair(values[row][j]);
            *state.add(idx) = a;
            *state.add(idx + 128) = b;
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn commit_gdn(
    journal: *const f32,
    state: *mut f32,
    capacity: u32,
    tokens: u32,
) {
    let idx = index() / 32;
    let lane = thread() % 32;
    let layer = batch();
    let head = idx / 128;
    let row = state.add((layer * 6144 + idx) * 128 + lane);
    let mut s = [0.; 4];
    for j in 0..4 {
        s[j] = *row.add(32 * j);
    }
    for t in 0..tokens as usize {
        let r = journal.add((layer * capacity as usize + t) * (2048 + 48 + 6144));
        let alpha = *r.add(2048 + head);
        let delta = *r.add(2048 + 48 + idx);
        for j in 0..4 {
            s[j] = fma(*r.add(head / 3 * 128 + lane + 32 * j), delta, alpha * s[j]);
        }
    }
    for j in 0..4 {
        *row.add(32 * j) = s[j];
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn commit_conv(
    journal: *const u16,
    hist: *mut u16,
    capacity: u32,
    tokens: u32,
) {
    let c = index();
    let base = hist.add(batch() * 3 * 10240 + c);
    let input = journal.add(batch() * capacity as usize * 10240 + c);
    let (mut a, mut b, mut d) = (*base, *base.add(10240), *base.add(20480));
    for t in 0..tokens as usize {
        a = b;
        b = d;
        d = *input.add(t * 10240);
    }
    *base = a;
    *base.add(10240) = b;
    *base.add(20480) = d;
}
fn scale8(x: f32) -> u8 {
    let packed: u16;
    unsafe {
        asm!("cvt.rn.satfinite.e4m3x2.f32 {}, {}, {};",out(reg16)packed,in(reg32)x,in(reg32)x,options(nostack,nomem,pure));
    }
    packed as u8
}
fn pack_pair(lo: f32, hi: f32) -> u8 {
    let packed: u16;
    unsafe {
        asm!("{{.reg .b8 lo; cvt.rn.satfinite.e2m1x2.f32 lo,{1},{2}; mov.b16 {0},{{lo,lo}};}}",out(reg16)packed,in(reg32)hi,in(reg32)lo,options(nostack,nomem,pure));
    }
    packed as u8
}
// A 144-byte head has 16 group scales followed by 32 aligned words.
// Lane L owns the eight codes for dimensions L + 32*j.
unsafe fn kv_head_addr(
    pages: *const *mut u8,
    layer: u32,
    pos: usize,
    value: usize,
    head: usize,
) -> *mut u8 {
    (*pages.add(pos / 128)).add((((layer as usize * 128 + pos % 128) * 2 + value) * 4 + head) * 144)
}
#[inline(always)]
unsafe fn kv_channel(value: f32, scale_slot: *mut u8, lane: usize) -> f32 {
    let mut peak = value.abs();
    // Two independent groups of 16 adjacent dimensions per warp.
    for offset in [8u32, 4, 2, 1] {
        let peer: f32;
        asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;",out(reg32)peer,in(reg32)peak,in(reg32)offset,options(nostack,nomem));
        peak = peak.max(peer);
    }
    let scale = if peak == 0. {
        0
    } else {
        scale8((peak / 6.).clamp(1. / 512., 448.))
    };
    if lane % 16 == 0 {
        *scale_slot = scale;
    }
    if peak == 0. { value } else { value / e4(scale) }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn kv_append(
    k: *const u16,
    v: *const u16,
    pages: *const *mut u8,
    layer: u32,
    start_ptr: *const u32,
    tokens: u32,
) {
    let start = *start_ptr;
    let warp = index() / 32;
    if warp >= tokens as usize * 8 {
        return;
    }
    let lane = thread() % 32;
    let t = warp / 8;
    let value = warp % 8 / 4;
    let head = warp % 4;
    let src = (if value == 0 { k } else { v }).add(t * 1024 + head * 256 + lane);
    let dst = kv_head_addr(pages, layer, start as usize + t, value, head);
    let mut codes = 0u32;
    for i in 0..4 {
        let scales = dst.add(i * 4 + lane / 16);
        let lo = kv_channel(bf(*src.add(i * 64)), scales, lane);
        let hi = kv_channel(bf(*src.add(i * 64 + 32)), scales.add(2), lane);
        codes |= u32::from(pack_pair(lo, hi)) << (8 * i);
    }
    *dst.add(16).cast::<u32>().add(lane) = codes;
}
struct KvFragment {
    codes: u32,
    scales: [u32; 4],
}
impl KvFragment {
    #[inline(always)]
    unsafe fn load(head: *const u8, lane: usize) -> Self {
        Self {
            codes: *head.add(16).cast::<u32>().add(lane),
            scales: *head.cast::<[u32; 4]>(),
        }
    }
}
unsafe fn attention<const SPLIT: bool, const TREE: bool>(
    q: *const u16,
    pages: *const *mut u8,
    y: *mut u16,
    part: *mut f32,
    layer: u32,
    start: u32,
    tokens: u32,
    width: u32,
    layout: *const i32,
) {
    let owner = index() / 32;
    if owner >= tokens as usize * 24 {
        return;
    }
    let t = owner / 24;
    let kv_head = owner % 24 / 6;
    let lane = thread() % 32;
    let mut query = [0.; 8];
    let mut acc = [0.; 8];
    for j in 0..8 {
        query[j] = bf(*q.add(owner * 256 + j * 32 + lane))
    }
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.;
    let tile = batch();
    let begin = if SPLIT { tile * width as usize } else { 0 };
    let end = if SPLIT {
        ((tile + 1) * width as usize).min(start as usize + t + 1)
    } else {
        start as usize + t + 1
    };
    let path = if TREE { *layout.add(8 + t) as u32 } else { 0 };
    for pos in begin..end {
        if TREE && pos >= start as usize && path & (1u32 << (pos - start as usize)) == 0 {
            continue;
        }
        let key = KvFragment::load(kv_head_addr(pages, layer, pos, 0, kv_head), lane);
        let mut dot = 0.;
        for j in 0..4 {
            let (a, b) = decoded_kv_pair(&key, j, lane);
            dot = fma(query[j * 2], a, dot);
            dot = fma(query[j * 2 + 1], b, dot);
        }
        let score = warp_sum(dot) / 16.;
        let hi = max.max(score);
        let a = exp(max - hi);
        let b = exp(score - hi);
        sum = sum * a + b;
        max = hi;
        let value = KvFragment::load(kv_head_addr(pages, layer, pos, 1, kv_head), lane);
        for j in 0..4 {
            let (lo, hi) = decoded_kv_pair(&value, j, lane);
            acc[j * 2] = fma(b, lo, acc[j * 2] * a);
            acc[j * 2 + 1] = fma(b, hi, acc[j * 2 + 1] * a);
        }
    }
    if SPLIT {
        let dst = part.add((tile * tokens as usize * 24 + owner) * 258);
        if lane == 0 {
            *dst = max;
            *dst.add(1) = sum
        }
        for j in 0..8 {
            *dst.add(2 + j * 32 + lane) = acc[j]
        }
    } else {
        for j in 0..8 {
            *y.add(owner * 256 + j * 32 + lane) = round(acc[j] / sum)
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attend(
    q: *const u16,
    pages: *const *mut u8,
    y: *mut u16,
    layer: u32,
    start_ptr: *const u32,
    tokens: u32,
) {
    let start = *start_ptr;
    attention::<false, false>(
        q,
        pages,
        y,
        core::ptr::null_mut(),
        layer,
        start,
        tokens,
        0,
        core::ptr::null(),
    )
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attend_parts(
    q: *const u16,
    pages: *const *mut u8,
    p: *mut f32,
    layer: u32,
    start_ptr: *const u32,
    tokens: u32,
    width: u32,
) {
    let start = *start_ptr;
    attention::<true, false>(
        q,
        pages,
        core::ptr::null_mut(),
        p,
        layer,
        start,
        tokens,
        width,
        core::ptr::null(),
    )
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attend_merge(
    p: *const f32,
    y: *mut u16,
    tokens: u32,
    tiles: u32,
) {
    let i = index();
    if i >= tokens as usize * 6144 {
        return;
    }
    let owner = i / 256;
    let d = i % 256;
    let mut max = f32::NEG_INFINITY;
    let (mut den, mut acc) = (0., 0.);
    for tile in 0..tiles as usize {
        let part = p.add((tile * tokens as usize * 24 + owner) * 258);
        let sum = *part.add(1);
        if sum > 0. {
            let m = *part;
            let new = max.max(m);
            let a = exp(max - new);
            let b = exp(m - new);
            acc = acc * a + b * *part.add(2 + d);
            den = den * a + b * sum;
            max = new
        }
    }
    *y.add(i) = round(acc / den);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn concat(
    a: *const u16,
    b: *const u16,
    y: *mut u16,
    width: u32,
    tokens: u32,
) {
    if width == 0 {
        return;
    }
    let i = index();
    if i >= width as usize * 2 * tokens as usize {
        return;
    }
    let row = i / (width as usize * 2);
    let col = i % (width as usize * 2);
    *y.add(i) = *(if col < width as usize { a } else { b })
        .add(row * width as usize + col % width as usize);
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn tree_attend(
    q: *const u16,
    pages: *const *mut u8,
    p: *mut f32,
    layer: u32,
    start: *const u32,
    t: u32,
    width: u32,
    layout: *const i32,
) {
    attention::<true, true>(
        q,
        pages,
        core::ptr::null_mut(),
        p,
        layer,
        *start,
        t,
        width,
        layout,
    )
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn tree_conv(
    q: *const u16,
    k: *const u16,
    v: *const u16,
    w: *const u16,
    hist: *const u16,
    y: *mut u16,
    tokens: u32,
    record: *mut u16,
    layout: *const i32,
) {
    let c = index();
    let t = batch();
    if c >= 10240 || t >= tokens as usize {
        return;
    }
    let (src, width, offset) = if c < 2048 {
        (q, 2048, c)
    } else if c < 4096 {
        (k, 2048, c - 2048)
    } else {
        (v, 6144, c - 4096)
    };
    let mut node = t as i32;
    let mut x = [0.; 4];
    for i in (0..4).rev() {
        if node >= 0 {
            let raw = *src.add(node as usize * width + offset);
            if i == 3 {
                *record.add(t * 10240 + c) = raw;
            }
            x[i] = bf(raw);
            node = *layout.add(node as usize);
        } else {
            x[i] = bf(*hist.add((node + 3) as usize * 10240 + c));
            node -= 1;
        }
    }
    let sum = x[0] * bf(*w.add(c))
        + x[1] * bf(*w.add(10240 + c))
        + x[2] * bf(*w.add(20480 + c))
        + x[3] * bf(*w.add(30720 + c));
    *y.add(t * 10240 + c) = round(sum * sigmoid(sum));
}
// The selected nodes are in increasing physical row order. Each thread compacts
// its own channel from left to right, including when the path crosses a KV page.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn tree_compact(
    data: *mut u32,
    path: *const u32,
    width: u32,
    stride: u32,
    count: u32,
) {
    let i = index();
    if i >= width as usize {
        return;
    }
    let p = data.add(batch() * stride as usize + i);
    for j in 0..count as usize {
        let src = *path.add(j) as usize;
        if src != j {
            *p.add(j * width as usize) = *p.add(src * width as usize);
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn tree_commit_kv(
    pages: *const *mut u8,
    path: *const u32,
    start: u32,
    count: u32,
) {
    let i = index();
    if i >= 8 * 36 {
        return;
    }
    let layer = batch() as u32;
    let val = i / (4 * 36);
    let head = i / 36 % 4;
    let word = i % 36;
    for j in 0..count as usize {
        let src = *path.add(j) as usize;
        if src != j {
            let p = kv_head_addr(pages, layer, start as usize + src, val, head)
                .cast::<u32>()
                .add(word);
            *kv_head_addr(pages, layer, start as usize + j, val, head)
                .cast::<u32>()
                .add(word) = *p;
        }
    }
}

#[inline(always)]
unsafe fn gdn_step(
    qkv: *const u16,
    qk: *const f32,
    ctrl: *const f32,
    out: *mut u16,
    journal: *mut f32,
    t: usize,
    mut s: [f32; 4],
) -> [f32; 4] {
    let idx = index() / 32;
    let lane = thread() % 32;
    let head = idx / 128;
    let key_head = head / 3;
    let base = t * 4096 + key_head * 128;
    let mut k = [0.; 4];
    let mut q = [0.; 4];
    let mut dot = 0.;
    for j in 0..4 {
        let i = base + lane + 32 * j;
        k[j] = *qk.add(i + 2048);
        q[j] = *qk.add(i);
        dot = fma(s[j], k[j], dot);
    }
    let alpha = *ctrl.add((t * 48 + head) * 2);
    let beta = *ctrl.add((t * 48 + head) * 2 + 1);
    let delta = beta * (bf(*qkv.add(t * 10240 + 4096 + idx)) - alpha * warp_sum(dot));
    if !journal.is_null() {
        let record = journal.add(t * (2048 + 48 + 6144));
        if idx % 384 == 0 {
            for j in 0..4 {
                *record.add(key_head * 128 + lane + j * 32) = k[j];
            }
        }
        if lane == 0 {
            *record.add(2048 + 48 + idx) = delta;
            if idx % 128 == 0 {
                *record.add(2048 + head) = alpha;
            }
        }
    }
    let mut result = 0.;
    for j in 0..4 {
        s[j] = fma(k[j], delta, alpha * s[j]);
        result = fma(q[j], s[j], result)
    }
    let z = warp_sum(result) * 0.08838834764831845;
    if lane == 0 {
        *out.add(t * 6144 + idx) = round(z)
    }
    s
}
// Fixed cases keep all eight parent states in registers. Dynamic indexing of
// a per-thread array spills these 128-dimensional recurrent rows to local memory.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn tree_register_gdn(
    qkv: *const u16,
    qk: *const f32,
    ctrl: *const f32,
    state: *mut f32,
    out: *mut u16,
    tokens: u32,
    journal: *mut f32,
    layout: *const i32,
) {
    let i = index() / 32 * 128 + thread() % 32;
    let initial = [
        *state.add(i),
        *state.add(i + 32),
        *state.add(i + 64),
        *state.add(i + 96),
    ];
    let root = gdn_step(qkv, qk, ctrl, out, journal, 0, initial);
    if tokens <= 1 {
        return;
    }
    let s1 = gdn_step(qkv, qk, ctrl, out, journal, 1, root);
    if tokens <= 2 {
        return;
    }
    let s2 = gdn_step(
        qkv,
        qk,
        ctrl,
        out,
        journal,
        2,
        match *layout.add(2) {
            1 => s1,
            _ => root,
        },
    );
    if tokens <= 3 {
        return;
    }
    let s3 = gdn_step(
        qkv,
        qk,
        ctrl,
        out,
        journal,
        3,
        match *layout.add(3) {
            1 => s1,
            2 => s2,
            _ => root,
        },
    );
    if tokens <= 4 {
        return;
    }
    let s4 = gdn_step(
        qkv,
        qk,
        ctrl,
        out,
        journal,
        4,
        match *layout.add(4) {
            1 => s1,
            2 => s2,
            3 => s3,
            _ => root,
        },
    );
    if tokens <= 5 {
        return;
    }
    let s5 = gdn_step(
        qkv,
        qk,
        ctrl,
        out,
        journal,
        5,
        match *layout.add(5) {
            1 => s1,
            2 => s2,
            3 => s3,
            4 => s4,
            _ => root,
        },
    );
    if tokens <= 6 {
        return;
    }
    let s6 = gdn_step(
        qkv,
        qk,
        ctrl,
        out,
        journal,
        6,
        match *layout.add(6) {
            1 => s1,
            2 => s2,
            3 => s3,
            4 => s4,
            5 => s5,
            _ => root,
        },
    );
    if tokens <= 7 {
        return;
    }
    let _ = gdn_step(
        qkv,
        qk,
        ctrl,
        out,
        journal,
        7,
        match *layout.add(7) {
            1 => s1,
            2 => s2,
            3 => s3,
            4 => s4,
            5 => s5,
            6 => s6,
            _ => root,
        },
    );
}
