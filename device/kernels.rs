#![no_std]
#![allow(unsafe_op_in_unsafe_fn)]
#![feature(abi_ptx, asm_experimental_arch)]
use core::arch::asm;
include!("state.rs");
include!("vision.rs");

macro_rules! sreg { ($name:literal) => {{ let v:u32; unsafe { asm!(concat!("mov.u32 {}, %",$name,";"),out(reg32) v,options(nostack,nomem,pure)); } v as usize }} }
fn thread() -> usize {
    sreg!("tid.x")
}
fn block() -> usize {
    sreg!("ctaid.x")
}
fn batch() -> usize {
    sreg!("ctaid.y")
}
fn grid_y() -> usize {
    sreg!("nctaid.y")
}
fn index() -> usize {
    block() * sreg!("ntid.x") + thread()
}
fn bf(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}
fn round(x: f32) -> u16 {
    let v: u16;
    unsafe {
        asm!("cvt.rn.bf16.f32 {}, {};",out(reg16)v,in(reg32)x,options(nostack,nomem,pure));
    }
    v
}
fn fma(a: f32, b: f32, c: f32) -> f32 {
    let v: f32;
    unsafe {
        asm!("fma.rn.f32 {}, {}, {}, {};",out(reg32)v,in(reg32)a,in(reg32)b,in(reg32)c,options(nostack,nomem,pure));
    }
    v
}
fn exp(x: f32) -> f32 {
    let v: f32;
    unsafe {
        asm!("ex2.approx.f32 {}, {};",out(reg32)v,in(reg32)(x*core::f32::consts::LOG2_E),options(nostack,nomem,pure));
    }
    v
}
fn ln(x: f32) -> f32 {
    let v: f32;
    unsafe {
        asm!("lg2.approx.f32 {}, {};",out(reg32)v,in(reg32)x,options(nostack,nomem,pure));
    }
    v * core::f32::consts::LN_2
}
fn rsqrt(x: f32) -> f32 {
    let v: f32;
    unsafe {
        asm!("rsqrt.approx.f32 {}, {};",out(reg32)v,in(reg32)x,options(nostack,nomem,pure));
    }
    v
}
fn warp_sum(mut x: f32) -> f32 {
    for offset in [16u32, 8, 4, 2, 1] {
        let other: f32;
        unsafe {
            asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;",out(reg32)other,in(reg32)x,in(reg32)offset,options(nostack,nomem));
        }
        x += other;
    }
    x
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}
fn e2(code: u8) -> f32 {
    let m = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(code & 7) as usize];
    if code & 8 != 0 { -m } else { m }
}
fn e4(code: u8) -> f32 {
    let exp = code >> 3;
    let m = (code & 7) as u32;
    if exp == 0 {
        m as f32 / 512.0
    } else {
        f32::from_bits(((exp as u32 + 120) << 23) | (m << 20))
    }
}
fn half(x: u16) -> f32 {
    let v: f32;
    unsafe {
        asm!("cvt.f32.f16 {}, {};",out(reg32)v,in(reg16)x,options(nostack,nomem,pure));
    }
    v
}
fn scale_index(row: usize, col: usize, k: usize) -> usize {
    (row / 128 * (k / 64) + col / 64) * 512
        + (row % 32) * 16
        + ((row % 128) / 32) * 4
        + col / 16 % 4
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn linear_bf16(
    w: *const u16,
    _s: *const u8,
    x: *const u16,
    y: *mut u16,
    first: u32,
    n: u32,
    k: u32,
    div: f32,
) {
    let row = index() / 32;
    if row >= n as usize {
        return;
    }
    let mut sum = 0.;
    for c in (thread() % 32..k as usize).step_by(32) {
        sum = fma(
            bf(*w.add((first as usize + row) * k as usize + c)),
            bf(*x.add(batch() * k as usize + c)),
            sum,
        );
    }
    let result = warp_sum(sum) / div;
    if thread() % 32 == 0 {
        *y.add(batch() * n as usize + row) = round(result);
    }
}
fn pair(a: u16, b: u16) -> u32 {
    a as u32 | ((b as u32) << 16)
}
// One warp computes 16 BF16 output rows by eight prompt tokens.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn prefill_bf16(
    w: *const u16,
    _s: *const u8,
    x: *const u16,
    y: *mut u16,
    first: u32,
    n: u32,
    k: u32,
    div: f32,
    tokens: u32,
) {
    let lane = thread() % 32;
    let g = lane / 4;
    let pair_col = (lane % 4) * 2;
    let row0 = index() / 32 * 16;
    let token0 = batch() * 8;
    if row0 >= n as usize {
        return;
    }
    let mut c0 = 0f32;
    let mut c1 = 0f32;
    let mut c2 = 0f32;
    let mut c3 = 0f32;
    let mut base = 0;
    while base < k as usize {
        let get_a = |row: usize, off: usize| -> u32 {
            if row >= n as usize {
                return 0;
            }
            let ptr = w.add((row + first as usize) * k as usize + base + pair_col + off);
            pair(*ptr, *ptr.add(1))
        };
        let get_b = |off: usize| -> u32 {
            if token0 + g >= tokens as usize {
                return 0;
            }
            let col = (token0 + g) * k as usize + base + pair_col + off;
            pair(*x.add(col), *x.add(col + 1))
        };
        let (a0, a1, a2, a3) = (
            get_a(row0 + g, 0),
            get_a(row0 + g + 8, 0),
            get_a(row0 + g, 8),
            get_a(row0 + g + 8, 8),
        );
        let (b0, b1) = (get_b(0), get_b(8));
        asm!("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{0},{1},{2},{3}}}, {{{4},{5},{6},{7}}}, {{{8},{9}}}, {{{0},{1},{2},{3}}};",
            inout(reg32)c0,inout(reg32)c1,inout(reg32)c2,inout(reg32)c3,in(reg32)a0,in(reg32)a1,in(reg32)a2,in(reg32)a3,in(reg32)b0,in(reg32)b1,options(nostack));
        base += 16;
    }
    for (row, col, val) in [
        (row0 + g, token0 + pair_col, c0),
        (row0 + g, token0 + pair_col + 1, c1),
        (row0 + g + 8, token0 + pair_col, c2),
        (row0 + g + 8, token0 + pair_col + 1, c3),
    ] {
        if row < n as usize && col < tokens as usize {
            *y.add(col * n as usize + row) = round(val / div);
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn embed(
    w: *const u8,
    s: *const u8,
    ids: *const u32,
    y: *mut u16,
    k: u32,
    t: u32,
) {
    if k == 0 {
        return;
    }
    let i = index();
    if i < k as usize * t as usize {
        let row = (*ids.add(i / k as usize)).min(248076) as usize;
        let idx = row * ((k as usize).next_multiple_of(128)) + i % k as usize;
        *y.add(i) = round((*w.cast::<i8>().add(idx)) as f32 * half(*s.cast::<u16>().add(idx / 32)));
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rms(
    x: *const u16,
    w: *const u16,
    y: *mut u16,
    width: u32,
    groups: u32,
    epsilon: f32,
    unit: u32,
) {
    let row = index() / 32;
    if row >= groups as usize {
        return;
    }
    let lane = thread() % 32;
    let start = row * width as usize;
    let mut ss = 0.;
    for i in (lane..width as usize).step_by(32) {
        let a = bf(*x.add(start + i));
        ss = fma(a, a, ss);
    }
    let scale = rsqrt(warp_sum(ss) / width as f32 + epsilon);
    for i in (lane..width as usize).step_by(32) {
        *y.add(start + i) = round(bf(*x.add(start + i)) * scale * (unit as f32 + bf(*w.add(i))));
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gated_norm(
    x: *mut u16,
    w: *const u16,
    z: *const u16,
    groups: u32,
) {
    let row = index() / 32;
    if row >= groups as usize {
        return;
    }
    let lane = thread() % 32;
    let mut sum = 0.;
    for j in 0..4 {
        let v = bf(*x.add(row * 128 + lane + 32 * j));
        sum = fma(v, v, sum)
    }
    let inv = rsqrt(warp_sum(sum) / 128. + 1e-6);
    for j in 0..4 {
        let c = lane + 32 * j;
        let i = row * 128 + c;
        let gate = bf(*z.add(i));
        *x.add(i) = round(bf(*x.add(i)) * inv * bf(*w.add(c)) * (gate * sigmoid(gate)));
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn element(
    x: *const u16,
    b: *const u16,
    y: *mut u16,
    len: u32,
    mode: u32,
) {
    let i = index();
    if i >= len as usize {
        return;
    }
    let a = bf(*x.add(i));
    let other = bf(*b.add(i));
    *y.add(i) = round(match mode {
        0 => a + other,
        1 => a * sigmoid(a) * other,
        2 => sigmoid(a) * other,
        _ => a * other,
    });
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rope_table(
    freq: *const f64,
    pos: *const u32,
    table: *mut f32,
    tokens: u32,
) {
    let i = index();
    if i >= tokens as usize * 32 {
        return;
    }
    let d = i % 32;
    let angle = *pos.add(i / 32 * 3 + d % 3) as f64 * *freq.add(d);
    let turns: f64;
    asm!("cvt.rni.f64.f64 {}, {};",out(reg64)turns,in(reg64)(angle/core::f64::consts::TAU),options(nostack,nomem,pure));
    let small = (angle - turns * core::f64::consts::TAU) as f32;
    let (c, s): (f32, f32);
    asm!("cos.approx.f32 {}, {};",out(reg32)c,in(reg32)small,options(nostack,nomem,pure));
    asm!("sin.approx.f32 {}, {};",out(reg32)s,in(reg32)small,options(nostack,nomem,pure));
    *table.add(i * 2) = c;
    *table.add(i * 2 + 1) = s;
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rope(x: *mut u16, table: *const f32, heads: u32, tokens: u32) {
    if heads == 0 {
        return;
    }
    let i = index();
    if i >= tokens as usize * heads as usize * 32 {
        return;
    }
    let d = i % 32;
    let h = i / 32;
    let p = ((h / heads as usize) * 32 + d) * 2;
    let (cos, sin) = (*table.add(p), *table.add(p + 1));
    let left = x.add(h * 256 + d);
    let right = left.add(32);
    let (a, b) = (bf(*left), bf(*right));
    *left = round(a * cos - b * sin);
    *right = round(b * cos + a * sin);
}

// One CTA reduces a wide hidden row. In-place normalization reads the reduction
// inputs before any lane is allowed to overwrite the original BF16 row.
#[inline(always)]
unsafe fn hidden_norm<const UNIT: bool>(x: *const u16, w: *const u16, y: *mut u16) {
    let row = block();
    let tid = thread();
    let lane = tid % 32;
    let warp = tid / 32;
    let source = x.add(row * 5120);
    let dst = y.add(row * 5120);
    let mut ss = 0.;
    for j in 0..10 {
        let v = bf(*source.add(tid + j * 512));
        ss = fma(v, v, ss);
    }
    let part = warp_sum(ss);
    let base: u32;
    asm!("{{.shared .align 4 .b32 partial[16]; mov.u32 {},partial;}}",out(reg32)base,options(nostack));
    if lane == 0 {
        asm!("st.shared.f32 [{}],{};",in(reg32)(base+warp as u32*4),in(reg32)part,options(nostack));
    }
    asm!("bar.sync 0;", options(nostack));
    let mut sum = 0f32;
    if lane < 16 {
        asm!("ld.shared.f32 {},[{}];",out(reg32)sum,in(reg32)(base+lane as u32*4),options(nostack,readonly));
    }
    let scale = rsqrt(warp_sum(sum) / 5120. + 1e-6);
    for j in 0..10 {
        let i = tid + j * 512;
        *dst.add(i) = round(bf(*source.add(i)) * scale * (u32::from(UNIT) as f32 + bf(*w.add(i))));
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rms_hidden(x: *const u16, w: *const u16, y: *mut u16) {
    hidden_norm::<true>(x, w, y);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rms_plain_hidden(x: *const u16, w: *const u16, y: *mut u16) {
    hidden_norm::<false>(x, w, y);
}
include!("packed.rs");
include!("native_prefill.rs");

include!("head.rs");

include!("attention.rs");

include!("dflash.rs");
include!("tensor_attention.rs");
include!("nvfp4_decode.rs");
