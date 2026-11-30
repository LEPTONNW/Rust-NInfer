// CUDA returns BF16 logits or a small array of (FP32 score, u32 token) pairs.
pub fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub fn bf16_logits(input: &[u16]) -> Vec<f32> {
    let mut result = Vec::with_capacity(input.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // The vector loop writes eight elements into spare capacity per iteration.
        unsafe { x86::expand(input, &mut result) };
    }
    result.extend(
        input[result.len()..]
            .iter()
            .map(|&x| f32::from_bits(u32::from(x) << 16)),
    );
    result
}

pub fn candidates(input: &[u32; 64], vocab: u32) -> Vec<(usize, f32)> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        return unsafe { x86::candidates(input, vocab) };
    }
    input
        .chunks_exact(2)
        .filter_map(|pair| {
            let score = f32::from_bits(pair[0]);
            (score.is_finite() && pair[1] < vocab).then_some((pair[1] as usize, score))
        })
        .collect()
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub unsafe fn expand(input: &[u16], output: &mut Vec<f32>) {
        let mut count = 0;
        for chunk in input.chunks_exact(8) {
            unsafe {
                let raw = _mm_loadu_si128(chunk.as_ptr().cast());
                let bits = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(raw));
                _mm256_storeu_ps(output.as_mut_ptr().add(count), _mm256_castsi256_ps(bits));
            }
            count += 8;
        }
        unsafe { output.set_len(count) };
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn candidates(input: &[u32; 64], vocab: u32) -> Vec<(usize, f32)> {
        let mut out = Vec::with_capacity(32);
        let shuffle = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        let bounds = _mm256_setr_epi32(
            0x7f800000,
            0x7f800000,
            0x7f800000,
            0x7f800000,
            (vocab ^ 0x80000000) as i32,
            (vocab ^ 0x80000000) as i32,
            (vocab ^ 0x80000000) as i32,
            (vocab ^ 0x80000000) as i32,
        );
        let magnitude = _mm256_setr_epi32(i32::MAX, i32::MAX, i32::MAX, i32::MAX, -1, -1, -1, -1);
        let unsigned = _mm256_setr_epi32(0, 0, 0, 0, i32::MIN, i32::MIN, i32::MIN, i32::MIN);
        for chunk in input.chunks_exact(8) {
            let raw = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
            let lanes = _mm256_permutevar8x32_epi32(raw, shuffle);
            let comparable = _mm256_xor_si256(_mm256_and_si256(lanes, magnitude), unsigned);
            let passed =
                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(bounds, comparable)));
            let mut mask = (passed & (passed >> 4)) as u32 & 15;
            while mask != 0 {
                let i = mask.trailing_zeros() as usize * 2;
                out.push((chunk[i + 1] as usize, f32::from_bits(chunk[i])));
                mask &= mask - 1;
            }
        }
        out
    }
}
