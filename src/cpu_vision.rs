use crate::{artifact::Artifact, vision::Picture};
use anyhow::{Result, ensure};
use half::bf16;
use rayon::prelude::*;
use std::collections::HashMap;

const HIDDEN: usize = 1152;
const HEAD: usize = 72;

pub struct CpuVision {
    weights: HashMap<String, Vec<bf16>>,
}

#[inline]
fn rounded(value: f32) -> f32 {
    bf16::from_f32(value).to_f32()
}

// All outputs are row-major, and the inputs may be transposed or head slices
// of a wider token row. Validate the last accessible element before calling SGEMM.
fn gemm(
    m: usize,
    k: usize,
    n: usize,
    a: (&[f32], usize, usize),
    b: (&[f32], usize, usize),
    out: &mut [f32],
    beta: f32,
) {
    assert!(m > 0 && k > 0 && n > 0);
    assert!((m - 1) * a.1 + (k - 1) * a.2 < a.0.len());
    assert!((k - 1) * b.1 + (n - 1) * b.2 < b.0.len());
    assert_eq!(out.len(), m * n);
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.,
            a.0.as_ptr(),
            a.1 as isize,
            a.2 as isize,
            b.0.as_ptr(),
            b.1 as isize,
            b.2 as isize,
            beta,
            out.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}

impl CpuVision {
    pub fn load(artifact: &Artifact) -> Result<Self> {
        let mut weights = HashMap::new();
        for (name, view) in &artifact.bindings {
            if !name.starts_with("vision/") {
                continue;
            }
            let object = &artifact.objects[view.object];
            ensure!(
                object.format == "bf16",
                "unsupported CPU vision weight format in {name}"
            );
            let bytes = artifact
                .bytes(view.object)
                .get(view.first * 2..(view.first + view.elements) * 2)
                .ok_or_else(|| anyhow::anyhow!("invalid vision weight slice in {name}"))?;
            let data = bytes
                .chunks_exact(2)
                .map(|v| bf16::from_bits(u16::from_le_bytes([v[0], v[1]])))
                .collect();
            weights.insert(name.clone(), data);
        }
        ensure!(!weights.is_empty(), "missing vision weights");
        Ok(Self { weights })
    }

    fn linear(&self, name: &str, x: &[f32], input: usize) -> Vec<f32> {
        let w = &self.weights[name];
        let bias = &self.weights[&format!("{name}_bias")];
        let output = bias.len();
        assert_eq!(w.len(), input * output);
        assert_eq!(x.len() % input, 0);
        let rows = x.len() / input;
        let mut result = vec![0.; rows * output];
        // Expand one weight panel per task. Keep the resident copy in BF16.
        for (block, dst) in result.chunks_mut(512 * output).enumerate() {
            let count = dst.len() / output;
            let act = &x[block * 512 * input..][..count * input];
            let mut transposed = vec![0.; count * output];
            transposed
                .par_chunks_mut(64 * count)
                .enumerate()
                .for_each(|(i, part)| {
                    let channels = part.len() / count;
                    let weights: Vec<_> = w[i * 64 * input..][..channels * input]
                        .iter()
                        .map(|v| v.to_f32())
                        .collect();
                    gemm(
                        channels,
                        input,
                        count,
                        (&weights, input, 1),
                        (act, 1, input),
                        part,
                        0.,
                    );
                });
            dst.par_chunks_mut(output).enumerate().for_each(|(r, row)| {
                for (j, y) in row.iter_mut().enumerate() {
                    // GPU projections round to BF16, then the bias kernel rounds again.
                    *y = rounded(rounded(transposed[j * count + r]) + bias[j].to_f32());
                }
            });
        }
        result
    }

    fn norm(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let w = &self.weights[&format!("{name}_weight")];
        let b = &self.weights[&format!("{name}_bias")];
        let mut out = vec![0.; x.len()];
        out.par_chunks_mut(HIDDEN)
            .zip(x.par_chunks(HIDDEN))
            .for_each(|(dst, src)| {
                let mean = src.iter().sum::<f32>() / HIDDEN as f32;
                let var = src.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / HIDDEN as f32;
                let inv = (var + 1e-6).sqrt().recip();
                for j in 0..HIDDEN {
                    dst[j] = rounded(((src[j] - mean) * inv).mul_add(w[j].to_f32(), b[j].to_f32()));
                }
            });
        out
    }

    pub fn encode(&self, picture: &Picture) -> Result<Vec<u16>> {
        let patches: Vec<_> = picture
            .patches
            .iter()
            .map(|&v| bf16::from_bits(v).to_f32())
            .collect();
        let mut x = self.linear("vision/patch_embedding", &patches, 1536);
        let (xy, ids, coef) = picture.geometry();
        let table = &self.weights["vision/position_embedding"];
        let count = x.len() / HIDDEN;
        x.par_chunks_mut(HIDDEN).enumerate().for_each(|(r, row)| {
            for (d, v) in row.iter_mut().enumerate() {
                let mut pos = 0.;
                for j in 0..4 {
                    pos = table[ids[4 * r + j] as usize * HIDDEN + d]
                        .to_f32()
                        .mul_add(coef[4 * r + j], pos);
                }
                *v = rounded(*v + pos);
            }
        });
        let mut angles = vec![[(0., 0.); 36]; count];
        for (r, row) in angles.iter_mut().enumerate() {
            for (d, angle) in row.iter_mut().enumerate() {
                *angle =
                    (xy[2 * r + d / 18] as f32 * 10000f32.powf(-((d % 18) as f32) / 18.)).sin_cos();
            }
        }
        for i in 0..27 {
            let layer = format!("vision/layers/{i}");
            {
                let h = self.norm(&format!("{layer}/norm1"), &x);
                let mut q = self.linear(&format!("{layer}/attention/query"), &h, HIDDEN);
                let mut k = self.linear(&format!("{layer}/attention/key"), &h, HIDDEN);
                let v = self.linear(&format!("{layer}/attention/value"), &h, HIDDEN);
                rotate(&mut q, &angles);
                rotate(&mut k, &angles);
                let att = attention(&q, &k, &v);
                residual(
                    &mut x,
                    &self.linear(&format!("{layer}/attention/output"), &att, HIDDEN),
                );
            }
            let h = self.norm(&format!("{layer}/norm2"), &x);
            let mut up = self.linear(&format!("{layer}/mlp/fc1"), &h, HIDDEN);
            up.par_iter_mut().for_each(|a| {
                let z = 1.5957691216 * (*a + 0.044715 * (*a) * (*a) * (*a));
                *a = rounded(*a / (1. + (-z).exp()));
            });
            residual(&mut x, &self.linear(&format!("{layer}/mlp/fc2"), &up, 4304));
        }
        let h = self.norm("vision/merger/norm", &x);
        let mut fc = self.linear("vision/merger/fc1", &h, 4 * HIDDEN);
        fc.par_iter_mut().for_each(|v| {
            let a = *v;
            let z = a.abs() * std::f32::consts::FRAC_1_SQRT_2;
            let t = 1. / (1. + 0.3275911 * z);
            let tail = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736)
                * t
                + 0.254829592)
                * t
                * (-z * z).exp();
            *v = rounded(0.5 * a * if a < 0. { tail } else { 2. - tail });
        });
        let out = self.linear("vision/merger/fc2", &fc, 4 * HIDDEN);
        ensure!(
            out.iter().all(|v| v.is_finite()),
            "non-finite CPU vision embedding"
        );
        Ok(out
            .into_iter()
            .map(|v| bf16::from_f32(v).to_bits())
            .collect())
    }
}

fn rotate(x: &mut [f32], angles: &[[(f32, f32); 36]]) {
    x.par_chunks_mut(HIDDEN)
        .zip(angles.par_iter())
        .for_each(|(row, trig)| {
            for h in row.chunks_exact_mut(HEAD) {
                for d in 0..36 {
                    let (s, c) = trig[d];
                    let (l, r) = (h[d], h[d + 36]);
                    h[d] = rounded(l * c - r * s);
                    h[d + 36] = rounded(l * s + r * c);
                }
            }
        });
}

fn residual(x: &mut [f32], update: &[f32]) {
    x.par_iter_mut()
        .zip(update.par_iter())
        .for_each(|(a, b)| *a = rounded(*a + *b));
}

// Full, bidirectional attention. Online softmax across key tiles bounds scratch
// even for large or non-square images; every patch participates in every head.
fn attention(q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    let count = q.len() / HIDDEN;
    let mut out = vec![0.; q.len()];
    out.par_chunks_mut(16 * HIDDEN)
        .enumerate()
        .for_each(|(tile, dst)| {
            let rows = dst.len() / HIDDEN;
            let mut scores = vec![0.; rows * count.min(256)];
            let mut acc = vec![0.; rows * HEAD];
            for h in 0..HIDDEN / HEAD {
                let col = h * HEAD;
                let query = &q[tile * 16 * HIDDEN + col..];
                let mut peaks = [f32::NEG_INFINITY; 16];
                let mut sums = [0.; 16];
                acc.fill(0.);
                for start in (0..count).step_by(256) {
                    let keys = (count - start).min(256);
                    let prob = &mut scores[..rows * keys];
                    gemm(
                        rows,
                        HEAD,
                        keys,
                        (query, HIDDEN, 1),
                        (&k[start * HIDDEN + col..], 1, HIDDEN),
                        prob,
                        0.,
                    );
                    for (r, p) in prob.chunks_mut(keys).enumerate() {
                        let top = peaks[r].max(
                            p.iter().copied().fold(f32::NEG_INFINITY, f32::max) * 0.1178511302,
                        );
                        let keep = (peaks[r] - top).exp();
                        let mut sum = 0.;
                        for z in p {
                            *z = (*z * 0.1178511302 - top).exp();
                            sum += *z;
                        }
                        for a in &mut acc[r * HEAD..(r + 1) * HEAD] {
                            *a *= keep;
                        }
                        sums[r] = sums[r] * keep + sum;
                        peaks[r] = top;
                    }
                    gemm(
                        rows,
                        keys,
                        HEAD,
                        (prob, keys, 1),
                        (&v[start * HIDDEN + col..], HIDDEN, 1),
                        &mut acc,
                        1.,
                    );
                }
                for r in 0..rows {
                    for d in 0..HEAD {
                        dst[r * HIDDEN + col + d] = rounded(acc[r * HEAD + d] / sums[r]);
                    }
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        gpu::{Gpu, download},
        model::WeightPlan,
    };
    use std::{path::PathBuf, time::Instant};

    #[test]
    #[ignore = "requires the supported model file and a CUDA device"]
    fn compare_cpu_vision_to_model_gpu_encoder() -> Result<()> {
        let path =
            PathBuf::from(std::env::var_os("NINFER_TEST_MODEL").expect("set NINFER_TEST_MODEL"));
        let a = Artifact::open(&path)?;
        let g = Gpu::new(0)?;
        let (_storage, weights) =
            WeightPlan::matching(&a, |name| name.starts_with("vision/"))?.upload(&a, &g)?;
        let cpu = CpuVision::load(&a)?;
        for (width, height) in [(16, 16), (12, 24)] {
            let patches = (0..width * height * 1536)
                .map(|i| {
                    let pix = ((i / 1536 * 17 + i / 32 * 7 + i % 16 * 3) % 251) as f32 / 125. - 1.;
                    bf16::from_f32(pix).to_bits()
                })
                .collect();
            let picture = Picture {
                width,
                height,
                patches,
            };
            let gpu = picture.encode_gpu(&g, &weights)?;
            let mut data = vec![0u8; gpu.bytes];
            download(gpu.p, &mut data)?;
            let start = Instant::now();
            let cpu = cpu.encode(&picture)?;
            assert_eq!(cpu.len() * 2, data.len());
            let (mut err, mut aa, mut bb, mut ab) = (0., 0., 0., 0.);
            for (p, r) in cpu.iter().zip(data.chunks_exact(2)) {
                let x = bf16::from_bits(*p).to_f32() as f64;
                let y = bf16::from_bits(u16::from_le_bytes([r[0], r[1]])).to_f32() as f64;
                err += (x - y) * (x - y);
                aa += x * x;
                bb += y * y;
                ab += x * y;
            }
            let rms = (err / bb).sqrt();
            let cosine = ab / (aa * bb).sqrt();
            println!(
                "{width}x{height} patches: relative RMS {rms:.6}, cosine {cosine:.6}, CPU {:.3}s",
                start.elapsed().as_secs_f64()
            );
            assert!(
                rms < 0.06 && cosine > 0.998,
                "CPU/GPU image embeddings diverged"
            );
        }
        Ok(())
    }
}
