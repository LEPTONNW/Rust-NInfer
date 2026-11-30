use crate::{
    gpu::{self, Arena, Buffer, Gpu, run},
    model::{Model, element},
};
use anyhow::{Context, Result, ensure};
use base64::Engine as _;
use image::{GenericImageView, imageops::FilterType};
use std::io::Cursor;

pub struct Picture {
    pub height: usize,
    pub width: usize,
    pub(crate) patches: Vec<u16>,
}
fn bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}
impl Picture {
    pub fn decode(url: &str) -> Result<Self> {
        let (meta, payload) = url
            .split_once(',')
            .context("image_url must contain an image data URI")?;
        ensure!(
            meta.starts_with("data:image/") && meta.ends_with(";base64"),
            "expected base64 image"
        );
        let raw = base64::engine::general_purpose::STANDARD.decode(payload)?;
        let reader = image::ImageReader::new(Cursor::new(&raw)).with_guessed_format()?;
        let (w, h) = reader.into_dimensions()?;
        ensure!(
            w > 0 && h > 0 && u64::from(w) * u64::from(h) <= 64 * 1024 * 1024,
            "invalid input image dimensions"
        );
        let image = image::load_from_memory(&raw)?;
        let (w, h) = image.dimensions();
        let (w, h) = (w as f64, h as f64);
        ensure!(w.max(h) / w.min(h) <= 200., "image aspect ratio > 200");
        let (mut outw, mut outh) = (
            (w / 32.).round_ties_even() * 32.,
            (h / 32.).round_ties_even() * 32.,
        );
        if outw * outh > 16777216. {
            let factor = (w * h / 16777216.).sqrt();
            outw = (w / factor / 32.).floor().max(1.) * 32.;
            outh = (h / factor / 32.).floor().max(1.) * 32.;
        } else if outw * outh < 65536. {
            let factor = (65536. / (w * h)).sqrt();
            outw = (w * factor / 32.).ceil() * 32.;
            outh = (h * factor / 32.).ceil() * 32.;
        }
        let im = image
            .resize_exact(outw as u32, outh as u32, FilterType::CatmullRom)
            .into_rgb8();
        let (width, height) = (im.width() as usize / 16, im.height() as usize / 16);
        let mut patches = Vec::with_capacity(width * height * 1536);
        let lut: Vec<u16> = (0..256)
            .map(|v| half::bf16::from_f32(v as f32 * (2. / 255.) - 1.).to_bits())
            .collect();
        for by in 0..height / 2 {
            for bx in 0..width / 2 {
                for iy in 0..2 {
                    for ix in 0..2 {
                        for ch in 0..3 {
                            for _frame in 0..2 {
                                for y in 0..16 {
                                    for x in 0..16 {
                                        let v = im.get_pixel(
                                            ((bx * 2 + ix) * 16 + x) as u32,
                                            ((by * 2 + iy) * 16 + y) as u32,
                                        )[ch];
                                        patches.push(lut[v as usize]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(Self {
            width,
            height,
            patches,
        })
    }
    pub(crate) fn geometry(&self) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
        let mut xy = Vec::new();
        let mut ids = Vec::new();
        let mut coef = Vec::new();
        for by in 0..self.height / 2 {
            for bx in 0..self.width / 2 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let (y, x) = (by * 2 + dy, bx * 2 + dx);
                        xy.extend([y as u32, x as u32]);
                        let fy = (y as f32) * 47. / (self.height - 1) as f32;
                        let fx = (x as f32) * 47. / (self.width - 1) as f32;
                        let (y0, x0) = (fy as u32, fx as u32);
                        let (y1, x1) = ((y0 + 1).min(47), (x0 + 1).min(47));
                        ids.extend([y0 * 48 + x0, y0 * 48 + x1, y1 * 48 + x0, y1 * 48 + x1]);
                        let (wy, wx) = (fy - y0 as f32, fx - x0 as f32);
                        coef.extend([
                            (1. - wy) * (1. - wx),
                            (1. - wy) * wx,
                            wy * (1. - wx),
                            wy * wx,
                        ]);
                    }
                }
            }
        }
        (xy, ids, coef)
    }
    pub fn encode(&self, g: &Gpu, m: &Model) -> Result<Buffer> {
        if let Some(cpu) = &m.cpu_vision {
            let start = std::time::Instant::now();
            let embedding = cpu.encode(self)?;
            let out = g.filled(bytes(&embedding))?;
            eprintln!(
                "Vision encoded | CPU | {} patches | {:.3}s",
                self.width * self.height,
                start.elapsed().as_secs_f64()
            );
            return Ok(out);
        }
        self.encode_gpu(g, &m.w)
    }
    pub(crate) fn encode_gpu(
        &self,
        g: &Gpu,
        weights: &std::collections::HashMap<String, crate::model::Weight>,
    ) -> Result<Buffer> {
        let count = self.height * self.width;
        let mut ws = Arena::new(g, count * 32768 + 65536)?;
        let patch = ws.take(self.patches.len() * 2)?;
        gpu::upload(patch, bytes(&self.patches))?;
        let x = weights["vision/patch_embedding"].project(g, &mut ws, patch, count)?;
        let bias = |name: &str, x: u64, width: usize, t: usize| run!(g,"bias",(width*t).div_ceil(128),1,128;x,weights[name].data(),width as u32,(width*t) as u32);
        bias("vision/patch_embedding_bias", x, 1152, count)?;
        let (xy, ids, coef) = self.geometry();
        let coords = g.filled(bytes(&xy))?;
        let indices = g.filled(bytes(&ids))?;
        let coeff = g.filled(bytes(&coef))?;
        let freq = g.filled(bytes(
            &(0..18)
                .map(|d| 10_000f32.powf(-(d as f32) / 18.))
                .collect::<Vec<_>>(),
        ))?;
        run!(g,"positional",(1152*count).div_ceil(128),1,128;x,weights["vision/position_embedding"].p,indices.p,coeff.p,count as u32)?;
        let mark = ws.mark();
        for i in 0..27 {
            let p = format!("vision/layers/{i}");
            let layers = |s: &str| weights[&format!("{p}/{s}")];
            let norm = |s: &str, h: u64| run!(g,"layernorm",count.div_ceil(4),1,128;x,layers(&format!("{s}_weight")).data(),layers(&format!("{s}_bias")).data(),h,count as u32);
            let h = ws.take(count * 2304)?;
            norm("norm1", h)?;
            let mut qkv = [0u64; 3];
            for (j, name) in ["query", "key", "value"].iter().enumerate() {
                let a = layers(&format!("attention/{name}")).project(g, &mut ws, h, count)?;
                bias(&format!("{p}/attention/{name}_bias"), a, 1152, count)?;
                if j < 2 {
                    run!(g,"vision_rope",(count*576).div_ceil(128),1,128;a,coords.p,freq.p,count as u32)?;
                }
                qkv[j] = a;
            }
            let att = ws.take(count * 2304)?;
            run!(g,"vision_attention",count*4,1,128;qkv[0],qkv[1],qkv[2],att,count as u32)?;
            let out = layers("attention/output").project(g, &mut ws, att, count)?;
            bias(&format!("{p}/attention/output_bias"), out, 1152, count)?;
            element(g, x, out, x, count * 1152, 0)?;
            ws.rewind(mark);
            let h = ws.take(count * 2304)?;
            norm("norm2", h)?;
            let up = layers("mlp/fc1").project(g, &mut ws, h, count)?;
            bias(&format!("{p}/mlp/fc1_bias"), up, 4304, count)?;
            run!(g,"gelu",(count*4304).div_ceil(128),1,128;up,(count*4304) as u32,0u32)?;
            let down = layers("mlp/fc2").project(g, &mut ws, up, count)?;
            bias(&format!("{p}/mlp/fc2_bias"), down, 1152, count)?;
            element(g, x, down, x, count * 1152, 0)?;
            ws.rewind(mark);
        }
        let h = ws.take(count * 2304)?;
        run!(g,"layernorm",count.div_ceil(4),1,128;x,weights["vision/merger/norm_weight"].data(),weights["vision/merger/norm_bias"].data(),h,count as u32)?;
        let merged = count / 4;
        let fc = weights["vision/merger/fc1"].project(g, &mut ws, h, merged)?;
        bias("vision/merger/fc1_bias", fc, 4608, merged)?;
        run!(g,"gelu",(merged*4608).div_ceil(128),1,128;fc,(merged*4608) as u32,1u32)?;
        let out = g.alloc(merged * 10240)?;
        weights["vision/merger/fc2"].linear(g, fc, out.p, merged)?;
        bias("vision/merger/fc2_bias", out.p, 5120, merged)?;
        Ok(out)
    }
}
