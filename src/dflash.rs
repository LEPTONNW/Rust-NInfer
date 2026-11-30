use crate::{
    artifact::Artifact,
    gpu::{self, Arena, Buffer, Gpu, GraphPart, run},
    model::{Model, Weight, WeightPlan, norm, upload_u32},
};
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub const RING_BYTES: usize = 5 * 2 * 2048 * 1024 * 2;
struct Conv {
    norm: Weight,
    base: Weight,
    projection: Weight,
}
struct Layer {
    attn: Conv,
    mlp: Conv,
    q: Weight,
    k: Weight,
    v: Weight,
    qn: Weight,
    kn: Weight,
    out: Weight,
    gate: Weight,
    down: Weight,
}
pub struct DFlash {
    _weights: Buffer,
    _packed: Vec<Buffer>,
    freq: Buffer,
    feature: Weight,
    context_norm: Weight,
    final_norm: Weight,
    layers: Vec<Layer>,
    selector: Weight,
    pred: Weight,
    succ: Weight,
}

// Full Q8 proposal-head mode shares each weight fetch across mask positions.
fn project(g: &Gpu, ws: &mut Arena, w: Weight, x: u64, t: usize) -> Result<u64> {
    if w.kind != 2 {
        return w.project(g, ws, x, t);
    }
    let y = ws.take(t * w.n as usize * 2)?;
    let mut done = 0;
    for width in [8, 4, 1] {
        let groups = (t - done) / width;
        if groups == 0 {
            continue;
        }
        let name = match width {
            8 => "vector_q8x8",
            4 => "vector_q8x4",
            _ => "vector_q8",
        };
        run!(g,name,(w.n as usize).div_ceil(4),groups,128;w.p,w.scale,x+(done*w.k as usize*2)as u64,y+(done*w.n as usize*2)as u64,w.first,w.n,w.k,w.divisor)?;
        done += groups * width;
    }
    Ok(y)
}
pub struct Proposal {
    pub ids: Vec<u32>,
    pub tree: Option<Tree>,
}
impl Proposal {
    pub fn linear(ids: Vec<u32>) -> Self {
        Self { ids, tree: None }
    }
}
pub struct Tree {
    // Parent indices followed by per-node ancestor masks for the eight verifier rows.
    pub layout: [u32; 16],
    pub depths: Vec<usize>,
}
fn branch_proposal(
    anchor: u32,
    k: usize,
    budget: usize,
    calibration: f32,
    items: &[u32],
    edges: &[u32],
) -> Result<Proposal> {
    let mut ids = vec![anchor];
    let mut depths = vec![0];
    let mut layout = [0u32; 16];
    layout[0] = u32::MAX;
    layout[8] = 1;
    // Expand the most probable unverified prefix while keeping every parent before its children.
    let mut pending = Vec::new();
    let mut parent = 0;
    let mut parent_rank = 0;
    let mut path_weight = 1.;
    for node in 1..=budget {
        let depth = depths[parent];
        if depth < k {
            let at = depth * 256 + parent_rank * 16;
            let scores = (0..16)
                .map(|rank| f32::from_bits(edges[at + rank]))
                .collect::<Vec<_>>();
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            ensure!(peak.is_finite(), "nonfinite draft branch");
            let prob = scores
                .iter()
                .map(|v| ((v - peak) / calibration).exp())
                .collect::<Vec<_>>();
            let mass = prob.iter().sum::<f32>();
            for rank in 0..16 {
                let id = items[depth * 32 + rank * 2 + 1];
                let score = path_weight * prob[rank] / mass;
                if id < 248077 && score > 0. {
                    pending.push((score, parent, rank, id));
                }
            }
        }
        let best = pending
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.0.total_cmp(&b.1.0))
            .context("empty draft tree")?
            .0;
        let (weight, p, rank, id) = pending.swap_remove(best);
        layout[node] = p as u32;
        layout[8 + node] = layout[8 + p] | (1 << node);
        depths.push(depths[p] + 1);
        ids.push(id);
        parent = node;
        parent_rank = rank;
        path_weight = weight;
    }
    if depths[budget] == budget {
        return Ok(Proposal::linear(ids));
    }
    Ok(Proposal {
        ids,
        tree: Some(Tree { depths, layout }),
    })
}
impl Conv {
    fn prepare(&self, g: &Gpu, ws: &mut Arena, x: u64, t: usize) -> Result<(u64, u64)> {
        let h = ws.take(t * 10240)?;
        norm(g, x, self.norm.data(), h, 5120, t, false)?;
        let delta = project(g, ws, self.projection, h, t)?;
        let y = ws.take(t * 10240)?;
        run!(g,"df_conv",(t*5120).div_ceil(128),1,128;h,delta,self.base.p,y,t as u32,0u32)?;
        Ok((y, delta))
    }
    fn finish(&self, g: &Gpu, branch: u64, delta: u64, x: u64, t: usize) -> Result<()> {
        run!(g,"df_conv",(t*5120).div_ceil(128),1,128;branch,delta,self.base.p,x,t as u32,1u32)
    }
}
impl DFlash {
    pub fn load(path: &Path, g: &Gpu) -> Result<Self> {
        let a = Artifact::open_dflash2(path)?;
        let tile_bf = |name: &str| {
            name.ends_with("/kernel_projection")
                || name == "dflash2/candidate_selector/hidden_projection"
        };
        let plan = WeightPlan::matching(&a, |name| {
            name.starts_with("dflash2/")
                && !tile_bf(name)
                && a.objects[a.bindings[name].object].format != "q8_g32_fp16"
        })?;
        let (storage, mut w) = plan.upload(&a, g)?;
        let mut packed = Vec::new();
        let mut parents = std::collections::BTreeSet::new();
        for (name, v) in &a.bindings {
            if name.starts_with("dflash2/") && a.objects[v.object].format == "q8_g32_fp16" {
                parents.insert(v.object);
            }
        }
        let largest = parents
            .iter()
            .map(|&i| a.objects[i].bytes)
            .max()
            .context("missing DFlash2 projections")?;
        let scratch = g.alloc(largest)?;
        for id in parents {
            let o = &a.objects[id];
            let n = o.shape[0];
            let k = o.shape[1];
            for (j, part) in a.bytes(id).chunks(16 << 20).enumerate() {
                gpu::upload(scratch.p + (j * (16 << 20)) as u64, part)?;
            }
            let src = Weight {
                p: scratch.p,
                scale: scratch.p + (n * k).next_multiple_of(256) as u64,
                n: n as u32,
                k: k as u32,
                kind: 2,
                divisor: 1.,
                first: 0,
            };
            let (buf, projection) = src.draft_fp4(g, None)?;
            packed.push(buf);
            for (name, v) in &a.bindings {
                if !name.starts_with("dflash2/") || v.object != id {
                    continue;
                }
                ensure!(
                    v.first % (k * 16) == 0 && v.elements % (k * 16) == 0,
                    "unaligned DFlash2 projection"
                );
                w.insert(
                    name.clone(),
                    Weight {
                        first: (v.first / k) as u32,
                        n: (v.elements / k) as u32,
                        ..projection
                    },
                );
            }
        }
        for (name, v) in &a.bindings {
            if !name.starts_with("dflash2/") || !tile_bf(name) {
                continue;
            }
            let o = &a.objects[v.object];
            let n = o.shape[0];
            let k = o.shape[1];
            ensure!(
                o.format == "bf16"
                    && v.first == 0
                    && n % 16 == 0
                    && k % 16 == 0
                    && o.bytes == n * k * 2,
                "invalid DFlash2 BF16 projection"
            );
            gpu::upload(scratch.p, a.bytes(v.object))?;
            let buf = g.alloc(o.bytes)?;
            run!(g,"tile_bf16",(n*k/8).div_ceil(128),1,128;scratch.p,buf.p,n as u32,k as u32)?;
            w.insert(
                name.clone(),
                Weight {
                    p: buf.p,
                    scale: 0,
                    first: 0,
                    n: n as u32,
                    k: k as u32,
                    kind: 6,
                    divisor: 1.,
                },
            );
            packed.push(buf);
        }
        let get = |key: &str| {
            w.get(&format!("dflash2/{key}"))
                .copied()
                .with_context(|| format!("missing DFlash2 {key}"))
        };
        let mut layers = Vec::new();
        for index in 0..5 {
            let p = |key: &str| get(&format!("layers/{index}/{key}"));
            let conv = |branch: &str, n: &str| -> Result<Conv> {
                Ok(Conv {
                    norm: p(n)?,
                    base: p(&format!("{branch}_conv/base_kernel"))?,
                    projection: p(&format!("{branch}_conv/kernel_projection"))?,
                })
            };
            let gate = p("mlp/gate")?;
            let up = p("mlp/up")?;
            ensure!(
                gate.p == up.p && gate.first + gate.n == up.first,
                "DFlash2 gate/up ordering"
            );
            layers.push(Layer {
                attn: conv("attention", "input_norm")?,
                mlp: conv("mlp", "post_attention_norm")?,
                q: p("attention/query")?,
                k: p("attention/key")?,
                v: p("attention/value")?,
                qn: p("attention/query_norm")?,
                kn: p("attention/key_norm")?,
                out: p("attention/output")?,
                gate: p("mlp/gate")?,
                down: p("mlp/down")?,
            });
        }
        let freq = (0..64)
            .flat_map(|i| 10_000_000f64.powf(-(i as f64) / 64.).to_le_bytes())
            .collect::<Vec<_>>();
        Ok(Self {
            _weights: storage,
            _packed: packed,
            freq: g.filled(&freq)?,
            layers,
            feature: get("feature_projection")?,
            context_norm: get("context_norm")?,
            final_norm: get("final_norm")?,
            selector: get("candidate_selector/hidden_projection")?,
            pred: get("candidate_selector/predecessor_codebook")?,
            succ: get("candidate_selector/successor_codebook")?,
        })
    }
    fn rotate(
        &self,
        g: &Gpu,
        data: u64,
        weight: Weight,
        heads: usize,
        start: u64,
        t: usize,
    ) -> Result<()> {
        norm(g, data, weight.data(), data, 128, t * heads, false)?;
        run!(g,"df_rope",(t*heads*64).div_ceil(128),1,128;data,self.freq.p,start,heads as u32,t as u32)
    }
    pub fn append(
        &self,
        g: &Gpu,
        ws: &mut Arena,
        features: u64,
        ring: u64,
        start: usize,
        t: usize,
        existing: Option<u64>,
    ) -> Result<()> {
        let mark = ws.mark();
        let ptr = match existing {
            Some(p) => p,
            None => {
                let p = ws.take(4)?;
                upload_u32(p, &[start as u32])?;
                p
            }
        };
        let key = (GraphPart::FlashAppend, t, ptr, ws.cursor());
        let mut materialize = || -> Result<()> {
            let context = project(g, ws, self.feature, features, t)?;
            norm(
                g,
                context,
                self.context_norm.data(),
                context,
                5120,
                t,
                false,
            )?;
            let layer_mark = ws.mark();
            for (index, l) in self.layers.iter().enumerate() {
                let k = project(g, ws, l.k, context, t)?;
                let v = project(g, ws, l.v, context, t)?;
                self.rotate(g, k, l.kn, 8, ptr, t)?;
                run!(g,"df_append",(t*1024).div_ceil(128),1,128;k,v,ring,index as u32,ptr,t as u32)?;
                ws.rewind(layer_mark);
            }
            Ok(())
        };
        if g.graphs_enabled && t <= 16 {
            g.replay(key, materialize)?;
        } else {
            materialize()?;
        }
        ws.rewind(mark);
        Ok(())
    }
    pub fn propose(
        &self,
        model: &Model,
        g: &Gpu,
        ws: &mut Arena,
        ring: u64,
        front: usize,
        anchor: u32,
        k: usize,
        budget: usize,
        calibration: f32,
        reduced: bool,
        ids: u64,
    ) -> Result<Proposal> {
        if k == 0 {
            return Ok(Proposal::linear(vec![anchor]));
        }
        let branch = k >= 2;
        let t = k + 1;
        let mut noise = vec![248070; t];
        noise[0] = anchor;
        noise.push(front as u32);
        let params = ws.take(noise.len() * 4)?;
        upload_u32(params, &noise)?;
        let ptr = params + (t * 4) as u64;
        let x = model.embed_ids(g, ws, params, t)?;
        let tiles = (front.min(2047) + t).div_ceil(32).next_power_of_two();
        let mark = ws.mark();
        let key = (GraphPart::Flash(reduced, tiles, branch), t, x, ws.cursor());
        let mut run_block = || -> Result<()> {
            for (index, l) in self.layers.iter().enumerate() {
                let (prepared, delta) = l.attn.prepare(g, ws, x, t)?;
                let q = project(g, ws, l.q, prepared, t)?;
                let key = project(g, ws, l.k, prepared, t)?;
                let v = project(g, ws, l.v, prepared, t)?;
                self.rotate(g, q, l.qn, 32, ptr, t)?;
                self.rotate(g, key, l.kn, 8, ptr, t)?;
                let att = ws.take(t * 4096 * 2)?;
                let scratch = ws.mark();
                let parts = ws.take(tiles * t * 32 * 130 * 4)?;
                run!(g,"df_attn",(t*32).div_ceil(4),tiles,128;q,key,v,ring,parts,index as u32,ptr,t as u32)?;
                run!(g,"df_merge",(t*4096).div_ceil(128),1,128;parts,att,t as u32,tiles as u32)?;
                ws.rewind(scratch);
                let out = project(g, ws, l.out, att, t)?;
                l.attn.finish(g, out, delta, x, t)?;
                ws.rewind(mark);
                let (prepared, delta) = l.mlp.prepare(g, ws, x, t)?;
                let gate = ws.take(t * 17408 * 2)?;
                l.gate.fused(g, prepared, gate, t, true)?;
                let down = project(g, ws, l.down, gate, t)?;
                l.mlp.finish(g, down, delta, x, t)?;
                ws.rewind(mark);
            }
            norm(g, x, self.final_norm.data(), x, 5120, t, false)?;
            let h = x + 10240;
            let w = if reduced {
                model.w["proposal/head"]
            } else {
                model.head
            };
            let count = 248077usize;
            let all = if k + 1 == 8 || k + 1 == 4 {
                project(g, ws, w, x, k + 1)? + w.n as u64 * 2
            } else {
                project(g, ws, w, h, k)?
            };
            let ranked = ids + (t * 4) as u64;
            let scratch = ws.mark();
            let mut source = all;
            let mut n = count;
            let mut entry = "df_top_scores";
            while n > 32 {
                let groups = n.div_ceil(256);
                let dst = ws.take(k * groups * 32 * 8)?;
                run!(g,entry,groups.div_ceil(4),k,128;source,dst,n as u32,w.n)?;
                source = dst;
                n = groups * 32;
                entry = "df_top_pairs";
            }
            run!(g,"df_shortlist",1,k,32;source,ranked)?;
            ws.rewind(scratch);
            let projected = project(g, ws, self.selector, h, k)?;
            if branch {
                run!(g,"df_edges",64,k,128;ranked,projected,self.pred.p,self.succ.p,params,ranked+(k*128) as u64)?;
            } else {
                run!(g,"df_select",1,1,512;ranked,projected,self.pred.p,self.succ.p,params,ids,k as u32)?;
            }
            ws.rewind(mark);
            Ok(())
        };
        if g.graphs_enabled {
            g.replay(key, run_block)?;
        } else {
            run_block()?;
        }
        let len = if branch { t + k * (32 + 256) } else { t };
        let mut result = vec![0u32; len];
        gpu::download(ids, unsafe {
            std::slice::from_raw_parts_mut(result.as_mut_ptr().cast(), len * 4)
        })?;
        result[0] = anchor;
        if branch {
            return branch_proposal(
                anchor,
                k,
                budget,
                calibration,
                &result[t..t + k * 32],
                &result[t + k * 32..],
            );
        }
        ensure!(
            result.iter().all(|&id| id < 248077),
            "invalid DFlash2 proposal"
        );
        Ok(Proposal::linear(result))
    }
}
