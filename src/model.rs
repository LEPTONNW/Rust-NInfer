use crate::{
    artifact::Artifact,
    gpu::{self, Arena, Buffer, Gpu, GraphPart, run},
};
use anyhow::{Context, Result, bail, ensure};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Clone, Copy, Default)]
pub struct Weight {
    pub p: u64,
    pub scale: u64,
    pub first: u32,
    pub n: u32,
    pub k: u32,
    pub kind: u8,
    pub divisor: f32,
}
impl Weight {
    pub(crate) fn draft_fp4(self, g: &Gpu, error: Option<u64>) -> Result<(Buffer, Weight)> {
        ensure!(
            self.kind == 2 && self.n % 128 == 0 && self.k % 512 == 0,
            "unsupported draft projection shape"
        );
        let elems = self.n as usize * self.k as usize;
        let bytes = elems / 2 + elems / 16;
        let raw = g.alloc(bytes)?;
        let packed = g.alloc(bytes)?;
        let rs = raw.p + (elems / 2) as u64;
        let ps = packed.p + (elems / 2) as u64;
        let offset = self.first as u64 * self.k as u64;
        run!(g,"draft_nvfp4",(elems/2).div_ceil(128),1,128;self.p+offset,self.scale+offset/16,raw.p,rs,self.n,self.k)?;
        if let Some(e) = error {
            run!(g,"head_error",(self.n as usize).div_ceil(4),1,128;self.p+offset,self.scale+offset/16,raw.p,rs,e,self.n,self.k)?;
        }
        run!(g,"pack_nvfp4",(elems/8).div_ceil(128),1,128;raw.p,rs,packed.p,ps,self.n,self.k)?;
        let proj = Weight {
            p: packed.p,
            scale: ps,
            first: 0,
            kind: 1,
            divisor: 128.,
            ..self
        };
        Ok((packed, proj))
    }
    pub fn linear(self, g: &Gpu, x: u64, y: u64, t: usize) -> Result<()> {
        if self.kind == 6 {
            return run!(g,"tiled_bf16",self.n as usize/16,t.div_ceil(8),256;self.p,x,y,self.n,self.k,t as u32);
        }
        if self.kind == 1 {
            return self.packed(g, x, y, t, "packed_linear");
        }
        let batch = t >= 8 && self.k % 16 == 0 && self.kind == 0;
        let name = match (batch, self.kind) {
            (true, 0) => "prefill_bf16",
            (false, 0) => "linear_bf16",
            (false, 2) => "vector_q8",
            (false, 3) => "vector_q4",
            _ => bail!("invalid projection type"),
        };
        if batch {
            run!(g,name,(self.n as usize).div_ceil(64),t.div_ceil(8),128;self.p,self.scale,x,y,self.first,self.n,self.k,self.divisor,t as u32)
        } else {
            for start in (0..t).step_by(65535) {
                let src = x + (start * self.k as usize * 2) as u64;
                let dst = y + (start * self.n as usize * 2) as u64;
                run!(g,name,(self.n as usize).div_ceil(4),(t-start).min(65535),128;self.p,self.scale,src,dst,self.first,self.n,self.k,self.divisor)?;
            }
            Ok(())
        }
    }
    pub fn data(self) -> u64 {
        self.p
            + u64::from(self.first)
                * if self.kind == 4 || self.kind == 5 {
                    4
                } else {
                    2
                }
    }
    fn packed(self, g: &Gpu, x: u64, y: u64, t: usize, name: &'static str) -> Result<()> {
        let threads = if t < 64 { 256 } else { 64 };
        let minimum_batch = if name == "packed_linear" { 4096 } else { 256 };
        let prefill_tiles = if t >= minimum_batch {
            g.prefill_tiles
        } else {
            1
        };
        let (entry, tiles) = match (name, prefill_tiles) {
            ("packed_linear", 2) => ("prefill_linear_2", 2),
            ("packed_add", 2) => ("prefill_add_2", 2),
            ("packed_swiglu", 2) => ("prefill_swiglu_2", 2),
            ("packed_split", 2) => ("prefill_split_2", 2),
            ("packed_linear", 4) => ("prefill_linear_4", 4),
            ("packed_add", 4) => ("prefill_add_4", 4),
            ("packed_swiglu", 4) => ("prefill_swiglu_4", 4),
            ("packed_split", 4) => ("prefill_split_4", 4),
            _ => (name, 1),
        };
        run!(g,entry,self.n as usize/16,t.div_ceil(8 * tiles),threads;self.p,self.scale,x,y,self.first,self.n,self.k,self.divisor,t as u32)
    }
    fn prefill_projection(
        self,
        g: &Gpu,
        ws: &mut Arena,
        x: u64,
        y: u64,
        t: usize,
        mode: &'static str,
    ) -> Result<()> {
        if !g.nvfp4_prefill || t < 256 {
            return self.packed(g, x, y, t, mode);
        }
        let (kernel, rows, columns) = match mode {
            "packed_add" => ("native_prefill_add", self.n, 32),
            "packed_split" => ("native_prefill_split", self.n, 32),
            "packed_swiglu" => ("native_prefill_swiglu", self.n * 2, 96),
            _ => bail!("unsupported native prefill projection {mode}"),
        };
        let weights = rows as usize * self.k as usize;
        let inputs = t.next_multiple_of(8) * self.k as usize;
        let mark = ws.mark();
        let wc = ws.take(weights / 2)?;
        let sw = ws.take(weights / 16)?;
        let xc = ws.take(inputs / 2)?;
        let sx = ws.take(inputs / 16)?;
        let gain = ws.take(t * 4)?;
        run!(g,"native_prefill_gain",t,1,128;x,gain,self.k)?;
        run!(g,"native_prefill_weights",(weights/8).div_ceil(128),1,128;self.p,self.scale,wc,sw,self.first,rows,self.k)?;
        run!(g,"native_prefill_activations",(inputs/16).div_ceil(128),1,128;x,xc,sx,gain,self.k,t as u32)?;
        let result = run!(g,kernel,(self.n as usize).div_ceil(64),t.div_ceil(columns),128;wc,sw,xc,sx,gain,y,self.n,self.k,t as u32,self.divisor);
        ws.rewind(mark);
        result
    }
    pub(crate) fn fused(self, g: &Gpu, x: u64, y: u64, t: usize, swiglu: bool) -> Result<()> {
        self.packed(
            g,
            x,
            y,
            t,
            if swiglu {
                "packed_swiglu"
            } else {
                "packed_add"
            },
        )
    }
    fn add(self, g: &Gpu, ws: &mut Arena, input: u64, residual: u64, t: usize) -> Result<()> {
        if self.kind == 1 {
            self.prefill_projection(g, ws, input, residual, t, "packed_add")
        } else {
            let delta = self.project(g, ws, input, t)?;
            element(g, residual, delta, residual, t * self.n as usize, 0)
        }
    }
    pub fn project(self, g: &Gpu, ws: &mut Arena, x: u64, t: usize) -> Result<u64> {
        let y = ws.take(self.n as usize * t * 2)?;
        self.linear(g, x, y, t)?;
        Ok(y)
    }
}
#[derive(Clone)]
struct Attention {
    q: Weight,
    k: Weight,
    v: Weight,
    gate: Weight,
    qn: Weight,
    kn: Weight,
    out: Weight,
}
struct Delta {
    q: Weight,
    k: Weight,
    v: Weight,
    z: Weight,
    a: Weight,
    b: Weight,
    alog: Weight,
    bias: Weight,
    conv: Weight,
    norm: Weight,
    out: Weight,
}
enum Mixer {
    Full(Attention),
    Gdn(Delta),
}
struct Block {
    input: Weight,
    post: Weight,
    gate: Weight,
    up: Weight,
    down: Weight,
    mixer: Mixer,
    index: usize,
}
pub struct Model {
    _storage: Buffer,
    pub w: HashMap<String, Weight>,
    blocks: Vec<Block>,
    mtp: Option<Block>,
    embedding: Weight,
    pub(crate) head: Weight,
    norm: Weight,
    pub freq: Buffer,
    _draft_weights: Option<Buffer>,
    error: Option<Buffer>,
    pub(crate) proposal_map: Option<Buffer>,
    pub flash: Option<crate::dflash::DFlash>,
    pub(crate) cpu_vision: Option<crate::cpu_vision::CpuVision>,
}
pub struct WeightPlan {
    pub bytes: usize,
    pub placements: Vec<(usize, Weight)>,
}
impl WeightPlan {
    pub fn new(a: &Artifact, vision: bool, mtp_enabled: bool, proposal: bool) -> Result<Self> {
        Self::matching(a, |name| {
            name.starts_with("text/")
                || (vision && name.starts_with("vision/"))
                || (mtp_enabled && name.starts_with("mtp/"))
                || (mtp_enabled && proposal && name == "proposal/head")
        })
    }
    pub(crate) fn matching(a: &Artifact, include: impl Fn(&str) -> bool) -> Result<Self> {
        let required: HashSet<_> = a
            .bindings
            .iter()
            .filter(|(name, _)| include(name))
            .map(|(_, v)| v.object)
            .collect();
        let bytes = a
            .objects
            .iter()
            .enumerate()
            .filter(|(i, _)| required.contains(i))
            .try_fold(0usize, |sum, (_, o)| {
                sum.checked_add(o.bytes.next_multiple_of(256))
            })
            .context("weight allocation overflow")?;
        let mut offset = 0usize;
        let mut placements = Vec::with_capacity(required.len());
        for (i, o) in a
            .objects
            .iter()
            .enumerate()
            .filter(|(i, o)| required.contains(i) && o.kind == "tensor")
        {
            let bytes = a.bytes(i);
            let p = offset as u64;
            offset += o.bytes.next_multiple_of(256);
            let n = o.shape[0];
            let k = o.shape.get(1).copied().unwrap_or(1);
            let (kind, scale, divisor) = match o.format.as_str() {
                "bf16" => (0, 0, 1.),
                "fp32" => (4, 0, 1.),
                "int32" => (5, 0, 1.),
                "q8_g32_fp16" => (
                    2,
                    p + (n * k.next_multiple_of(128)).next_multiple_of(256) as u64,
                    1.,
                ),
                "q4_g64_fp16" => (
                    3,
                    p + (n * k.next_multiple_of(128) / 2).next_multiple_of(256) as u64,
                    1.,
                ),
                "nvfp4" => {
                    let d = f32::from_le_bytes(bytes[bytes.len() - 4..].try_into()?);
                    ensure!(d.is_finite() && d > 0., "invalid divisor {}", o.id);
                    (1, p + (n * k / 2).next_multiple_of(256) as u64, d)
                }
                s => bail!("unsupported encoding {s}"),
            };
            placements.push((
                i,
                Weight {
                    p,
                    scale,
                    first: 0,
                    n: n.try_into()?,
                    k: k.try_into()?,
                    kind,
                    divisor,
                },
            ));
        }
        ensure!(offset == bytes, "weight placement size mismatch");
        Ok(Self { bytes, placements })
    }
}
impl WeightPlan {
    pub(crate) fn upload(self, a: &Artifact, g: &Gpu) -> Result<(Buffer, HashMap<String, Weight>)> {
        let plan = self;
        let storage = g.alloc(plan.bytes)?;
        let mut parents = HashMap::new();
        let largest = plan
            .placements
            .iter()
            .filter(|(_, w)| w.kind == 1)
            .map(|(i, _)| a.objects[*i].bytes)
            .max()
            .unwrap_or(1);
        let scratch = g.alloc(largest)?;
        for (i, mut weight) in plan.placements {
            weight.p += storage.p;
            if weight.scale != 0 {
                weight.scale += storage.p;
            }
            let upload_to = if weight.kind == 1 {
                scratch.p
            } else {
                weight.p
            };
            for (j, chunk) in a.bytes(i).chunks(16 << 20).enumerate() {
                gpu::upload(upload_to + (j * (16 << 20)) as u64, chunk)
                    .with_context(|| a.objects[i].id.clone())?;
            }
            if weight.kind == 1 {
                ensure!(
                    weight.n % 16 == 0 && weight.k % 512 == 0,
                    "unaligned NVFP4 object"
                );
                let source_scales = scratch.p + (weight.scale - weight.p);
                run!(g,"pack_nvfp4",(weight.n as usize*weight.k as usize/8).div_ceil(128),1,128;scratch.p,source_scales,weight.p,weight.scale,weight.n,weight.k)?;
            }
            parents.insert(i, weight);
        }
        drop(scratch);
        let mut w = HashMap::new();
        for (name, v) in &a.bindings {
            let Some(mut weight) = parents.get(&v.object).copied() else {
                continue;
            };
            let k = weight.k as usize;
            ensure!(
                v.first % k == 0 && v.elements % k == 0,
                "partial row in {name}"
            );
            weight.first = (v.first / k).try_into()?;
            weight.n = (v.elements / k).try_into()?;
            ensure!(
                weight.kind != 1 || (weight.first % 16 == 0 && weight.n % 16 == 0),
                "unaligned NVFP4 binding {name}"
            );
            w.insert(name.clone(), weight);
        }
        Ok((storage, w))
    }
}
impl Model {
    pub fn load(
        a: &Artifact,
        g: &Gpu,
        vision: bool,
        mtp_enabled: bool,
        proposal: bool,
    ) -> Result<Self> {
        let plan = WeightPlan::new(a, vision, mtp_enabled, proposal)?;
        let (storage, mut w) = plan.upload(a, g)?;
        let block = |prefix: &str, full: bool, index: usize| -> Result<Block> {
            let p = |suffix: &str| {
                w.get(&format!("{prefix}/{suffix}"))
                    .copied()
                    .with_context(|| format!("{prefix}/{suffix}"))
            };
            let mixer = if full {
                Mixer::Full(Attention {
                    q: p("attention/query")?,
                    k: p("attention/key")?,
                    v: p("attention/value")?,
                    gate: p("attention/gate")?,
                    qn: p("attention/query_norm")?,
                    kn: p("attention/key_norm")?,
                    out: p("attention/output")?,
                })
            } else {
                Mixer::Gdn(Delta {
                    q: p("gdn/query")?,
                    k: p("gdn/key")?,
                    v: p("gdn/value")?,
                    z: p("gdn/z")?,
                    a: p("gdn/a_projection")?,
                    b: p("gdn/b_projection")?,
                    alog: p("gdn/a_log")?,
                    bias: p("gdn/dt_bias")?,
                    conv: p("gdn/convolution")?,
                    norm: p("gdn/norm")?,
                    out: p("gdn/output")?,
                })
            };
            Ok(Block {
                input: p("input_norm")?,
                post: p("post_attention_norm")?,
                gate: p("mlp/gate")?,
                up: p("mlp/up")?,
                down: p("mlp/down")?,
                mixer,
                index,
            })
        };
        let mut blocks = Vec::new();
        let (mut full, mut recurrent) = (0, 0);
        for i in 0..64 {
            let is_full = i % 4 == 3;
            let index = if is_full {
                full += 1;
                full - 1
            } else {
                recurrent += 1;
                recurrent - 1
            };
            blocks.push(block(&format!("text/layers/{i}"), is_full, index)?);
        }
        let mtp = mtp_enabled
            .then(|| block("mtp/layers/0", true, 16))
            .transpose()?;
        let mut freq = Vec::new();
        for i in 0..32 {
            freq.extend_from_slice(&10_000_000f64.powf(-(i as f64) / 32.).to_le_bytes());
        }
        let proposal_map = if proposal && mtp_enabled {
            let ids = a.bytes(a.get("proposal/token_ids")?.object);
            ensure!(
                ids.chunks_exact(4)
                    .all(|b| u32::from_le_bytes(b.try_into().unwrap()) < 248077),
                "invalid proposal vocabulary"
            );
            Some(g.filled(ids)?)
        } else {
            None
        };
        let mut error = None;
        let draft_weights = if proposal && !mtp_enabled {
            error = Some(g.alloc(w["text/output_head"].n as usize * 4)?);
            let (storage, projection) =
                w["text/output_head"].draft_fp4(g, error.as_ref().map(|v| v.p))?;
            w.insert("proposal/head".into(), projection);
            Some(storage)
        } else {
            None
        };
        Ok(Self {
            embedding: w["text/token_embedding"],
            head: w["text/output_head"],
            norm: w["text/final_norm"],
            w,
            _storage: storage,
            blocks,
            mtp,
            freq: g.filled(&freq)?,
            proposal_map,
            error,
            _draft_weights: draft_weights,
            flash: None,
            cpu_vision: None,
        })
    }
    pub(crate) fn embed(&self, g: &Gpu, ws: &mut Arena, ids: &[u32]) -> Result<u64> {
        ensure!(
            ids.iter().all(|i| *i < 248077),
            "token outside public vocabulary"
        );
        let index = ws.take(ids.len() * 4)?;
        upload_u32(index, ids)?;
        self.embed_ids(g, ws, index, ids.len())
    }
    pub(crate) fn embed_ids(&self, g: &Gpu, ws: &mut Arena, index: u64, t: usize) -> Result<u64> {
        let out = ws.take(t * 10240)?;
        run!(g,"embed",(t*5120).div_ceil(128),1,128;self.embedding.p,self.embedding.scale,index,out,5120u32,t as u32)?;
        Ok(out)
    }
    pub fn target(
        &self,
        g: &Gpu,
        state: &mut State,
        ws: &mut Arena,
        ids: &[u32],
        positions: &[[u32; 3]],
        start: usize,
        visual: &[(usize, u64)],
        journal: Option<&VerifyJournal>,
        taps: Option<u64>,
        topology: Option<&[u32; 16]>,
    ) -> Result<(u64, u64)> {
        let t = ids.len();
        ensure!(
            t > 0 && t == positions.len() && start + t <= state.max,
            "target context overflow"
        );
        state.ensure_pages(g, start + t)?;
        ensure!(
            ids.iter().all(|&id| id < 248077),
            "target token outside vocabulary"
        );
        let mut data = Vec::with_capacity(5 * t + topology.map_or(0, |v| v.len()));
        data.extend_from_slice(ids);
        data.extend_from_slice(positions.as_flattened());
        data.extend((start..start + t).map(|i| i as u32));
        if let Some(layout) = topology {
            data.extend_from_slice(layout);
        }
        let meta = ws.take(data.len() * 4)?;
        upload_u32(meta, &data)?;
        let x = self.embed_ids(g, ws, meta, t)?;
        let pos = ws.take(t * 32 * 8)?;
        let start_ptr = meta + (t * 16) as u64;
        let tree = if topology.is_some() {
            meta + (t * 20) as u64
        } else {
            0
        };
        run!(g,"rope_table",(t*32).div_ceil(128),1,128;self.freq.p,meta+(t*4)as u64,pos,t as u32)?;
        for &(at, src) in visual {
            ensure!(at < t, "visual embedding outside chunk");
            gpu::copy(x + (at * 10240) as u64, src, 10240)?;
        }
        let (width, tiles) = attention_split(t, start + t);
        let key = (
            GraphPart::Target(journal.is_some(), tree != 0, width, tiles),
            t,
            x,
            ws.cursor(),
        );
        let mut compute = || -> Result<()> {
            for (layer, b) in self.blocks.iter().enumerate() {
                self.block(
                    g,
                    state,
                    ws,
                    b,
                    x,
                    pos,
                    start_ptr,
                    width,
                    tiles,
                    t,
                    start + t,
                    journal,
                    tree,
                )?;
                if let Some(buffer) = taps {
                    if let Some(slot) = [5, 19, 33, 47, 61].iter().position(|&l| l == layer) {
                        let keep = t.min(2048);
                        run!(g,"df_capture",(keep*5120).div_ceil(128),1,128;x+((t-keep)*10240) as u64,buffer,slot as u32,keep as u32)?;
                    }
                }
            }
            norm(g, x, self.norm.data(), x, 5120, t, true)
        };
        if g.graphs_enabled && t <= 16 {
            g.replay(key, compute)?;
        } else {
            compute()?;
        }
        Ok((x, start_ptr))
    }
    pub fn draft_kv(
        &self,
        g: &Gpu,
        state: &mut State,
        ws: &mut Arena,
        ids: &[u32],
        hidden: u64,
        positions: &[[u32; 3]],
        start: usize,
        visual: &[(usize, u64)],
    ) -> Result<()> {
        let t = ids.len();
        ensure!(
            t > 0 && t == positions.len() && start + t <= state.max,
            "MTP context overflow"
        );
        state.ensure_pages(g, start + t)?;
        let mark = ws.mark();
        let (pos, start_ptr) = positions_to_gpu(g, self.freq.p, ws, positions, start)?;
        let x = ws.take(t * 10240)?;
        let e = self.embed(g, ws, ids)?;
        for &(at, src) in visual {
            ensure!(at < t, "visual MTP embedding outside chunk");
            gpu::copy(e + (at * 10240) as u64, src, 10240)?;
        }
        self.draft_input(g, ws, e, hidden, x, t)?;
        let mtp = self.mtp.as_ref().context("MTP is disabled")?;
        let Mixer::Full(attn) = &mtp.mixer else {
            bail!("invalid MTP block")
        };
        let h = ws.take(t * 10240)?;
        norm(g, x, mtp.input.data(), h, 5120, t, true)?;
        self.append_kv(g, state, ws, attn, h, pos, mtp.index, start_ptr, t)?;
        ws.rewind(mark);
        Ok(())
    }
    fn draft_input(
        &self,
        g: &Gpu,
        ws: &mut Arena,
        e: u64,
        hidden: u64,
        x: u64,
        t: usize,
    ) -> Result<()> {
        let mark = ws.mark();
        let h = ws.take(t * 10240)?;
        norm(g, e, self.w["mtp/embedding_norm"].data(), e, 5120, t, true)?;
        norm(
            g,
            hidden,
            self.w["mtp/hidden_norm"].data(),
            h,
            5120,
            t,
            true,
        )?;
        let packed = ws.take(t * 20480)?;
        run!(g,"concat",(t*10240).div_ceil(128),1,128;e,h,packed,5120u32,t as u32)?;
        self.w["mtp/input_projection"].linear(g, packed, x, t)?;
        ws.rewind(mark);
        Ok(())
    }
    pub fn propose(
        &self,
        g: &Gpu,
        state: &mut State,
        ws: &mut Arena,
        seed: u32,
        hidden: u64,
        positions: &[[u32; 3]],
        start: usize,
        reduced: bool,
        ids: u64,
    ) -> Result<Vec<u32>> {
        let t = positions.len();
        if t == 0 {
            return Ok(vec![seed]);
        }
        state.ensure_pages(g, start + t)?;
        let (pos, starts) = positions_to_gpu(g, self.freq.p, ws, positions, start)?;
        upload_u32(ids, &[seed])?;
        let x = ws.take(10240)?;
        let mark = ws.mark();
        let mtp = self.mtp.as_ref().context("MTP is disabled")?;
        let (width, tiles) = attention_split(1, start + t);
        let key = (
            GraphPart::Propose(reduced, width, tiles),
            t,
            hidden,
            ws.cursor(),
        );
        let mut compute = || -> Result<()> {
            for i in 0..t {
                let e = self.embed_ids(g, ws, ids + i as u64 * 4, 1)?;
                self.draft_input(g, ws, e, if i == 0 { hidden } else { x }, x, 1)?;
                ws.rewind(mark);
                self.block(
                    g,
                    state,
                    ws,
                    mtp,
                    x,
                    pos + i as u64 * 256,
                    starts + i as u64 * 4,
                    width,
                    tiles,
                    1,
                    start + i + 1,
                    None,
                    0,
                )?;
                norm(g, x, self.w["mtp/final_norm"].data(), x, 5120, 1, true)?;
                self.greedy_store(g, ws, x, reduced, ids + (i + 1) as u64 * 4)?;
            }
            Ok(())
        };
        if g.graphs_enabled {
            g.replay(key, compute)?;
        } else {
            compute()?;
        }
        let mut candidates = vec![0u32; t + 1];
        gpu::download(ids, unsafe {
            std::slice::from_raw_parts_mut(candidates.as_mut_ptr().cast(), (t + 1) * 4)
        })?;
        ensure!(
            candidates.iter().all(|&id| id < 248077),
            "nonfinite draft logits"
        );
        Ok(candidates)
    }
    fn append_kv(
        &self,
        g: &Gpu,
        state: &State,
        ws: &mut Arena,
        a: &Attention,
        h: u64,
        pos: u64,
        layer: usize,
        start_ptr: u64,
        t: usize,
    ) -> Result<()> {
        let k = a.k.project(g, ws, h, t)?;
        let v = a.v.project(g, ws, h, t)?;
        self.write_kv(g, state, a, k, v, pos, layer, start_ptr, t)
    }
    fn write_kv(
        &self,
        g: &Gpu,
        state: &State,
        a: &Attention,
        k: u64,
        v: u64,
        pos: u64,
        layer: usize,
        start_ptr: u64,
        t: usize,
    ) -> Result<()> {
        norm(g, k, a.kn.data(), k, 256, t * 4, true)?;
        run!(g,"rope",(t*4*32).div_ceil(128),1,128;k,pos,4u32,t as u32)?;
        run!(g,"kv_append",t*2,1,128;k,v,state.table.p,layer as u32,start_ptr,t as u32)
    }
    fn block(
        &self,
        g: &Gpu,
        state: &State,
        ws: &mut Arena,
        b: &Block,
        x: u64,
        pos: u64,
        start_ptr: u64,
        width: usize,
        tiles: usize,
        t: usize,
        visible: usize,
        journal: Option<&VerifyJournal>,
        tree: u64,
    ) -> Result<()> {
        let mark = ws.mark();
        let h = ws.take(t * 10240)?;
        norm(g, x, b.input.data(), h, 5120, t, true)?;
        match &b.mixer {
            Mixer::Full(a) => {
                let (q, k, gate, v) = self.mixer_inputs(g, ws, h, t, [a.q, a.k, a.gate, a.v])?;
                self.write_kv(g, state, a, k, v, pos, b.index, start_ptr, t)?;
                norm(g, q, a.qn.data(), q, 256, t * 24, true)?;
                run!(g,"rope",(t*24*32).div_ceil(128),1,128;q,pos,24u32,t as u32)?;
                let out = ws.take(t * 12288)?;
                if tiles > 0 {
                    let before = ws.mark();
                    let partial = ws.take(tiles * t * 24 * 258 * 4)?;
                    let pair = width == 256 && tiles >= 32;
                    let owners = if pair { t * 12 } else { t * 24 };
                    let prefix = match &state.decode_cache {
                        Some(cache) if pair && t >= 3 && b.index < ATTENTION_LAYERS => {
                            cache.attend_prefix(g, ws, state.table.p, b.index, q, partial, t)?
                        }
                        _ => 0,
                    };
                    if prefix > 0 {
                        if tiles > prefix {
                            run!(g,"attend_packed_suffix",owners,tiles-prefix,256;q,state.table.p,partial,b.index as u32,start_ptr,t as u32,tree,prefix as u32)?;
                        }
                    } else if tree != 0 && width >= 64 {
                        let kernel = if pair {
                            "tree_parallel_pair"
                        } else {
                            "tree_parallel"
                        };
                        run!(g,kernel,owners,tiles,256;q,state.table.p,partial,b.index as u32,start_ptr,t as u32,width as u32,tree)?;
                    } else if tree != 0 {
                        run!(g,"tree_attend",(t*24).div_ceil(4),tiles,128;q,state.table.p,partial,b.index as u32,start_ptr,t as u32,width as u32,tree)?;
                    } else if width >= 64 {
                        let kernel = if pair {
                            "attend_parallel_pair"
                        } else {
                            "attend_parallel"
                        };
                        run!(g,kernel,owners,tiles,256;q,state.table.p,partial,b.index as u32,start_ptr,t as u32,width as u32)?;
                    } else {
                        run!(g,"attend_parts",(t*24).div_ceil(4),tiles,128;q,state.table.p,partial,b.index as u32,start_ptr,t as u32,width as u32)?;
                    }
                    run!(g,"attend_merge",(t*6144).div_ceil(128),1,128;partial,out,t as u32,tiles as u32)?;
                    ws.rewind(before);
                } else if g.nvfp4_prefill && t >= 256 {
                    let mark = ws.mark();
                    let padded = visible.next_multiple_of(16);
                    let spare = ws.capacity().saturating_sub(mark);
                    let small_batch =
                        t <= 1536 && visible <= 131072 && spare >= padded * 4096 + 512;
                    let heads = if visible <= PACK_ALL_KV_LIMIT || small_batch {
                        4
                    } else {
                        1
                    };
                    let keys = ws.take(padded * heads * 512)?;
                    let values = ws.take(padded * heads * 512)?;
                    if heads == 4 {
                        run!(g,"attention_pack_tiles",padded/2,1,128;state.table.p,b.index as u32,start_ptr,t as u32,keys,values)?;
                        run!(g,"attention_tensor_prefill",t.div_ceil(16)*6,1,128;q,keys,values,out,start_ptr,t as u32)?;
                    } else {
                        let stripe_bytes = attention_stripe_bytes(t, visible);
                        let scratch = if stripe_bytes > 0 {
                            ws.take(stripe_bytes)?
                        } else {
                            0
                        };
                        let blocks = (t.div_ceil(16) * 6).div_ceil(4);
                        for head in 0..4u32 {
                            run!(g,"attention_pack_head",padded/8,1,128;state.table.p,b.index as u32,start_ptr,t as u32,keys,values,head)?;
                            if scratch == 0 {
                                run!(g,"attention_tensor_head",blocks,1,128;q,keys,values,out,start_ptr,t as u32,head)?;
                            } else {
                                for begin in (0..visible).step_by(8192) {
                                    run!(g,"attention_stripe",blocks,1,128;q,keys,values,out,start_ptr,t as u32,head,scratch,begin as u32,8192u32)?;
                                }
                            }
                        }
                    }
                    ws.rewind(mark);
                } else if (9..=32).contains(&t) && visible >= 49152 {
                    run!(g,"attend_exact_tail",t*24,1,256;q,state.table.p,out,b.index as u32,start_ptr,t as u32)?;
                } else if t >= 128 {
                    run!(g,"attend_grouped_prefill",t*2,1,128;q,state.table.p,out,b.index as u32,start_ptr,t as u32)?;
                } else {
                    run!(g,"attend",(t*24).div_ceil(4),1,128;q,state.table.p,out,b.index as u32,start_ptr,t as u32)?;
                }
                element(g, gate, out, out, t * 6144, 2)?;
                a.out.add(g, ws, out, x, t)?;
            }
            Mixer::Gdn(d) => {
                let (q, k, v, z) = self.mixer_inputs(g, ws, h, t, [d.q, d.k, d.v, d.z])?;
                let ctrl = ws.take(t * 48 * 8)?;
                if g.nvfp4_prefill && t >= 256 {
                    run!(g,"gdn_controls_tensor",(t.div_ceil(8)*3).div_ceil(4),1,128;h,d.a.p,d.b.p,d.alog.p,d.bias.p,ctrl,t as u32)?;
                } else {
                    run!(g,"gdn_controls",t*48,1,256;h,d.a.p,d.b.p,d.alog.p,d.bias.p,ctrl,t as u32)?;
                }
                let conv = ws.take(t * 20480)?;
                let out = ws.take(t * 12288)?;
                let hist = state.conv.p + (b.index * 3 * 10240 * 2) as u64;
                let rec = state.rec.p + (b.index * 6144 * 128 * 4) as u64;
                let conv_record =
                    journal.map_or(0, |j| j.conv.p + (b.index * j.capacity * 10240 * 2) as u64);
                if tree != 0 {
                    run!(g,"tree_conv",80,t,128;q,k,v,d.conv.p,hist,conv,t as u32,conv_record,tree)?;
                } else {
                    let time_tiles = if t >= 256 { t.div_ceil(16) } else { 1 };
                    run!(g,"conv",80,time_tiles,128;q,k,v,d.conv.p,hist,conv,t as u32,conv_record)?;
                }

                let qk = ws.take(t * 4096 * 4)?;
                run!(g,"gdn_qk",(t*32).div_ceil(4),1,128;conv,qk,t as u32)?;
                let step = if journal.is_none() && tree == 0 && t >= 1024 {
                    8192
                } else {
                    256
                };
                for begin in (0..t).step_by(step) {
                    let len = (t - begin).min(step);
                    let record = journal.map_or(0, |j| {
                        j.rec.p + ((b.index * j.capacity + begin) * (2048 + 48 + 6144) * 4) as u64
                    });
                    if tree != 0 {
                        run!(g,"tree_register_gdn",1536,1,128;conv,qk,ctrl,rec,out,len as u32,record,tree)?;
                    } else if t >= 128 && journal.is_none() {
                        run!(g,"gdn_prefill",384,1,128;conv+(begin*20480) as u64,qk+(begin*16384) as u64,ctrl+(begin*384) as u64,rec,out+(begin*12288) as u64,len as u32)?;
                    } else {
                        run!(g,"gdn",1536,1,128;conv+(begin*20480) as u64,qk+(begin*16384) as u64,ctrl+(begin*384) as u64,rec,out+(begin*12288) as u64,len as u32,record)?;
                    }
                }
                run!(g,"gated_norm",(t*48).div_ceil(4),1,128;out,d.norm.data(),z,(t*48) as u32)?;
                d.out.add(g, ws, out, x, t)?;
            }
        };
        ws.rewind(mark);
        self.feed_forward(g, ws, b, x, t)
    }
    fn mixer_inputs(
        &self,
        g: &Gpu,
        ws: &mut Arena,
        h: u64,
        t: usize,
        weights: [Weight; 4],
    ) -> Result<(u64, u64, u64, u64)> {
        let [a, b, c, d] = weights;
        if a.kind != 1 {
            return Ok((
                a.project(g, ws, h, t)?,
                b.project(g, ws, h, t)?,
                c.project(g, ws, h, t)?,
                d.project(g, ws, h, t)?,
            ));
        }
        let weight = Weight {
            n: a.n + b.n + c.n + d.n,
            ..a
        };
        let out = ws.take(t * weight.n as usize * 2)?;
        weight.prefill_projection(g, ws, h, out, t, "packed_split")?;
        let offset = |rows: u32| out + (rows as usize * t * 2) as u64;
        Ok((out, offset(a.n), offset(a.n + b.n), offset(a.n + b.n + c.n)))
    }
    fn feed_forward(&self, g: &Gpu, ws: &mut Arena, b: &Block, x: u64, t: usize) -> Result<()> {
        let mark = ws.mark();
        let h = ws.take(t * 10240)?;
        norm(g, x, b.post.data(), h, 5120, t, true)?;
        let gate = ws.take(t * 17408 * 2)?;
        if b.gate.kind == 1 {
            b.gate
                .prefill_projection(g, ws, h, gate, t, "packed_swiglu")?
        } else {
            b.gate.linear(g, h, gate, t)?;
            let up = b.up.project(g, ws, h, t)?;
            element(g, gate, up, gate, t * 17408, 1)?;
        }
        b.down.add(g, ws, gate, x, t)?;
        ws.rewind(mark);
        Ok(())
    }
    pub fn prepare_screen(
        &self,
        g: &Gpu,
        ws: &mut Arena,
        x: u64,
        t: usize,
        greedy: bool,
    ) -> Result<Option<(u64, u64)>> {
        if self.error.is_none() || t < 4 || !greedy {
            return Ok(None);
        }
        let h = self.head;
        let approx = self.w["proposal/head"].project(g, ws, x, t)?;
        let stats = ws.take(t * 8)?;
        let mark = ws.mark();
        let groups = 248077usize.div_ceil(256);
        let partial = ws.take(t * groups * 8)?;
        run!(g,"head_best_rows",groups.div_ceil(4),t,128;approx,partial,248077u32,h.n)?;
        run!(g,"head_cut",t,1,256;h.p,h.scale,x,partial,stats,groups as u32)?;
        ws.rewind(mark);
        Ok(Some((approx, stats)))
    }
    pub fn screened_row(
        &self,
        g: &Gpu,
        ws: &mut Arena,
        x: u64,
        screen: (u64, u64),
        row: usize,
    ) -> Result<u64> {
        let h = self.head;
        let logits = ws.take(248077 * 2)?;
        run!(g,"screened_head",248077usize.div_ceil(4),1,128;h.p,h.scale,x+(row*10240)as u64,screen.0+row as u64*self.head_stride(),screen.1+(row*8)as u64,self.error.as_ref().unwrap().p,logits,248077u32)?;
        Ok(logits)
    }
    pub fn head_stride(&self) -> u64 {
        u64::from(self.head.n) * 2
    }
    pub fn head_rows(&self, g: &Gpu, ws: &mut Arena, x: u64, t: usize) -> Result<u64> {
        if t == 2 || t == 4 {
            let w = self.head;
            let y = ws.take(t * w.n as usize * 2)?;
            let entry = if t == 4 { "vector_q8x4" } else { "vector_q8x2" };
            run!(g,entry,(w.n as usize).div_ceil(4),1,128;w.p,w.scale,x,y,w.first,w.n,w.k,w.divisor)?;
            return Ok(y);
        }
        self.head.project(g, ws, x, t)
    }
    pub fn logits(&self, p: u64) -> Result<Vec<f32>> {
        let mut data = vec![0u16; 248077];
        gpu::download(p, unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr().cast(), 248077 * 2)
        })?;
        Ok(crate::sampling_cpu::bf16_logits(&data))
    }
    fn greedy_store(&self, g: &Gpu, ws: &mut Arena, x: u64, proposal: bool, id: u64) -> Result<()> {
        let mark = ws.mark();
        let w = if proposal {
            self.w["proposal/head"]
        } else {
            self.head
        };
        let count = if proposal { w.n as usize } else { 248077 };
        let logits = w.project(g, ws, x, 1)?;
        let map = if proposal {
            self.proposal_map.as_ref().map_or(0, |m| m.p)
        } else {
            0
        };
        self.reduce_best(g, ws, logits, count, map, id)?;
        ws.rewind(mark);
        Ok(())
    }
    fn reduce_best(
        &self,
        g: &Gpu,
        ws: &mut Arena,
        logits: u64,
        count: usize,
        map: u64,
        id: u64,
    ) -> Result<()> {
        let groups = count.div_ceil(256);
        let partial = ws.take(groups * 8)?;
        run!(g,"best_partial",groups.div_ceil(4),1,128;logits,partial,count as u32)?;
        run!(g,"best_final",1,1,32;partial,id,groups as u32,map)
    }
    pub fn greedy(&self, g: &Gpu, ws: &mut Arena, logits: u64) -> Result<u32> {
        let mark = ws.mark();
        let id = ws.take(4)?;
        self.reduce_best(g, ws, logits, 248077, 0, id)?;
        let mut word = [0; 4];
        gpu::download(id, &mut word)?;
        ws.rewind(mark);
        let token = u32::from_le_bytes(word);
        ensure!(token < 248077, "nonfinite logits");
        Ok(token)
    }
    fn reduce_top32(&self, g: &Gpu, ws: &mut Arena, mut p: u64) -> Result<u64> {
        let mut count = 248077usize;
        let mut entry = "top_scores";
        while count > 32 {
            let groups = count.div_ceil(256);
            let out = ws.take(groups * 32 * 8)?;
            run!(g,entry,groups.div_ceil(4),1,128;p,out,count as u32)?;
            p = out;
            count = groups * 32;
            entry = "top_pairs";
        }
        Ok(p)
    }
    pub fn top32(&self, g: &Gpu, ws: &mut Arena, logits: u64) -> Result<Vec<(usize, f32)>> {
        let mark = ws.mark();
        let p = self.reduce_top32(g, ws, logits)?;
        let mut pairs = [0u32; 64];
        gpu::download(p, unsafe {
            std::slice::from_raw_parts_mut(pairs.as_mut_ptr().cast(), std::mem::size_of_val(&pairs))
        })?;
        ws.rewind(mark);
        let out = crate::sampling_cpu::candidates(&pairs, 248077);
        ensure!(!out.is_empty(), "nonfinite logits");
        Ok(out)
    }
}
pub fn norm(
    g: &Gpu,
    x: u64,
    w: u64,
    out: u64,
    width: usize,
    groups: usize,
    unit: bool,
) -> Result<()> {
    if width == 5120 {
        let entry = if unit {
            "rms_hidden"
        } else {
            "rms_plain_hidden"
        };
        return run!(g,entry,groups,1,512;x,w,out);
    }
    run!(g,"rms",groups.div_ceil(4),1,128;x,w,out,width as u32,groups as u32,1e-6f32,unit as u32)
}
pub fn element(g: &Gpu, x: u64, b: u64, y: u64, len: usize, mode: u32) -> Result<()> {
    run!(g,"element",len.div_ceil(128),1,128;x,b,y,len as u32,mode)
}
pub fn upload_u32(dst: u64, values: &[u32]) -> Result<()> {
    gpu::upload(dst, unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values))
    })
}
pub const PACK_ALL_KV_LIMIT: usize = 32768;

pub fn attention_stripe_bytes(t: usize, visible: usize) -> usize {
    if t >= 6144 && visible >= 49152 {
        // 6 query heads, 32 lanes, 33 four-float fragments per lane.
        t.div_ceil(16) * 6 * 32 * 33 * 16
    } else {
        0
    }
}

pub fn attention_split(t: usize, visible: usize) -> (usize, usize) {
    if t > 8 {
        return (0, 0);
    }
    let width = if visible <= 256 {
        16
    } else if visible <= 1024 {
        64
    } else {
        256
    };
    // Keep one graph for a range of positions while limiting empty attention
    // tiles. Empty tiles have zero softmax mass and add no contribution.
    let active = visible.div_ceil(width);
    let tiles = if active > 64 {
        active.next_multiple_of(16)
    } else {
        active.next_power_of_two().max(16)
    };
    (width, tiles)
}
fn positions_to_gpu(
    g: &Gpu,
    freq: u64,
    ws: &mut Arena,
    positions: &[[u32; 3]],
    start: usize,
) -> Result<(u64, u64)> {
    let mut data = Vec::with_capacity(positions.len() * 4);
    data.extend_from_slice(positions.as_flattened());
    data.extend((start..start + positions.len()).map(|i| i as u32));
    let p = ws.take(data.len() * 4)?;
    upload_u32(p, &data)?;
    let t = positions.len();
    let tab = ws.take(t * 32 * 8)?;
    run!(g,"rope_table",(t*32).div_ceil(128),1,128;freq,p,tab,t as u32)?;
    Ok((tab, p + (t * 12) as u64))
}
impl Model {
    pub fn kv_page_bytes(&self) -> usize {
        (ATTENTION_LAYERS + usize::from(self.mtp.is_some())) * 128 * TENSOR_KV_LAYER_BYTES
    }
}
pub struct VerifyJournal {
    capacity: usize,
    conv: Buffer,
    rec: Buffer,
}
impl VerifyJournal {
    pub fn new(g: &Gpu, capacity: usize) -> Result<Self> {
        Ok(Self {
            capacity,
            conv: g.alloc(48 * capacity * 10240 * 2)?,
            rec: g.alloc(48 * capacity * (2048 + 48 + 6144) * 4)?,
        })
    }
    pub fn compact(
        &self,
        g: &Gpu,
        state: &State,
        features: u64,
        ptr: u64,
        start: usize,
        path: &[u32],
    ) -> Result<()> {
        if path.iter().enumerate().all(|(i, &v)| i == v as usize) {
            return Ok(());
        }
        upload_u32(ptr, path)?;
        for (data, width, layers) in [
            (self.conv.p, 5120usize, 48usize),
            (self.rec.p, 8240, 48),
            (features, 12800, 1),
        ] {
            run!(g,"tree_compact",width.div_ceil(128),layers,128;data,ptr,width as u32,(self.capacity*width)as u32,path.len()as u32)?;
        }
        run!(g,"tree_commit_kv",3,16,128;state.table.p,ptr,start as u32,path.len()as u32)
    }
    pub fn commit(&self, g: &Gpu, state: &State, t: usize) -> Result<()> {
        ensure!(t > 0 && t <= self.capacity, "invalid verification frontier");
        run!(g,"commit_conv",80,48,128;self.conv.p,state.conv.p,self.capacity as u32,t as u32)?;
        run!(g,"commit_gdn",1536,48,128;self.rec.p,state.rec.p,self.capacity as u32,t as u32)
    }
}
struct DecodeCache {
    buffer: Option<Buffer>,
    tokens: usize,
    resident: usize,
    window: usize,
    budget: usize,
}
// Keep whole immutable layers only if the rest can stream through a wide
// window. At ~256K a narrow remainder forces dozens of launches per layer.
fn tensor_cache_layout(tokens: usize, budget: usize) -> (usize, usize) {
    let rows = budget / (256 * TENSOR_KV_LAYER_BYTES) * 256;
    let mut resident = (rows / tokens).min(ATTENTION_LAYERS);
    if resident == ATTENTION_LAYERS {
        return (resident, 0);
    }
    let mut tail = rows - resident * tokens;
    if resident > 0 && tail < tokens.min(65536) {
        resident -= 1;
        tail += tokens;
    }
    (resident, tail.min(tokens))
}

#[cfg(test)]
mod tensor_cache_tests {
    use super::*;
    #[test]
    #[ignore = "requires an sm_120 GPU"]
    fn pack_decode_tile_range_covers_all_heads_sides_and_pages() -> Result<()> {
        let g = Gpu::new(0)?;
        let key_code = |pos: usize, head: usize| ((pos + head * 3) % 16) as u8;
        let value_code = |pos: usize, head: usize| {
            if (pos / 16 + head) % 2 == 0 {
                7u8
            } else {
                15u8
            }
        };
        let mut pages = Vec::new();
        for page in 0..2 {
            // Put the data in layer 1 and reverse the physical page order.
            let mut data = vec![0u8; 2 * 128 * TENSOR_KV_LAYER_BYTES];
            for row in 0..128 {
                let pos = (1 - page) * 128 + row;
                for head in 0..4 {
                    for (side, code) in [key_code(pos, head), value_code(pos, head)]
                        .into_iter()
                        .enumerate()
                    {
                        let start = ((128 + row) * 8 + side * 4 + head) * 144;
                        data[start..start + 16].fill(0x38); // E4M3 scale of one
                        data[start + 16..start + 144].fill(code * 0x11);
                    }
                }
            }
            pages.push(g.filled(&data)?);
        }
        let table = g.filled(&[pages[1].p.to_le_bytes(), pages[0].p.to_le_bytes()].concat())?;
        let bytes = 256 * TENSOR_KV_LAYER_BYTES / 2;
        let k = g.zero(bytes)?;
        let v = g.zero(bytes)?;
        pack_decode_tile_range(&g, table.p, 1, 256, k.p, v.p)?;
        for (side, ptr) in [k.p, v.p].into_iter().enumerate() {
            let mut data = vec![0; bytes];
            gpu::download(ptr, &mut data)?;
            for (i, word) in data.chunks_exact(4).enumerate() {
                let slot = i % 72;
                let head = i / (72 * 32) % 4;
                let start = i / (72 * 32 * 4) * 64;
                let expected = if slot >= 64 {
                    0x38
                } else if side == 0 {
                    let row = (i / 72 % 32 / 4) * 8 + slot / 8;
                    key_code(start + row, head) * 0x11
                } else {
                    let group = (slot % 2) * 2 + slot / 4 % 2;
                    value_code(start + group * 16, head) * 0x11
                };
                assert_eq!(word, [expected; 4], "side {side}, word {i}");
            }
        }
        Ok(())
    }

    #[test]
    fn long_cache_keeps_a_wide_stream_and_respects_its_budget() {
        let n = 261888;
        assert_eq!(tensor_cache_layout(n, 297 << 20), (0, n));
        let n = 228864;
        let (layers, window) = tensor_cache_layout(n, 384 << 20);
        assert_eq!(layers, 1);
        assert!(window >= 65536 && (layers * n + window) * TENSOR_KV_LAYER_BYTES <= 384 << 20);
        assert_eq!(
            tensor_cache_layout(n, 16 * n * TENSOR_KV_LAYER_BYTES),
            (16, 0)
        );
    }
}
// A CTA packs 64 positions for one of four heads and either K or V.
// Both the resident prefix and the streaming window start on 256-token boundaries.
fn pack_decode_tile_range(
    g: &Gpu,
    pages: u64,
    layer: usize,
    tokens: usize,
    keys: u64,
    values: u64,
) -> Result<()> {
    debug_assert!(tokens > 0 && tokens % 64 == 0);
    let blocks = (tokens / 64) * 4 * 2;
    run!(g,"pack_decode_nvfp4",blocks,1,512;pages,layer as u32,keys,values)
}

impl DecodeCache {
    fn attend_prefix(
        &self,
        g: &Gpu,
        ws: &mut Arena,
        pages: u64,
        layer: usize,
        q: u64,
        partial: u64,
        t: usize,
    ) -> Result<usize> {
        let (storage, window) = if let Some(buffer) = &self.buffer {
            let slot = layer.min(self.resident);
            (
                buffer.p + (slot * self.tokens * TENSOR_KV_LAYER_BYTES) as u64,
                if layer < self.resident {
                    self.tokens
                } else {
                    self.window
                },
            )
        } else {
            // Long output allowances reserve canonical pages. Stream immutable tiles
            // through the unused decode arena when no complete layer fits the budget.
            let spare = ws
                .capacity()
                .saturating_sub(ws.mark().next_multiple_of(256))
                .min(self.budget);
            let window = (spare / TENSOR_KV_LAYER_BYTES).min(8192).min(self.tokens) / 256 * 256;
            if window == 0 {
                return Ok(0);
            }
            (ws.take(window * TENSOR_KV_LAYER_BYTES)?, window)
        };
        let values = storage + (window * TENSOR_KV_LAYER_BYTES / 2) as u64;
        for begin in (0..self.tokens).step_by(window) {
            let len = (self.tokens - begin).min(window);
            if layer >= self.resident {
                // Windows start on whole KV pages and 256-position reduction cells.
                let table = pages + (begin / 128 * 8) as u64;
                pack_decode_tile_range(g, table, layer, len, storage, values)?;
            }
            let destination = partial + (begin / 256 * t * 24 * 258 * 4) as u64;
            run!(g,"tensor_decode_nvfp4",(t*6).div_ceil(16),len/256,128;q,storage,values,destination,t as u32)?;
        }
        Ok(self.tokens / 256)
    }
}
// NVFP4 pages remain authoritative. The cache contains only immutable full
// prompt tiles and is released before the state is retained for another turn.
// Four heads, K and V, nine bytes per sixteen NVFP4 values (codes + scale).
const TENSOR_KV_LAYER_BYTES: usize = 4 * 2 * (256 / 16) * 9;
const ATTENTION_LAYERS: usize = 16;
// The device page table retains its 128-token ABI. Multiple page addresses
// share a single device allocation, avoiding allocation overhead on WDDM.
struct KvPage {
    storage: Arc<Buffer>,
    slot: usize,
}
impl KvPage {
    fn address(&self, page_bytes: usize) -> u64 {
        self.storage.p + (self.slot * page_bytes) as u64
    }
    fn device_storage(g: &Gpu, count: usize, page_bytes: usize) -> Result<Option<Arc<Buffer>>> {
        let mut pages = count.min(32);
        while pages > 0 {
            if let Some(buffer) = g.try_alloc(pages * page_bytes)? {
                return Ok(Some(Arc::new(buffer)));
            }
            pages /= 2;
        }
        Ok(None)
    }
}
pub struct HostKv {
    pages: Vec<KvPage>,
    page_bytes: usize,
}
pub struct State {
    decode_cache: Option<DecodeCache>,
    pub max: usize,
    rec: Buffer,
    conv: Buffer,
    table: Buffer,
    pages: Vec<KvPage>,
    page_bytes: usize,
    host_limit: usize,
    host_bytes: usize,
}
impl State {
    pub fn into_host_kv(self, g: &Gpu) -> Result<HostKv> {
        let mut pages = Vec::with_capacity(self.pages.len());
        let mut copies = Vec::new();
        for block in self.pages.chunks(32) {
            let storage = Arc::new(g.mapped(block.len() * self.page_bytes)?);
            let mut offset = 0;
            for span in
                block.chunk_by(|a, b| Arc::ptr_eq(&a.storage, &b.storage) && b.slot == a.slot + 1)
            {
                copies.push((
                    storage.p + (offset * self.page_bytes) as u64,
                    span[0].address(self.page_bytes),
                    span.len() * self.page_bytes,
                ));
                offset += span.len();
            }
            pages.extend((0..block.len()).map(|slot| KvPage {
                storage: storage.clone(),
                slot,
            }));
        }
        gpu::copy_batch(&copies)?;
        Ok(HostKv {
            pages,
            page_bytes: self.page_bytes,
        })
    }

    pub fn from_host_kv(g: &Gpu, max: usize, host_limit: usize, kv: HostKv) -> Result<Self> {
        let mut state = Self::new(g, max, host_limit, kv.page_bytes)?;
        state.host_bytes = kv.pages.len() * kv.page_bytes;
        let pointers: Vec<u8> = kv
            .pages
            .iter()
            .flat_map(|page| page.address(kv.page_bytes).to_le_bytes())
            .collect();
        if !pointers.is_empty() {
            gpu::upload(state.table.p, &pointers)?;
        }
        state.pages = kv.pages;
        Ok(state)
    }

    pub fn cache_checkpoint(&self, g: &Gpu, host: bool) -> Result<(Buffer, Buffer)> {
        if host {
            Ok((g.mapped(self.rec.bytes)?, g.mapped(self.conv.bytes)?))
        } else {
            self.checkpoint(g)
        }
    }
    pub fn trim_after(&mut self, n: usize) {
        self.pages.truncate(n.div_ceil(128));
        self.host_bytes = self
            .pages
            .iter()
            .filter(|page| page.storage.is_host())
            .count()
            * self.page_bytes;
    }
    pub fn checkpoint(&self, g: &Gpu) -> Result<(Buffer, Buffer)> {
        Ok((g.alloc(self.rec.bytes)?, g.alloc(self.conv.bytes)?))
    }
    pub fn save(&self, b: &(Buffer, Buffer)) -> Result<()> {
        gpu::copy(b.0.p, self.rec.p, self.rec.bytes)?;
        gpu::copy(b.1.p, self.conv.p, self.conv.bytes)
    }
    pub fn restore(&self, b: &(Buffer, Buffer)) -> Result<()> {
        gpu::copy(self.rec.p, b.0.p, self.rec.bytes)?;
        gpu::copy(self.conv.p, b.1.p, self.conv.bytes)
    }
    pub fn new(g: &Gpu, max: usize, host_limit: usize, page_bytes: usize) -> Result<Self> {
        ensure!((1..=262144).contains(&max), "unsupported context size");
        Ok(Self {
            max,
            rec: g.zero(48 * 6144 * 128 * 4)?,
            conv: g.zero(48 * 3 * 10240 * 2)?,
            table: g.alloc(max.div_ceil(128) * 8)?,
            pages: Vec::new(),
            page_bytes,
            host_limit,
            host_bytes: 0,
            decode_cache: None,
        })
    }
    pub fn prepare_decode_cache(
        &mut self,
        g: &Gpu,
        prompt: usize,
        limit: usize,
        budget: usize,
    ) -> Result<Option<(usize, usize, usize)>> {
        if budget == 0 || prompt < 8192 || limit < 32 {
            return Ok(None);
        }
        // Account for potential new canonical KV pages before using spare memory.
        let extra_pages = (prompt + limit)
            .div_ceil(128)
            .saturating_sub(self.pages.len());
        let growth = extra_pages * self.page_bytes;
        let free = g.free()?.saturating_sub(growth);
        let normal = free.saturating_sub(1024 << 20).min(budget);
        let tokens = prompt / 256 * 256;
        let layer_bytes = tokens * TENSOR_KV_LAYER_BYTES;
        let mut available = normal.min(ATTENTION_LAYERS * layer_bytes) / layer_bytes * layer_bytes;
        if prompt >= 196608 && self.host_bytes == 0 {
            if let Some(room) = g.vram_headroom() {
                // Both the next output's canonical KV and the driver need room.
                let expanded = room
                    .saturating_sub(growth)
                    .min(free.saturating_sub(96 << 20))
                    .min(normal.saturating_add(384 << 20))
                    .min(budget);
                available = expanded.min(ATTENTION_LAYERS * layer_bytes);
            }
        }
        let tile = 256 * TENSOR_KV_LAYER_BYTES;
        available = available / tile * tile;
        // A smaller staging buffer would launch more kernels than the existing arena.
        while available >= 8192 * TENSOR_KV_LAYER_BYTES {
            let (resident, window) = tensor_cache_layout(tokens, available);
            let bytes = (resident * tokens + window) * TENSOR_KV_LAYER_BYTES;
            if let Some(buffer) = g.try_alloc(bytes)? {
                for layer in 0..resident {
                    let k = buffer.p + (layer * layer_bytes) as u64;
                    let v = k + (tokens * TENSOR_KV_LAYER_BYTES / 2) as u64;
                    pack_decode_tile_range(g, self.table.p, layer, tokens, k, v)?;
                }
                self.decode_cache = Some(DecodeCache {
                    buffer: Some(buffer),
                    tokens,
                    resident,
                    window,
                    budget,
                });
                return Ok(Some((bytes, resident, window)));
            }
            available = available / 2 / tile * tile;
        }
        self.decode_cache = Some(DecodeCache {
            buffer: None,
            tokens,
            resident: 0,
            window: 0,
            budget,
        });
        Ok(Some((0, 0, 0)))
    }
    pub fn release_decode_cache(&mut self) {
        self.decode_cache = None;
    }
    pub fn host_kv_bytes(&self) -> usize {
        self.host_bytes
    }

    pub fn promote_host_kv(&mut self, g: &Gpu, reserve: usize, budget: usize) -> Result<usize> {
        if self.host_bytes == 0 || budget < self.page_bytes {
            return Ok(0);
        }
        let pages_to_move = (g.free()?.saturating_sub(reserve).min(budget) / self.page_bytes)
            .min(self.host_bytes / self.page_bytes);
        if pages_to_move == 0 {
            return Ok(0);
        }
        let indices: Vec<_> = self
            .pages
            .iter()
            .enumerate()
            .filter(|(_, page)| page.storage.is_host())
            .map(|(index, _)| index)
            .take(pages_to_move)
            .collect();
        let mut replacements = Vec::with_capacity(indices.len());
        let mut copies = Vec::new();
        while replacements.len() < indices.len() {
            let moved_pages = replacements.len();
            let Some(storage) =
                KvPage::device_storage(g, indices.len() - moved_pages, self.page_bytes)?
            else {
                break;
            };
            let count = storage.bytes / self.page_bytes;
            let mut offset = 0;
            for span in indices[moved_pages..moved_pages + count].chunk_by(|&a, &b| {
                Arc::ptr_eq(&self.pages[a].storage, &self.pages[b].storage)
                    && self.pages[b].slot == self.pages[a].slot + 1
            }) {
                copies.push((
                    storage.p + (offset * self.page_bytes) as u64,
                    self.pages[span[0]].address(self.page_bytes),
                    span.len() * self.page_bytes,
                ));
                offset += span.len();
            }
            for slot in 0..count {
                replacements.push(KvPage {
                    storage: storage.clone(),
                    slot,
                });
            }
        }
        if replacements.is_empty() {
            return Ok(0);
        }
        gpu::copy_batch(&copies)?;
        let mut addresses = self
            .pages
            .iter()
            .map(|page| page.address(self.page_bytes))
            .collect::<Vec<_>>();
        for (&index, replacement) in indices.iter().zip(&replacements) {
            addresses[index] = replacement.address(self.page_bytes);
        }
        let pointers: Vec<u8> = addresses.into_iter().flat_map(u64::to_le_bytes).collect();
        // Keep the old buffers alive until the new table has been uploaded.
        gpu::upload(self.table.p, &pointers)?;
        let bytes = replacements.len() * self.page_bytes;
        for (index, replacement) in indices.into_iter().zip(replacements) {
            self.pages[index] = replacement;
        }
        self.host_bytes -= bytes;
        Ok(bytes)
    }
    fn ensure_pages(&mut self, g: &Gpu, len: usize) -> Result<()> {
        self.reserve_pages(g, len, 256 << 20)
    }
    pub fn reserve_pages(&mut self, g: &Gpu, len: usize, headroom: usize) -> Result<()> {
        let missing = len.div_ceil(128).saturating_sub(self.pages.len());
        if missing == 0 {
            return Ok(());
        }
        let mut device_budget = g.free()?.saturating_sub(headroom);
        let mut host_bytes = self.host_bytes;
        let mut pages = Vec::with_capacity(missing);
        // A cached prefix may end partway through a slab. Reuse its unreferenced
        // suffix before allocating another one.
        if let Some(last) = self.pages.last() {
            let used = last.slot + 1;
            let available = last.storage.bytes / self.page_bytes - used;
            let reusable = if last.storage.is_host() {
                let count = available
                    .min(missing)
                    .min(self.host_limit.saturating_sub(host_bytes) / self.page_bytes);
                host_bytes += count * self.page_bytes;
                count
            } else {
                available.min(missing)
            };
            pages.extend((used..used + reusable).map(|slot| KvPage {
                storage: last.storage.clone(),
                slot,
            }));
        }
        while pages.len() < missing {
            let left = missing - pages.len();
            let count = left.min(device_budget / self.page_bytes);
            if let Some(storage) = KvPage::device_storage(g, count, self.page_bytes)? {
                device_budget -= storage.bytes;
                pages.extend((0..storage.bytes / self.page_bytes).map(|slot| KvPage {
                    storage: storage.clone(),
                    slot,
                }));
            } else {
                device_budget = 0;
                host_bytes += left * self.page_bytes;
                ensure!(
                    host_bytes <= self.host_limit,
                    "execution KV memory exhausted"
                );
                for _ in 0..left {
                    pages.push(KvPage {
                        storage: Arc::new(g.mapped(self.page_bytes)?),
                        slot: 0,
                    });
                }
            }
        }
        let pointers: Vec<u8> = pages
            .iter()
            .flat_map(|page| page.address(self.page_bytes).to_le_bytes())
            .collect();
        gpu::upload(self.table.p + (self.pages.len() * 8) as u64, &pointers)?;
        self.pages.extend(pages);
        self.host_bytes = host_bytes;
        Ok(())
    }
}
