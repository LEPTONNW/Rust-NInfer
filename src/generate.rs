use crate::{
    frontend::Prompt,
    gpu::{self, Arena, Gpu},
    model::{HostKv, Model, State, VerifyJournal},
    reasoning::{CLOSE, OPEN, Reasoning},
};
use anyhow::{Context, Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::Value;
use std::time::{Duration, Instant};
use std::{
    collections::{HashMap, VecDeque},
    sync::Mutex,
};

pub struct Settings {
    pub chunk: usize,
    pub context: usize,
    pub host_kv: usize,
    pub decode_cache_bytes: usize,
    pub kv_promotion_bytes: usize,
    pub drafts: usize,
    pub reduced_head: bool,
}
pub struct Sample {
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    presence: f32,
    frequency: f32,
    counts: HashMap<u32, u32>,
    rng: StdRng,
}
impl Sample {
    fn target(
        &mut self,
        g: &Gpu,
        m: &Model,
        ws: &mut Arena,
        hidden: u64,
        reasoning: &mut Reasoning,
    ) -> Result<u32> {
        let mark = ws.mark();
        let logits = m.head_rows(g, ws, hidden, 1)?;
        let token = self.select(g, m, ws, hidden, logits, reasoning);
        ws.rewind(mark);
        token
    }
    fn apply_penalties(&self, scores: &mut [f32]) {
        for (&token, &count) in &self.counts {
            scores[token as usize] -= self.presence + self.frequency * (count as f32);
        }
    }
    fn select(
        &mut self,
        g: &Gpu,
        m: &Model,
        ws: &mut Arena,
        hidden: u64,
        logits: u64,
        reasoning: &mut Reasoning,
    ) -> Result<u32> {
        let mut id = if reasoning.must_close() {
            CLOSE
        } else {
            self.sample_logits(g, m, ws, logits)?
        };
        if reasoning.blocked(id) {
            // Greedy screening can omit the runner-up. Recompute the exact Q8 row
            // only when a forbidden delimiter would otherwise be emitted.
            let mark = ws.mark();
            let full = m.head_rows(g, ws, hidden, 1)?;
            let mut scores = m.logits(full)?;
            ws.rewind(mark);
            self.apply_penalties(&mut scores);
            for delimiter in [OPEN, CLOSE, 248044, 248046] {
                if reasoning.blocked(delimiter) {
                    scores[delimiter as usize] = f32::NEG_INFINITY;
                }
            }
            id = self.pick(&scores)?;
        }
        let id = reasoning.accept(id);
        if self.presence != 0. || self.frequency != 0. {
            *self.counts.entry(id).or_default() += 1;
        }
        Ok(id)
    }
    fn sample_logits(&mut self, g: &Gpu, m: &Model, ws: &mut Arena, logits: u64) -> Result<u32> {
        if self.presence != 0. || self.frequency != 0. {
            let mut scores = m.logits(logits)?;
            self.apply_penalties(&mut scores);
            return self.pick(&scores);
        }
        if self.temp == 0. {
            return m.greedy(g, ws, logits);
        }
        if (1..=32).contains(&self.top_k) {
            let mut top = m.top32(g, ws, logits)?;
            top.truncate(self.top_k);
            return Ok(self.from_sorted(&mut top));
        }
        self.pick(&m.logits(logits)?)
    }
    pub fn new(req: &Value) -> Result<Self> {
        let presence = req["presence_penalty"].as_f64().unwrap_or(0.) as f32;
        let frequency = req["frequency_penalty"].as_f64().unwrap_or(0.) as f32;
        ensure!(
            (-2.0..=2.0).contains(&presence) && (-2.0..=2.0).contains(&frequency),
            "invalid frequency/presence penalty"
        );
        let temp = req["temperature"].as_f64().unwrap_or(1.) as f32;
        let top_p = req["top_p"].as_f64().unwrap_or(0.95) as f32;
        let min_p = req["min_p"].as_f64().unwrap_or(0.) as f32;
        let top_k = req["top_k"].as_u64().unwrap_or(20) as usize;
        ensure!(
            temp.is_finite()
                && temp >= 0.
                && top_p > 0.
                && top_p <= 1.
                && (0.0..=1.0).contains(&min_p),
            "invalid sampling parameters"
        );
        Ok(Self {
            temp,
            top_k,
            top_p,
            min_p,
            frequency,
            presence,
            counts: HashMap::new(),
            rng: StdRng::seed_from_u64(
                req["seed"]
                    .as_i64()
                    .map(|v| v as u64)
                    .unwrap_or_else(rand::random),
            ),
        })
    }
    pub fn pick(&mut self, scores: &[f32]) -> Result<u32> {
        if self.temp == 0. {
            return best(scores);
        }
        let mut top: Vec<(usize, f32)> = scores
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, s)| s.is_finite())
            .collect();
        ensure!(!top.is_empty(), "nonfinite logits");
        let cmp = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if self.top_k > 0 && top.len() > self.top_k {
            top.select_nth_unstable_by(self.top_k, cmp);
            top.truncate(self.top_k);
        }
        top.sort_unstable_by(cmp);
        Ok(self.from_sorted(&mut top))
    }
    fn from_sorted(&mut self, top: &mut [(usize, f32)]) -> u32 {
        let peak = top[0].1;
        let mut total = 0f32;
        for (_, s) in top.iter_mut() {
            *s = ((*s - peak) / self.temp).exp();
            total += *s
        }
        let mut kept = 0.;
        let mut count = 0;
        for &(_, w) in top.iter() {
            if count > 0 && (kept >= total * self.top_p || w < self.min_p) {
                break;
            }
            count += 1;
            kept += w
        }
        let mut draw = self.rng.random::<f32>() * kept;
        for &(id, w) in &top[..count] {
            draw -= w;
            if draw <= 0. {
                return id as u32;
            }
        }
        top[count - 1].0 as u32
    }
}
fn best(scores: &[f32]) -> Result<u32> {
    scores
        .iter()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .map(|(i, _)| i as u32)
        .context("nonfinite logits")
}
#[derive(Clone, Copy, Default)]
pub struct DecodeTiming {
    pub tokens: usize,
    pub elapsed: Duration,
}
impl DecodeTiming {
    pub fn tokens_per_second(self) -> Option<f64> {
        (self.tokens > 1 && !self.elapsed.is_zero())
            .then(|| (self.tokens - 1) as f64 / self.elapsed.as_secs_f64())
    }
}
pub struct Usage {
    pub reasoning_tokens: usize,
    pub timing: DecodeTiming,
    pub reason: &'static str,
}
pub enum Emission {
    Continue,
    Answer,
    Stop,
}
fn prefill_progress(cached: usize, end: usize, total: usize, elapsed: Duration) -> String {
    let processed = end - cached;
    let phase = if end == total { "done" } else { "progress" };
    let seconds = elapsed.as_secs_f64();
    let rate = if cached == total {
        "n/a (cache hit)".to_owned()
    } else if seconds > 0.0 {
        format!("{:.1} tok/s", processed as f64 / seconds)
    } else {
        "n/a".to_owned()
    };
    format!(
        "prefill {phase} | {processed}/{} new tokens | {cached} cached | {rate} | {seconds:.3}s",
        total - cached
    )
}
pub struct Prefix {
    flash_ring: Option<gpu::Buffer>,
    ids: Vec<u32>,
    state: State,
    checkpoint: (crate::gpu::Buffer, crate::gpu::Buffer),
    hidden: crate::gpu::Buffer,
}
struct ParkedPrefix {
    flash_ring: Option<gpu::Buffer>,
    ids: Vec<u32>,
    kv: HostKv,
    checkpoint: (gpu::Buffer, gpu::Buffer),
    hidden: gpu::Buffer,
}

fn in_host(g: &Gpu, buffer: gpu::Buffer) -> Result<gpu::Buffer> {
    if buffer.is_host() {
        return Ok(buffer);
    }
    let mapped = g.mapped(buffer.bytes)?;
    gpu::copy(mapped.p, buffer.p, buffer.bytes)?;
    Ok(mapped)
}

impl Prefix {
    fn park(self, g: &Gpu) -> Result<ParkedPrefix> {
        Ok(ParkedPrefix {
            flash_ring: self.flash_ring.map(|b| in_host(g, b)).transpose()?,
            ids: self.ids,
            kv: self.state.into_host_kv(g)?,
            checkpoint: (
                in_host(g, self.checkpoint.0)?,
                in_host(g, self.checkpoint.1)?,
            ),
            hidden: in_host(g, self.hidden)?,
        })
    }
}

impl ParkedPrefix {
    fn restore(self, g: &Gpu, settings: &Settings) -> Result<Prefix> {
        let mut state = State::from_host_kv(g, settings.context, settings.host_kv, self.kv)?;
        let required = state.host_kv_bytes().saturating_sub(settings.host_kv);
        state.promote_host_kv(g, 768 << 20, settings.kv_promotion_bytes.max(required))?;
        ensure!(
            state.host_kv_bytes() <= settings.host_kv,
            "saved KV does not fit the execution budget"
        );
        Ok(Prefix {
            flash_ring: self.flash_ring,
            ids: self.ids,
            state,
            checkpoint: self.checkpoint,
            hidden: self.hidden,
        })
    }
}

struct ParkedEntry {
    prefix: ParkedPrefix,
    bytes: usize,
}

#[derive(Default)]
struct PoolEntries {
    // Oldest first. A hit takes ownership so other workers cannot mutate a
    // returned request state; when next displaced it rejoins at the back.
    ready: VecDeque<ParkedEntry>,
    bytes: usize,
    saving: usize,
}

pub struct PrefixPool {
    limits: (usize, usize),
    entries: Mutex<PoolEntries>,
    hot: Mutex<Vec<Option<Prefix>>>,
}

impl PrefixPool {
    pub fn new(slots: usize, bytes: usize, workers: usize) -> Self {
        Self {
            limits: (slots, bytes),
            entries: Mutex::new(PoolEntries::default()),
            hot: Mutex::new((0..workers).map(|_| None).collect()),
        }
    }

    fn take_hot(
        &self,
        worker: usize,
        ids: Option<&[u32]>,
    ) -> (Option<(usize, Prefix)>, Option<Prefix>) {
        let mut hot = self.hot.lock().unwrap();
        let matching = ids.and_then(|ids| {
            hot.iter()
                .enumerate()
                .filter(|(index, _)| self.limits.0 > 0 || *index == worker)
                .filter_map(|(index, prefix)| {
                    let prefix = prefix.as_ref()?;
                    ids.starts_with(&prefix.ids)
                        .then_some((index, prefix.ids.len()))
                })
                .max_by_key(|&(_, tokens)| tokens)
                .map(|(index, _)| index)
        });
        let hit = matching.and_then(|index| hot[index].take().map(|prefix| (index, prefix)));
        (hit, hot[worker].take())
    }

    fn take(&self, ids: &[u32], minimum: usize) -> Option<ParkedPrefix> {
        let mut entries = self.entries.lock().unwrap();
        let index = entries
            .ready
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                entry.prefix.ids.len() > minimum && ids.starts_with(&entry.prefix.ids)
            })
            .max_by_key(|(_, entry)| entry.prefix.ids.len())?
            .0;
        let entry = entries.ready.remove(index)?;
        entries.bytes -= entry.bytes;
        Some(entry.prefix)
    }

    fn park(&self, g: &Gpu, prefix: Prefix, bytes: usize, request_id: &str) {
        let (slots, capacity) = self.limits;
        if slots == 0 || bytes > capacity {
            return;
        }
        let mut evicted = Vec::new();
        {
            let mut entries = self.entries.lock().unwrap();
            if entries
                .ready
                .iter()
                .any(|entry| entry.prefix.ids == prefix.ids)
            {
                return;
            }
            while entries.ready.len() + entries.saving >= slots || entries.bytes + bytes > capacity
            {
                let Some(oldest) = entries.ready.pop_front() else {
                    return;
                };
                entries.bytes -= oldest.bytes;
                evicted.push(oldest);
            }
            entries.bytes += bytes;
            entries.saving += 1;
        }
        drop(evicted);
        let tokens = prefix.ids.len();
        let started = Instant::now();
        let saved = prefix.park(g);
        let mut entries = self.entries.lock().unwrap();
        entries.saving -= 1;
        match saved {
            Ok(prefix) => {
                entries.ready.push_back(ParkedEntry { prefix, bytes });
                eprintln!(
                    "[{request_id}] prefix parked | {tokens} tokens | {:.1} MiB | {:.3}s",
                    bytes as f64 / 1048576.0,
                    started.elapsed().as_secs_f64()
                );
            }
            Err(error) => {
                entries.bytes -= bytes;
                eprintln!("[{request_id}] prefix parking skipped: {error:#}");
            }
        }
    }
}

fn prefix_bytes(model: &Model, tokens: usize) -> usize {
    usize::from(model.flash.is_some()) * crate::dflash::RING_BYTES
        + 48 * 6144 * 128 * 4
        + 48 * 3 * 10240 * 2
        + 10240 // saved final hidden row
        + tokens * size_of::<u32>()
        + tokens.div_ceil(128) * model.kv_page_bytes()
}

pub fn generate(
    g: &Gpu,
    m: &Model,
    prompt: Prompt,
    settings: &Settings,
    mut sample: Sample,
    pool: &PrefixPool,
    worker: usize,
    cache_budget: usize,
    cache_host: bool,
    request_id: &str,
    mut emit: impl FnMut(u32, DecodeTiming) -> Result<Emission>,
) -> Result<Usage> {
    g.reset_graphs();
    let n = prompt.ids.len();
    let limit = prompt.limit;
    let mut reasoning = Reasoning::new(prompt.reasoning_budget);
    if limit == 0 {
        eprintln!("[{request_id}] prefill skipped | 0 new tokens | n/a");
        return Ok(Usage {
            reasoning_tokens: 0,
            timing: DecodeTiming::default(),
            reason: "length",
        });
    }
    let text_only = prompt.images.is_empty();
    let cacheable = text_only && cache_budget >= prefix_bytes(m, n);
    let lookup = text_only && cache_budget != 0 && (cacheable || pool.limits.0 > 0);
    let (hot, displaced) = pool.take_hot(worker, lookup.then_some(prompt.ids.as_slice()));
    let mut prior = hot.map(|(owner, prefix)| {
        if owner != worker {
            eprintln!(
                "[{request_id}] prefix transferred | {} tokens | worker {owner} -> {worker}",
                prefix.ids.len()
            );
        }
        prefix
    });
    let minimum = prior.as_ref().map_or(0, |prefix| prefix.ids.len());
    let saved = if lookup {
        pool.take(&prompt.ids, minimum)
    } else {
        None
    };
    let replaced = if saved.is_some() { prior.take() } else { None };
    // Claim the matching RAM entry before parking the old hot state. Otherwise
    // parking could evict the very checkpoint this request was about to use.
    for old in displaced.into_iter().chain(replaced) {
        let bytes = prefix_bytes(m, old.ids.len());
        pool.park(g, old, bytes, request_id);
    }
    if let Some(saved) = saved {
        let restore_start = Instant::now();
        let tokens = saved.ids.len();
        match saved.restore(g, settings) {
            Ok(restored) => {
                prior = Some(restored);
                eprintln!(
                    "[{request_id}] prefix restored from RAM | {tokens} tokens | {:.3}s",
                    restore_start.elapsed().as_secs_f64()
                );
            }
            Err(error) => eprintln!("[{request_id}] prefix restore skipped: {error:#}"),
        }
    }
    let mut visual = Vec::new();
    let mut owners = Vec::new();
    for (at, picture) in prompt.images {
        let embedding = picture.encode(g, m)?;
        let count = picture.width * picture.height / 4;
        for i in 0..count {
            visual.push((at + i, embedding.p + (i * 10240) as u64));
        }
        owners.push(embedding);
    }
    let slice_visual = |begin: usize, end: usize| -> Vec<(usize, u64)> {
        let lo = visual.partition_point(|(i, _)| *i < begin);
        let hi = visual.partition_point(|(i, _)| *i < end);
        visual[lo..hi]
            .iter()
            .map(|(i, p)| (i - begin, *p))
            .collect()
    };
    let ring = if m.flash.is_some() {
        Some(match prior.as_mut().and_then(|p| p.flash_ring.take()) {
            Some(buf) if buf.is_host() => {
                let device = g.alloc(crate::dflash::RING_BYTES)?;
                gpu::copy(device.p, buf.p, buf.bytes)?;
                device
            }
            Some(buf) => buf,
            None => g.zero(crate::dflash::RING_BYTES)?,
        })
    } else {
        None
    };
    let saved_hidden = g.alloc(10240)?;
    let (mut state, cached, mut checkpoint) = if let Some(p) = prior {
        p.state.restore(&p.checkpoint)?;
        gpu::copy(saved_hidden.p, p.hidden.p, 10240)?;
        (p.state, p.ids.len(), Some(p.checkpoint))
    } else {
        (
            State::new(g, settings.context, settings.host_kv, m.kv_page_bytes())?,
            0,
            None,
        )
    };
    let verify_width = if m.flash.is_some() {
        8.max(settings.drafts + 1)
    } else {
        settings.drafts + 1
    };
    let batch = settings.chunk.min(n - cached).max(verify_width);
    let long_cpu_vision = m.cpu_vision.is_some() && n >= 196608;
    let near_capacity = long_cpu_vision && n >= 245760;
    // The draft ring consumes only the last 2048 feature rows. At near-full
    // context collect them over several forwards and reuse these 512 rows.
    let feature_rows = batch.min(if near_capacity { 512 } else { 2048 });
    let feature_begin = n.saturating_sub(2048) / 512 * 512;
    let mut features = if m.flash.is_some() {
        Some(g.alloc(feature_rows * 5120 * 5 * 2)?)
    } else {
        None
    };
    let feature_ptr = features.as_ref().map(|b| b.p);
    let flash_buffers = |ptr| {
        m.flash
            .as_ref()
            .zip(ring.as_ref())
            .zip(ptr)
            .map(|((df, buf), ptr)| (df, buf.p, ptr))
    };
    let flash = flash_buffers(feature_ptr);
    // Recurrent and FFN scratch are mutually exclusive. Include the aligned roots that stay
    // live while MTP consumes target hidden states, plus partial attention for a short tail.
    let workspace_bytes = |t: usize, visible: usize| {
        // Peak staging sizes for the combined gate/up weights and the down projection input.
        let staging = if g.nvfp4_prefill && t >= 256 {
            ((2 * 17408 * 5120 + t.next_multiple_of(8) * 17408) * 9 / 16 + t * 4 + 1280).max(
                (visible
                    .min(crate::model::PACK_ALL_KV_LIMIT)
                    .next_multiple_of(16)
                    * 4096)
                    .max(
                        visible.next_multiple_of(16) * 1024
                            + crate::model::attention_stripe_bytes(t, visible),
                    )
                    + 512,
            )
        } else {
            0
        };
        staging
            + usize::from(flash.is_some()) * 32 * 1024 * 1024
            + (t * 128 * 1024 + 4 * 1024 * 1024).max(
                crate::model::attention_split(t.min(8), visible).1 * 24 * 258 * 4 * t.min(8)
                    + 8 * 1024 * 1024,
            )
    };
    let normal_bytes = workspace_bytes(batch, n);
    // Short suffixes otherwise launch too few warps when processing one KV head.
    // Try a wider temporary layout only while there is room for the canonical KV.
    let extra = if g.nvfp4_prefill && (256..=1536).contains(&batch) && (32769..=131072).contains(&n)
    {
        n.next_multiple_of(16) * 3 * 1024
    } else {
        0
    };
    let growth = (n.div_ceil(128) - cached.div_ceil(128)) * m.kv_page_bytes();
    let bigger =
        if extra > 0 && g.free()?.saturating_sub(growth + (1024 << 20)) >= normal_bytes + extra {
            Arena::try_new(g, normal_bytes + extra)?
        } else {
            None
        };
    let mut ws = match bigger {
        Some(arena) => arena,
        None => Arena::new(g, normal_bytes)?,
    };
    let draft_ids =
        g.alloc((settings.drafts + 1 + usize::from(flash.is_some()) * settings.drafts * 288) * 4)?;
    let commit_path = if flash.is_some() {
        Some(g.alloc(8 * 4)?)
    } else {
        None
    };
    let mut seed = 0;
    let prefill_start = Instant::now();
    let mut last_prefill_report = prefill_start;
    if cached == n {
        eprintln!(
            "[{request_id}] {}",
            prefill_progress(cached, n, n, Duration::ZERO)
        );
        seed = sample.target(g, m, &mut ws, saved_hidden.p, &mut reasoning)?;
    }
    if cached > 0 && cached < n && settings.drafts > 0 && flash.is_none() {
        m.draft_kv(
            g,
            &mut state,
            &mut ws,
            &prompt.ids[cached..cached + 1],
            saved_hidden.p,
            &prompt.positions[cached - 1..cached],
            cached - 1,
            &[],
        )?;
    }
    // Keep the final instruction and first-token logits at full activation precision.
    let tail = if g.nvfp4_prefill && n.saturating_sub(cached) >= 256 {
        n - 32
    } else {
        n
    };
    let mut promotion_budget = settings.kv_promotion_bytes;
    let min_chunk = if near_capacity { 512 } else { 1024 };
    let mut begin = cached;
    let mut chunk = settings.chunk.min(batch);
    while begin < n {
        let phase_end = if begin < tail { tail } else { n };
        // Keep canonical KV on device as it grows. Only late, memory-limited
        // chunks trade tensor batch width for a smaller transient workspace.
        let headroom = if long_cpu_vision && g.nvfp4_prefill && begin < tail {
            g.vram_headroom()
        } else {
            None
        };
        if long_cpu_vision && begin < tail && chunk > min_chunk {
            let free = g.free()?;
            let before = chunk;
            while chunk > min_chunk {
                let end = (begin + chunk).min(tail);
                let growth = (end.div_ceil(128) - begin.div_ceil(128)) * m.kv_page_bytes();
                let reclaim = ws.capacity().saturating_sub(workspace_bytes(chunk, n));
                let fits_extra =
                    headroom.is_some_and(|room| room.saturating_add(reclaim) >= growth);
                let margin_mib = if fits_extra || (near_capacity && chunk <= 1024) {
                    112
                } else {
                    272
                };
                if free + reclaim >= (margin_mib << 20) + growth {
                    break;
                }
                chunk = match (headroom.is_some(), chunk) {
                    (true, 8192) => 6144,
                    (true, 6144) => 4096,
                    _ => (chunk / 2).max(min_chunk),
                };
            }
            if chunk < before {
                g.reset_graphs();
                drop(ws);
                ws = Arena::new(g, workspace_bytes(chunk, n))?;
                eprintln!(
                    "[{request_id}] Prefill block {before} -> {chunk} at {begin} tokens to keep execution KV in VRAM"
                );
            }
        }
        let mut end = (begin + chunk).min(phase_end);
        if near_capacity {
            let boundary = if begin < feature_begin {
                feature_begin
            } else {
                begin + feature_rows
            };
            end = end.min(boundary);
        }
        let growth = (end.div_ceil(128) - begin.div_ceil(128)) * m.kv_page_bytes();
        if (near_capacity && chunk <= 1024) || headroom.is_some_and(|room| room >= growth) {
            state.reserve_pages(g, end, 96 << 20)?;
        }
        let t = end - begin;
        if begin == tail && (n >= 98304 || state.host_kv_bytes() > 0) {
            // The 32-token BF16 tail can release the large NVFP4 prefill workspace.
            // Exact attention otherwise rereads long-lived mapped pages across PCIe.
            let tail_bytes = workspace_bytes(t, n);
            if ws.capacity() > tail_bytes {
                g.reset_graphs();
                drop(ws);
                ws = Arena::new(g, tail_bytes)?;
                let margin_mib = if near_capacity { 256 } else { 768 };
                let moved = state.promote_host_kv(g, margin_mib << 20, promotion_budget)?;
                promotion_budget -= moved;
                eprintln!(
                    "[{request_id}] KV placement before prefill tail | {} MiB returned to GPU | {} MiB in RAM | {} MiB free",
                    moved >> 20,
                    state.host_kv_bytes() >> 20,
                    g.free()? >> 20
                );
            }
        }
        // Draft attention can only address the last 2048 absolute positions.
        let ring_start = begin.max(n.saturating_sub(2048));
        let ring_count = end.saturating_sub(ring_start);
        ws.rewind(0);
        let (hidden, _) = m.target(
            g,
            &mut state,
            &mut ws,
            &prompt.ids[begin..end],
            &prompt.positions[begin..end],
            begin,
            &slice_visual(begin, end),
            None,
            feature_ptr.filter(|_| ring_count > 0),
            None,
        )?;
        if end == n {
            let last = hidden + ((t - 1) * 10240) as u64;
            gpu::copy(saved_hidden.p, last, 10240)?;
            seed = sample.target(g, m, &mut ws, last, &mut reasoning)?;
        }
        if let Some((df, ring, features)) = flash {
            if ring_count > 0 {
                let skip = t.min(2048) - ring_count;
                let tail = features + (skip * 5 * 5120 * 2) as u64;
                df.append(g, &mut ws, tail, ring, ring_start, ring_count, None)?;
            }
        } else if settings.drafts > 0 {
            let shift_end = end.min(n - 1);
            if shift_end > begin {
                m.draft_kv(
                    g,
                    &mut state,
                    &mut ws,
                    &prompt.ids[begin + 1..=shift_end],
                    hidden,
                    &prompt.positions[begin..shift_end],
                    begin,
                    &slice_visual(begin + 1, shift_end + 1),
                )?;
            }
        }
        if end == n || last_prefill_report.elapsed() >= Duration::from_secs(1) {
            // Kernel launches are asynchronous. Count only completed prompt work.
            gpu::wait_for_default_stream()?;
            let now = Instant::now();
            eprintln!(
                "[{request_id}] {}",
                prefill_progress(cached, end, n, now.duration_since(prefill_start))
            );
            last_prefill_report = now;
        }
        begin = end;
    }
    drop(owners);
    // Verification needs only a single proposal tree after the draft ring
    // has consumed the final prefill features. Release the 2048-row buffer.
    if long_cpu_vision && feature_rows > verify_width {
        if let Some(compact) = g.try_alloc(verify_width * 5120 * 5 * 2)? {
            g.reset_graphs();
            features = Some(compact);
        }
    }
    let feature_ptr = features.as_ref().map(|b| b.p);
    let flash = flash_buffers(feature_ptr);
    let decode_bytes = workspace_bytes(verify_width, n + limit);
    if ws.capacity() != decode_bytes {
        drop(ws);
        g.reset_graphs();
        ws = Arena::new(g, decode_bytes)?;
    }
    let journal = if settings.drafts > 0 {
        Some(VerifyJournal::new(g, verify_width)?)
    } else {
        None
    };
    let saved_prefix = if cacheable {
        let save_host = cache_host || pool.limits.0 > 0;
        let allocate = |bytes| {
            if save_host {
                g.mapped(bytes)
            } else {
                g.alloc(bytes)
            }
        };
        let saved = (|| -> Result<_> {
            let snap = match checkpoint.take() {
                Some(s) => s,
                None => state.cache_checkpoint(g, save_host)?,
            };
            state.save(&snap)?;
            let last = allocate(10240)?;
            gpu::copy(last.p, saved_hidden.p, 10240)?;
            let draft_cache = if let Some((_, ring, _)) = flash {
                let buffer = allocate(crate::dflash::RING_BYTES)?;
                gpu::copy(buffer.p, ring, buffer.bytes)?;
                Some(buffer)
            } else {
                None
            };
            Ok((snap, last, draft_cache))
        })();
        match saved {
            Ok(saved) => Some(saved),
            Err(error) => {
                eprintln!("[{request_id}] prefix checkpoint skipped: {error:#}");
                None
            }
        }
    } else {
        None
    };
    if n >= 98304 || state.host_kv_bytes() > 0 {
        let upcoming_pages = (n + limit.min(1024)).div_ceil(128) - n.div_ceil(128);
        let new_kv = upcoming_pages * m.kv_page_bytes();
        // After workspace and journal allocation, retain at least the normal
        // page allocator headroom. Use the lower margin only if all remaining
        // execution KV can fit, including the upcoming output pages.
        let fits = long_cpu_vision
            && state.host_kv_bytes() > 0
            && g.free()? >= (256 << 20) + new_kv + state.host_kv_bytes();
        let margin_mib = if fits { 256 } else { 512 };
        let reserve = (margin_mib << 20) + new_kv;
        let moved = state.promote_host_kv(g, reserve, promotion_budget)?;
        promotion_budget -= moved;
        eprintln!(
            "[{request_id}] KV placement before decode | {} MiB returned to GPU | {} MiB in RAM | {} MiB free",
            moved >> 20,
            state.host_kv_bytes() >> 20,
            g.free()? >> 20
        );
    }
    if settings.decode_cache_bytes > 0 && m.flash.is_some() {
        match state.prepare_decode_cache(
            g,
            n,
            limit,
            settings.decode_cache_bytes.min(promotion_budget),
        )? {
            Some((0, _, _)) => {
                eprintln!("[{request_id}] NVFP4 tensor attention KV cache | using decode workspace")
            }
            Some((bytes, resident, window)) => eprintln!(
                "[{request_id}] NVFP4 tensor attention KV cache | {} MiB | {resident}/16 resident layers | {window} tokens per shared window",
                bytes >> 20
            ),
            None => {}
        }
    }
    let result = (|| -> Result<Usage> {
        let mut produced = 0;
        let mut start = n;
        let mut recent_commit = 4.0f32;
        let mut rounds = 0usize;
        let position = |idx: usize| {
            if idx < n {
                prompt.positions[idx]
            } else {
                [prompt.next_position + (idx - n) as u32; 3]
            }
        };
        let mut first_token = None;
        let mut last_decode_report = Duration::ZERO;
        let mut deliver =
            |id: u32, produced: &mut usize, reasoning: &mut Reasoning| -> Result<Option<Usage>> {
                *produced += 1;
                let now = Instant::now();
                let timing = DecodeTiming {
                    tokens: *produced,
                    elapsed: now.duration_since(*first_token.get_or_insert(now)),
                };
                if timing.elapsed.saturating_sub(last_decode_report) >= Duration::from_secs(1) {
                    if let Some(rate) = timing.tokens_per_second() {
                        eprintln!(
                            "[{request_id}] decode | {} output tokens | {rate:.1} tok/s",
                            timing.tokens
                        );
                    }
                    last_decode_report = timing.elapsed;
                }
                let emitted = if matches!(id, 248046 | 248044) {
                    Emission::Stop
                } else {
                    emit(id, timing)?
                };
                if matches!(emitted, Emission::Answer) {
                    reasoning.answer_started();
                }
                let reason = if matches!(emitted, Emission::Stop) {
                    "stop"
                } else if *produced == limit {
                    "length"
                } else {
                    return Ok(None);
                };
                Ok(Some(Usage {
                    timing,
                    reason,
                    reasoning_tokens: reasoning.used,
                }))
            };
        if let Some(done) = deliver(seed, &mut produced, &mut reasoning)? {
            return Ok(done);
        }
        loop {
            let shorter = flash.is_some()
                && sample.temp > 0.
                && settings.drafts >= 7
                && rounds >= 3
                && recent_commit < 3.25;
            let depth = if shorter { 4 } else { settings.drafts };
            // The verifier also emits a target correction or a bonus token.
            let remaining = (limit - produced - 1).min(settings.context - start - 1);
            let count = depth.min(remaining);
            ws.rewind(0);
            let draft_positions: Vec<_> = (start - 1..start - 1 + count).map(position).collect();
            let proposal = if let Some((df, ring, _)) = flash {
                df.propose(
                    m,
                    g,
                    &mut ws,
                    ring,
                    start,
                    seed,
                    count,
                    remaining.min(7),
                    if shorter { 1.6 } else { 1.1 },
                    settings.reduced_head,
                    draft_ids.p,
                )?
            } else {
                crate::dflash::Proposal::linear(m.propose(
                    g,
                    &mut state,
                    &mut ws,
                    seed,
                    saved_hidden.p,
                    &draft_positions,
                    start - 1,
                    settings.reduced_head,
                    draft_ids.p,
                )?)
            };
            ws.rewind(0);
            let candidates = proposal.ids;
            let tree = proposal.tree;
            let pos: Vec<_> = (0..candidates.len())
                .map(|node| position(start + tree.as_ref().map_or(node, |v| v.depths[node])))
                .collect();
            let (h, start_ptr) = m.target(
                g,
                &mut state,
                &mut ws,
                &candidates,
                &pos,
                start,
                &[],
                journal.as_ref(),
                feature_ptr,
                tree.as_ref().map(|v| &v.layout),
            )?;
            let mut path = Vec::new();
            let mut j = 0;
            let continuation;
            let top = sample.temp == 0. && sample.presence == 0. && sample.frequency == 0.;
            let screen = m.prepare_screen(g, &mut ws, h, candidates.len(), top)?;
            let head_mark = ws.mark();
            let mut logits = 0;
            let width = if tree.is_some() && candidates.len() == 8 {
                4
            } else {
                2
            };
            let mut base = usize::MAX;
            loop {
                let first = j / width * width;
                let row = if let Some(screen) = screen {
                    ws.rewind(head_mark);
                    m.screened_row(g, &mut ws, h, screen, j)?
                } else {
                    if first != base {
                        base = first;
                        ws.rewind(head_mark);
                        logits = m.head_rows(
                            g,
                            &mut ws,
                            h + (base * 10240) as u64,
                            (candidates.len() - base).min(width),
                        )?;
                    }
                    logits + (j - base) as u64 * m.head_stride()
                };
                let target =
                    sample.select(g, m, &mut ws, h + (j * 10240) as u64, row, &mut reasoning)?;
                path.push(j as u32);

                let child = if let Some(tree) = &tree {
                    (j + 1..candidates.len())
                        .find(|&c| tree.layout[c] == j as u32 && candidates[c] == target)
                } else {
                    (candidates.get(j + 1) == Some(&target)).then_some(j + 1)
                };
                if let Some(done) = deliver(target, &mut produced, &mut reasoning)? {
                    return Ok(done);
                }
                if let Some(next) = child {
                    j = next;
                } else {
                    continuation = target;
                    break;
                }
            }
            ws.rewind(head_mark);
            let consumed = path.len();
            recent_commit = 0.7 * recent_commit + 0.3 * consumed as f32;
            rounds += 1;
            if let Some(journal) = &journal {
                if tree.is_some() {
                    journal.compact(
                        g,
                        &state,
                        feature_ptr.unwrap(),
                        commit_path.as_ref().unwrap().p,
                        start,
                        &path,
                    )?;
                }
                journal.commit(g, &state, consumed)?;
            }
            let committed = h;
            if let Some((df, ring, features)) = flash {
                df.append(g, &mut ws, features, ring, start, consumed, Some(start_ptr))?;
            } else if settings.drafts > 0 && consumed > 1 {
                // The first proposal already appended the committed (seed, hidden) pair.
                // Rebuild the remaining accepted KV entries with verified target hidden states.
                m.draft_kv(
                    g,
                    &mut state,
                    &mut ws,
                    &candidates[1..consumed],
                    committed,
                    &pos[..consumed - 1],
                    start,
                    &[],
                )?;
            }
            if flash.is_none() {
                gpu::copy(saved_hidden.p, committed + (j * 10240) as u64, 10240)?;
            }
            seed = continuation;
            start += consumed;
        }
    })();
    state.release_decode_cache();
    if result.is_ok() {
        if let Some((checkpoint, hidden, flash_ring)) = saved_prefix {
            state.trim_after(n);
            if pool.limits.0 > 0 {
                gpu::wait_for_default_stream()?;
            }
            pool.hot.lock().unwrap()[worker] = Some(Prefix {
                flash_ring,
                ids: prompt.ids,
                state,
                checkpoint,
                hidden,
            });
        }
    }
    result
}

#[cfg(test)]
mod timing_tests {
    use super::*;

    #[test]
    fn prefill_excludes_reused_tokens_and_decode_excludes_first_token_latency() {
        let second = Duration::from_secs(1);
        assert!(prefill_progress(0, 100, 100, second).contains("100.0 tok/s"));
        assert!(
            prefill_progress(90, 94, 100, second)
                .contains("progress | 4/10 new tokens | 90 cached | 4.0 tok/s")
        );
        assert!(
            prefill_progress(100, 100, 100, Duration::ZERO)
                .contains("done | 0/0 new tokens | 100 cached | n/a (cache hit)")
        );
        assert_eq!(
            DecodeTiming {
                tokens: 9,
                elapsed: second
            }
            .tokens_per_second(),
            Some(8.0)
        );
        assert_eq!(
            DecodeTiming {
                tokens: 1,
                elapsed: second
            }
            .tokens_per_second(),
            None
        );
    }
}
