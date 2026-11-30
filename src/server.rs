use crate::{
    cli::Options,
    frontend::Frontend,
    generate::{self, DecodeTiming, PrefixPool, Sample},
    gpu::Gpu,
    model::Model,
    output::Output,
    responses,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    sync::{Arc, Mutex, mpsc},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

fn reply(r: Request, code: u16, value: Value) {
    let response = Response::from_string(value.to_string())
        .with_header(Header::from_bytes("Content-Type", "application/json; charset=utf-8").unwrap())
        .with_status_code(StatusCode(code));
    let _ = r.respond(response);
}
fn web_asset(path: &str) -> Option<(&'static str, &'static str)> {
    match path {
        "/" | "/index.html" => Some(("text/html; charset=utf-8", include_str!("web/chat.html"))),
        "/assets/chat.js" => Some((
            "text/javascript; charset=utf-8",
            include_str!("web/chat.js"),
        )),
        "/assets/sse.js" => Some(("text/javascript; charset=utf-8", include_str!("web/sse.js"))),
        "/parallel" => Some((
            "text/html; charset=utf-8",
            include_str!("web/parallel.html"),
        )),
        _ => None,
    }
}
fn error(text: impl ToString) -> Value {
    json!({"error":{"message":text.to_string(),"type":"invalid_request_error"}})
}
fn decode_timings(t: DecodeTiming) -> Value {
    json!({
        "predicted_n": t.tokens,
        "predicted_ms": t.elapsed.as_secs_f64() * 1000.0,
        "predicted_per_second": t.tokens_per_second()
    })
}
type StreamWriter = Arc<Mutex<Box<dyn Write + Send>>>;
struct Stream {
    out: StreamWriter,
    stop: Option<mpsc::Sender<()>>,
    heartbeat: Option<std::thread::JoinHandle<()>>,
}
fn send_chunk(out: &StreamWriter, data: &[u8]) -> std::io::Result<()> {
    let mut w = out
        .lock()
        .map_err(|_| std::io::Error::other("stream writer unavailable"))?;
    write!(w, "{:x}\r\n", data.len())?;
    w.write_all(data)?;
    w.write_all(b"\r\n")?;
    w.flush()
}
impl Stream {
    fn new(r: Request) -> Result<Self> {
        let mut out = r.into_writer();
        out.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\nCache-Control: no-cache\r\n\r\n")?;
        out.flush()?;
        let out = Arc::new(Mutex::new(out));
        let writer = out.clone();
        let (tx, rx) = mpsc::channel();
        let heartbeat = std::thread::spawn(move || {
            while let Err(mpsc::RecvTimeoutError::Timeout) =
                rx.recv_timeout(std::time::Duration::from_secs(5))
            {
                if send_chunk(&writer, b": keep-alive\n\n").is_err() {
                    break;
                }
            }
        });
        Ok(Self {
            out,
            stop: Some(tx),
            heartbeat: Some(heartbeat),
        })
    }
    fn send(&mut self, payload: &str) -> Result<()> {
        let data = format!("data: {payload}\n\n");
        send_chunk(&self.out, data.as_bytes())?;
        Ok(())
    }
    fn response_event(&mut self, event: Value) -> Result<()> {
        let name = event["type"]
            .as_str()
            .context("missing Responses event type")?;
        send_chunk(
            &self.out,
            format!("event: {name}\ndata: {event}\n\n").as_bytes(),
        )?;
        Ok(())
    }
    fn stop_heartbeat(&mut self) {
        self.stop.take();
        if let Some(h) = self.heartbeat.take() {
            let _ = h.join();
        }
    }
    fn finish(&mut self) -> Result<()> {
        self.stop_heartbeat();
        self.send("[DONE]")?;
        let mut out = self.out.lock().unwrap();
        out.write_all(b"0\r\n\r\n")?;
        out.flush()?;
        Ok(())
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        self.stop_heartbeat()
    }
}
pub fn serve(o: &Options, f: &Frontend, m: &Model, id: &str) -> Result<()> {
    let server = Server::http((o.host.as_str(), o.port)).map_err(anyhow::Error::msg)?;
    let (tx, rx) = mpsc::sync_channel::<Request>(16);
    let rx = Arc::new(Mutex::new(rx));
    let pool = PrefixPool::new(o.shared_prefixes, o.host_cache, o.workers);
    std::thread::scope(|scope| -> Result<()> {
        let (ready_tx, ready_rx) = mpsc::channel();
        for index in 0..o.workers {
            let rx = rx.clone();
            let started = ready_tx.clone();
            let pool = &pool;
            scope.spawn(move || {
                let mut gpu = match Gpu::new(o.device) {
                    Ok(g) => g,
                    Err(e) => {
                        let _ = started.send(Err(e));
                        return;
                    }
                };
                if o.workers == 1 && m.cpu_vision.is_some() {
                    gpu.enable_vram_budget();
                }
                gpu.graphs_enabled = o.graphs;
                gpu.prefill_tiles = o.prefill_tiles;
                gpu.nvfp4_prefill = o.nvfp4_prefill;
                let _ = started.send(Ok(()));
                loop {
                    let next = rx.lock().unwrap().recv();
                    let Ok(r) = next else { break };
                    if let Err(e) = handle(r, &gpu, f, m, id, o, pool, index) {
                        eprintln!("request: {e:#}");
                    }
                }
            });
        }
        drop(ready_tx);
        // Drop the sender on every early return so already initialized workers can exit.
        let sender = tx;
        for _ in 0..o.workers {
            ready_rx.recv()??;
        }
        eprintln!(
            "Rust NInfer ready at {}:{} | {} CUDA workers | {} | CUDA Graph {} | CPU sampling {} | prefill activations {}",
            o.host,
            o.port,
            o.workers,
            id,
            if o.graphs { "on" } else { "off" },
            if crate::sampling_cpu::has_avx2() {
                "AVX2"
            } else {
                "scalar"
            },
            if o.nvfp4_prefill {
                "NVFP4 (BF16 tail)"
            } else {
                "BF16"
            }
        );
        if o.settings.decode_cache_bytes > 0 {
            eprintln!(
                "DFlash2 long-context NVFP4 tensor attention | per-worker cache limit {} MiB",
                o.settings.decode_cache_bytes >> 20
            );
        }
        if o.shared_prefixes > 0 {
            eprintln!(
                "Shared RAM prefix cache | {} parked states | {} MiB",
                o.shared_prefixes,
                o.host_cache >> 20
            );
        }
        let created = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
        for r in server.incoming_requests() {
            let path = r.url().split('?').next().unwrap_or("");
            if matches!(r.method(), &Method::Get | &Method::Head) {
                if let Some((mime, body)) = web_asset(path) {
                    let response = Response::from_data(body.as_bytes())
                        .with_header(Header::from_bytes("Content-Type", mime).unwrap())
                        .with_header(Header::from_bytes("Cache-Control", "no-store").unwrap());
                    let _ = r.respond(response);
                    continue;
                }
                if path == "/favicon.ico" {
                    let _ = r.respond(Response::empty(StatusCode(204)));
                    continue;
                }
            }
            if r.method() == &Method::Get && matches!(path, "/health" | "/healthz") {
                reply(r, 200, json!({"status":"ok"}));
                continue;
            }
            if o.key.as_ref().is_some_and(|key| {
                !r.headers().iter().any(|h| {
                    h.field.equiv("Authorization")
                        && h.value.as_str().strip_prefix("Bearer ") == Some(key.as_str())
                })
            }) {
                reply(r, 401, error("invalid API key"));
                continue;
            }
            match (r.method(), path) {
                (&Method::Get, "/props" | "/v1/props") => reply(
                    r,
                    200,
                    json!({"total_slots":o.workers,"n_ctx":o.settings.context,"context_length":o.settings.context,
                        "default_generation_settings":{"n_ctx":o.settings.context,"params":{"reasoning_effort":"medium"}},
                        "reasoning_efforts":crate::reasoning::LEVELS,"reasoning":{"default":"medium","efforts":crate::reasoning::LEVELS}}),
                ),
                (&Method::Get, "/v1/models") => reply(
                    r,
                    200,
                    json!({"object":"list","data":[model_metadata(id,created,o.settings.context,o.vision)]}),
                ),
                (&Method::Get, path) if path.strip_prefix("/v1/models/") == Some(id) => reply(
                    r,
                    200,
                    model_metadata(id, created, o.settings.context, o.vision),
                ),
                (&Method::Post, "/v1/chat/completions" | "/v1/responses") => {
                    if let Err(e) = sender.try_send(r) {
                        match e {
                            mpsc::TrySendError::Full(r) | mpsc::TrySendError::Disconnected(r) => {
                                reply(r, 503, error("generation queue unavailable"))
                            }
                        }
                    }
                }
                _ => reply(r, 404, error("unknown endpoint")),
            }
        }
        Ok(())
    })
}
fn model_metadata(id: &str, created: u64, context: usize, vision: bool) -> Value {
    let levels = crate::reasoning::LEVELS;
    let modalities = if vision {
        vec!["text", "image"]
    } else {
        vec!["text"]
    };
    json!({"id":id,"object":"model","created":created,"owned_by":"local","max_model_len":context,
        "context_length":context,"architecture":{"input_modalities":modalities,"output_modalities":["text"]},
        "capabilities":{"vision":vision,"reasoning":true},"supported_parameters":["tools","reasoning","reasoning_effort"],
        "reasoning_efforts":levels,"supported_reasoning_efforts":levels,"default_reasoning_effort":"medium",
        "effort":{"supported_levels":levels,"default_level":"medium"}})
}
fn handle(
    mut req: Request,
    g: &Gpu,
    f: &Frontend,
    m: &Model,
    id: &str,
    o: &Options,
    pool: &PrefixPool,
    worker: usize,
) -> Result<()> {
    let responses_api = req.url().split('?').next() == Some("/v1/responses");
    let prepared = (|| -> Result<_> {
        const LIMIT: u64 = 384 << 20;
        let mut body = Vec::new();
        req.as_reader().take(LIMIT + 1).read_to_end(&mut body)?;
        ensure!(body.len() as u64 <= LIMIT, "request exceeds body limit");
        let v: Value = serde_json::from_slice(&body)?;
        let v = if responses_api {
            responses::chat_request(v)?
        } else {
            v
        };
        ensure!(
            v["response_format"].is_null() || v["response_format"]["type"] == "text",
            "constrained output is unsupported"
        );
        ensure!(
            v["logprobs"] != true && v["top_logprobs"].as_u64().unwrap_or(0) == 0,
            "log probabilities are unsupported"
        );
        ensure!(
            v["repetition_penalty"].as_f64().unwrap_or(1.) == 1.,
            "non-neutral repetition_penalty is unsupported"
        );
        ensure!(
            v["logit_bias"].is_null()
                || v["logit_bias"]
                    .as_object()
                    .is_some_and(|m| m.values().all(|x| x.as_f64() == Some(0.))),
            "nonzero logit_bias is unsupported"
        );
        let mdl = v["model"].as_str().unwrap_or(id);
        ensure!(mdl == id, "unknown model {mdl}");
        ensure!(v["n"].as_u64().unwrap_or(1) == 1, "only n=1 supported");
        let prompt = f.prepare(&v, o.settings.context, o.vision, o.preserve)?;
        let sample = Sample::new(&v)?;
        let stops = match &v["stop"] {
            Value::Null => Vec::new(),
            Value::String(s) => vec![s.clone()],
            Value::Array(a) => a
                .iter()
                .map(|v| v.as_str().map(str::to_owned).context("invalid stop"))
                .collect::<Result<Vec<_>>>()?,
            _ => anyhow::bail!("invalid stop"),
        };
        ensure!(stops.iter().all(|s| !s.is_empty()), "empty stop");
        Ok((v, prompt, sample, stops))
    })();
    let (v, prompt, sample, stops) = match prepared {
        Ok(p) => p,
        Err(e) => {
            reply(req, 400, error(format!("{e:#}")));
            return Ok(());
        }
    };
    let n = prompt.ids.len();
    let start = SystemTime::now().duration_since(UNIX_EPOCH)?;
    let prefix = if responses_api {
        "resp_rust"
    } else {
        "chatcmpl-rust"
    };
    let rid = format!("{prefix}-{}-{worker}", start.as_nanos());
    let mut responses = responses_api.then(|| responses::Output::new(&rid, id, start.as_secs()));
    let chunk = |delta: Value, reason: Value, timing: Option<DecodeTiming>| {
        let mut frame = json!({"id":rid,"object":"chat.completion.chunk","created":start.as_secs(),"model":id,"choices":[{"index":0,"delta":delta,"finish_reason":reason}]});
        if let Some(t) = timing {
            frame["timings"] = decode_timings(t);
        }
        frame
    };
    let mut req = Some(req);
    let mut sse = if v["stream"].as_bool() == Some(true) {
        Some(Stream::new(req.take().unwrap())?)
    } else {
        None
    };
    if let Some(w) = &mut sse {
        if let Some(resp) = responses.as_mut() {
            w.response_event(resp.created())?;
        } else {
            w.send(&chunk(json!({"role":"assistant"}), Value::Null, None).to_string())?;
        }
    }
    let mut decode = f.tokenizer.decode_stream(false);
    let mut out = Output::new(prompt.reasoning_budget > 0, stops);
    let cache_on = worker < o.states.max(o.device_states);
    let budget = if cache_on && o.shared_prefixes > 0 {
        o.host_cache
    } else if cache_on {
        o.host_cache / o.workers
    } else {
        0
    };
    let mut last_report = None;
    let result = generate::generate(
        g,
        m,
        prompt,
        &o.settings,
        sample,
        pool,
        worker,
        budget,
        worker >= o.device_states,
        &rid,
        |token, timing| {
            let mut emitted = generate::Emission::Continue;
            let mut report = None;
            if !responses_api
                && sse.is_some()
                && timing.tokens > 1
                && last_report.is_none_or(|last| {
                    timing.elapsed.saturating_sub(last) >= Duration::from_millis(300)
                })
            {
                last_report = Some(timing.elapsed);
                report = Some(timing);
            }
            if let Some(text) = decode.step(token).map_err(anyhow::Error::msg)? {
                let deltas = out.push(&text, false);
                if deltas.iter().any(|d| {
                    d["content"].as_str().is_some_and(|s| !s.trim().is_empty())
                        || d.get("tool_calls").is_some()
                }) {
                    emitted = generate::Emission::Answer;
                }
                if let Some(resp) = responses.as_mut() {
                    for delta in deltas {
                        for event in resp.push(&delta) {
                            if let Some(w) = &mut sse {
                                w.response_event(event)?;
                            }
                        }
                    }
                } else if let Some(w) = &mut sse {
                    for delta in deltas {
                        w.send(&chunk(delta, Value::Null, report.take()).to_string())?;
                    }
                }
            }
            if let (Some(w), Some(t)) = (&mut sse, report) {
                w.send(&chunk(json!({}), Value::Null, Some(t)).to_string())?;
            }
            Ok(if out.stopped {
                generate::Emission::Stop
            } else {
                emitted
            })
        },
    );
    let usage = match result {
        Ok(x) => x,
        Err(e) => {
            if let Some(w) = &mut sse {
                if let Some(resp) = responses.as_mut() {
                    w.response_event(resp.failed(format!("{e:#}")))?;
                } else {
                    w.send(&error(format!("{e:#}")).to_string())?;
                }
                w.finish()?;
            } else {
                reply(req.take().unwrap(), 500, error(format!("{e:#}")));
            }
            return Err(e.context(format!("[{rid}] generation failed")));
        }
    };
    let tail = out.push("", true);
    let finish = if out.tools.is_empty() {
        usage.reason
    } else {
        "tool_calls"
    };
    let tokens = usage.timing.tokens;
    let rate = usage
        .timing
        .tokens_per_second()
        .map(|r| format!("{r:.1} tok/s"))
        .unwrap_or_else(|| "n/a".to_owned());
    eprintln!("[{rid}] decode done | {tokens} output tokens | {rate}");
    let counts = json!({"prompt_tokens":n,"completion_tokens":tokens,"total_tokens":n+tokens,"completion_tokens_details":{"reasoning_tokens":usage.reasoning_tokens}});
    let timings = decode_timings(usage.timing);
    if let Some(mut resp) = responses {
        for d in tail {
            for event in resp.push(&d) {
                if let Some(w) = &mut sse {
                    w.response_event(event)?;
                }
            }
        }
        let (events, body) = resp.finish(usage.reason, &counts);
        if let Some(w) = &mut sse {
            for event in events {
                w.response_event(event)?;
            }
            w.finish()?;
        } else {
            reply(req.take().unwrap(), 200, body);
        }
    } else if let Some(w) = &mut sse {
        for d in tail {
            w.send(&chunk(d, Value::Null, None).to_string())?;
        }
        w.send(&chunk(json!({}), json!(finish), Some(usage.timing)).to_string())?;
        if v["stream_options"]["include_usage"] == true {
            w.send(&json!({"id":rid,"object":"chat.completion.chunk","created":start.as_secs(),"model":id,"choices":[],"usage":counts,"timings":timings}).to_string())?;
        }
        w.finish()?;
    } else {
        let mut message = json!({"role":"assistant","content":out.answer});
        if !out.reasoning.is_empty() {
            message["reasoning_content"] = json!(out.reasoning);
        }
        if !out.tools.is_empty() {
            message["tool_calls"] = json!(out.tools);
        }
        reply(
            req.take().unwrap(),
            200,
            json!({"id":rid,"object":"chat.completion","created":start.as_secs(),"model":id,"choices":[{"index":0,"message":message,"finish_reason":finish}],"usage":counts,"timings":timings}),
        );
    }
    Ok(())
}
