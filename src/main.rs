mod artifact;
mod cli;
mod cpu_vision;
mod dflash;
mod frontend;
mod generate;
mod gpu;
mod model;
mod output;
mod reasoning;
mod responses;
mod sampling_cpu;
mod server;
mod vision;
mod vram;
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::path::Path;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "--help" | "-h") {
        println!("{}", cli::HELP);
        return Ok(());
    }
    if matches!(args[0].as_str(), "inspect" | "prompt") {
        let a = artifact::Artifact::open(Path::new(args.get(1).context("expected model path")?))?;
        let frontend = frontend::Frontend::new(&a)?;
        if args[0] == "inspect" {
            let plan = model::WeightPlan::new(&a, true, true, true)?;
            println!(
                "{}",
                serde_json::to_string_pretty(
                    &json!({"name":a.name,"file_bytes":artifact::MODEL_BYTES,"objects":a.objects.len(),"bindings":a.bindings.len(),"text_layers":a.components["text"]["config"]["num_hidden_layers"],"vision_layers":a.components["vision"]["config"]["depth"],"mtp":a.components.contains_key("mtp"),"tokenizer_entries":frontend.tokenizer.get_vocab_size(true),"device_weight_bytes_planned":plan.bytes,"device_weight_objects":plan.placements.len(),"gpu_initialized":false})
                )?
            );
        } else {
            let path = args
                .get(2)
                .context("expected request JSON (use - for stdin)")?;
            let v: serde_json::Value = if path == "-" {
                serde_json::from_reader(std::io::stdin().lock())?
            } else {
                serde_json::from_reader(std::fs::File::open(path)?)?
            };
            let v = if v.get("input").is_some() && v.get("messages").is_none() {
                responses::chat_request(v)?
            } else {
                v
            };
            let prompt = frontend.prepare(&v, 262144, true, true)?;
            println!(
                "{}",
                json!({"prompt_tokens":prompt.ids.len(),"images":prompt.images.len(),"next_position":prompt.next_position,"ids":prompt.ids,"reasoning_budget_tokens":prompt.reasoning_budget,"max_completion_tokens":prompt.limit})
            );
        }
        return Ok(());
    }
    let o = cli::Options::parse(args[0].clone().into(), &args[1..])?;
    let a = artifact::Artifact::open(&o.path)?;
    let id = o.model_id.clone().unwrap_or_else(|| a.name.clone());
    ensure!(!id.is_empty(), "empty model ID");
    let f = frontend::Frontend::new(&a)?;
    let g = gpu::Gpu::new(o.device)?;
    let cpu_vision = o.vision && o.draft_model.is_some();
    let mut m = model::Model::load(
        &a,
        &g,
        o.vision && !cpu_vision,
        o.settings.drafts > 0 && o.draft_model.is_none(),
        o.settings.drafts > 0 && o.settings.reduced_head,
    )?;
    if cpu_vision {
        m.cpu_vision = Some(cpu_vision::CpuVision::load(&a)?);
        eprintln!("Vision encoder ready | CPU/RAM | merged image embeddings uploaded to GPU");
    }
    eprintln!(
        "Execution KV | {} layers | {} bytes/page",
        m.kv_page_bytes() / (128 * 1152),
        m.kv_page_bytes()
    );
    drop(a);
    if let Some(path) = &o.draft_model {
        m.flash = Some(dflash::DFlash::load(path, &g)?);
        eprintln!(
            "DFlash2 draft component ready | target Heretic + Super-adapter | {} masks",
            o.settings.drafts
        );
    }
    server::serve(&o, &f, &m, &id)
}
