use crate::generate::Settings;
use anyhow::{Context, Result, bail, ensure};
use std::path::PathBuf;
pub const HELP: &str = "Rust NInfer for Qwen3.8 27B Heretic Super (sm_120)\n  rust-ninfer inspect MODEL\n  rust-ninfer prompt MODEL REQUEST.json\n  rust-ninfer MODEL [--host 127.0.0.1] [--port 8080] [--model-id ID]\n    [--device N] [--max-context N] [--kv-capacity N] [--kv-dtype nvfp4]\n    [--max-concurrency N] [--prefill-chunk 8192] [--prefill-tiles 1|2|4] [--prefill-activation bf16|nvfp4] [--decode-cache-mib 0..3072]\n    [--spec mtp|dflash2|none [--draft-model DFLASH2_CONTAINER]] [--draft-tokens 4]\n    [--lm-head-draft] [--vision] [--preserve-thinking] [--api-key KEY]\n    [--execution-host-kv-mib N] [--host-state-slots N] [--host-kv-mib N]\n    [--device-state-slots N] [--max-shared-prefixes N] [--no-cuda-graph]";
pub struct Options {
    pub path: PathBuf,
    pub host: String,
    pub port: u16,
    pub model_id: Option<String>,
    pub key: Option<String>,
    pub device: i32,
    pub vision: bool,
    pub draft_model: Option<PathBuf>,
    pub preserve: bool,
    pub workers: usize,
    pub settings: Settings,
    pub states: usize,
    pub graphs: bool,
    pub prefill_tiles: usize,
    pub nvfp4_prefill: bool,
    pub host_cache: usize,
    pub device_states: usize,
    pub shared_prefixes: usize,
}
fn mib(value: &str) -> Result<usize> {
    value
        .parse::<usize>()?
        .checked_mul(1024 * 1024)
        .context("MiB overflow")
}
impl Options {
    pub fn parse(path: PathBuf, args: &[String]) -> Result<Self> {
        let mut o = Self {
            path,
            host: "127.0.0.1".into(),
            port: 8080,
            model_id: None,
            key: None,
            device: 0,
            vision: false,
            draft_model: None,
            preserve: false,
            workers: 1,
            states: 1,
            graphs: true,
            prefill_tiles: 4,
            nvfp4_prefill: cfg!(feature = "delta-nvfp4-prefill"),
            host_cache: 0,
            device_states: 1,
            shared_prefixes: 0,
            settings: Settings {
                chunk: 8192,
                context: 8192,
                host_kv: 0,
                kv_promotion_bytes: 3072 << 20,
                decode_cache_bytes: if cfg!(feature = "delta-tensor-decode") {
                    3072 << 20
                } else {
                    0
                },
                drafts: 4,
                reduced_head: false,
            },
        };
        let mut mode = false;
        let mut flash = false;
        let mut kv = None;
        let mut it = args.iter();
        while let Some(flag) = it.next() {
            let mut value = || {
                it.next()
                    .with_context(|| format!("missing value for {flag}"))
            };
            match flag.as_str() {
                "--host" => o.host = value()?.clone(),
                "--port" => o.port = value()?.parse()?,
                "--model-id" => o.model_id = Some(value()?.clone()),
                "--api-key" => o.key = Some(value()?.clone()),
                "--device" => o.device = value()?.parse()?,
                "--vision" => o.vision = true,
                "--preserve-thinking" => o.preserve = true,
                "--max-context" => o.settings.context = value()?.parse()?,
                "--kv-capacity" => kv = Some(value()?.parse::<usize>()?),
                "--kv-dtype" => ensure!(value()? == "nvfp4", "this build implements NVFP4 KV"),
                "--max-concurrency" => o.workers = value()?.parse()?,
                "--prefill-chunk" => o.settings.chunk = value()?.parse()?,
                "--prefill-tiles" => o.prefill_tiles = value()?.parse()?,
                "--prefill-activation" => {
                    o.nvfp4_prefill = match value()?.as_str() {
                        "bf16" => false,
                        "nvfp4" => true,
                        other => bail!("unsupported prefill activation {other}"),
                    }
                }
                "--spec" => {
                    let method = value()?;
                    flash = method == "dflash2";
                    mode = match method.as_str() {
                        "mtp" | "dflash2" => true,
                        "none" => false,
                        v => bail!("unsupported speculative mode {v}"),
                    }
                }
                "--draft-model" => o.draft_model = Some(value()?.into()),
                "--draft-tokens" => o.settings.drafts = value()?.parse()?,
                "--lm-head-draft" => o.settings.reduced_head = true,
                "--execution-host-kv-mib" => o.settings.host_kv = mib(value()?)?,
                "--decode-cache-mib" => {
                    let size = mib(value()?)?;
                    ensure!(size <= 3072 << 20, "decode cache maximum is 3072 MiB");
                    ensure!(
                        size == 0 || cfg!(feature = "delta-tensor-decode"),
                        "a nonzero decode cache requires the tensor-decode profile"
                    );
                    o.settings.decode_cache_bytes = size;
                }
                "--host-kv-mib" => o.host_cache = mib(value()?)?,
                "--host-state-slots" => o.states = value()?.parse()?,
                "--device-state-slots" => o.device_states = value()?.parse()?,
                "--max-shared-prefixes" => o.shared_prefixes = value()?.parse()?,
                "--no-cuda-graph" => o.graphs = false,
                "--rope-yarn-factor" => ensure!(
                    value()?.parse::<f32>()? == 1.,
                    "only native 256K RoPE is supported"
                ),
                _ => bail!("unsupported argument {flag}"),
            }
        }
        ensure!(
            (1..=8).contains(&o.workers) && (1..=262144).contains(&o.settings.context),
            "invalid concurrency or context"
        );
        ensure!(
            o.shared_prefixes <= 32,
            "shared prefix maximum is 32 entries"
        );
        ensure!(
            o.shared_prefixes == 0 || o.host_cache > 0,
            "shared prefixes require a nonzero --host-kv-mib"
        );
        o.settings.host_kv /= o.workers;
        o.settings.decode_cache_bytes /= o.workers;
        o.settings.kv_promotion_bytes /= o.workers;
        if let Some(cap) = kv {
            ensure!(
                cap >= o.settings.context * o.workers,
                "KV capacity below configured simultaneous contexts"
            );
        }
        ensure!(
            o.settings.chunk > 0 && o.settings.chunk <= 262144 && o.settings.chunk % 128 == 0,
            "prefill chunk must be a positive multiple of 128"
        );
        ensure!(
            matches!(o.prefill_tiles, 1 | 2 | 4),
            "prefill tiles must be 1, 2 or 4"
        );
        ensure!(
            (1..=16).contains(&o.settings.drafts),
            "draft tokens must be in 1..16"
        );
        ensure!(
            flash == o.draft_model.is_some(),
            "DFlash2 requires --draft-model with the supported Qwen3.8-27B draft component"
        );
        ensure!(
            !flash || o.settings.drafts <= 15,
            "DFlash2 supports up to 15 masks"
        );
        if !mode {
            o.settings.drafts = 0
        }
        Ok(o)
    }
}
#[cfg(test)]
mod tests {
    use super::Options;
    use std::path::PathBuf;

    #[test]
    fn prefill_precision_uses_build_default_and_honors_explicit_selection() {
        let parse = |args: &[&str]| {
            let args = args.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            Options::parse(PathBuf::from("model.ninfer"), &args)
        };
        assert_eq!(
            parse(&[]).unwrap().nvfp4_prefill,
            cfg!(feature = "delta-nvfp4-prefill")
        );
        assert!(
            parse(&["--prefill-activation", "nvfp4"])
                .unwrap()
                .nvfp4_prefill
        );
        assert!(
            !parse(&["--prefill-activation", "bf16"])
                .unwrap()
                .nvfp4_prefill
        );
        assert!(parse(&["--prefill-activation", "unknown"]).is_err());
        let tensor_profile = cfg!(feature = "delta-tensor-decode");
        assert_eq!(
            parse(&[]).unwrap().settings.decode_cache_bytes > 0,
            tensor_profile
        );
        assert_eq!(
            parse(&["--decode-cache-mib", "512"]).is_ok(),
            tensor_profile
        );
        assert_eq!(
            parse(&["--decode-cache-mib", "0"])
                .unwrap()
                .settings
                .decode_cache_bytes,
            0
        );
        assert!(parse(&["--decode-cache-mib", "3073"]).is_err());
    }
}
