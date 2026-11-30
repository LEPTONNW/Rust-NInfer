# Rust NInfer

Rust NInfer is a Rust port and reimplementation of [NInfer](https://github.com/Neroued/ninfer), developed for RABI DELTA. It is based on the original C++/CUDA engine and the [NInfer Windows port](https://github.com/natpate/ninfer-windows/tree/fe115cdecd16acc96df72206053e94f5c8f25214). The host inference runtime and GPU kernels were rewritten in Rust. The device code compiles to PTX, which NVIDIA's `ptxas` assembles for the CUDA Driver API runtime.

Rust NInfer는 원본 NInfer와 Windows 포트의 소스를 참고해, 호스트 추론 런타임과 GPU 커널을 Rust로 다시 구현한 포트입니다. RABI DELTA에서 사용하던 엔진을 독립 저장소로 공개합니다.

## Features

- Windows x64 server for NVIDIA Blackwell GPUs with compute capability 12.0. Tested on an RTX 5090 Laptop GPU.
- NVFP4 weights and KV cache, optional NVFP4 Tensor Core prefill and decode paths, CUDA Graphs, and AVX2 CPU sampling when available.
- MTP and DFlash2 speculative decoding, CPU vision encoding with the DFlash2 configuration, and input windows up to 262,144 tokens.
- OpenAI-compatible chat completions, streaming and tool calls, a subset of the Responses API, and a local web UI at `/` and `/parallel`.
- Optional shared RAM prefix cache. It restores the longest matching saved text prefix, including NVFP4 KV pages, recurrent and convolution state, and the DFlash2 feature ring. Cached prefixes can move between workers within the same engine process.

The attention optimization drew on [Strata's QSA kernel](https://github.com/Niko1221/Strata/blob/4560d03793482ef367294cfbd86a4df8d5679e72/engine/src/kernels/cuda/qsa_prompt_attn.cu). [LMCache](https://github.com/LMCache/LMCache) informed the shared RAM cache design.

## Model compatibility

This revision specializes in an exact Qwen3.8 27B Heretic + Super-adapter NVFP4 Q8 NInfer container. DFlash2 requires the matching Swift 1.5 draft container. The loader verifies container size, ID, and directory hash because the kernels specialize in those tensor layouts. The supported identifiers are in [src/artifact.rs](src/artifact.rs). Supply the compatible model and draft containers separately.

## Build on Windows

Install the Visual Studio C++ Build Tools with the Windows SDK, the compatible NVIDIA driver, and the CUDA 13.3 toolkit for `ptxas`. Install the pinned host and device Rust toolchains.

```powershell
rustup toolchain install 1.95.0 --profile minimal
rustup toolchain install nightly-2026-04-16 --profile minimal --target nvptx64-nvidia-cuda
.\Build.ps1 -DeltaTensorDecode
```

The build places `rust-ninfer-tensor-decode.exe` in the checkout. If CUDA 13.3's `ptxas.exe` is outside PATH, pass its full path to `-Ptxas`. Use `.\Build.ps1` for the standard executable. Cargo dependencies are pinned in `Cargo.lock`.

## Run

```powershell
.\Start-Heretic.ps1 -DFlash2 -Model .\models\target.ninfer -DraftModel .\models\draft.ninfer
```

Use the compatible containers described above. The script binds to `127.0.0.1:18090`. Open the web UI in a browser or use `http://127.0.0.1:18090/v1` from an API client. Use `--help` on the executable for engine options.

## Verification

```powershell
cargo +1.95.0 test --locked --release --features delta-tensor-decode
```

The built-in CPU tests cover request parsing, streaming, thinking budgets, and cache layout. GPU- and model-dependent unit tests are marked ignored for a standard test run.

In a local RTX 5090 Laptop test, a 229,070-token request took 218.31 seconds to produce its first token on a cold run. After a 53-token auxiliary request, replaying the first request restored its prefix from RAM in 0.29 seconds. The first token arrived in 0.72 seconds, and the response hash matched. These measurements describe the tested cache-hit workload.

## License

Rust NInfer is distributed under the [Apache License 2.0](LICENSE). [NOTICE](NOTICE) records the upstream projects and the Windows reference revision.
