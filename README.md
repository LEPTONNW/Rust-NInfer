# Rust NInfer

한국어 · [English](README.en.md)

Rust NInfer는 RABI DELTA를 위해 개발한 [NInfer](https://github.com/Neroued/ninfer)의 Rust 포트입니다. 원본 C++/CUDA 엔진과 [NInfer Windows 포트](https://github.com/natpate/ninfer-windows/tree/fe115cdecd16acc96df72206053e94f5c8f25214)의 소스를 바탕으로 호스트 추론 런타임과 GPU 커널을 Rust로 다시 구현했습니다. GPU 코드는 PTX로 컴파일하고, NVIDIA의 `ptxas`로 어셈블한 뒤 CUDA Driver API에서 실행합니다.

## 주요 기능

- CUDA Compute Capability 12.0을 지원하는 NVIDIA Blackwell GPU용 Windows x64 추론 서버입니다. RTX 5090 Laptop GPU에서 검증했습니다.
- NVFP4 가중치와 KV 캐시, 선택형 NVFP4 텐서 코어 프리필·디코딩, CUDA Graph를 지원합니다. CPU가 AVX2를 지원하면 샘플링에 활용합니다.
- MTP·DFlash2 추측 디코딩과 최대 262,144토큰 문맥을 지원합니다. DFlash2 설정에서는 비전 인코딩을 CPU에서 처리합니다.
- OpenAI 호환 Chat Completions, 스트리밍, 도구 호출, Responses API 일부를 지원합니다. `/`와 `/parallel`에서 로컬 웹 UI를 제공합니다.
- 공유 RAM 접두사 캐시를 켜면 새 입력과 일치하는 저장 상태 중 가장 긴 접두사를 복원합니다. NVFP4 KV 페이지, 순환·컨볼루션 상태, DFlash2 특징 링을 함께 복원하며 같은 엔진 프로세스의 워커끼리 상태를 공유할 수 있습니다.

어텐션 최적화에는 [Strata의 QSA 커널](https://github.com/Niko1221/Strata/blob/4560d03793482ef367294cfbd86a4df8d5679e72/engine/src/kernels/cuda/qsa_prompt_attn.cu)을, 공유 RAM 캐시 설계에는 [LMCache](https://github.com/LMCache/LMCache)를 참고했습니다.

## 지원 모델

이 버전은 특정 **Qwen3.8 27B Heretic + Super-adapter NVFP4 Q8** NInfer 모델 파일에 맞춰 구현했습니다. DFlash2에는 호환되는 Swift 1.5 초안 파일이 필요합니다. 커널이 해당 텐서 배치에 맞춰져 있으므로 로더는 파일 크기, ID, 디렉터리 해시를 검증합니다. 지원하는 식별자는 [src/artifact.rs](src/artifact.rs)에서 확인할 수 있습니다. 호환되는 본 모델과 초안 파일은 별도로 준비해야 합니다.

## Windows에서 빌드

Windows SDK가 포함된 Visual Studio C++ Build Tools, 호환 NVIDIA 드라이버, `ptxas`가 포함된 CUDA 13.3 툴킷이 필요합니다. 아래 명령으로 호스트와 GPU 코드에 사용할 Rust 툴체인을 설치하고 빌드합니다.

```powershell
rustup toolchain install 1.95.0 --profile minimal
rustup toolchain install nightly-2026-04-16 --profile minimal --target nvptx64-nvidia-cuda
.\Build.ps1 -DeltaTensorDecode
```

빌드하면 저장소 폴더에 `rust-ninfer-tensor-decode.exe`가 생성됩니다. CUDA 13.3의 `ptxas.exe`가 PATH에 없다면 `-Ptxas`에 전체 경로를 지정하세요. 기본 실행 파일은 `.\Build.ps1`로 빌드합니다. Cargo 의존성 버전은 `Cargo.lock`에 고정되어 있습니다.

## 실행

```powershell
.\Start-Heretic.ps1 -DFlash2 -Model .\models\target.ninfer -DraftModel .\models\draft.ninfer
```

예제 경로를 호환되는 모델 파일 경로로 바꿔 실행하세요. 서버는 기본적으로 `127.0.0.1:18090`에서 대기합니다. 브라우저에서 웹 UI를 열거나 API 클라이언트의 기본 주소를 `http://127.0.0.1:18090/v1`로 설정하면 됩니다. 세부 옵션은 실행 파일의 `--help`에서 확인할 수 있습니다.

## 테스트와 실측

```powershell
cargo +1.95.0 test --locked --release --features delta-tensor-decode
```

기본 CPU 테스트는 요청 파싱, 스트리밍, 추론 토큰 예산, 캐시 배치를 확인합니다. GPU와 모델 파일이 필요한 테스트는 별도로 실행할 수 있도록 구분되어 있습니다.

RTX 5090 Laptop GPU에서 229,070토큰을 처음 처리했을 때 첫 토큰까지 218.31초가 걸렸습니다. 53토큰의 보조 요청을 처리한 뒤 같은 요청을 보내자 RAM에서 접두사를 복원하는 데 0.29초, 첫 토큰까지 0.72초가 걸렸습니다. 최초 요청과 재요청의 답변 해시는 일치했습니다. 이 수치는 동일한 요청으로 캐시에 적중한 실험 결과입니다.

## 라이선스

Rust NInfer는 [Apache License 2.0](LICENSE)으로 배포합니다. 원본 프로젝트와 참조한 Windows 포트의 기준 커밋은 [NOTICE](NOTICE)에 기록했습니다.
