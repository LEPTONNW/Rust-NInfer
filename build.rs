use std::{env, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=device/kernels.rs");
    println!("cargo:rerun-if-changed=device/state.rs");
    println!("cargo:rerun-if-changed=device/vision.rs");
    println!("cargo:rerun-if-changed=device/packed.rs");
    println!("cargo:rerun-if-changed=device/native_prefill.rs");
    println!("cargo:rerun-if-changed=device/head.rs");
    println!("cargo:rerun-if-changed=device/tensor_attention.rs");
    println!("cargo:rerun-if-changed=device/nvfp4_decode.rs");
    println!("cargo:rerun-if-changed=device/attention.rs");
    println!("cargo:rerun-if-changed=device/dflash.rs");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let ptx = out.join("kernels.ptx");
    let status = Command::new("rustup")
        .args([
            "run",
            "nightly-2026-04-16",
            "rustc",
            "device/kernels.rs",
            "--edition=2024",
            "--target=nvptx64-nvidia-cuda",
            "--crate-type=rlib",
            "--emit=asm",
            "-C",
            "opt-level=3",
            "-C",
            "panic=abort",
            "-C",
            "target-cpu=sm_120a",
            "-C",
            "target-feature=+ptx87",
            "-o",
        ])
        .arg(&ptx)
        .status()
        .expect("rustup and the pinned NVPTX target are required");
    assert!(status.success(), "Rust device compilation failed");
    // LLVM emits PTX 8.7. CUDA 13.3 supplies the SM120 BF16x2 conversions used in inline PTX.
    let asm = std::fs::read_to_string(&ptx).expect("read Rust PTX");
    assert!(
        asm.lines().any(|line| line == ".version 8.7"),
        "unexpected Rust PTX version"
    );
    std::fs::write(&ptx, asm.replacen(".version 8.7", ".version 9.3", 1))
        .expect("write PTX ISA header");
    println!("cargo:rerun-if-env-changed=PTXAS");
    let status = Command::new(env::var_os("PTXAS").unwrap_or_else(|| "ptxas".into()))
        .args(["-arch=sm_120a", "-O3"])
        .arg(ptx)
        .arg("-o")
        .arg(out.join("kernels.cubin"))
        .output()
        .expect("CUDA ptxas is required");
    assert!(
        status.status.success(),
        "offline GPU assembly failed\n{}{}",
        String::from_utf8_lossy(&status.stdout),
        String::from_utf8_lossy(&status.stderr)
    );
}
