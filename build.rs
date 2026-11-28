//! Compiles the GPU kernels when a GPU feature is on.
//!
//! `hip` (AMD, ROCm):
//! - `MICHI_HIP_ARCH`: GPU target(s), comma separated (default `gfx1200`).
//! - `HIPCC`: compiler (default `hipcc`).
//! - `ROCM_PATH`: extra library directory `<ROCM_PATH>/lib`.
//!
//! `cuda` (NVIDIA):
//! - `MICHI_CUDA_ARCH`: compute capabilities, comma separated, as numbers
//!   without the dot (default `80`). For each, the code object holds machine
//!   code for that GPU generation; PTX of the highest one is also embedded,
//!   so newer GPUs can compile it at load time.
//! - `NVCC`: compiler (default `nvcc`).
//! - `CUDA_PATH`: the CUDA toolkit (default `/usr/local/cuda`), for
//!   `libcublasLt` and, when no driver is installed, the `libcuda` stub.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn run(mut cmd: Command, what: &str) {
    let status = cmd.status().unwrap_or_else(|e| panic!("failed to run {:?}: {}", cmd.get_program(), e));
    if !status.success() {
        panic!("{:?} failed to compile {}", cmd.get_program(), what);
    }
}

fn hip(out: &Path) {
    let arch = env::var("MICHI_HIP_ARCH").unwrap_or_else(|_| "gfx1200".to_string());
    let hipcc = env::var("HIPCC").unwrap_or_else(|_| "hipcc".to_string());
    let mut cmd = Command::new(&hipcc);
    cmd.arg("--genco").arg("-O3").arg("-std=c++17");
    for a in arch.split(',') {
        cmd.arg(format!("--offload-arch={}", a.trim()));
    }
    cmd.arg("src/backend/hip/kernels.hip").arg("-o").arg(out.join("kernels.hsaco"));
    run(cmd, "src/backend/hip/kernels.hip");
    println!("cargo:rustc-link-search=native=/usr/lib64");
    if let Ok(rocm) = env::var("ROCM_PATH") {
        println!("cargo:rustc-link-search=native={}/lib", rocm);
    }
}

fn cuda(out: &Path) {
    let arch = env::var("MICHI_CUDA_ARCH").unwrap_or_else(|_| "80".to_string());
    let nvcc = env::var("NVCC").unwrap_or_else(|_| "nvcc".to_string());
    let mut archs: Vec<u32> = arch
        .split(',')
        .map(|a| a.trim().parse().unwrap_or_else(|_| panic!("MICHI_CUDA_ARCH: invalid compute capability {:?}", a)))
        .collect();
    archs.sort();
    archs.dedup();
    let mut cmd = Command::new(&nvcc);
    cmd.arg("--fatbin").arg("-O3").arg("-std=c++17");
    for a in &archs {
        cmd.arg(format!("--generate-code=arch=compute_{a},code=sm_{a}"));
    }
    let top = archs.last().expect("MICHI_CUDA_ARCH is empty");
    cmd.arg(format!("--generate-code=arch=compute_{top},code=compute_{top}"));
    cmd.arg("src/backend/cuda/kernels.cu").arg("-o").arg(out.join("kernels.fatbin"));
    run(cmd, "src/backend/cuda/kernels.cu");
    let root = env::var("CUDA_PATH").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    println!("cargo:rustc-link-search=native={}/lib64", root);
    println!("cargo:rustc-link-search=native=/usr/lib64");
    println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
    // Last: the stub `libcuda.so` lets the build link without a driver; at
    // run time the driver's `libcuda.so.1` is loaded.
    println!("cargo:rustc-link-search=native={}/lib64/stubs", root);
}

fn main() {
    println!("cargo:rerun-if-changed=src/backend/kernels/common.h");
    println!("cargo:rerun-if-changed=src/backend/hip/kernels.hip");
    println!("cargo:rerun-if-changed=src/backend/cuda/kernels.cu");
    for v in ["MICHI_HIP_ARCH", "HIPCC", "ROCM_PATH", "MICHI_CUDA_ARCH", "NVCC", "CUDA_PATH"] {
        println!("cargo:rerun-if-env-changed={}", v);
    }
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    if env::var_os("CARGO_FEATURE_HIP").is_some() {
        hip(&out);
    }
    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        cuda(&out);
    }
}
