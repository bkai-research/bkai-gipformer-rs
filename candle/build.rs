//! Builds the CUDA kernels when feature `cuda` is on; needs `nvcc` in PATH.
fn main() {
    println!("cargo:rerun-if-changed=src/gpu.cu");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let out = std::env::var("OUT_DIR").expect("cargo sets OUT_DIR") + "/gpu.ptx";
    let ok = std::process::Command::new("nvcc")
        .args(["--ptx", "-O3", "--use_fast_math", "src/gpu.cu", "-o", &out])
        .status();
    assert!(ok.expect("cannot run nvcc").success(), "nvcc failed");
}
