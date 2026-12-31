fn main() {
    println!("cargo:rustc-check-cfg=cfg(nirs4all_archive_v2_source_consumer)");
    println!("cargo:rerun-if-env-changed=DEP_N4M_LINKAGE");
    println!("cargo:rerun-if-env-changed=DEP_N4M_RUNTIME_RPATH");

    // The dataset dispatcher can exhaust the default 1 MiB MSVC main stack
    // even in release mode. Reserve 8 MiB for the standalone CLI and its worker.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bin=nirs4all-core-archive=/STACK:8388608");
    }

    // n4m (`links = "n4m"`) publishes its linkage and, when N4M_RUNTIME_RPATH is
    // set for the build, the directory the executables must search for libn4m.
    // Its own link argument reaches only n4m's targets, so this package repeats
    // it for its tests, binaries and examples. Nothing is recorded in a
    // `methods-dynamic` build or when N4M_RUNTIME_RPATH is unset (the loader then
    // follows the platform's usual policy, e.g. LD_LIBRARY_PATH).
    if std::env::var("DEP_N4M_LINKAGE").as_deref() != Ok("linked") {
        return;
    }
    let Ok(rpath) = std::env::var("DEP_N4M_RUNTIME_RPATH") else {
        return;
    };
    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") | Ok("macos") => println!("cargo:rustc-link-arg=-Wl,-rpath,{rpath}"),
        _ => println!(
            "cargo:warning=N4M_RUNTIME_RPATH is not applied on this target; make libn4m \
             discoverable through the platform's dynamic-loader policy"
        ),
    }
}
