fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        // Use chained fixups for the cdylib so Apple ld64 keeps LINKEDIT string pool
        // 8-byte aligned even when `-undefined dynamic_lookup` is passed.
        println!("cargo:rustc-cdylib-link-arg=-Wl,-fixup_chains");
    }
}
