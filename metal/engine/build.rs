fn main() {
    println!("cargo:rerun-if-changed=src/signpost.c");
    cc::Build::new()
        .file("src/signpost.c")
        .flag("-O2")
        .compile("warpspec_signpost");
}
