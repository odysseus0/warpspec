# Machine

Recorded 2026-12-02 by the launcher, before Phase 0.

- MacBook Pro, Mac16,5: Apple M4 Max, 16 CPU cores (12 performance, 4 efficiency), 40-core GPU.
- Memory: 128 GB unified (`hasUnifiedMemory` true).
- Metal: GPU families Apple7, Apple8, Apple9 supported; Apple10 not. Metal 3 and Metal 4 families supported.
  `maxBufferLength` 86.6 GB; `recommendedMaxWorkingSetSize` 115.4 GB.
- macOS 27.2.1 (26B131); Xcode 27.2 (27B52) at /Applications/Xcode.app.
- **Offline Metal compiler: missing.** `xcrun -sdk macosx metal -v` fails: "missing Metal Toolchain;
  use: xcodebuild -downloadComponent MetalToolchain". Runtime compilation from source
  (`MTLDevice.makeLibrary(source:)`) does not need it.
- Rust: cargo 1.93.0, rustc 1.93.0 (stable default); toolchains also installed: nightly, 1.88, 1.95.0, 1.97.1.
  The repo has no rust-toolchain file.
- Java: OpenJDK 22.0.1 (Temurin) at /usr/bin/java.
- TLC: no `tools/tla2tools.jar` in the checkout and none found on the machine; the committed TLC
  logs under `results/` are the reference (`xtask/src/tlc.rs` expects `tools/tla2tools.jar`).
- Power: on AC; `pmset -g therm` reports no thermal or performance warning.
- Disk: about 719 GB free on the data volume. The checkout is at ~/.cache/warpspec-metal (not iCloud-synced).
