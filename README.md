# RoaringBitmap [![github-actions-badge][]][github-actions] [![release-badge][]][cargo] [![docs-badge][]][docs] [![rust-version-badge][]][rust-version]

This is a [Rust][] port of the [Roaring bitmap][] data structure, initially
defined as a [Java library][roaring-java] and described in [_Better bitmap
performance with Roaring bitmaps_][roaring-paper].

## Rust version policy

This crate only supports the current stable version of Rust, patch releases may
use new features at any time.

## Developing

This project uses [Clippy][], [rustfmt][], and denies warnings in CI builds. Available via
`rustup component add clippy rustfmt`.

To ensure your changes will be accepted please check them with:
```
cargo fmt -- --check
cargo clippy --all-targets -- -D warnings
```

In addition, ensure all tests are passing with `cargo test`

### Benchmarking

It is recommended to run the `cargo bench` command.
The [benchmarks directory](./benchmarks) contains a library that is dedicated to benchmarking the 
Roaring library by using a set of [real-world datasets][]. It is also advised to run the benchmarks
on a bare-metal machine, running them on the base branch and then on the contribution PR
branch to better see the changes.

Those benchmarks are designed on top of the Criterion library,
you can read more about it [on the user guide][].

## License

Licensed under either of

 * Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or https://www.apache.org/licenses/LICENSE-2.0)
 * MIT license ([LICENSE-MIT](LICENSE-MIT) or https://opensource.org/licenses/MIT)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you shall be dual licensed as above, without any
additional terms or conditions.

[github-actions-badge]:
https://github.com/RoaringBitmap/roaring-rs/actions/workflows/test.yml/badge.svg
[github-actions]: https://github.com/RoaringBitmap/roaring-rs/actions
[release-badge]: https://img.shields.io/github/release/RoaringBitmap/roaring-rs.svg?style=flat-square
[cargo]: https://crates.io/crates/roaring
[docs-badge]: https://img.shields.io/badge/API-docs-blue.svg?style=flat-square
[docs]: https://docs.rs/roaring
[rust-version-badge]: https://img.shields.io/badge/rust-latest%20stable-blue.svg?style=flat-square
[rust-version]: https://github.com/RoaringBitmap/roaring-rs#rust-version-policy

[Rust]: https://www.rust-lang.org/
[Roaring bitmap]: https://roaringbitmap.org/
[roaring-java]: https://github.com/lemire/RoaringBitmap
[roaring-paper]: https://arxiv.org/pdf/1402.6407v4
[Clippy]: https://github.com/rust-lang/rust-clippy
[rustfmt]: https://github.com/rust-lang/rustfmt

[real-world datasets]: https://github.com/RoaringBitmap/real-roaring-datasets
[on the user guide]: https://bheisler.github.io/criterion.rs/book/user_guide/user_guide.html

## SIMD

Some operations are accelerated with SIMD, implemented with the [fearless_simd] crate. Which level those kernels run
at is decided by the target architecture first and by the `std` feature second:

- On x86 and x86-64 with `std` enabled — the default — the best available instruction set is detected at runtime on
  the first call and cached for the life of the process.
- On any other architecture, and in any build without `std`, the level is fixed at build time by the enabled target
  features (e.g. with `-C target-cpu=native`): for those targets `fearless_simd` returns its ["strongest statically
  supported level"][level-new].

Runtime detection on x86 therefore does not carry over to arm64. With `std` enabled there, the `fearless_simd` level
is still the compile-time one: on aarch64 it is NEON whenever the build has the `neon` target feature — rustc enables
that by default on aarch64 — and the scalar fallback without it. The runtime gate described under Arm64 / SVE2 below
is our own `is_aarch64_feature_detected!("sve2")` check, not `fearless_simd`'s.

[fearless_simd]: https://docs.rs/fearless_simd
[level-new]: https://docs.rs/fearless_simd/latest/fearless_simd/enum.Level.html#method.new

### Arm64 / SVE2

The arm64 machines this work targets are SVE2 parts with a 128-bit vector length: the NVIDIA DGX Spark
and AWS Graviton4 / Graviton5. `fearless_simd` has no SVE backend, so where an SVE2 kernel exists for
an operation it is hand-written and selected at runtime by `std::arch::is_aarch64_feature_detected!("sve2")`.
When that check fails — a Graviton2, or any CPU without SVE2 — the portable NEON and scalar paths run
instead, so nothing here requires SVE. Under `no_std` that macro is not available, so which path is taken
there is fixed at compile time by the enabled target features.

[docs/ARM64.md](./docs/ARM64.md) covers the hardware, the build variants, the SVE-in-stable-Rust traps
and how measurements are taken, and it labels every number with its provenance. Two of its points
belong here because they change how a number should be read. Performance is measured on the DGX Spark
(Cortex-X925, SVE2 at VL=128) and not in CI, and the Graviton4/5 figures are *expected*, not measured —
same ISA tier and vector length, never benchmarked there. And the three flag settings a measurement is
taken at — `-C target-cpu=generic`, `-C target-cpu=native`, and
`-C target-cpu=generic -C target-feature=+sve2` — are a diagnostic axis into what the compiler can
already do, not three results to compare: `generic` is the portable floor, `native` is the ceiling of
LLVM's own work rather than the goal, and `+sve2` exists to exercise SVE2 codegen where no
hand-written kernel is involved.

Correctness on SVE2 is covered on the Spark and, independently, by CI on a Neoverse-N2 runner (also
SVE2 at VL=128). The case no machine we can reach provides — a CPU with no SVE at all — is covered by a
CI step that runs the release suite under qemu with SVE hidden from the guest, under only a `-cpu`
model the step's own probe accepts as SVE-free. What that still does not give you is a machine without
SVE: the qemu run is emulation on a runner that has it, at the job's default flags and default
features. So "the portable path must work everywhere" stays a design rule, held by review and by tests
that compare each kernel against its scalar reference at every length.
