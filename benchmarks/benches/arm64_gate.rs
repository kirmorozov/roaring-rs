//! A deliberate id collision, kept in the tree so the table loader is checked before it is trusted.
//!
//! Two benchmark groups, one shared `BenchmarkId`. criterion sanitises `bench_function("dup/1")` into a
//! single directory per group, so the two rows land at
//! `<home>/gate_a/dup_1/<leg>/estimates.json` and `<home>/gate_b/dup_1/<leg>/estimates.json` - the shortest
//! legal layout, and the one a loader that walks parents rather than the full id either collapses to one row
//! or drops entirely. (Note the flattening: `dup/1` becomes `dup_1` on disk, so a guard that greps for the
//! spelling it typed will report "no rows" against a working loader. The gate discovers the paths instead of
//! asserting a shape.)
//!
//! So: run this (`tmp/gate-ids.sh`), and refuse to measure anything else until the tool reports **2** ids
//! for it. A guard that has never been seen to pass is not a guard, and a loader whose collision behaviour
//! is argued rather than observed is a table where one measurement silently stands in for two.
//!
//! Measured, not assumed: on the current loader (`table.py e9ce315a…`) this pair **does** come out as two
//! rows, `gate_a/dup_1` and `gate_b/dup_1`, and their workloads measure 3.99x apart against a designed 4x.
//! So this file is regression protection, not a bug report about today's tool - which is the right kind of
//! thing for a guard in a tree to be.
//!
//! ## Why the two workloads are written this way
//!
//! They must differ by a known factor - the gate's whole point is that a pair collapsed into one row is
//! *visible*, and a ratio of 1.000 is not. The first version was `(0..256).sum::<u16>()` against
//! `(0..1024).sum::<u16>()`, which reads as a 4x pair and is nothing of the sort: the ranges are
//! compile-time constants, so LLVM folded both to a literal and the two "workloads" measured about
//! 0 ns each. `black_box` on the bound and on the accumulator is what makes the loop actually run.
//!
//! The bound is `black_box` rather than a literal so the trip count is not known when the loop is
//! compiled, and the sum is `black_box`ed at the end so the loop cannot be deleted as dead code. The
//! factor is then the ratio of two trip counts, which is exact enough (measured separation is asserted
//! by `tmp/gate-ids.sh`, not assumed from this comment).
//!
//! `black_box` comes from `std::hint`, as it does in `lib.rs`, not from `criterion` (whose re-export is
//! deprecated). It does mean this file inherits `lib.rs`'s known `incompatible_msrv` complaints - the
//! benchmarks crate declares `rust-version = 1.65` and `std::hint::black_box` stabilised in 1.66 - which is
//! upstream's own state (67 such complaints on `lib.rs`) and CI does not clippy this crate. Consistency with
//! the file this one copies beat a locally cleaner lint.
//!
//! This file measures nothing about roaring. Its cost is one extra bench target that only builds when
//! `RIG_BENCH=arm64_gate` asks for it.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};

/// Work proportional to `n`: a real dependency chain the optimizer has to keep.
#[inline(never)]
fn work(n: u64) -> u64 {
    let mut acc: u64 = black_box(0x9e37_79b9_7f4a_7c15);
    for i in 0..black_box(n) {
        // xorshift keeps a loop-carried dependency, so this cannot be reduced to a closed form even
        // with the trip count known.
        acc ^= acc << 13;
        acc ^= acc >> 7;
        acc ^= acc << 17;
        acc = acc.wrapping_add(black_box(i));
    }
    acc
}

const SHORT: u64 = 4_000;
const LONG: u64 = SHORT * 4;

fn collide(c: &mut Criterion) {
    // Same id, 4x the work. If the loader keeps one row per id, one of these two numbers disappears and
    // the table says 4x apart when the truth is that it only ever saw one of them.
    let mut a = c.benchmark_group("gate_a");
    a.bench_function("dup/1", |b| b.iter(|| work(black_box(SHORT))));
    a.finish();

    let mut b = c.benchmark_group("gate_b");
    b.bench_function("dup/1", |b| b.iter(|| work(black_box(LONG))));
    b.finish();
}

criterion_group!(benches, collide);
criterion_main!(benches);
