//! A deliberate id collision, kept in the tree so the table loader is checked before it is trusted.
//!
//! Two benchmark groups, one shared `BenchmarkId`. criterion sanitises `bench_function("dup/1")` into a
//! single directory per group, so the two rows land at
//! `<home>/gate_a/dup/1/.../estimates.json` and `<home>/gate_b/dup/1/.../estimates.json` - the shortest
//! legal layout, and the one a loader that walks parents rather than the full id either collapses to one
//! row or drops entirely. `table.py` printed *zero rows with exit 0* on exactly this shape once already.
//!
//! So: run this, and refuse to measure anything else until the tool reports **2** ids for it. A guard
//! that has never been seen to pass is not a guard, and a loader whose collision behaviour is argued
//! rather than observed is how a 64.7x "win" turned out to be two different ids colliding.
//!
//! This file measures nothing about roaring. Its cost is one extra bench target that only builds when
//! `RIG_BENCH=arm64_gate` asks for it.

use criterion::{criterion_group, criterion_main, Criterion};

fn collide(c: &mut Criterion) {
    // Deliberately different work under the same id, so a loader that keeps only one of the two cannot
    // hide it behind a ratio of 1.0: the two rows differ by ~4x and a collapsed pair is obvious.
    let mut a = c.benchmark_group("gate_a");
    a.bench_function("dup/1", |b| b.iter(|| (0..256u64).sum::<u64>()));
    a.finish();

    let mut b = c.benchmark_group("gate_b");
    b.bench_function("dup/1", |b| b.iter(|| (0..1024u64).sum::<u64>()));
    b.finish();
}

criterion_group!(benches, collide);
criterion_main!(benches);
