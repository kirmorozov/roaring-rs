//! Container-scale benchmarks for the `ArrayStore` search paths.
//!
//! The `lib.rs` benches run against the real datasets, where a `contains` lands on whatever
//! container the data happens to produce - often a one-element array, where a binary search has
//! nothing to beat. These benches synthesize the curve instead: one array container, cardinality
//! from a few lanes up to `ARRAY_LIMIT`, and the search-dominated operations
//! (`contains`, `rank`, `select`, `is_subset`, `is_disjoint`, `intersection_len`, the
//! bitmap->array expansion and `next_many`) measured as a function of that cardinality.
//!
//! They are the instrument for kernel decisions on arm64: at that size a container is L1/L2
//! resident by construction (4096 u16 = 8 KiB), so a difference here is instructions per element,
//! not memory bandwidth.
//!
//! Run through the Spark rig with:
//!   spark-bench.sh <worktree> native arm64_array

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use roaring::RoaringBitmap;

/// Cardinalities to sweep. Deliberately ragged around the vector lengths (8, 16) and around the
/// power-of-two boundaries: `whilelt` tails and scalar remainders only show up at those sizes.
const SIZES: [usize; 14] = [1, 2, 3, 7, 8, 9, 15, 16, 31, 64, 128, 512, 2048, 4096];

/// Probes per iteration, so one measurement averages over many distinct search paths instead of
/// hitting the same branch outcome 100 times in a row.
const PROBES: usize = 64;

/// Distinct keys each probe group draws from - a power of two so the draw is a mask.
const PROBE_POOL: usize = 1024;

/// Deterministic PRNG so every variant of every run probes the same keys.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// A probe sequence whose *order* the branch predictor cannot learn.
///
/// Criterion replays the same closure millions of times, so iterating a fixed 64-key array in a
/// fixed order turns every compare inside `binary_search` into a perfectly predictable branch after
/// the first pass. That is not hypothetical: with the fixed order this file measured its own
/// branchless search kernels as 1.09x-1.30x *slower* than upstream at 7 of 14 sizes, because the one
/// cost a branchless search removes - mispredicts - had been scheduled out of the measurement by the
/// benchmark harness rather than by the code. Drawing each key from a larger pool through a xorshift
/// keeps data-dependent branches data-dependent, which is the case both implementations have to
/// survive in production.
///
/// The draw itself costs something, so `array_control` runs the identical drawing loop with the
/// container lookup removed: those rows say what the harness costs, and no row elsewhere here should
/// be read as a kernel cost without subtracting them.
struct ProbeSeq {
    pool: Box<[u32]>,
    state: u64,
}

impl ProbeSeq {
    fn new(pool: Vec<u32>, seed: u64) -> Self {
        assert_eq!(pool.len(), PROBE_POOL);
        Self { pool: pool.into_boxed_slice(), state: seed | 1 }
    }

    /// Next key, in an order that cannot be memorized. The pool is `PROBE_POOL` long, a power of two.
    #[inline(always)]
    fn next_key(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        // Masked, not `%`: the draw must not cost more than the lookup it is feeding.
        self.pool[(x as usize) & (PROBE_POOL - 1)]
    }

    /// The probe loop shared by every group that measures a single-value lookup, and by the control.
    /// `f` is the thing under measurement; `black_box` on the key keeps the compare live.
    fn probe_each(&mut self, f: impl FnMut(u32) -> bool) -> u64 {
        let mut acc = 0u64;
        let mut f = f;
        for _ in 0..PROBES {
            let k = self.next_key();
            acc += u64::from(f(black_box(k)));
        }
        acc
    }
}

/// A single array container holding `len` values spread evenly over `0..65535`.
fn spread(len: usize) -> RoaringBitmap {
    bitmap(&values(len))
}

/// Builds a bitmap from in-container values. `RoaringBitmap` only implements `FromIterator<u32>`,
/// so everything here that builds a container from `values`' `u16` goes through this.
fn bitmap<'a>(values: impl IntoIterator<Item = &'a u16>) -> RoaringBitmap {
    values.into_iter().map(|&v| u32::from(v)).collect()
}

/// `len` distinct values spread evenly over `0..=u16::MAX`. The stride is at least 16 at every
/// length benched here, so a neighbouring value is always a valid in-container miss.
fn values(len: usize) -> Vec<u16> {
    let step = (u16::MAX as usize + 1) / len;
    (0..len).map(|i| (i * step) as u16).collect()
}

/// Probe keys that are in the container.
fn present_keys(len: usize) -> Vec<u32> {
    let v = values(len);
    let mut rng = Rng(0x5EED_1234_ABCD_0001 | (len as u64) << 32);
    (0..PROBE_POOL).map(|_| u32::from(v[rng.below(len)])).collect()
}

/// Probe keys that are definitely not in the container: one past a value. The spread leaves a gap
/// of at least 15 between consecutive values at every length benched here, so `v[i] + 1` is a miss
/// that still lands in the same container.
fn absent_keys(len: usize) -> Vec<u32> {
    let v = values(len);
    let mut rng = Rng(0x1234_5678_9ABC_DEF0 | (len as u64) << 32);
    (0..PROBE_POOL).map(|_| u32::from(v[rng.below(len)]) + 1).collect()
}

fn control(c: &mut Criterion) {
    // The instrument's own floor: the identical drawing loop with the container lookup taken out.
    // A `contains` row is only a measurement of the search if it costs meaningfully more than this;
    // where the two agree, the benchmark is measuring its own loop and no kernel change can show up.
    // It also bounds what `select` costs, since that is an indexed load with no search in it.
    let mut group = c.benchmark_group("array_control");
    for &len in &SIZES {
        group.bench_function(BenchmarkId::new("probes", len), |b| {
            // Built here, before `b.iter`, so setup is not timed and nothing has to be moved out of
            // a closure capture.
            let mut seq = ProbeSeq::new(present_keys(len), 0xC0FFEE ^ (len as u64) << 32);
            b.iter(|| black_box(seq.probe_each(|k| k != u32::MAX)))
        });
    }
    group.finish();
}

fn contains(c: &mut Criterion) {
    let mut group = c.benchmark_group("array_contains");
    for &len in &SIZES {
        group.bench_function(BenchmarkId::new("present", len), |b| {
            let bitmap = spread(len);
            let mut seq = ProbeSeq::new(present_keys(len), 0xA5A5_0000 ^ (len as u64) << 32);
            b.iter(|| black_box(seq.probe_each(|k| bitmap.contains(k))))
        });

        group.bench_function(BenchmarkId::new("absent", len), |b| {
            let bitmap = spread(len);
            let mut seq = ProbeSeq::new(absent_keys(len), 0x5A5A_0000 ^ (len as u64) << 32);
            b.iter(|| black_box(seq.probe_each(|k| bitmap.contains(k))))
        });
    }
    group.finish();
}

fn rank(c: &mut Criterion) {
    let mut group = c.benchmark_group("array_rank");
    for &len in &SIZES {
        group.bench_function(BenchmarkId::new("rank", len), |b| {
            let bitmap = spread(len);
            let mut seq = ProbeSeq::new(present_keys(len), 0x0BAD_0000 ^ (len as u64) << 32);
            b.iter(|| {
                let mut acc = 0u64;
                for _ in 0..PROBES {
                    let k = seq.next_key();
                    acc += bitmap.rank(black_box(k));
                }
                black_box(acc)
            })
        });
    }
    group.finish();
}

fn select(c: &mut Criterion) {
    // Control: `select` in an array container is an indexed load, so it bounds what a pure
    // container-level walk costs with no search inside it.
    let mut group = c.benchmark_group("array_select");
    for &len in &SIZES {
        let bitmap = spread(len);
        let mut rng = Rng(0xACE1_0000_0000_0000 | len as u64);
        let ns: Vec<u32> = (0..PROBES).map(|_| rng.below(len) as u32).collect();
        group.bench_function(BenchmarkId::new("select", len), |b| {
            b.iter(|| {
                let mut acc = 0u64;
                for &n in ns.iter() {
                    acc += u64::from(bitmap.select(black_box(n)).is_some());
                }
                black_box(acc)
            })
        });
    }
    group.finish();
}

fn is_subset(c: &mut Criterion) {
    let mut group = c.benchmark_group("array_is_subset");
    for &len in &SIZES {
        let all = values(len);
        // half of the container: every other value, so the answer is true and the merge is even
        let half = bitmap(all.iter().step_by(2));
        let whole = spread(len);
        group.bench_function(BenchmarkId::new("half_true", len), |b| {
            b.iter(|| black_box(half.is_subset(&whole)))
        });

        // same length, one value moved into a gap: the answer is false, and how fast that is
        // found is the whole point of the early exit
        let mut broken = all.clone();
        let last = broken.len() - 1;
        // `+ 1` lands in the gap after the last value: the spread leaves at least 15 free slots
        // between values at every length benched here, so it is not in `whole`.
        broken[last] = broken[last].checked_add(1).expect("spread leaves room at the top");
        let broken = bitmap(&broken);
        if broken.len() == len as u64 {
            // Only when the move did not collide with an existing value
            group.bench_function(BenchmarkId::new("same_false", len), |b| {
                b.iter(|| black_box(broken.is_subset(&whole)))
            });
        }

        // skewed: a tiny subset searched in a large container, where galloping beats merging
        if len >= 64 {
            let small = bitmap(all.iter().step_by(len / 8).take(8));
            group.bench_function(BenchmarkId::new("skewed_true", len), |b| {
                b.iter(|| black_box(small.is_subset(&whole)))
            });
        }
    }
    group.finish();
}

fn is_disjoint(c: &mut Criterion) {
    let mut group = c.benchmark_group("array_is_disjoint");
    for &len in &SIZES {
        let all = values(len);
        let even = bitmap(all.iter().step_by(2));
        let odd = bitmap(all.iter().skip(1).step_by(2));
        group.bench_function(BenchmarkId::new("true", len), |b| {
            b.iter(|| black_box(even.is_disjoint(&odd)))
        });
        group.bench_function(BenchmarkId::new("false", len), |b| {
            // same values, so the first comparison already intersects
            b.iter(|| black_box(even.is_disjoint(&even)))
        });
    }
    group.finish();
}

fn intersection_len(c: &mut Criterion) {
    let mut group = c.benchmark_group("array_intersection_len");
    for &len in &SIZES {
        let all = values(len);
        let even = bitmap(all.iter().step_by(2));
        let whole = spread(len);
        group.bench_function(BenchmarkId::new("half", len), |b| {
            b.iter(|| black_box(even.intersection_len(&whole)))
        });
        if len >= 64 {
            // Skewed enough that `intersect` should pick the binary-search path over the merge
            let small = bitmap(all.iter().step_by(len / 8).take(8));
            group.bench_function(BenchmarkId::new("skewed", len), |b| {
                b.iter(|| black_box(small.intersection_len(&whole)))
            });
        }
    }
    group.finish();
}

fn intersect_ratio(c: &mut Criterion) {
    // Where `intersect` should hand off from the vectorized merge to the skewed binary search.
    // `large` is fixed and `small` shrinks, so the length ratio crosses `SKEWED_THRESHOLD` (64)
    // from both sides: below the threshold the merge should win, above it the search should.
    let mut group = c.benchmark_group("array_intersect_ratio");
    let all = values(1024);
    let large = bitmap(&all);
    for &small_len in &[2usize, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256] {
        let step = 1024 / small_len;
        let small = bitmap(all.iter().step_by(step).take(small_len));
        // ratio 1024/small_len, i.e. 512 down to 4
        group.bench_function(BenchmarkId::new("1024_vs", small_len), |b| {
            b.iter(|| black_box(small.intersection_len(&large)))
        });
    }
    group.finish();
}

fn from_lsb0_bytes(c: &mut Criterion) {
    // Expands a bitmap into an *array* container: the ctz loop in `ArrayStore::from_lsb0_bytes`,
    // which is the arm64 version of the x86 PDEXT trick.
    let mut group = c.benchmark_group("array_from_lsb0_bytes");
    for &set in &[8usize, 64, 512, 2048, 4096] {
        // evenly spread bits inside one container
        let mut bytes = vec![0u8; 8192];
        let step = (8192 * 8) / set;
        for i in 0..set {
            let bit = i * step;
            bytes[bit / 8] |= 1 << (bit % 8);
        }
        group.bench_function(BenchmarkId::new("one_container", set), |b| {
            b.iter(|| black_box(RoaringBitmap::from_lsb0_bytes(black_box(0), black_box(&bytes))))
        });
    }
    group.finish();
}

fn next_many(c: &mut Criterion) {
    let mut group = c.benchmark_group("array_next_many");
    for &len in &SIZES {
        let bitmap = spread(len);
        let mut buf = vec![0u32; 256];
        group.bench_function(BenchmarkId::new("iter", len), |b| {
            b.iter(|| {
                let mut iter = bitmap.iter();
                let mut acc = 0u64;
                loop {
                    let n = iter.next_many(&mut buf).len();
                    if n == 0 {
                        break;
                    }
                    acc += u64::from(buf[n - 1]);
                }
                black_box(acc)
            })
        });
    }
    group.finish();
}

fn iter_for_each(c: &mut Criterion) {
    // The plain `for x in bitmap` path over an array container, which is what `next_many`'s
    // scalar loop is compared against.
    let mut group = c.benchmark_group("array_iter");
    for &len in &SIZES {
        let bitmap = spread(len);
        group.bench_function(BenchmarkId::new("for_each", len), |b| {
            b.iter(|| {
                let mut acc = 0u64;
                for x in bitmap.iter() {
                    acc += u64::from(black_box(x));
                }
                black_box(acc)
            })
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    control,
    contains,
    rank,
    select,
    is_subset,
    is_disjoint,
    intersection_len,
    intersect_ratio,
    from_lsb0_bytes,
    next_many,
    iter_for_each,
);
criterion_main!(benches);
