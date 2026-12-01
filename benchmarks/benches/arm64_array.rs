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

/// How many distinct operand pairs a pairwise group rotates through. The same size as `PROBE_POOL` on
/// purpose: a pool small enough to be memorized is not a fix, it is a smaller fixed vector, and criterion
/// replays the closure millions of times.
const PAIR_POOL: usize = 1024;

/// Two array containers whose *relationship* (subset / disjoint / overlapping) is what a group measures.
struct Pair {
    a: RoaringBitmap,
    b: RoaringBitmap,
}

/// A pool of `PAIR_POOL` distinct operand pairs, drawn in an order the branch predictor cannot learn.
///
/// The pairwise groups need this for the same reason `ProbeSeq` exists, and for one extra reason that
/// matters more here. `is_subset`, `is_disjoint` and `intersection_len` are merge walks whose branches are
/// functions of the data - which side is smaller at each step, and for the early-exit shapes, how far the
/// walk runs before it can answer. Criterion replaying *one* fixed pair makes every one of those branches
/// perfectly predictable after the first pass, which flatters exactly the branchy baseline the kernels are
/// compared against. For a ship/no-ship verdict that bias is disclosable ("the win is a lower bound"). For
/// this campaign it is not, because the job is choosing `LINEAR_SEARCH_MAX` / `RANK_LINEAR_MAX` /
/// `BRANCHLESS_SEARCH_MAX` / `GALLOP_THRESHOLD`: a bias that shifts a ratio also moves the *crossing*, and a
/// crossing moved by the harness ships the wrong constant.
///
/// What rotation deliberately does not change is the shape. Every pair in a pool has the same cardinalities
/// and the same relationship as the pair it replaces - `a` is still a subset of `b`, still `len/2` of `b`'s
/// values, still 8 elements in a 4096 container - so a group still measures the same kind of workload.
/// Rotation changes which elements, not which workload.
///
/// The sequence is identical on both arms: the seeds are literals in this file, and the campaign runner
/// copies this file byte-for-byte onto both trees, so head and opt draw the same pairs in the same order.
/// Two arms drawing different work would be two experiments, not a comparison.
struct PairSeq {
    pairs: Box<[Pair]>,
    state: u64,
}

impl PairSeq {
    /// Builds the pool outside any timed region. `build` is called once per pair with a seeded `Rng`, so
    /// the pool is reproducible from the seed alone and identical on both arms.
    fn new(len: usize, seed: u64, build: impl Fn(usize, &mut Rng) -> Pair) -> Self {
        let mut rng = Rng(seed | 1);
        let pairs: Vec<Pair> = (0..PAIR_POOL).map(|_| build(len, &mut rng)).collect();
        assert_eq!(pairs.len(), PAIR_POOL);
        Self { pairs: pairs.into_boxed_slice(), state: seed.rotate_left(32) | 1 }
    }

    /// The pairwise loop shared by every two-container group, and by the control row that prices it.
    /// Exactly one operation per iteration, as the fixed-operand version did: a rotated row and a static
    /// row have to differ in the rotation and nothing else, or the comparison proves nothing.
    fn for_each<O>(&mut self, mut f: impl FnMut(&Pair) -> O) -> O {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        // Masked, not `%`, for the same reason as `ProbeSeq::next_key`: the draw must not cost more than
        // the operation it is feeding.
        f(&self.pairs[(x as usize) & (PAIR_POOL - 1)])
    }
}

/// `k` of `all`, drawn without replacement, returned sorted (an array container needs its input sorted to
/// stay an array container). Partial Fisher-Yates: only the first `k` slots are touched.
fn sample(all: &[u16], k: usize, rng: &mut Rng) -> Vec<u16> {
    let k = k.min(all.len());
    let mut picks = all.to_vec();
    for i in 0..k {
        let j = i + rng.below(all.len() - i);
        picks.swap(i, j);
    }
    picks.truncate(k);
    picks.sort_unstable();
    picks
}

/// Fisher-Yates, for the shapes that need a partition rather than a subset.
fn shuffle<T>(v: &mut [T], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        let j = rng.below(i + 1);
        v.swap(i, j);
    }
}

/// `a` is a random half of `b`: the even merge, where both cursors advance and the answer is true.
fn pair_subset_half(len: usize, rng: &mut Rng) -> Pair {
    let all = values(len);
    Pair { a: bitmap(&sample(&all, len / 2, rng)), b: bitmap(&all) }
}

/// `a` is `b` with one value nudged into a gap, so the answer is false. Where the nudge lands is part of
/// what rotates: the old fixed pair always nudged the *last* element, which pinned the early exit at the
/// end of the walk - the single most memorizable branch in the file. With the position drawn per pair, the
/// walk's length is data again, and across the pool it averages out to the middle.
///
/// `+ 1` cannot collide: `values` leaves a gap of at least 16 at every length benched here.
fn pair_subset_false(len: usize, rng: &mut Rng) -> Pair {
    let all = values(len);
    let mut a = all.clone();
    let i = rng.below(a.len());
    a[i] = a[i].checked_add(1).expect("spread leaves room at the top");
    Pair { a: bitmap(&a), b: bitmap(&all) }
}

/// `a` is 8 random elements of `b`: the skewed shape, where galloping or binary search should beat merging.
fn pair_subset_skewed(len: usize, rng: &mut Rng) -> Pair {
    let all = values(len);
    Pair { a: bitmap(&sample(&all, 8, rng)), b: bitmap(&all) }
}

/// A random partition into two equal halves: disjoint by construction, and `a` and `b` are each other's
/// complement, which is the `is_disjoint` true case at the same cardinality as the fixed version.
fn pair_disjoint_true(len: usize, rng: &mut Rng) -> Pair {
    let mut shuffled = values(len);
    shuffle(&mut shuffled, rng);
    let mid = shuffled.len() / 2;
    Pair { a: bitmap(&shuffled[..mid]), b: bitmap(&shuffled[mid..]) }
}

/// The same container on both sides, so the first comparison intersects: the `is_disjoint` false case.
fn pair_disjoint_false(len: usize, rng: &mut Rng) -> Pair {
    let all = values(len);
    let a = bitmap(&sample(&all, len / 2, rng));
    Pair { a: a.clone(), b: a }
}

/// `a` is a random half of `b`: `intersection_len` where the answer is `len/2`.
fn pair_overlap_half(len: usize, rng: &mut Rng) -> Pair {
    let all = values(len);
    Pair { a: bitmap(&sample(&all, len / 2, rng)), b: bitmap(&all) }
}

/// `b` is a fixed 1024-element container and `a` is `len` random elements of it: the ratio sweep, where
/// `intersect` is supposed to hand off from the vectorized merge to the skewed binary search.
fn pair_overlap_ratio(len: usize, rng: &mut Rng) -> Pair {
    let all = values(1024);
    Pair { a: bitmap(&sample(&all, len, rng)), b: bitmap(&all) }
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
        let mut seq = PairSeq::new(len, 0x5AB1_0000 ^ (len as u64) << 32, pair_subset_half);
        group.bench_function(BenchmarkId::new("half_true", len), |b| {
            b.iter(|| black_box(seq.for_each(|p| p.a.is_subset(&p.b))))
        });

        let mut seq = PairSeq::new(len, 0x77C0_0000 ^ (len as u64) << 32, pair_subset_false);
        group.bench_function(BenchmarkId::new("same_false", len), |b| {
            b.iter(|| black_box(seq.for_each(|p| p.a.is_subset(&p.b))))
        });
    }
    group.finish();

    // Skewed: a tiny subset searched in a large container, where galloping beats merging. Separate group
    // name rather than a third shape inside `array_is_subset`, because the lengths it exists at are the
    // `len >= 64` ones and a shape that only exists for some ids makes a per-length table read as gaps.
    let mut group = c.benchmark_group("array_subset_skewed");
    for &len in SIZES.iter().filter(|&&l| l >= 64) {
        let mut seq = PairSeq::new(len, 0x1357_0000 ^ (len as u64) << 32, pair_subset_skewed);
        group.bench_function(BenchmarkId::new("true", len), |b| {
            b.iter(|| black_box(seq.for_each(|p| p.a.is_subset(&p.b))))
        });
    }
    group.finish();
}

/// The same three shapes as `array_is_subset` / `array_subset_skewed`, with **one fixed pair replayed**
/// instead of a rotating pool - kept deliberately, not left over from before rotation.
///
/// This is the measurement that turns "replaying one pair flatters the branchy baseline" from a claim into a
/// number. Diff these rows against the rotated ones and you have, in nanoseconds per iteration, what the
/// predictor was worth to the branchy code: the rotated row is the honest one, and the gap between them is
/// the size of the bias the harness used to schedule out. Group name deliberately does not extend
/// `array_is_subset`, so a leg filtered to `array_is_subset` measures the real groups and leaves these.
fn subset_static(c: &mut Criterion) {
    let mut group = c.benchmark_group("array_subset_static");
    for &len in &SIZES {
        let all = values(len);
        let half = bitmap(all.iter().step_by(2));
        let whole = spread(len);
        group.bench_function(BenchmarkId::new("half_true", len), |b| {
            b.iter(|| black_box(half.is_subset(&whole)))
        });

        let mut broken = all.clone();
        let last = broken.len() - 1;
        broken[last] = broken[last].checked_add(1).expect("spread leaves room at the top");
        let broken = bitmap(&broken);
        if broken.len() == len as u64 {
            group.bench_function(BenchmarkId::new("same_false", len), |b| {
                b.iter(|| black_box(broken.is_subset(&whole)))
            });
        }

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
        let mut seq = PairSeq::new(len, 0xD150_0000 ^ (len as u64) << 32, pair_disjoint_true);
        group.bench_function(BenchmarkId::new("true", len), |b| {
            b.iter(|| black_box(seq.for_each(|p| p.a.is_disjoint(&p.b))))
        });
        let mut seq = PairSeq::new(len, 0xD15F_0000 ^ (len as u64) << 32, pair_disjoint_false);
        group.bench_function(BenchmarkId::new("false", len), |b| {
            b.iter(|| black_box(seq.for_each(|p| p.a.is_disjoint(&p.b))))
        });
    }
    group.finish();
}

fn intersection_len(c: &mut Criterion) {
    let mut group = c.benchmark_group("array_intersection_len");
    for &len in &SIZES {
        let mut seq = PairSeq::new(len, 0x1E75_0000 ^ (len as u64) << 32, pair_overlap_half);
        group.bench_function(BenchmarkId::new("half", len), |b| {
            b.iter(|| black_box(seq.for_each(|p| p.a.intersection_len(&p.b))))
        });
    }
    group.finish();

    // Skewed enough that `intersect` should pick the binary-search path over the merge.
    let mut group = c.benchmark_group("array_intersection_skewed");
    for &len in SIZES.iter().filter(|&&l| l >= 64) {
        let mut seq = PairSeq::new(len, 0x53E0_0000 ^ (len as u64) << 32, pair_subset_skewed);
        group.bench_function(BenchmarkId::new("half", len), |b| {
            b.iter(|| black_box(seq.for_each(|p| p.a.intersection_len(&p.b))))
        });
    }
    group.finish();
}

fn intersect_ratio(c: &mut Criterion) {
    // Where `intersect` should hand off from the vectorized merge to the skewed binary search. `b` is a
    // fixed 1024-element container and `a` shrinks, so the length ratio crosses the skewed threshold (64)
    // from both sides: below it the merge should win, above it the search should.
    let mut group = c.benchmark_group("array_intersect_ratio");
    for &small_len in &[2usize, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256] {
        let mut seq =
            PairSeq::new(small_len, 0xD410_0000 ^ (small_len as u64) << 32, pair_overlap_ratio);
        // ratio 1024/small_len, i.e. 512 down to 4
        group.bench_function(BenchmarkId::new("1024_vs", small_len), |b| {
            b.iter(|| black_box(seq.for_each(|p| p.a.intersection_len(&p.b))))
        });
    }
    group.finish();
}

/// The floor for every pairwise row: the identical pool-advance loop with the container operation removed.
///
/// A rotated row pays for the xorshift, the masked index and the load of a pair's two `RoaringBitmap`s; a
/// `is_subset` row is only a measurement of the subset walk if it costs meaningfully more than this, and at
/// the small end of the sweep it may not. Same argument as `array_control/probes`, for the other kind of
/// group. The pool is built from the subset-half builder because that is the shape whose rows these price.
fn pair_control(c: &mut Criterion) {
    let mut group = c.benchmark_group("array_pair_control");
    for &len in &SIZES {
        let mut seq = PairSeq::new(len, 0xC0DE_0000 ^ (len as u64) << 32, pair_subset_half);
        group.bench_function(BenchmarkId::new("draw", len), |b| {
            b.iter(|| {
                seq.for_each(|p| {
                    // The two container references are consumed, so the draw cannot be optimized away into
                    // "load two pointers and throw them out" - it has to fetch what a real row would fetch.
                    black_box(p.a.len() != 0 && p.b.len() != 0)
                })
            })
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
    subset_static,
    is_disjoint,
    intersection_len,
    intersect_ratio,
    pair_control,
    from_lsb0_bytes,
    next_many,
    iter_for_each,
);
criterion_main!(benches);
