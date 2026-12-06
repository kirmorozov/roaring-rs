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
//! That sentence needs one qualification, and `POOL_BUDGET` is what keeps it true. A single container is
//! cache-resident, but a pairwise group rotates through *many* operand pairs so that its branches stay
//! data-dependent (see `PairSeq`), and unbounded rotation at `len = 4096` is a 12 MB working set - a
//! memory-system benchmark with a subset test painted on it. The pool is therefore sized from its own
//! footprint, and `array_subset_pool` measures the ladder that choice rests on rather than asserting it.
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

/// Upper bound on how many distinct operand pairs a pairwise group rotates through.
///
/// It is an upper bound and not the value, because "as many distinct operands as possible" is the wrong
/// target once the pool outgrows the cache. A 1024-pair pool at `len = 4096` is ~12 MB of containers, and
/// then the row stops measuring the branch predictor and starts measuring DRAM: rotated `half_true/4096`
/// measured 19.2 us against 1.6 us for the same walk on one pair, while `array_pair_control/draw/4096` -
/// the same pool advance with the operation removed - costs 3.7 ns. 9.4 ns per merge step is a cold cache,
/// not a mispredict. So the pool is sized from the pool's own footprint (`POOL_BUDGET`), which keeps this
/// file's opening claim - a container here is cache-resident by construction, so a difference is
/// instructions per element and not memory bandwidth - true of the *operands* and not just of one container.
const PAIR_POOL: usize = 1024;

/// How much container data a pairwise group is allowed to cycle through, in bytes. Sized to stay inside the
/// Spark's per-core L2 (and inside a typical Graviton's), so every draw hits something the previous draw
/// warmed. The full `PAIR_POOL` needs a pair to fit `512 KiB / 1024 = 512` bytes - two array containers of
/// at most ~128 elements each - so the budget binds well before `len` reaches 512: roughly 256 distinct
/// pairs at `len = 512`, 128 at 1024, and the `MIN_PAIRS` floor of 64 from ~2048 up (the arithmetic is
/// `POOL_BUDGET / serialized pair footprint` floored to a power of two - `pairs_for`). Groups whose pair
/// has a fixed long side are bound from their first row: every `array_skewed_search/4096_vs/*` row rotates
/// 64 pairs because the 4096 side alone is ~8 KiB serialized. That depth is a property each row must state
/// when it is read, because depth bounds what a row can prove about a predictor.
const POOL_BUDGET: usize = 512 * 1024;

/// Never rotate through fewer than this many pairs, however big they are. Sixty-four is the floor because
/// the point of rotation is to defeat a branch predictor, and a pool small enough to be memorized is not a
/// fix - it is a smaller fixed vector. `array_subset_pool` measures where that line actually is.
const MIN_PAIRS: usize = 64;

/// How many pairs each ladder arm rotates through. `1` is the fixed-operand control (what this file did
/// before rotation existed), and the ladder exists so "64 is enough to defeat the predictor, the rest of
/// the gap was cache" is a row in a table instead of a sentence in a comment.
const POOL_LADDER: [usize; 4] = [1, 16, 64, 1024];

/// Two array containers whose *relationship* (subset / disjoint / overlapping) is what a group measures.
struct Pair {
    a: RoaringBitmap,
    b: RoaringBitmap,
}

/// A pool of distinct operand pairs, drawn in an order the branch predictor cannot learn.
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
    /// Builds the pool outside any timed region, sized by its own footprint. `build` is called once per
    /// pair with a seeded `Rng`, so the pool is reproducible from the seed alone and identical on both arms.
    fn new(len: usize, seed: u64, build: impl Fn(usize, &mut Rng) -> Pair) -> Self {
        // The size comes from a real pair's real storage, not from a guess about the shape: `sample` can
        // produce run containers as easily as array ones, and a hardcoded bytes-per-element would quietly
        // let the pool grow past the budget for the shapes it did not think about.
        let probe = build(len, &mut Rng(seed | 1));
        let bytes = probe.a.serialized_size() + probe.b.serialized_size();
        Self::with_pool(len, seed, pairs_for(bytes), build)
    }

    /// The ladder's entry point: exactly `pool` pairs, whatever the budget says. Only the instrument group
    /// uses this - a real group that pinned its own pool size would be re-introducing the defect `new` fixes.
    fn with_pool(
        len: usize,
        seed: u64,
        pool: usize,
        build: impl Fn(usize, &mut Rng) -> Pair,
    ) -> Self {
        assert!(
            pool.is_power_of_two(),
            "pool {pool} must be a power of two: the draw masks, it does not divide"
        );
        let mut rng = Rng(seed | 1);
        let pairs: Vec<Pair> = (0..pool).map(|_| build(len, &mut rng)).collect();
        assert_eq!(pairs.len(), pool);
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
        f(&self.pairs[(x as usize) & (self.pairs.len() - 1)])
    }
}

/// How many pairs fit the residency budget, rounded down to a power of two and floored at `MIN_PAIRS`.
fn pairs_for(pair_bytes: usize) -> usize {
    let want = (POOL_BUDGET / pair_bytes.max(1)).clamp(MIN_PAIRS, PAIR_POOL);
    // Floor to a power of two, not ceiling: the draw masks, it does not divide. `next_power_of_two()/2`
    // halves the exact powers of two on the way (`128 -> 64`), which is how a "smart" sizing rule silently
    // cuts every pool in half; the identity case has to be spelled out.
    let floor = if want.is_power_of_two() { want } else { want.next_power_of_two() / 2 };
    // ...and then lift back off the floor. Both clamps are deliberate, and both are the kind of clamp that
    // turns a residency rule into a fixed vector if someone gets it the wrong way round.
    floor.max(MIN_PAIRS)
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

/// `b` is a fixed 4096-element container and `a` is `len` random elements of it.
///
/// [`pair_overlap_ratio`]'s shape with the long side long enough that the whole sweep stays on one side of
/// `is_skewed`: at 4096 the ratio test (`min * 64 < max`) holds for every `len` below 64, so a length in
/// [`skewed_search`] is a point on the search path rather than an accident of the ratio.
fn pair_overlap_4096(len: usize, rng: &mut Rng) -> Pair {
    let all = values(4096);
    Pair { a: bitmap(&sample(&all, len, rng)), b: bitmap(&all) }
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

/// Lengths that exist only to place the scan/search crossing, and nothing else.
///
/// **These lengths are not the ones this group shipped with.** It used to be `[160, 192, 224, 256, 320,
/// 384, 448]`, chosen because round 1 read the crossing as sitting in `(128, 512]`: `array_contains`
/// scanned 4x better than "the search" at 128 and 2.5x worse at 512. Both arms of that reading were
/// measured against this module's hand-written branchless search, which round 6 then showed was 3.1x-4.0x
/// slower than the standard library's at every length above the scan threshold (module docs in
/// `array_store/search.rs`, with the table). A crossing measured against a kernel that should not have
/// been in the comparison is that kernel's crossing, not the policy's. With the tier removed, the scan
/// beats core's search at 8..31 and loses by 1.43x at 128, so the real crossing is inside `(32, 128]` and
/// the old ladder was seven points on the far side of a cliff it was built to find. Straddling `(128, 512]`
/// now measures two lengths of core's search against each other, which is nothing.
///
/// So the seven points sit between the last length the scan is read ahead and the first it is read behind,
/// at spacing fine enough to place the top of the window (`LINEAR_SEARCH_MAX`: the round-7 pair reads 4 %
/// ahead at 48 and 1.5 % behind at 56, which is not separated from this instrument's floor, so the constant
/// stays at 32 until a repeated pair says otherwise) and, once `rank`'s own poles are re-run,
/// `RANK_LINEAR_MAX` inside `(31, 64)`. 31, 64 and 128 come from `SIZES`, so the full curve the two poles
/// read is 31, 36, 40, 48, 56, 64, 72, 88, 104, 128.
///
/// **And three points at the other end of the window.** A scan loses at both ends - the round-7 `lin` poles
/// read it 1.77x slower than core's search at len 1, 1.28x at 2 and 1.09x at 3, and ahead from 7 - so
/// [`LINEAR_SEARCH_MIN`] and [`RANK_LINEAR_MIN`] need a crossing too, and `SIZES` jumps 3 -> 7 with nothing
/// between. 4, 5 and 6 are the gap. They are cheap (three lengths x three shapes) and they are the only
/// thing that can tell a floor of 4 from a floor of 7 rather than letting one be guessed.
///
/// Why a group of its own instead of more entries in `SIZES`: cost is not free. `SIZES` multiplies across
/// every group, including the acceptance rows, so buying ten points on one curve would make every future
/// leg most again longer. As a group they cost their own ids and nothing else, they are filterable apart
/// (`array_threshold` is not a substring of any other group, and no other group's filter matches them),
/// and they stay out of the acceptance set.
const THRESHOLD_SIZES: [usize; 10] = [4, 5, 6, 36, 40, 48, 56, 72, 88, 104];

/// The threshold curve itself: `contains` and `rank` at lengths where scan and search are close.
///
/// Read it as pairs of legs, not one: `lin0` (contains never scans) against `linhuge` (contains always
/// scans), and `rank0` against `rankhuge`, each pair at the same lengths. Where a pair's ratio crosses 1.0
/// is the length at which the two policies trade places, and that length is what `LINEAR_SEARCH_MAX` /
/// `RANK_LINEAR_MAX` should encode. Comparing either leg to the committed configuration would not work: at
/// these lengths the committed constant *is* one of the two policies, so one side of that comparison is a
/// no-op row. The two pairs are separate legs rather than one `scan0`/`scanhuge` pair because the constants
/// are separate decisions, and round 6 showed they land in different places.
///
/// Shapes are the same three the real groups use - a present key, an absent key, and `rank` - because the
/// absent case is the one that walks the whole container before it can answer, and that is where a scan's
/// cost per element is charged in full.
fn threshold_curve(c: &mut Criterion) {
    // Same guard as the pool ladder: a leg that measures a curve whose shape builders drifted would place a
    // threshold from numbers nothing validates. Cheap here (a handful of asserts) and it runs before sampling.
    check_pool_policy();
    let mut group = c.benchmark_group("array_threshold");
    for &len in &THRESHOLD_SIZES {
        group.bench_function(BenchmarkId::new("contains_present", len), |b| {
            let bitmap = spread(len);
            let mut seq = ProbeSeq::new(present_keys(len), 0x7E40_0000 ^ (len as u64) << 32);
            b.iter(|| black_box(seq.probe_each(|k| bitmap.contains(k))))
        });

        group.bench_function(BenchmarkId::new("contains_absent", len), |b| {
            let bitmap = spread(len);
            let mut seq = ProbeSeq::new(absent_keys(len), 0x0E74_0000 ^ (len as u64) << 32);
            b.iter(|| black_box(seq.probe_each(|k| bitmap.contains(k))))
        });

        group.bench_function(BenchmarkId::new("rank", len), |b| {
            let bitmap = spread(len);
            let mut seq = ProbeSeq::new(present_keys(len), 0x4A17_0000 ^ (len as u64) << 32);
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
/// The same shape as `array_is_subset/half_true`, replayed at four pool sizes.
///
/// This group exists because a claim about the harness has to be a row, not a caption. Rotation was added
/// because criterion replays a closure millions of times and one fixed pair makes every branch of a merge
/// walk perfectly predictable, which flatters the branchy baseline. That is true as far as it goes, and the
/// first version of this file overstated what it justified: with 1024 pairs at `len = 4096` the rotated row
/// measured 19.2 us against 1.6 us for the same walk on one pair, while the pool advance on its own
/// (`array_pair_control/draw/4096`) costs 3.7 ns. The extra 12x was the pool - ~12 MB of containers, so every
/// iteration walked a cold slice - and a row dominated by cache misses can move a *crossing*, which is what
/// this campaign is for.
///
/// So the ladder measures the two effects separately. `n1` is the fixed-operand control, built by the **same
/// builder** as the rotated rows and drawn from the same seed: the only difference between `half_true_n1` and
/// the real group is how many distinct pairs it cycles through. If `n16`, `n64` and `n1024` agree inside their
/// spreads while `n1` differs, the predictor needed 64 and the rest was memory - which is what `pairs_for`
/// assumes. If instead `n1024` keeps getting slower, rotation itself is costing residency and the budget has
/// to come down, not my estimate of what the predictor needs.
///
/// Group names deliberately do not extend `array_is_subset`, and `array_subset_fixed` is not a prefix of it
/// either: a leg filtered to the real groups measures the real groups and leaves the instrument behind.
fn subset_pool(c: &mut Criterion) {
    check_pool_policy();
    let mut group = c.benchmark_group("array_subset_pool");
    for &n in &POOL_LADDER {
        for &len in &SIZES {
            // Seed differs per (shape, len, pool) but is a literal, so both arms of every comparison build the
            // identical pool. The pool size here is *declared*, not policy-derived: the ladder's whole point is
            // to hold pool size as the one independent variable.
            let seed = 0x5AB1_0000 ^ (len as u64) << 32 ^ (n as u64) << 48;
            let mut seq = PairSeq::with_pool(len, seed, n, pair_subset_half);
            group.bench_function(BenchmarkId::new(format!("half_true_n{n}"), len), |b| {
                b.iter(|| black_box(seq.for_each(|p| p.a.is_subset(&p.b))))
            });
        }
    }
    group.finish();

    // The early-exit shape's fixed control, at the lengths where the exit has somewhere to land. This shape
    // does not need the full ladder: its rotated-vs-fixed gap is about where in the walk the broken element
    // sits (an average of half the walk versus a fixed walk to the end), which is the effect rotation was
    // added for and which 64 pairs already average out. The even-merge walk above is where residency bites.
    let mut group = c.benchmark_group("array_subset_fixed");
    for &len in SIZES.iter().filter(|&&l| l >= 64) {
        let mut seq =
            PairSeq::with_pool(len, 0x77C0_0000 ^ (len as u64) << 32, 1, pair_subset_false);
        group.bench_function(BenchmarkId::new("same_false_n1", len), |b| {
            b.iter(|| black_box(seq.for_each(|p| p.a.is_subset(&p.b))))
        });
    }
    group.finish();
}

/// The `intersection_len/half` shape at four pool sizes: the residency question for the merge that counts
/// rather than exits.
///
/// `array_subset_pool` answers this for `is_subset`; it does not answer it here, and the two shapes fail
/// differently - `is_subset` can stop early on a mismatch, `intersection_len` cannot, so the counting walk
/// touches every element of both containers. This group exists because one row of an early screening series
/// (round 1, per-leg box dirs) reported `half/4096` at 2.044x - a loss - against a patch that won everywhere
/// else in the group, and the two explanations for that (working-set residency vs a code path the patch changes)
/// had opposite consequences for whether the kernel ships at all.
///
/// The ladder answered it, and the answer is residency, confined to the arm the committed policy never enters.
/// At `len=4096` the four arms read 1.008 / 1.001 / 1.001 / **1.877** (`intpool-{head,opt}-r5`, opt/head): flat
/// at the fixed-operand, 16-pair and policy arms, and 1.877x only at the unbounded 1024-pair arm, which is 16 MB
/// of distinct operand pairs. `pairs_for()` sizes the shipped pool from the pool's own footprint (`POOL_BUDGET`
/// 512 KiB, floored at `MIN_PAIRS`), so at this length the policy rotates 64 pairs ~ 1 MB - the arm that reads
/// 1.001. Head slows in the 16 MB arm too (1181 to 2571 ns) but the patch slows more (1190 to 4826), which is
/// what it looks like when instruction count stops being the variable.
///
/// And the 2.044x did not survive being measured again: the same id on the same two trees reads **1.002** here
/// (head 1208.9 ns, opt 1211.2 ns), while head's own number in the suspect reading was 1.83x its value in this
/// one. That leg carried `load=3.36` against its partner's 2.53, so what was being measured was the box. The
/// lesson this group encodes is the one at the top of this file, now with a row behind it: past a certain
/// footprint a ratio is bandwidth, and a pool that large is a probe of the harness rather than a configuration
/// anyone ships.
fn intersection_pool(c: &mut Criterion) {
    check_pool_policy();
    let mut group = c.benchmark_group("array_intersection_pool");
    for &n in &POOL_LADDER {
        for &len in &[512usize, 2048, 4096] {
            // Declared, not policy-derived: the ladder holds pool size as the one independent variable, and a
            // seed that is a literal so both arms build the identical pool.
            let seed = 0x1E75_0000 ^ (len as u64) << 32 ^ (n as u64) << 48;
            let mut seq = PairSeq::with_pool(len, seed, n, pair_overlap_half);
            group.bench_function(BenchmarkId::new(format!("half_n{n}"), len), |b| {
                b.iter(|| black_box(seq.for_each(|p| p.a.intersection_len(&p.b))))
            });
        }
    }
    group.finish();
}

/// The pool policy is arithmetic, so it is tested as arithmetic. `cargo test -p benchmarks --benches` is a CI
/// line, which is what makes this a gate rather than a comment: a pool that quietly halved, or that grew past
/// the budget for a shape this file did not think about, fails a build instead of moving a ratio by 12x.
#[test]
fn pool_policy_stays_inside_its_budget_and_stays_maskable() {
    check_pool_policy();
}

/// The checks, in a function the benches call too. A `#[test]` in a `harness = false` bench target is not
/// run by `cargo test --benches` (cargo builds the target and lets its own `main` answer for it), so the
/// gate that actually protects a leg is the one that runs while the groups are being built: a pool policy
/// that has drifted panics before the first sample is taken, which costs a build and not a 20-minute leg
/// whose rows all measure the wrong working set.
fn check_pool_policy() {
    // Exact powers of two must survive: `next_power_of_two()/2` on its own turns 128 into 64, and nothing
    // else in the file would ever notice.
    assert_eq!(pairs_for(POOL_BUDGET / 128), 128);
    assert_eq!(pairs_for(POOL_BUDGET / 256), 256);
    // A big pair (the 4096-element subset shape is ~12 KB) lands on the floor, not on 32.
    assert_eq!(pairs_for(12 * 1024), MIN_PAIRS);
    // A tiny pair clamps to the ceiling.
    assert_eq!(pairs_for(4), PAIR_POOL);
    for n in [MIN_PAIRS, 128, 256, PAIR_POOL] {
        assert_eq!(pairs_for(POOL_BUDGET / n), n, "exact sizes must round-trip");
    }
    // And the two ends of the clamp, spelled out: `pairs_for` has a floor, so it can never return 1 - the
    // fixed-operand control gets its single pair from `PairSeq::with_pool`, which declares the size instead
    // of asking the policy for it. Conflating the two is how a control silently becomes a rotated row.
    assert_eq!(pairs_for(POOL_BUDGET), MIN_PAIRS);
    assert_eq!(pairs_for(1), PAIR_POOL);
    // The invariants every consumer assumes: power of two (the draw masks), and inside the budget.
    for bytes in [1usize, 7, 512, 4096, 12 * 1024, 64 * 1024, 1 << 20] {
        let p = pairs_for(bytes);
        assert!(p.is_power_of_two(), "pairs_for({bytes}) = {p} is not maskable");
        assert!(
            (MIN_PAIRS..=PAIR_POOL).contains(&p),
            "pairs_for({bytes}) = {p} escapes its bounds"
        );
        assert!(
            p * bytes <= POOL_BUDGET || p == MIN_PAIRS,
            "pairs_for({bytes}) = {p} breaks the residency budget without hitting the floor"
        );
    }
    for n in POOL_LADDER {
        assert!(n.is_power_of_two() && n <= PAIR_POOL, "ladder arm {n} is not a legal pool size");
    }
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

/// The `lower_bounds` probe: a short container drawn out of one fixed 4096-element container.
///
/// Every other group that reaches `scalar::and_skewed` does so incidentally. `array_intersect_ratio` fixes
/// the long side at 1024, so its ratio crosses `is_skewed`'s 64 boundary at `len` 16 and only its four
/// shortest rows are searches at all; `array_intersection_skewed` fixes the *short* side at 8 elements, so
/// it is two four-key calls per operation at three lengths and nothing else. Neither can say whether
/// interleaving four searches beats asking [`core`] four times as the number of interleaved lanes grows,
/// which is the claim this group's namesake kernel makes.
///
/// So `len` is the number of lanes under test: `scalar::and_skewed` chunks the short side into groups of
/// four, and `search::lower_bounds` runs once per group - `len`/4 calls, each with `min(len, 4)` lanes live.
/// 4, 8, 16, 24, 32 and 48 are all skewed (48 * 64 = 3072 < 4096) and cover 1 to 12 groups.
///
/// **64 and 96 are in the list on purpose and they are not searches.** `64 * 64 = 4096` is not *less than*
/// 4096, so those two rows take `vector::and` - same machine code whichever way the constant points. They
/// are the pair's identical-code control at the same builder, the same pool and the same sizes as the test
/// rows, next to the draw floors in `array_control` and `array_pair_control`; `tmp/pole-ctl.py` reads them
/// that way. A control that shares the shape of the thing it prices is worth more than one borrowed from a
/// different group.
fn skewed_search(c: &mut Criterion) {
    let mut group = c.benchmark_group("array_skewed_search");
    for &small_len in &[4usize, 8, 16, 24, 32, 48, 64, 96] {
        let mut seq =
            PairSeq::new(small_len, 0x5A0E_0000 ^ (small_len as u64) << 32, pair_overlap_4096);
        group.bench_function(BenchmarkId::new("4096_vs", small_len), |b| {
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
    threshold_curve,
    select,
    is_subset,
    subset_pool,
    is_disjoint,
    intersection_len,
    intersection_pool,
    intersect_ratio,
    skewed_search,
    pair_control,
    from_lsb0_bytes,
    next_many,
    iter_for_each,
);
criterion_main!(benches);
