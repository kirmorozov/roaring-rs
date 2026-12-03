//! Container-scale benchmarks for the array-store kernels.
//!
//! `benches/lib.rs` measures these kernels at the scale of a whole real-world bitmap collection,
//! where one call is one of millions and a ±10% wobble is weather. This file measures them at the
//! size where the kernel itself is the clock: two `ArrayStore`s inside one container, so every
//! call goes through `array_store::vector` and nothing else is on the clock.
//!
//! ```text
//! cargo bench --bench container_scale
//! ```
//!
//! A second `[[bench]]` target next to `lib`, not a replacement for it: `cargo bench -p benchmarks`
//! runs both. What separates them is scale, and the two answer different questions - `lib` asks
//! "is the library faster on real collections", this asks "which kernel is faster".
//!
//! What the identifiers mean, and what to look at:
//!
//! * `aspect` is `and`, `sub`, `intersection_len`, `or`, or `control`. The first three are the
//!   kernels. **`or` is a control**: nothing here touches it, so its ratio against any other build
//!   has to read flat. If `or` moves, the run is void - something other than the kernel changed.
//!   **`control` is a different kind of control**: it runs the operand-drawing loop of [`ProbePairs`]
//!   with the set operation removed, so the cost the drawing loop adds to every row is published
//!   beside the ratios instead of being hidden inside them. See "what the operands are" below.
//! * `n` is the size of each operand container. 4096 is the array/bitmap threshold; `n=6000`
//!   crosses it into `BitmapStore` and is a second control row, flat by the same argument. The
//!   ragged sizes (37, 131) are in the list rather than trimmed - that is where tail handling pays
//!   or does not, and a table without them is a table where the losses were removed.
//! * `overlap` is the fraction of each side that is shared, and it is exact rather than
//!   approximate: both sides are cut from the *same* shuffle (see [`pair`]), so "5%" is 5% and not
//!   "5% plus whatever two random halves collide on". Every pair in a row's pool carries this
//!   assertion, not just the first one.
//! * `dist` is the value distribution, and it is part of the claim rather than a detail. The
//!   baseline is Lemire's merge (`vector::and_impl`), which runs two data-dependent branches per
//!   chunk pair to decide which index to advance. How well those predict depends on the spread of
//!   the values, not only on the overlap: `spread` is uniform over the u16 domain, where they are
//!   close to coin flips; `blocked` is two contiguous runs, where they go the same way for long
//!   runs. A win that survives `spread` but is visible only in `blocked` is a win over a branch
//!   predictor, not over an algorithm.
//! * `pool` is how many distinct operand pairs the row rotates through (see [`ProbePairs`]). It is
//!   in the id rather than in a comment because it bounds what the row can prove: a small pool means
//!   a small set of branch patterns is in play, and at the largest sizes the cache budget, not the
//!   claim, decides it.
//!
//! # What the operands are, and why they are drawn rather than fixed
//!
//! criterion replays the measured closure millions of times. If the closure closes over one
//! `(a, b)` pair, then every one of those replays feeds the baseline the *same* comparisons in the
//! *same* order, and the branch predictor is handed the answer key by the harness: `and_impl`'s two
//! data-dependent compares per chunk pair stop mispredicting, which is precisely the cost the
//! branchless kernels exist to remove. Fixed operands therefore flatter the branchy baseline and
//! **understate** a MATCH+CNTP win, and a flat `or` row does not detect it - a control that is
//! itself insensitive to branches proves only that the instrument sees nothing but the code.
//!
//! So each row builds a pool of distinct operand pairs and a fixed pseudo-random tape of indices
//! into it, and every measured call takes its operands from the next tape entry. Three properties
//! matter, and they are the fleet's rule for benches that probe data:
//!
//! * **Same sequence on both arms.** The pool and the tape are generated from a seed derived only
//!   from `(n, overlap, dist)`, by a deterministic xorshift, before any timing starts. Head and
//!   candidate walk identical indices through identical data, so a difference in the table is a
//!   difference in the code.
//! * **A pool big enough to defeat the predictor, small enough to stay in cache.** The budget is
//!   ~1 MiB of live operands per row, clamped to `[64, 1024]` pairs. At `n=8` that is the full 1024
//!   pairs; at `n=6000` it is 64. Growing the pool without limit would be a different kind of
//!   dishonesty - tens of megabytes of operands turn the row into a memory-latency benchmark and
//!   wash the kernel difference out, which flatters nothing and measures nothing.
//! * **The draw's price is published.** `control` runs the same loop with the set operation removed.
//!   It prices the tape read, the indexed load and the pointer chase; it does not price scanning the
//!   operands, because neither does a `len()` on the result. Read the smallest rows as
//!   `row - control`, not as `row`.
//!
//! Both sides of a comparison must be built with the same flags - on an SVE2 machine that means
//! `-C target-cpu=native` for both - or the measurement compares the flag and not the code.

use core::hint::black_box;
use criterion::{criterion_group, criterion_main, Criterion};
use roaring::RoaringBitmap;

/// Sizes per operand container. Up to and including 4096 each operand stays an `ArrayStore`;
/// 6000 crosses the threshold and is there to be seen doing nothing.
const SIZES: &[usize] = &[8, 16, 37, 64, 131, 512, 1024, 2048, 4096, 6000];

/// The overlap sweep, in percent of each side. 50 is the shape of the table; 5 and 95 bound it,
/// because the cost that bounds the writer kernels - the compress - scales with the output size,
/// which scales with the overlap.
const OVERLAPS: &[usize] = &[5, 50, 95];

/// Live operand bytes per row. The point of a pool is unpredictable branch patterns, not cold
/// operands: ~1 MiB keeps the working set inside the mid-caches of the cores this is measured on,
/// so a row still prices the kernel rather than a memory stall.
const POOL_BYTES: usize = 1 << 20;

/// Smallest pool that still means something. Below this a row would rotate through a handful of
/// branch patterns at the very sizes where the operand scan is long enough to be memorised.
const POOL_MIN: usize = 64;

/// Largest pool worth having. Past 1024 distinct pairs the predictor is already out of reach, and
/// setup time (every pair is a Fisher-Yates cut plus two `RoaringBitmap` builds) grows for nothing.
const POOL_MAX: usize = 1024;

/// Entries in the index tape. A power of two so the wrap is a mask. One entry per measured call for
/// 2^18 calls, far past any branch history, and small enough (1 MiB) that the tape itself streams
/// through cache instead of becoming the thing that is measured.
const TAPE_LEN: usize = 1 << 18;

/// Deterministic on purpose: two builds on two commits must see bit-identical inputs, or a
/// difference in the table is a difference in the data.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 33) as usize % n
    }
}

/// The first `k` positions of a Fisher-Yates shuffle of `[0, universe)`.
fn shuffle(seed: u64, k: usize, universe: usize) -> Vec<u32> {
    assert!(k <= universe);
    let mut rng = Rng(seed);
    let mut pool: Vec<u32> = (0..universe as u32).collect();
    for i in 0..k {
        let j = i + rng.below(pool.len() - i);
        pool.swap(i, j);
    }
    pool
}

/// Two sorted sets of `n` values sharing **exactly** `overlap` of them, cut from one shuffle.
///
/// Both sides come from the same permutation: `a` is its first `n` positions, and the part of `b`
/// that must be new comes from positions past `n`, so disjointness of the new part holds by
/// construction. Taking the two sides from independent shuffles would make the overlap a request
/// rather than a property - at n=4096 two random halves of a 65536 universe share ~250 values on
/// their own, which is 6% of the container, more than the margin several of these rows claim.
fn pair(seed: u64, n: usize, overlap: usize) -> (Vec<u32>, Vec<u32>) {
    let universe = 65_536;
    assert!(overlap <= n);
    assert!(2 * n <= universe, "need room for {n} + {n} values");
    let pool = shuffle(seed, 2 * n, universe);
    let mut a: Vec<u32> = pool[..n].to_vec();
    let mut b: Vec<u32> = a[..overlap].to_vec();
    b.extend_from_slice(&pool[n..n + (n - overlap)]);
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(b.len(), n);
    assert_eq!(
        a.iter().filter(|v| b.binary_search(v).is_ok()).count(),
        overlap,
        "asked for overlap {overlap} of {n} and built something else",
    );
    (a, b)
}

/// Two contiguous runs sharing exactly `overlap` values: the distribution where the baseline's
/// chunk-pair comparisons predict well.
///
/// `offset` slides both runs through the domain. Without it every pair in the row's pool would be
/// the same two runs, and the row would be back to one memorisable branch pattern - which is the
/// failure this whole file exists to avoid, and it would bite hardest exactly here, where the
/// patterns are the most predictable. The distribution stays blocked for any offset: the runs are
/// still contiguous and still share the same count.
fn pair_blocked(n: usize, overlap: usize, offset: u32) -> (Vec<u32>, Vec<u32>) {
    let universe = 65_536u32;
    assert!(overlap <= n);
    assert!(2 * n as u32 <= universe, "need room for {n} + {n} values");
    // a = [offset, offset+n), b = [offset + (n-overlap), offset + (n-overlap) + n)
    let max_off = universe - 2 * n as u32;
    let offset = offset % (max_off + 1);
    let a: Vec<u32> = (offset..offset + n as u32).collect();
    let start = offset + (n - overlap) as u32;
    let b: Vec<u32> = (start..start + n as u32).collect();
    assert_eq!(
        a.iter().filter(|v| b.binary_search(v).is_ok()).count(),
        overlap,
        "asked for overlap {overlap} of {n} and built something else",
    );
    (a, b)
}

/// How many distinct operand pairs a row rotates through, given the size of one pair.
fn pool_len_for(n: usize) -> usize {
    // Both operands, n u16 values each, plus a container's worth of slack for the store's own
    // bookkeeping. Order of magnitude is what the clamp cares about.
    let pair_bytes = 4 * n + 128;
    (POOL_BYTES / pair_bytes).clamp(POOL_MIN, POOL_MAX)
}

/// A row's operands: `pool.len()` distinct `(a, b)` pairs, visited through `TAPE_LEN` fixed
/// pseudo-random indices, one index per measured call.
///
/// This is the reason a row here is not a row that closes over one pair. See the module docs: a
/// fixed pair lets the harness teach the baseline's data-dependent compares, and the branchless
/// kernels pay for it in the table.
struct ProbePairs {
    pool: Vec<(RoaringBitmap, RoaringBitmap)>,
    tape: Vec<u32>,
    cursor: usize,
}

impl ProbePairs {
    fn new(n: usize, overlap: usize, dist: &str) -> Self {
        // Seeded on the row alone - (n, overlap, dist) and nothing else. The aspect is deliberately
        // not part of the seed, so `and`, `sub`, `intersection_len`, `or` and `control` at the same
        // (n, overlap, dist) draw the same operands in the same order. A control row is only a
        // control if it walked the same indices the measured row did.
        let base = 0x9E37_79B9_7F4A_7C15
            ^ (n as u64) << 17
            ^ (overlap as u64) << 41
            ^ (dist.as_bytes()[0] as u64) << 7;
        let pool_len = pool_len_for(n);
        let mut pool = Vec::with_capacity(pool_len);
        for i in 0..pool_len {
            let (a, b) = match dist {
                "spread" => pair(base ^ (i as u64).wrapping_mul(0x517C_C1B7_2722_0A95), n, overlap),
                "blocked" => {
                    let mut rng = Rng(base ^ !(i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    pair_blocked(n, overlap, rng.below(65_536) as u32)
                }
                other => panic!("no such distribution: {other}"),
            };
            let a: RoaringBitmap = a.into_iter().collect();
            let b: RoaringBitmap = b.into_iter().collect();
            // Asserted rather than trusted, and per pair: at n=8 a two-container operand, or a pair
            // whose overlap drifted, would quietly measure the container merge instead of the
            // kernel, and it would do it for one index in a thousand - invisible in a median.
            assert_eq!(a.len() as usize, n);
            assert_eq!(b.len() as usize, n);
            pool.push((a, b));
        }
        let mut rng = Rng(base ^ 0xD1B5_4A32_D192_ED03);
        let tape: Vec<u32> = (0..TAPE_LEN).map(|_| rng.below(pool.len()) as u32).collect();
        assert_eq!(tape.len(), TAPE_LEN);
        assert!(TAPE_LEN.is_power_of_two());
        Self { pool, tape, cursor: 0 }
    }

    fn pool_len(&self) -> usize {
        self.pool.len()
    }

    /// The next pair in the row's fixed sequence. Sequential read of the tape, indexed read of the
    /// pool: what the predictor cannot do is reuse the *branch pattern* of the pair it lands on,
    /// which is the thing that has to be unpredictable for these kernels to be measured honestly.
    #[inline]
    fn next(&mut self) -> (&RoaringBitmap, &RoaringBitmap) {
        let i = self.tape[self.cursor & (TAPE_LEN - 1)] as usize;
        self.cursor = self.cursor.wrapping_add(1);
        let (a, b) = &self.pool[i];
        (a, b)
    }
}

fn case(c: &mut Criterion, aspect: &str, n: usize, overlap_pct: usize, dist: &str) {
    let overlap = n * overlap_pct / 100;
    let mut p = ProbePairs::new(n, overlap, dist);

    // The aspect is a criterion *group*, not a prefix of the id. That is not cosmetic: the shared
    // acceptance instrument keys rows on the path components below the results dir, and a flat
    // `and/n=…` id sanitises into ONE directory, so the rows it is asked to compare are invisible
    // to it rather than wrong - an empty table that prints no error, which is the worst way for a
    // check to fail. As a group, the tree is `<leg>/<aspect>/<row>/<baseline>`, which is what the
    // instrument walks, and `--filter '^and/'` selects one aspect's rows.
    let mut group = c.benchmark_group(aspect);
    let id = format!("n={n}/overlap={overlap_pct}pct/dist={dist}/pool={}", p.pool_len());
    match aspect {
        "and" => {
            group.bench_function(&id, |bencher| {
                bencher.iter(|| {
                    let (a, b) = p.next();
                    black_box(a & b).len()
                })
            });
        }
        "sub" => {
            group.bench_function(&id, |bencher| {
                bencher.iter(|| {
                    let (a, b) = p.next();
                    black_box(a - b).len()
                })
            });
        }
        "intersection_len" => {
            group.bench_function(&id, |bencher| {
                bencher.iter(|| {
                    let (a, b) = p.next();
                    a.intersection_len(black_box(b))
                })
            });
        }
        // The control. Untouched by the kernels, so a ratio here that is not 1.00 means the two
        // builds differ in something other than the code under test.
        "or" => {
            group.bench_function(&id, |bencher| {
                bencher.iter(|| {
                    let (a, b) = p.next();
                    black_box(a | b).len()
                })
            });
        }
        // The other control: the drawing loop, with the operation removed. Its own ratio must be
        // flat, and its absolute time is what the smallest rows have to be read against.
        "control" => {
            group.bench_function(&id, |bencher| {
                bencher.iter(|| {
                    let (a, b) = p.next();
                    // u64 rather than a tuple: `iter` wants a scalar it can keep, and a sum keeps
                    // both operands live without teaching the optimiser to drop one.
                    black_box(a.len()) + black_box(b.len())
                })
            });
        }
        other => panic!("no such aspect: {other}"),
    }
    group.finish();
}

fn container_scale(c: &mut Criterion) {
    for &aspect in &["intersection_len", "and", "sub", "or"] {
        for &n in SIZES {
            for &pct in OVERLAPS {
                case(c, aspect, n, pct, "spread");
            }
        }
    }
    // The same sweep on the distribution the baseline's branches predict well, for the two aspects
    // that pay for them. If a ratio here is flat where the spread rows are not, the ratio belongs
    // to the branch predictor.
    for &aspect in &["intersection_len", "sub"] {
        for &n in SIZES {
            case(c, aspect, n, 50, "blocked");
        }
    }
    // The draw's price, published beside the rows that pay it: same pool budget, same tape, same
    // seeds, set operation removed. Every aspect above draws, so every aspect gets its own control.
    for &n in SIZES {
        for &pct in OVERLAPS {
            case(c, "control", n, pct, "spread");
        }
        case(c, "control", n, 50, "blocked");
    }
}

criterion_group!(benches, container_scale);
criterion_main!(benches);
