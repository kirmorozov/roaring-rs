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
//! * `aspect` is `and`, `sub`, `intersection_len`, or `or`. The first three are the kernels. **`or`
//!   is a control**: nothing here touches it, so its ratio against any other build has to read
//!   flat. If `or` moves, the run is void - something other than the kernel changed.
//! * `n` is the size of each operand container. 4096 is the array/bitmap threshold; `n=6000`
//!   crosses it into `BitmapStore` and is a second control row, flat by the same argument. The
//!   ragged sizes (37, 131) are in the list rather than trimmed - that is where tail handling pays
//!   or does not, and a table without them is a table where the losses were removed.
//! * `overlap` is the fraction of each side that is shared, and it is exact rather than
//!   approximate: both sides are cut from the *same* shuffle (see [`pair`]), so "5%" is 5% and not
//!   "5% plus whatever two random halves collide on".
//! * `dist` is the value distribution, and it is part of the claim rather than a detail. The
//!   baseline is Lemire's merge (`vector::and_impl`), which runs two data-dependent branches per
//!   chunk pair to decide which index to advance. How well those predict depends on the spread of
//!   the values, not only on the overlap: `spread` is uniform over the u16 domain, where they are
//!   close to coin flips; `blocked` is two contiguous runs, where they go the same way for long
//!   runs. A win that survives `spread` but is visible only in `blocked` is a win over a branch
//!   predictor, not over an algorithm.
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
fn pair(n: usize, overlap: usize) -> (Vec<u32>, Vec<u32>) {
    let universe = 65_536;
    assert!(overlap <= n);
    assert!(2 * n <= universe, "need room for {n} + {n} values");
    // Seeded on `n` alone, so within one table every overlap row shares the same `a`.
    let pool = shuffle(0x9E37_79B9_7F4A_7C15 ^ (n as u64) << 17, 2 * n, universe);
    let mut a: Vec<u32> = pool[..n].to_vec();
    let mut b: Vec<u32> = a[..overlap].to_vec();
    b.extend_from_slice(&pool[n..n + (n - overlap)]);
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(b.len(), n);
    assert_eq!(
        a.iter().filter(|v| b.binary_search(v).is_ok()).count(),
        overlap,
        "asked for overlap {overlap} of {n} and built something else"
    );
    (a, b)
}

/// Two contiguous runs sharing exactly `overlap` values: the distribution where the baseline's
/// chunk-pair comparisons predict well.
fn pair_blocked(n: usize, overlap: usize) -> (Vec<u32>, Vec<u32>) {
    let a: Vec<u32> = (0..n as u32).collect();
    let start = (n - overlap) as u32;
    let b: Vec<u32> = (start..start + n as u32).collect();
    assert_eq!(
        a.iter().filter(|v| b.binary_search(v).is_ok()).count(),
        overlap,
        "asked for overlap {overlap} of {n} and built something else"
    );
    (a, b)
}

fn case(c: &mut Criterion, aspect: &str, n: usize, overlap_pct: usize, dist: &str) {
    let overlap = n * overlap_pct / 100;
    let (a, b) = match dist {
        "spread" => pair(n, overlap),
        "blocked" => pair_blocked(n, overlap),
        other => panic!("no such distribution: {other}"),
    };
    // One container each, so both operands stay `ArrayStore`s and every call reaches
    // `array_store::vector`. Asserted rather than trusted: at n=8 a two-container operand would
    // quietly measure the container merge instead of the kernel.
    let a: RoaringBitmap = a.into_iter().collect();
    let b: RoaringBitmap = b.into_iter().collect();
    assert_eq!(a.len() as usize, n);
    assert_eq!(b.len() as usize, n);

    // The aspect is a criterion *group*, not a prefix of the id. That is not cosmetic: the shared
    // acceptance instrument keys rows on the path components below the results dir, and a flat
    // `and/n=…` id sanitises into ONE directory, so the rows it is asked to compare are invisible
    // to it rather than wrong - an empty table that prints no error, which is the worst way for a
    // check to fail. As a group, the tree is `<leg>/<aspect>/<row>/<baseline>`, which is what the
    // instrument walks, and `--filter '^and/'` selects one aspect's rows.
    let mut group = c.benchmark_group(aspect);
    let id = format!("n={n}/overlap={overlap_pct}pct/dist={dist}");
    match aspect {
        "and" => {
            group.bench_function(&id, |bencher| bencher.iter(|| black_box(&a & &b).len()));
        }
        "sub" => {
            group.bench_function(&id, |bencher| bencher.iter(|| black_box(&a - &b).len()));
        }
        "intersection_len" => {
            group.bench_function(&id, |bencher| bencher.iter(|| a.intersection_len(black_box(&b))));
        }
        // The control. Untouched by the kernels, so a ratio here that is not 1.00 means the two
        // builds differ in something other than the code under test.
        "or" => {
            group.bench_function(&id, |bencher| bencher.iter(|| black_box(&a | &b).len()));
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
}

criterion_group!(benches, container_scale);
criterion_main!(benches);
