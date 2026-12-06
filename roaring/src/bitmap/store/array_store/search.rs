//! Branchless search over the sorted `u16` array behind `ArrayStore`.
//!
//! # Why these are written by hand
//!
//! `ArrayStore`'s operations are search-dominated: `contains` and `rank` are one search each,
//! `is_subset`/`is_disjoint` walk two sorted arrays, and the skewed intersection binary searches a
//! large array for four elements of a small one at a time. Written with `core`'s `binary_search`
//! and `partition_point`, every level of those searches is a *three-way comparison feeding an
//! unpredictable branch*: `core` compares, jumps on equality, and picks a half to continue with.
//! Probes against a container are effectively random relative to its contents, so those branches
//! mispredict often, and a mispredict costs far more than the compare-and-select that
//! the data-dependent arithmetic compiles to.
//!
//! So every search here is written as data-dependent arithmetic - `base += (array[mid] < key) *
//! half` - which LLVM turns into a `csel`, and the only branches left are the loop count (a
//! compile-time-bounded trip, predictable) and the early exit of the subset/disjoint tests (not
//! taken in the common case). That is a *portable* restructuring: it pays at `-C
//! target-cpu=generic` as much as at `native`, which is the point - it does not need a target
//! feature to work.
//!
//! # The vector-length question
//!
//! At the lengths an array container actually holds (up to `ARRAY_LIMIT`, so at most 8 KiB of
//! L1-resident `u16`s) a linear scan can be competitive with a binary search: the scan is a chain of
//! independent compares, while a binary search pays one *dependent* load per level. Which one wins is
//! a crossover, not a style choice, so three shapes exist here and the constants say where the
//! measured crossings are: a scan below `LINEAR_SEARCH_MAX`/`RANK_LINEAR_MAX`, the branchless search
//! up to `BRANCHLESS_SEARCH_MAX`, and the standard library's branchy search above it.
//!
//! "Can be" is load-bearing. The first version of this module wrote the scan as an ordinary Rust loop
//! and claimed in this comment that it was a chain of vector compares. Nobody had checked, and the
//! symptom was that `rank` at 64 elements measured 2.7x *slower* than the six-level binary search it
//! was meant to replace. Checking meant counting: the library's assembly went from 75 `pcmpeqw` and 30
//! `popcnt` to 85 and 40 when the two scan kernels were rewritten against `fearless_simd`, ten of each
//! for the two kernels across the levels x86 instantiates. The loop had been compiling to a scalar
//! compare-and-branch per element, exactly the thing the comment claimed it was not. Writing it against
//! `fearless_simd`, the way `super::vector` does, is the version whose vector claim is in the object
//! file rather than in prose.
//!
//! The vector kernels here are NEON/AdvSIMD at a fixed 128 bits, not SVE. `fearless_simd` 1.3.0 has
//! no SVE backend at all: its `aarch64` module exports only `Neon` (`fearless_simd-1.3.0/src/lib.rs`
//! 256-259), and `Level::new()` on any non-x86 target returns `Level::baseline()` under the crate's own
//! comment "targets other than x86 do not perform any runtime detection" (465-469). On aarch64
//! `baseline()` is `Neon` when the target has `neon` and `Fallback` when it does not (688-694), so the
//! vector-versus-scalar choice is made at COMPILE time from target features and the CPU is never
//! probed. That is exactly what makes a SIGILL impossible: a target without `neon` compiles the
//! `Fallback` implementation of the same traits, which is plain Rust. It also fixes the width —
//! `u16x8`, eight `u16` per register — which is why the tails below overlap by eight lanes and the
//! chunk loop steps by eight. (x86 is the one arch `fearless_simd` really does detect at runtime.)

use fearless_simd::prelude::*;
use fearless_simd::{dispatch, u16x8, Level};
use fearless_simd_macros::simd;

/// The SIMD level to scan at, chosen the way `super::vector` chooses it.
///
/// On x86 `fearless_simd` detects the level at runtime and caches it. On aarch64 there is nothing to
/// detect: `Level::new()` returns `Level::baseline()`, and on that arch `baseline()` is decided by the
/// target's own `neon` feature (module docs, with the crate's lines). `no_std` cannot detect anything
/// either, so it asks for `baseline()` directly and gets precisely what its target features promise.
/// Either way the scalar path stays correct, because the fallback level implements the same traits in
/// plain Rust — a build without vector support runs that, rather than faulting.
#[inline]
fn level() -> Level {
    #[cfg(feature = "std")]
    return Level::new();
    #[cfg(not(feature = "std"))]
    return Level::baseline();
}

/// Elements at or below this length: `contains` scans the array with independent compares instead
/// of binary searching it. Measured on the DGX Spark (see the commit that set it); at these lengths
/// the scan is a couple of vector compares with no dependency chain, while a binary search pays one
/// dependent load per level.
///
/// Setting it to 0 forces the binary search everywhere, which is what the crossover measurement
/// does to get the other curve.
const LINEAR_SEARCH_MAX: usize = 32;

/// Like [`LINEAR_SEARCH_MAX`], for `rank`, which counts rather than finds: a scan there is a
/// compare-and-accumulate over the whole array, so it stays ahead of a binary search to a slightly
/// larger length.
const RANK_LINEAR_MAX: usize = 64;

/// Elements at or below this length: `contains` and `rank` use this module's branchless binary
/// search; above it they defer to the standard library's.
///
/// This is not a style preference, it is a measured shape. A branchless search replaces "predict the
/// next compare and run its load early" with "wait for the previous load, then compute the next
/// address", so it costs one L1 latency per level *whether or not* the predictor would have guessed
/// right. `slice::binary_search` keeps the branches, and where the predictor can learn the key stream
/// the loads pipeline: at len 4096 that difference measured 898 ns vs 2845 ns per 64 probes on x86 at a
/// screening budget, and the same shape showed up in a Spark leg. Neither number is an acceptance
/// claim; the sweep legs are what settle where the line is. The branchless form is still the right one below this
/// length because there the mispredicts, not the latency chain, dominate - but "still" needs to be
/// re-measured, which is what setting this to 0 or to a huge value does in the crossover campaign.
///
/// `is_subset`'s skip path keeps using the branchless kernels unconditionally: there the search runs
/// once per element of the short side, so its cost is buried in the merge and the shapes below do not
/// apply to it.
const BRANCHLESS_SEARCH_MAX: usize = 128;

/// If one side is more than this many times longer than the other, `is_subset`/`is_disjoint` binary
/// search the short side's elements in the long one (skipping along it) instead of merging through
/// both: merging costs `|lhs| + |rhs|` steps, searching costs `|lhs| * log(|rhs|)`.
///
/// Same ratio convention as [`super::SKEWED_THRESHOLD`], which picks the same strategy for
/// intersection.
const GALLOP_THRESHOLD: usize = 64;

/// The first index of `array` whose value is >= `key`, searching a non-empty slice.
///
/// Branchless: the only loop branch is the trip count, and the comparison feeds arithmetic rather
/// than a jump.
#[inline(always)]
fn lower_bound_nonempty(array: &[u16], key: u16) -> usize {
    debug_assert!(!array.is_empty());
    let mut base = 0usize;
    let mut size = array.len();
    while size > 1 {
        let half = size / 2;
        // SAFETY: `size > 1` implies `half = size / 2 < size`, and the invariant `base + size <=
        // array.len()` (below) gives `base + half < array.len()`.
        let mid = unsafe { *array.get_unchecked(base + half) };
        // Both halves of the comparison are branchless: `base` advances by `half` or by nothing.
        base += (mid < key) as usize * half;
        size -= half;
    }
    // Invariant, maintained by both updates: every element before `base` is < `key`, and every
    // element at or after `base + size` is >= `key`. At the exit `size == 1`, so the boundary is at
    // `base` or `base + 1`, which is what the final comparison decides. It also bounds `base` by
    // `base + size - 1 == array.len() - 1`, so the load below is in bounds.
    // SAFETY: `base < array.len()` by the bound above.
    let last = unsafe { *array.get_unchecked(base) };
    base + (last < key) as usize
}

/// The first index of `array` whose value is > `key`, searching a non-empty slice.
#[inline(always)]
fn upper_bound_nonempty(array: &[u16], key: u16) -> usize {
    debug_assert!(!array.is_empty());
    let mut base = 0usize;
    let mut size = array.len();
    while size > 1 {
        let half = size / 2;
        // SAFETY: as in `lower_bound_nonempty`, `half < size` and `base + size <= array.len()`.
        let mid = unsafe { *array.get_unchecked(base + half) };
        base += (mid <= key) as usize * half;
        size -= half;
    }
    // SAFETY: as in `lower_bound_nonempty`, `base < array.len()`.
    let last = unsafe { *array.get_unchecked(base) };
    base + (last <= key) as usize
}

/// The first index of `array` whose value is >= `key`, or `array.len()`.
#[inline]
pub(crate) fn lower_bound(array: &[u16], key: u16) -> usize {
    if array.is_empty() {
        0
    } else {
        lower_bound_nonempty(array, key)
    }
}

/// The number of elements of `array` that are <= `key`, i.e. the first index whose value is >
/// `key`.
#[inline]
pub(crate) fn upper_bound(array: &[u16], key: u16) -> usize {
    if array.is_empty() {
        0
    } else {
        upper_bound_nonempty(array, key)
    }
}

/// The same boundary as [`lower_bound`], from the standard library's branchy search.
///
/// `Err(i)` is the insertion point, which is exactly the first index whose value is >= `key`, so both
/// arms of the match are the same value.
#[inline]
fn lower_bound_std(array: &[u16], key: u16) -> usize {
    match array.binary_search(&key) {
        Ok(i) | Err(i) => i,
    }
}

/// The same boundary as [`upper_bound`], from the standard library's branchy search.
///
/// A container holds no duplicates, so the first index above `key` is the insertion point plus one
/// when `key` is present.
#[inline]
fn upper_bound_std(array: &[u16], key: u16) -> usize {
    let index = lower_bound_std(array, key);
    index + usize::from(array.get(index) == Some(&key))
}

/// The first index of `array` whose value is >= `key`, by whichever search shape [`BRANCHLESS_SEARCH_MAX`]
/// says is cheaper at this length. This, not [`lower_bound`], is what the container call sites use.
#[inline]
pub(crate) fn search_lower(array: &[u16], key: u16) -> usize {
    if array.len() <= BRANCHLESS_SEARCH_MAX {
        lower_bound(array, key)
    } else {
        lower_bound_std(array, key)
    }
}

/// As [`search_lower`], for the exclusive boundary.
#[inline]
pub(crate) fn search_upper(array: &[u16], key: u16) -> usize {
    if array.len() <= BRANCHLESS_SEARCH_MAX {
        upper_bound(array, key)
    } else {
        upper_bound_std(array, key)
    }
}

/// Whether `key` occurs in `array`, by scanning.
///
/// Dispatched like the rest of this module's vector code: one `Level` lookup, then the generic body
/// compiled for that level's target features. See [`any_eq_impl`] for why the loop is written as lane
/// compares feeding an accumulator rather than as a Rust-level `||`, and [`any_eq_scalar`] for why the
/// lookup is skipped entirely below one vector.
#[inline]
pub(crate) fn any_eq(array: &[u16], key: u16) -> bool {
    if array.len() < 8 {
        return any_eq_scalar(array, key);
    }
    dispatch!(level(), simd => any_eq_impl(simd, array, key))
}

/// Whether `key` occurs in `array`, scanning eight elements at a time. Caller guarantees `len >= 8`.
///
/// `|` rather than `||`: every comparison is independent, so this is eight lane compares and one test
/// per iteration instead of a chain of conditional branches.
///
/// This used to be a plain `for &value in array { found |= value == key }`, which looked like the
/// vectorized scan this comment described and was not one: the scan kernels contributed no `pcmpeqw`
/// and no `popcnt` to the library until they were written against `fearless_simd` (see the module doc
/// for the counting). A comment claiming "the scan is a couple of vector compares" is not evidence that
/// it is one.
///
/// # The test on `found` comes last, and that is a measured decision
///
/// Until now this loop accumulated the chunks and then did `if found != 0 { return true }` before the
/// tail, on the reasoning that returning as early as possible is what `|`-instead-of-`||` is for. It is
/// not: `|` removed the branch *inside* the loop and left a branch *after* it, and the branch after is
/// the one whose outcome depends on the key. The bench caught it by comparing two shapes of the same
/// kernel over the same 1024-key pool:
///
/// ```text
///   array_contains/present/15   427.0 ns      array_contains/absent/15   145.4 ns
///   array_contains/present/31   318.3 ns      array_contains/absent/31   183.6 ns
///   array_contains/present/16   153.1 ns      array_contains/absent/16   153.1 ns
/// ```
///
/// (one leg of the sealed campaign `a2a3a5`, `rig=c557180b`, M=5/S=50, screening grade: the *pattern* is
/// the claim, the individual ns are not). A scan that never exits early costs the same whether the key
/// is there or not, so present and absent should agree. They agree exactly at 8 and 16 - lengths with no
/// remainder, where "found" is always true for a present key and the branch is perfectly predicted - and
/// diverge by 2.9x and 1.7x at 15 and 31. Those are the lengths with a non-empty tail, where the branch's
/// outcome is the key's business and not the code's: a present key sits in the chunked part with
/// probability `8*floor(len/8)/len` (8/15 at len 15, 24/31 at len 31) and in the tail otherwise, so at len
/// 15 the branch is a coin flip, and a coin flip per probe at these lengths is worth more than every
/// vector compare in the function. `count_le`, which has no such branch, shows no such split (`rank/15`
/// 196.4 against `rank/16` 181.8), which is what makes this a comparison of two shapes rather than an
/// excuse. `present/7` was never slow (144.8) for the same reason: at len 7 there is no chunked part, so
/// the branch was always not-taken and always predicted.
///
/// So the tail's vector is now always taken and always OR-ed in, and the single test on `found` is the
/// only branch left. Testing the overlapping final vector cannot change an OR: at `len >= 8` it re-tests
/// up to seven elements the loop already tested, and re-testing an element in an OR is a no-op. The cost
/// is one extra vector compare and a `cnt`-free OR; the gain is that nothing in this function reads the
/// key to decide where to go next.
#[simd]
fn any_eq_impl<S: Simd>(simd: S, array: &[u16], key: u16) -> bool {
    debug_assert!(array.len() >= 8, "any_eq_impl is the >= 8 path; any_eq gates below it");
    let keyv = u16x8::splat(simd, key);
    let mut found = 0u64;
    for chunk in array.as_chunks::<8>().0 {
        // `& 0xff` for the same reason `count_le_impl` does it: the mask type is wide enough for the
        // widest level, so a lane that does not exist is defined rather than guaranteed to read zero -
        // and here a stray bit is not a miscount, it is a `contains` that answers true.
        found |= u16x8::from_slice(simd, chunk).simd_eq(keyv).to_bitmask() & 0xff;
    }
    // Not guarded by `if found != 0`, which is the whole point of this function's shape. `array.len() >= 8`
    // makes `array[len - 8..]` in bounds with no mask and no branch.
    found |= u16x8::from_slice(simd, &array[array.len() - 8..]).simd_eq(keyv).to_bitmask() & 0xff;
    found != 0
}

/// Whether `key` occurs in `array`, for arrays too short to contain a whole vector.
///
/// This is a length gate, not a value gate: `any_eq` asks it once per call, on a quantity the caller's
/// loop does not change, so it predicts perfectly. What it buys is the way *in*. Going through
/// [`dispatch`] to discover that there is nothing to vectorize costs about as much as the scan itself at
/// these lengths - `array_contains/present/1` read 153.2 ns and `array_rank/rank/1` 216.9 ns on the
/// sealed campaign's committed leg against `head`'s 75.2 and 108.2, at a length where the actual work is
/// one compare.
///
/// The fold is `|`, not `||`, for the same reason the vector loop is: the value of each compare is wanted
/// and the control flow is not. This is also where the scan's original bug report belongs - the pre-history
/// is that `remainder.contains(&key)` stood here, on the argument that seven scalar compares are cheaper
/// than building a mask, and `array_contains/present` cost **502.3 ns at len 7** against **119.7 ns at
/// len 8** (round-1 screening figures, one leg; the shape is the claim, and it is a time that tracks the
/// tail's length rather than the array's). A fold removes the branch; the overlapping-vector trick that
/// removed it above 8 could not, because below 8 there is no full vector to overlap.
#[inline]
fn any_eq_scalar(array: &[u16], key: u16) -> bool {
    debug_assert!(array.len() < 8);
    array.iter().fold(0u8, |found, &value| found | u8::from(value == key)) != 0
}

/// How many elements of `array` are <= `key`, by scanning and accumulating.
#[inline]
pub(crate) fn count_le(array: &[u16], key: u16) -> usize {
    // Same length gate as [`any_eq`], same reason: at these lengths the `Level` lookup is the cost, not
    // the compare. `rank` reaches this path for every key at `len <= RANK_LINEAR_MAX`, so it pays that
    // lookup on every probe - `array_rank/rank/1` measured 216.9 ns against `head`'s 108.2.
    if array.len() < 8 {
        return count_le_scalar(array, key);
    }
    dispatch!(level(), simd => count_le_impl(simd, array, key))
}

/// How many elements of `array` are <= `key`, for arrays too short to hold a whole vector.
///
/// A fold with `+` on the comparison's `u8`, which is what `count_le_impl` accumulates per vector
/// (`count_ones` of the lane mask) reduced to its one-element case. No early exit: `rank` needs the
/// count, not a found/not-found, so there is nothing to exit to.
#[inline]
fn count_le_scalar(array: &[u16], key: u16) -> usize {
    debug_assert!(array.len() < 8);
    array.iter().fold(0usize, |acc, &value| acc + usize::from(value <= key))
}

/// As [`count_le`], eight elements at a time.
///
/// Population count of the lane mask, per vector: `simd_le` gives the mask, `to_bitmask` gives its bits
/// in one instruction on the levels that matter, and `count_ones` is a single instruction wherever
/// `POPCNT`/`CNT` exists. Same reason as [`any_eq_impl`] for not writing this as a Rust-level loop.
#[simd]
fn count_le_impl<S: Simd>(simd: S, array: &[u16], key: u16) -> usize {
    debug_assert!(array.len() >= 8, "count_le_impl is the >= 8 path; count_le gates below it");
    let keyv = u16x8::splat(simd, key);
    let (chunks, remainder) = array.as_chunks::<8>();
    let mut count = 0usize;
    for chunk in chunks {
        // `& 0xff`: `to_bitmask` is wide enough for the widest mask type on every level, so the lanes
        // above this vector's eight are defined to be zero rather than guaranteed to be, and counting
        // them would count garbage. vector.rs narrows the same way.
        let mask = u16x8::from_slice(simd, chunk).simd_le(keyv).to_bitmask();
        count += (mask & 0xff).count_ones() as usize;
    }
    scan_tail_le(simd, keyv, array, remainder, count)
}

/// The elements left over by [`count_le_impl`]'s vector loop, without double-counting the ones the loop
/// already summed. Caller guarantees `len >= 8`, which is what makes the overlap below always in bounds.
///
/// Not left to a scalar loop because the tail's cost is a branch per element and `rank` pays it on every
/// key. What that cost was, measured twice on the same ids over the same 1024-key pool:
///
/// ```text
///                        pre-fix (round 1)   tail as overlapping vector (round 6)
///   rank/len  7               201.3                    217.2
///   rank/len  8               155.9                    151.9
///   rank/len 31               307.4                    266.2
///   rank/len 16               190.4                    181.8
/// ```
///
/// (one leg each, sealed campaign `a2a3a5`, `rig=c557180b`, M=5/S=50: screening grade, so the columns are
/// comparable in *shape* and not in absolute ns, and cross-round drift is ±13 %.) The fix moved `rank` at
/// 31 down by an eighth and left the pattern - a len just below a multiple of eight is the expensive one -
/// which is what says the tail was the thing and not the array. `rank` at 7 still costs more than at 8
/// because at 7 the whole array is a tail; that one is [`count_le_scalar`]'s case now, and the gate there
/// is what has to make it cheap.
///
/// The overlapping final vector cannot simply be summed here, because the `8 - r` elements it shares with the
/// loop would be counted twice. So the mask is shifted: the remainder is exactly the last `r` lanes of that
/// vector, and `(mask & 0xff) >> (8 - r)` leaves those lanes and nothing else - the `& 0xff` comes first so
/// nothing from an above-eight lane can be shifted down into the count. One vector compare, one shift, one
/// `cnt`, no branch.
#[inline]
fn scan_tail_le<S: Simd>(
    simd: S,
    keyv: u16x8<S>,
    array: &[u16],
    remainder: &[u16],
    mut count: usize,
) -> usize {
    debug_assert!(array.len() >= 8, "count_le gates below one vector, so the overlap is in bounds");
    let left = remainder.len();
    if left == 0 {
        return count;
    }
    let mask = u16x8::from_slice(simd, &array[array.len() - 8..]).simd_le(keyv).to_bitmask();
    // `& 0xff` *before* the shift, so a lane above this vector's eight cannot be shifted down into the
    // count. After the shift at most `left` bits can remain - bits 0..=7 moved down by `8 - left` - so
    // nothing has to be masked off afterwards. (That mask is not forgotten, it is provably empty: a
    // mutation test that deletes it finds no test to fail it.)
    count += ((mask & 0xff) >> (8 - left)).count_ones() as usize;
    count
}

/// Whether `key` is in the sorted `array`.
#[inline]
pub(crate) fn contains(array: &[u16], key: u16) -> bool {
    if array.len() <= LINEAR_SEARCH_MAX {
        return any_eq(array, key);
    }
    let index = search_lower(array, key);
    // `index` can be `array.len()`; `get` keeps this a compare rather than a panic path.
    matches!(array.get(index), Some(&value) if value == key)
}

/// The number of elements of the sorted `array` that are <= `key`.
#[inline]
pub(crate) fn rank(array: &[u16], key: u16) -> u64 {
    if array.len() <= RANK_LINEAR_MAX {
        return count_le(array, key) as u64;
    }
    search_upper(array, key) as u64
}

/// Whether every element of the sorted `lhs` is in the sorted `rhs`.
///
/// Merging is `O(|lhs| + |rhs|)` and searching is `O(|lhs| log |rhs|)`, so the length ratio picks
/// the algorithm; see [`GALLOP_THRESHOLD`].
#[inline]
pub(crate) fn is_subset(lhs: &[u16], rhs: &[u16]) -> bool {
    match (lhs, rhs) {
        ([], _) => true,
        (_, []) => false,
        (lhs, rhs) if lhs.len() * GALLOP_THRESHOLD < rhs.len() => is_subset_skip(lhs, rhs),
        (lhs, rhs) => is_subset_merge(lhs, rhs),
    }
}

/// Whether the sorted `lhs` and `rhs` share no element.
#[inline]
pub(crate) fn is_disjoint(lhs: &[u16], rhs: &[u16]) -> bool {
    match (lhs, rhs) {
        ([], _) | (_, []) => true,
        (lhs, rhs) if lhs.len() * GALLOP_THRESHOLD < rhs.len() => is_disjoint_skip(lhs, rhs),
        (lhs, rhs) => is_disjoint_merge(lhs, rhs),
    }
}

/// Merge-based subset test, for arrays of comparable length.
#[inline]
fn is_subset_merge(lhs: &[u16], rhs: &[u16]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < lhs.len() && j < rhs.len() {
        // SAFETY: both indices are below the respective length by the loop condition.
        let a = unsafe { *lhs.get_unchecked(i) };
        let b = unsafe { *rhs.get_unchecked(j) };
        if a < b {
            // `a` is behind the front of `rhs`: everything still to come in `rhs` is >= `b` > `a`,
            // and everything already consumed from `rhs` was < some earlier element of `lhs`, which
            // is <= `a`. So `a` is not in `rhs` and the test is over. This is the one branch, and
            // for a subset it is never taken.
            return false;
        }
        // Advance each front while it is not ahead of the other; both advance when they are equal.
        i += (a <= b) as usize;
        j += (b <= a) as usize;
    }
    i == lhs.len()
}

/// Merge-based disjointness test, for arrays of comparable length.
#[inline]
fn is_disjoint_merge(lhs: &[u16], rhs: &[u16]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < lhs.len() && j < rhs.len() {
        // SAFETY: both indices are below the respective length by the loop condition.
        let a = unsafe { *lhs.get_unchecked(i) };
        let b = unsafe { *rhs.get_unchecked(j) };
        if a == b {
            return false;
        }
        // Whichever front is behind advances; the comparison feeds arithmetic instead of a jump.
        i += (a < b) as usize;
        j += (b < a) as usize;
    }
    true
}

/// Subset test for a short `small` and a much longer `large`: binary search `large` for each
/// element of `small`, skipping the prefix of `large` that is now known to be too small.
#[inline]
fn is_subset_skip(small: &[u16], large: &[u16]) -> bool {
    debug_assert!(!small.is_empty() && !large.is_empty());
    let mut large = large;
    for &value in small {
        if large.is_empty() {
            return false;
        }
        let index = lower_bound_nonempty(large, value);
        if large.get(index) != Some(&value) {
            return false;
        }
        // Everything at or before `index` in `large` is < the next value of `small`, which is
        // greater than `value`.
        large = &large[index + 1..];
    }
    true
}

/// Disjointness test for a short `small` and a much longer `large`.
#[inline]
fn is_disjoint_skip(small: &[u16], large: &[u16]) -> bool {
    debug_assert!(!small.is_empty() && !large.is_empty());
    let mut large = large;
    for &value in small {
        if large.is_empty() {
            return true;
        }
        let index = lower_bound_nonempty(large, value);
        if large.get(index) == Some(&value) {
            return false;
        }
        // Elements before `index` are < `value`, and the values of `small` only grow, so they can
        // be dropped without another comparison.
        large = &large[index..];
    }
    true
}

/// Lower bounds of four targets in one sorted array, interleaved so the searches overlap.
///
/// This is the inner loop of the skewed intersection: four independent branchless binary searches,
/// which is where the four-way interleaving pays - the loads of the four lanes are independent, so
/// the pipeline covers their latency for free.
///
/// `array` must not be empty.
#[inline(always)]
pub(crate) fn lower_bounds(array: &[u16], targets: [u16; 4]) -> [usize; 4] {
    debug_assert!(!array.is_empty());
    let mut bases = [0usize; 4];
    let mut size = array.len();
    while size > 1 {
        let half = size / 2;
        for (base, target) in bases.iter_mut().zip(targets) {
            // SAFETY: for each lane, `half < size` and `base + size <= array.len()`, so `base +
            // half` is in bounds (the same invariant as in `lower_bound_nonempty`, per lane).
            let mid = unsafe { *array.get_unchecked(*base + half) };
            *base += (mid < target) as usize * half;
        }
        size -= half;
    }
    core::array::from_fn(|lane| {
        let base = bases[lane];
        // SAFETY: `base <= array.len() - 1` per lane, as above.
        let last = unsafe { *array.get_unchecked(base) };
        base + (last < targets[lane]) as usize
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    // The no_std build has no prelude `Vec`; the tests build arrays and expected values with it, so the
    // import is spelled the way `vector.rs`'s tests spell it. Without it, `cargo clippy -p roaring
    // --all-targets --no-default-features` - which CI runs - fails to compile this module, while the
    // lib-only check the same flags appear to pass.
    use alloc::vec;
    use alloc::vec::Vec;
    use proptest::collection::btree_set;
    use proptest::prelude::*;

    // References: the obvious definitions, straight out of `core`. Every kernel in this module is
    // checked against these, the way `vector.rs` checks itself against `scalar.rs`.
    fn lower_bound_reference(array: &[u16], key: u16) -> usize {
        array.partition_point(|&x| x < key)
    }

    fn upper_bound_reference(array: &[u16], key: u16) -> usize {
        array.partition_point(|&x| x <= key)
    }

    fn contains_reference(array: &[u16], key: u16) -> bool {
        array.binary_search(&key).is_ok()
    }

    fn rank_reference(array: &[u16], key: u16) -> u64 {
        array.partition_point(|&x| x <= key) as u64
    }

    fn is_subset_reference(lhs: &[u16], rhs: &[u16]) -> bool {
        lhs.iter().all(|&x| rhs.binary_search(&x).is_ok())
    }

    fn is_disjoint_reference(lhs: &[u16], rhs: &[u16]) -> bool {
        lhs.iter().all(|&x| rhs.binary_search(&x).is_err())
    }

    /// `ArrayStore::contains_range` and `ArrayStore::intersection_len_interval`, rebuilt here out of
    /// the same kernels the dispatch uses. Every kernel has its own reference; these two are what the
    /// call sites actually compute, and they are what a plausible-but-wrong kernel breaks first - a
    /// `lower_bound` that is right on its own and wrong when paired with `upper_bound` passes every
    /// per-kernel test and still returns the wrong cardinality.
    fn contains_range_via_kernels(array: &[u16], start: u16, end: u16) -> bool {
        let range_count = usize::from(end - start) + 1;
        if array.len() < range_count {
            return false;
        }
        let start_i = search_lower(array, start);
        if array.get(start_i) != Some(&start) {
            return false;
        }
        array.get(start_i + range_count - 1) == Some(&end)
    }

    fn contains_range_reference(array: &[u16], start: u16, end: u16) -> bool {
        (start..=end).all(|v| array.binary_search(&v).is_ok())
    }

    fn interval_len_via_kernels(array: &[u16], start: u16, end: u16) -> usize {
        let start_id = search_lower(array, start);
        let end_id = search_upper(array, end);
        end_id.saturating_sub(start_id)
    }

    fn interval_len_reference(array: &[u16], start: u16, end: u16) -> usize {
        array.iter().filter(|&&v| start <= v && v <= end).count()
    }

    /// Lengths every per-length test must cover: around zero, around each vector length, around
    /// each power of two, and around each constant that switches algorithm. The lengths at which a
    /// kernel is most likely to be wrong are the ones where it stops being used.
    fn interesting_lengths() -> Vec<usize> {
        let mut lens = vec![0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127];
        for &threshold in
            &[LINEAR_SEARCH_MAX, RANK_LINEAR_MAX, GALLOP_THRESHOLD, BRANCHLESS_SEARCH_MAX]
        {
            for delta in 0..3usize {
                lens.extend(threshold.saturating_sub(delta)..=threshold + delta);
            }
        }
        lens.extend([255, 256, 511, 512, 1023, 1024, 2048, 4095, 4096]);
        lens.retain(|&len| len <= 4096);
        lens.sort_unstable();
        lens.dedup();
        lens
    }

    /// `len` distinct values spread evenly over `0..=u16::MAX`, shifted by `offset`.
    ///
    /// `len <= 4096` keeps the stride at 16 or more, so a small offset cannot collide with the next
    /// value and the highest value stays below `u16::MAX`.
    fn spread(len: usize, offset: usize) -> Vec<u16> {
        let step = (usize::from(u16::MAX) + 1) / len.max(1);
        (0..len).map(|i| (i * step + offset) as u16).collect()
    }

    /// Keys to probe an array with: its own values, its neighbours, the gaps between values, and
    /// both ends of the domain.
    fn probe_keys(array: &[u16]) -> Vec<u16> {
        let mut keys = vec![u16::MIN, u16::MAX];
        for &value in array.iter().step_by(3) {
            keys.push(value);
            keys.extend(value.checked_sub(1));
            keys.extend(value.checked_add(1));
        }
        keys
    }

    /// Checks every search kernel against its reference for one pair of sorted arrays.
    fn check_pair(lhs: &[u16], rhs: &[u16]) {
        assert!(lhs.windows(2).all(|w| w[0] < w[1]), "lhs must be strictly sorted");
        assert!(rhs.windows(2).all(|w| w[0] < w[1]), "rhs must be strictly sorted");

        for key in
            lhs.iter().chain(rhs.iter()).copied().chain(probe_keys(lhs)).chain(probe_keys(rhs))
        {
            assert_eq!(
                lower_bound(lhs, key),
                lower_bound_reference(lhs, key),
                "lower_bound({key})"
            );
            assert_eq!(
                upper_bound(lhs, key),
                upper_bound_reference(lhs, key),
                "upper_bound({key})"
            );
            assert_eq!(contains(lhs, key), contains_reference(lhs, key), "contains({key})");
            assert_eq!(rank(lhs, key), rank_reference(lhs, key), "rank({key})");
            if !rhs.is_empty() {
                assert_eq!(
                    lower_bound(rhs, key),
                    lower_bound_reference(rhs, key),
                    "lower_bound rhs {key}"
                );
                assert_eq!(
                    upper_bound(rhs, key),
                    upper_bound_reference(rhs, key),
                    "upper_bound rhs {key}"
                );
            }
        }

        assert_eq!(
            is_subset(lhs, rhs),
            is_subset_reference(lhs, rhs),
            "is_subset {} -> {}",
            lhs.len(),
            rhs.len()
        );
        assert_eq!(is_disjoint(lhs, rhs), is_disjoint_reference(lhs, rhs), "is_disjoint");

        if !rhs.is_empty() {
            let first = rhs[0];
            let last = rhs[rhs.len() - 1];
            let middle = rhs[rhs.len() / 2];
            for targets in [
                [0u16; 4],
                [u16::MAX; 4],
                [first, middle, last, first.saturating_sub(1)],
                [last.saturating_add(1), first, last, middle.saturating_add(1)],
            ] {
                assert_eq!(
                    lower_bounds(rhs, targets),
                    core::array::from_fn(|i| lower_bound_reference(rhs, targets[i])),
                    "lower_bounds {targets:?}"
                );
            }
        }
    }

    #[test]
    fn kernels_match_references_at_every_interesting_length() {
        for &len in &interesting_lengths() {
            let lhs = spread(len, 0);
            assert_eq!(lhs.len(), len, "spread({len}) lost values to truncation");
            assert!(lhs.windows(2).all(|w| w[0] < w[1]), "spread({len}) is not strictly sorted");
            for other in [0, 1, 3, len / 2, len, len + 1, 64, 4096] {
                check_pair(&lhs, &spread(other.min(4096), 1));
            }
        }
    }

    #[test]
    fn kernels_match_references_on_overlapping_arrays() {
        for &len in &interesting_lengths() {
            let all = spread(len, 0);
            let even: Vec<u16> = all.iter().step_by(2).copied().collect();
            let odd: Vec<u16> = all.iter().skip(1).step_by(2).copied().collect();
            check_pair(&even, &odd);
            check_pair(&odd, &even);
            check_pair(&even, &all);
            check_pair(&all, &even);
            check_pair(&all, &all);
        }
    }

    /// Every tail shape, on dense data.
    ///
    /// The scan kernels split an array into whole vectors of eight plus a remainder, and the remainder is
    /// handled by re-testing the *overlapping* final vector: `any_eq` can afford the repeat because its
    /// combine is an OR, `count_le` has to shift the mask so the shared elements are not counted twice. Both
    /// are wrong in a way only a boundary can show - a lane dropped, a lane counted twice, or bit i read as
    /// lane 7-i - and `spread()`'s stride-16 data is one shape too few to trust them. So this walks every
    /// length from 0 to 64 (every tail width, repeatedly) over stride-1 arrays, which puts the tail's values
    /// next to the loop's values rather than 16 apart. Per element position it probes the value, the value
    /// minus one and the value plus one - present, just below, just above - and then a fixed set of edges
    /// (0, 7, 8, 56, 57, 63, 64, `u16::MAX`) that straddle the vector boundary from both sides.
    #[test]
    fn scan_tails_match_references_at_every_length_and_position() {
        for len in 0..=64usize {
            let array: Vec<u16> = (0..len as u16).collect();
            assert_eq!(array.len(), len);
            for &key in &array {
                for probe in [key, key.saturating_sub(1), key.saturating_add(1)] {
                    assert_eq!(
                        any_eq(&array, probe),
                        array.contains(&probe),
                        "any_eq len {len} probe {probe}"
                    );
                    assert_eq!(
                        count_le(&array, probe),
                        array.iter().filter(|&&v| v <= probe).count(),
                        "count_le len {len} probe {probe}"
                    );
                }
            }
            // The tail lanes are the interesting ones for the shift: every element in the last eight, plus
            // one below the array and one above it.
            for probe in [0u16, 7, 8, 56, 57, 63, 64, u16::MAX] {
                assert_eq!(
                    any_eq(&array, probe),
                    array.contains(&probe),
                    "any_eq len {len} edge probe {probe}"
                );
                assert_eq!(
                    count_le(&array, probe),
                    array.iter().filter(|&&v| v <= probe).count(),
                    "count_le len {len} edge probe {probe}"
                );
            }
        }
    }

    #[test]
    fn lower_bounds_matches_reference_on_dense_targets() {
        for &len in &[1usize, 2, 3, 7, 8, 16, 17, 64, 65, 512, 4096] {
            let array = spread(len, 0);
            let base = u32::from(array[0]);
            // Sweep the whole domain, four targets at a time, so every level of every search is
            // exercised against the reference.
            let targets: Vec<u16> = (0..(len as u32 * 2).min(u32::from(u16::MAX) / 2))
                .map(|i| (base + i * 2) as u16)
                .collect();
            for chunk in targets.as_chunks::<4>().0 {
                let targets = [chunk[0], chunk[1], chunk[2], chunk[3]];
                assert_eq!(
                    lower_bounds(&array, targets),
                    core::array::from_fn(|i| lower_bound_reference(&array, targets[i])),
                    "lower_bounds {targets:?} in an array of len {len}"
                );
            }
        }
    }

    #[test]
    fn the_dispatch_compositions_match_references() {
        for &len in &interesting_lengths() {
            let array = spread(len, 0);
            // Anchors at values, one past values, and both ends of the domain: the cases where
            // `lower_bound` and `upper_bound` can disagree about where a range starts and ends.
            let step = (len / 32).max(1);
            let mut anchors = vec![u16::MIN, u16::MAX];
            for &v in array.iter().step_by(step) {
                anchors.push(v);
                anchors.push(v.saturating_add(1));
                anchors.push(v.saturating_sub(1));
            }
            for &start in &anchors {
                for width in [0usize, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64] {
                    let end = start.saturating_add(width as u16);
                    assert_eq!(
                        contains_range_via_kernels(&array, start, end),
                        contains_range_reference(&array, start, end),
                        "contains_range {start}..={end} in an array of len {len}"
                    );
                    assert_eq!(
                        interval_len_via_kernels(&array, start, end),
                        interval_len_reference(&array, start, end),
                        "intersection_len_interval {start}..={end} in an array of len {len}"
                    );
                }
            }
        }
    }

    proptest! {
        #[test]
        fn proptest_kernels_match_references(
            lhs in btree_set(any::<u16>(), 0..=200),
            rhs in btree_set(any::<u16>(), 0..=200),
        ) {
            check_pair(&Vec::from_iter(lhs), &Vec::from_iter(rhs));
        }

        #[test]
        fn proptest_kernels_match_references_skewed(
            small in btree_set(any::<u16>(), 0..=8),
            large in btree_set(any::<u16>(), 0..=4096),
        ) {
            let small = Vec::from_iter(small);
            let large = Vec::from_iter(large);
            check_pair(&small, &large);
            check_pair(&large, &small);
        }

        /// Every tail width by construction, on values that are not the fixed stride-1 shape of the
        /// exhaustive test above.
        ///
        /// `len % 8` *is* the scan's tail width, so drawing the length from 8..=72 covers each width 1..=7
        /// eight times over rather than leaving the partial vector to chance - a random-length array can
        /// happily be a whole number of vectors every time, which is the case that cannot fail. The range is
        /// also where the scan is still the policy for `contains` (`LINEAR_SEARCH_MAX` 32) and `rank`
        /// (`RANK_LINEAR_MAX` 64), so a tail wrong by one lane shows up as a `rank` wrong by one on every
        /// key, not as a rare miscount. Probes are anchored on the last eight elements - the region the
        /// overlapping final vector re-tests - at the element, one below it, and one above.
        ///
        /// The lower bound is 1 and not 8, which it was before: below one vector the kernels take a path of
        /// their own ([`any_eq_scalar`], [`count_le_scalar`]) with no vector to overlap and no mask to shift,
        /// and a range that starts at 8 cannot reach it. Widths 1..=7 therefore get tested in two regimes -
        /// as a remainder of a longer array, and as the whole array - which is the same distinction the
        /// measured sawtooth turned on (`present/15` 427.0 ns against `present/16` 153.1 ns).
        #[test]
        fn proptest_scan_tails_match_references(
            len in 1usize..=72,
            offset in 0usize..16,
            lane in 0usize..8,
        ) {
            let array = spread(len, offset);
            let last = len - 1;
            // `lane` counts back from the end. Below eight elements the array *is* the tail, so clamp rather
            // than wrap: the probe geometry is then the same one the >= 8 case gets, instead of this test
            // quietly skipping every length a vector does not cover.
            for &anchor in &[array[last - lane.min(last)], array[last]] {
                for probe in [anchor, anchor.saturating_sub(1), anchor.saturating_add(1)] {
                    prop_assert_eq!(
                        any_eq(&array, probe),
                        array.contains(&probe),
                        "any_eq len {} lane {} probe {}", len, lane, probe
                    );
                    prop_assert_eq!(
                        count_le(&array, probe),
                        array.iter().filter(|&&v| v <= probe).count(),
                        "count_le len {} lane {} probe {}", len, lane, probe
                    );
                    prop_assert_eq!(
                        rank(&array, probe),
                        rank_reference(&array, probe),
                        "rank len {} lane {} probe {}", len, lane, probe
                    );
                }
            }
        }

        #[test]
        fn proptest_search_matches_reference(
            array in btree_set(any::<u16>(), 0..=4096),
            key in any::<u16>(),
            which in 0u8..4,
        ) {
            let array = Vec::from_iter(array);
            // A uniform `u16` almost never lands on a value the container holds, and the hit path is
            // where the interesting code lives. Worse, the search's two comparisons (the loop's select
            // and the final correction) are equivalent everywhere except where the loop leaves `base`
            // sitting on the key itself - which is only reachable when the key is the array's minimum.
            // Mutating the final `<` to `<=` and watching this proptest stay green proved a random
            // "hit" is not enough, so a third of the cases probe the two ends and a third a random
            // element.
            let key = match which {
                0 if !array.is_empty() => array[0],
                1 if !array.is_empty() => array[array.len() - 1],
                2 if !array.is_empty() => array[usize::from(key) % array.len()],
                _ => key,
            };
            prop_assert_eq!(contains(&array, key), contains_reference(&array, key));
            prop_assert_eq!(rank(&array, key), rank_reference(&array, key));
            prop_assert_eq!(lower_bound(&array, key), lower_bound_reference(&array, key));
            prop_assert_eq!(upper_bound(&array, key), upper_bound_reference(&array, key));
            // The policy wrappers, which may substitute the standard library's search above
            // BRANCHLESS_SEARCH_MAX, must return the same boundary as the kernels they replace. This
            // is the only test here whose arrays reach past the threshold.
            prop_assert_eq!(search_lower(&array, key), lower_bound_reference(&array, key));
            prop_assert_eq!(search_upper(&array, key), upper_bound_reference(&array, key));
        }

        #[test]
        fn proptest_dispatch_compositions(
            array in btree_set(any::<u16>(), 0..=4096),
            start in any::<u16>(),
            width in 0u16..64u16,
        ) {
            let array = Vec::from_iter(array);
            let end = start.saturating_add(width);
            prop_assert_eq!(
                contains_range_via_kernels(&array, start, end),
                contains_range_reference(&array, start, end),
                "contains_range {}..={} over {} values",
                start,
                end,
                array.len()
            );
            prop_assert_eq!(
                interval_len_via_kernels(&array, start, end),
                interval_len_reference(&array, start, end),
                "intersection_len_interval {}..={} over {} values",
                start,
                end,
                array.len()
            );
        }
    }
}
