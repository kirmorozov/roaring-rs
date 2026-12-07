//! Ported from CRoaring and arXiv:1709.07821
//! Lemire et al, Roaring Bitmaps: Implementation of an Optimized Software Library
//!
//! Prior work: Schlegel et al., Fast Sorted-Set Intersection using SIMD Instructions
//!
//! Rust port notes:
//! Like CRoaring, the intersection and difference use the x86 PCMPISTRM instruction (falling back
//! to PCMPESTRM while a zero may be present) where SSE4.2 is available. Other SIMD levels use a
//! portable all-pairs comparison (see `matrix_cmp_u16`) instead.
//!
//! The public functions pick a SIMD level (at runtime on x86 and x86-64 with `std`,
//! at compile time on every other target - see `level()`) and call implementations generic
//! over that level. Those are annotated with `#[simd]`, so that they are compiled with the
//! matching target features enabled.
//!
//! The small helpers they call are `#[inline(always)]` rather than `#[simd]`: they get the target
//! features by being inlined, and `#[simd]` does not force inlining, which can leave them out of
//! line in the hot loops.
//!
//! On aarch64 there is a third layer in front of both: when the CPU has SVE2, `and` and `sub`
//! walk the same chunks against the kernels in `store::aarch64`, which replace the all-pairs
//! comparison with one `MATCH` (the PCMPISTRM equivalent) and hand the packed block to a
//! [`BinaryOperationVisitor`] via its `visit_packed`. fearless_simd has no SVE backend and cannot
//! express a predicate, so those kernels are hand-written asm over pointers.

use super::scalar;
use crate::bitmap::store::array_store::visitor::BinaryOperationVisitor;
use core::hint::select_unpredictable;
use fearless_simd::prelude::*;
use fearless_simd::{dispatch, mask16x8, u16x8, Level};
use fearless_simd_macros::simd;

#[cfg(target_arch = "aarch64")]
use crate::bitmap::store::aarch64;

/// The number of lanes in a `u16x8`
pub(crate) const LANES: usize = 8;

/// The SIMD level to use.
///
/// The target architecture decides this first and the `std` feature second, the spine
/// `README.md`'s SIMD section uses. `fearless_simd`'s `Level::new()` asks the CPU only under
/// `cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))`; on any other
/// target - aarch64 included, `std` on or off - it returns `Level::baseline()`, its "strongest
/// statically supported level", fixed by the compile-time target features. Upstream says so
/// itself ("targets other than x86 do not perform any runtime detection") and tests it, in
/// `level_new_uses_baseline_outside_x86`.
///
/// Which on arm64 means NEON, and never SVE: the aarch64 arm of `baseline()` is `Neon` whenever
/// `target_feature = "neon"`, and rustc enables that by default for `aarch64-unknown-linux-gnu` -
/// `-C target-cpu=generic` included, so `rustc --print cfg` shows it without being asked. `Level`
/// has no SVE level to return at all. The SVE2 paths reachable from here are only the hand-written
/// kernels in `store::aarch64` and the walks in this module that call them, gated by that module's
/// own `is_aarch64_feature_detected!("sve2")` check. So an arm64 difference belongs to that
/// check or to the compile-time features, and never to runtime detection - `report_cpu_features`
/// prints both halves (`cfg_sve2=false cfg_neon=true`) in the arm64 jobs.
#[inline]
fn level() -> Level {
    #[cfg(feature = "std")]
    return Level::new();
    #[cfg(not(feature = "std"))]
    return Level::baseline();
}

// a one-pass union algorithm
pub fn or(lhs: &[u16], rhs: &[u16], visitor: &mut impl BinaryOperationVisitor) {
    // Attributed like the two gated entry points. `or` has no gate and no SVE2 walk, so nothing else
    // would ever note it - but it is the campaign's control aspect, and a control the attribution
    // instrument is deaf to cannot be shown to be the *same code* on both arms rather than the same
    // name. `the_control_aspect_walks_the_portable_path` is only meaningful because this line is here.
    note_portable_walk();
    dispatch!(level(), simd => or_impl(simd, lhs, rhs, visitor))
}

#[simd]
fn or_impl<S: Simd>(simd: S, lhs: &[u16], rhs: &[u16], visitor: &mut impl BinaryOperationVisitor) {
    // De-duplicates `slice` in place
    // Returns the end index of the deduplicated slice.
    // elements after the return value are not guaranteed to be unique or in order
    #[inline]
    fn dedup(slice: &mut [u16]) -> usize {
        let mut pos: usize = 1;
        for i in 1..slice.len() {
            if slice[i] != slice[i - 1] {
                slice[pos] = slice[i];
                pos += 1;
            }
        }
        pos
    }

    // returns `new`, with a mask of its values which were not already written,
    // assuming that the previously written vector was `old`
    #[inline(always)]
    fn handle_vector<S: Simd>(old: u16x8<S>, new: u16x8<S>) -> (u16x8<S>, mask16x8<S>) {
        // `[old[7], new[0], ..., new[6]]`
        let tmp: u16x8<S> = old.slide::<7>(new);
        (new, tmp.simd_ne(new))
    }

    let (lhs_chunks, lhs_remain) = lhs.as_chunks::<LANES>();
    let (rhs_chunks, rhs_remain) = rhs.as_chunks::<LANES>();
    let ([lhs_first, ..], [rhs_first, ..]) = (lhs_chunks, rhs_chunks) else {
        scalar::or(lhs, rhs, visitor);
        return;
    };

    let v_a = u16x8::load_array_ref(simd, lhs_first);
    let v_b = u16x8::load_array_ref(simd, rhs_first);
    let (mut v_min, mut v_max) = bitonic_merge(v_a, v_b);

    let mut i = 1;
    let mut j = 1;
    let (v, m) = handle_vector(u16x8::splat(simd, u16::MAX), v_min);
    visitor.visit_vector(v, m);
    let mut v_prev = v_min;
    while let (Some(lhs_chunk), Some(rhs_chunk)) = (lhs_chunks.get(i), rhs_chunks.get(j)) {
        let take_lhs = lhs_chunk[0] <= rhs_chunk[0];
        let (src, side) = select_unpredictable(take_lhs, (lhs_chunk, &mut i), (rhs_chunk, &mut j));
        let v = u16x8::load_array_ref(simd, src);
        *side += 1;
        (v_min, v_max) = bitonic_merge(v_max, v);
        let (v, m) = handle_vector(v_prev, v_min);
        visitor.visit_vector(v, m);
        v_prev = v_min;
    }

    debug_assert!(i == lhs_chunks.len() || j == rhs_chunks.len());

    // we finish the rest off using a scalar algorithm
    // could be improved?
    //
    // copy the small end on a tmp buffer
    let mut buffer: [u16; 16] = [0; 16];
    let (v, m) = handle_vector(v_prev, v_max);
    v.compress(m).store_array(buffer.first_chunk_mut().unwrap());
    let mut rem = count_set_lanes(m);

    let (tail_a, tail_b) = if i == lhs_chunks.len() {
        (lhs_remain, &rhs[LANES * j..])
    } else {
        (rhs_remain, &lhs[LANES * i..])
    };

    buffer[rem..rem + tail_a.len()].copy_from_slice(tail_a);
    rem += tail_a.len();

    if rem == 0 {
        visitor.visit_slice(tail_b)
    } else {
        buffer[..rem].sort_unstable();
        rem = dedup(&mut buffer[..rem]);
        scalar::or(&buffer[..rem], tail_b, visitor);
    }
}

pub fn and(lhs: &[u16], rhs: &[u16], visitor: &mut impl BinaryOperationVisitor) {
    and_gate(lhs, rhs, visitor, have_sve2_gate())
}

/// The runtime gate every SVE2 dispatch in this module goes through, in one place.
///
/// A function rather than a call at each site so that the tests can name the decision: passing the
/// gate both ways by hand is the only way to show that the SVE2 walk runs when the feature is
/// present *and* that the portable walk runs when it is not, which is the pair of claims a green
/// suite otherwise leaves open. `#[inline]` so the check lands in the caller's own prologue, the
/// way it did before the gate was a function of its own.
#[inline]
fn have_sve2_gate() -> bool {
    #[cfg(target_arch = "aarch64")]
    return aarch64::have_sve2();
    #[cfg(not(target_arch = "aarch64"))]
    return false;
}

// Which walk the last call took, for the path-identity tests at the bottom of this module.
//
// Thread-local, and compiled out of everything but `cfg(test)`: the point of those assertions is
// *which code ran*, and the honest way to know that is to be told by the code that ran. A counter
// on the release hot path would be the wrong fix - the tests are the only consumer, and production
// pays nothing for them.
//
// They also need `std`, for `thread_local!` and for printing the diagnostic. Under `no_std` the
// kernels are still reachable - `have_sve2()` falls back to `cfg!(target_feature = "sve2")` there,
// so a build with the feature enabled really does run them - but this crate has no thread-local
// without a dependency, and an `AtomicU32` would let libtest's other threads inflate a count and
// make "exactly this walk ran, and nothing else" unsayable. So the attribution tests are `std`
// tests, which is every leg that matters: CI's aarch64 job, the native-codegen leg, and the Spark
// run all have it. What `no_std` still proves is the output equality in `check_all`.
#[cfg(all(test, feature = "std"))]
thread_local! {
    static PORTABLE_WALKS: core::cell::Cell<u32> = const { core::cell::Cell::new(0) };
}

#[cfg(all(test, target_arch = "aarch64", feature = "std"))]
thread_local! {
    static SVE2_WRITER_WALKS: core::cell::Cell<u32> = const { core::cell::Cell::new(0) };
    static SVE2_COUNTER_WALKS: core::cell::Cell<u32> = const { core::cell::Cell::new(0) };
}

#[cfg(all(test, feature = "std"))]
fn note_portable_walk() {
    PORTABLE_WALKS.with(|c| c.set(c.get() + 1));
}

#[cfg(all(test, target_arch = "aarch64", feature = "std"))]
fn note_sve2_writer_walk() {
    SVE2_WRITER_WALKS.with(|c| c.set(c.get() + 1));
}

#[cfg(all(test, target_arch = "aarch64", feature = "std"))]
fn note_sve2_counter_walk() {
    SVE2_COUNTER_WALKS.with(|c| c.set(c.get() + 1));
}

// The same names where no test is listening (or where `std` is absent), so the calls in the
// dispatch below compile to nothing. Defined only on the targets that contain a call.
#[cfg(not(all(test, feature = "std")))]
#[inline(always)]
fn note_portable_walk() {}

#[cfg(all(target_arch = "aarch64", not(all(test, feature = "std"))))]
#[inline(always)]
fn note_sve2_writer_walk() {}

#[cfg(all(target_arch = "aarch64", not(all(test, feature = "std"))))]
#[inline(always)]
fn note_sve2_counter_walk() {}

/// `and` with the dispatch decision taken out of it.
///
/// `sve` must not be `true` unless the CPU implements SVE2: production callers take it from
/// [`have_sve2_gate`], and the tests that pass it by hand gate on the feature themselves.
fn and_gate(lhs: &[u16], rhs: &[u16], visitor: &mut impl BinaryOperationVisitor, sve: bool) {
    #[cfg(not(target_arch = "aarch64"))]
    let _ = sve; // the only gate that exists here is the portable one
    #[cfg(target_arch = "aarch64")]
    if sve {
        // Both walks stop exactly where `and_impl` stops, so the caller finishes the tail with the
        // same scalar call.
        if let Some((i, j)) = and_count_sve2(lhs, rhs, visitor) {
            note_sve2_counter_walk();
            scalar::and(&lhs[LANES * i..], &rhs[LANES * j..], visitor);
            return;
        }
        // A visitor that is not a counter falls through to the portable walk. It used to get an SVE2
        // writer walk here, and that walk is deleted rather than kept behind a heuristic: measured on
        // the Spark against the branchy baseline it was flat at every size and every overlap, with
        // the four n>=512 rows at 5% overlap pointing the same way against it in both rounds. A
        // kernel that measures flat does not get a place in the tree, and it does not get a gate
        // branch waiting for a better day.
    }
    note_portable_walk();
    dispatch!(level(), simd => and_impl(simd, lhs, rhs, visitor))
}

/// The chunk walk for a [`CardinalityCounter`], which does not want the values: the membership
/// predicate is counted by `cntp` where `MATCH` produces it, without weights, swizzle or store.
///
/// Returns `None` if `visitor` is not a counter, so that the caller can take the portable path;
/// the consumed chunk indices otherwise. This is a function rather than a branch in [`and`]
/// because the counter borrow has to be over before the visitor is used again.
///
/// [`CardinalityCounter`]: crate::bitmap::store::array_store::visitor::CardinalityCounter
#[cfg(target_arch = "aarch64")]
fn and_count_sve2(
    lhs: &[u16],
    rhs: &[u16],
    visitor: &mut impl BinaryOperationVisitor,
) -> Option<(usize, usize)> {
    let counter = visitor.as_counter()?;
    // SAFETY: the only caller checks `have_sve2()`, and this kernel only reads.
    let (i, j, matches) = unsafe { and_count_walk_sve2(lhs, rhs) };
    counter.add_matches(matches);
    Some((i, j))
}

/// The chunk walk behind [`and_count_sve2`]: one `MATCH` plus a `cntp` per block, so no lane is
/// ever stored or converted to a bitmask.
///
/// Returns the consumed chunk indices and the number of matched values.
///
/// # Safety
///
/// The CPU must implement SVE2.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve2")]
unsafe fn and_count_walk_sve2(lhs: &[u16], rhs: &[u16]) -> (usize, usize, usize) {
    let (lhs_chunks, _) = lhs.as_chunks::<LANES>();
    let (rhs_chunks, _) = rhs.as_chunks::<LANES>();

    let mut i = 0;
    let mut j = 0;
    let mut matches = 0;
    if let ([lhs_first, ..], [rhs_first, ..]) = (lhs_chunks, rhs_chunks) {
        let mut lhs_chunk: &[u16; LANES] = lhs_first;
        let mut rhs_chunk: &[u16; LANES] = rhs_first;
        loop {
            // SAFETY: same SVE2 precondition as the caller's.
            matches +=
                unsafe { aarch64::sve2::match_count(lhs_chunk.as_ptr(), rhs_chunk.as_ptr()) };

            let a_max = *lhs_chunk.last().unwrap();
            let b_max = *rhs_chunk.last().unwrap();
            if a_max <= b_max {
                i += 1;
                match lhs_chunks.get(i) {
                    Some(next) => lhs_chunk = next,
                    None => break,
                }
            }
            if b_max <= a_max {
                j += 1;
                match rhs_chunks.get(j) {
                    Some(next) => rhs_chunk = next,
                    None => break,
                }
            }
        }
    }

    (i, j, matches)
}

#[simd]
fn and_impl<S: Simd>(simd: S, lhs: &[u16], rhs: &[u16], visitor: &mut impl BinaryOperationVisitor) {
    let (lhs_chunks, _) = lhs.as_chunks::<LANES>();
    let (rhs_chunks, _) = rhs.as_chunks::<LANES>();

    let mut i = 0;
    let mut j = 0;
    if let ([lhs_first, ..], [rhs_first, ..]) = (lhs_chunks, rhs_chunks) {
        let mut lhs_chunk = lhs_first;
        let mut rhs_chunk = rhs_first;
        let mut v_a = u16x8::load_array_ref(simd, lhs_chunk);
        let mut v_b = u16x8::load_array_ref(simd, rhs_chunk);
        loop {
            let mask = matrix_cmp_mask(v_a, v_b, lhs_chunk[0] == 0 || rhs_chunk[0] == 0);
            visitor.visit_vector(v_a, mask);

            let a_max = *lhs_chunk.last().unwrap();
            let b_max = *rhs_chunk.last().unwrap();
            if a_max <= b_max {
                i += 1;
                match lhs_chunks.get(i) {
                    Some(next) => lhs_chunk = next,
                    None => break,
                }
                v_a = u16x8::load_array_ref(simd, lhs_chunk);
            }
            if b_max <= a_max {
                j += 1;
                match rhs_chunks.get(j) {
                    Some(next) => rhs_chunk = next,
                    None => break,
                }
                v_b = u16x8::load_array_ref(simd, rhs_chunk);
            }
        }
    }

    // intersect the tail using scalar intersection
    scalar::and(&lhs[LANES * i..], &rhs[LANES * j..], visitor);
}

// a one-pass xor algorithm
pub fn xor(lhs: &[u16], rhs: &[u16], visitor: &mut impl BinaryOperationVisitor) {
    dispatch!(level(), simd => xor_impl(simd, lhs, rhs, visitor))
}

#[simd]
fn xor_impl<S: Simd>(simd: S, lhs: &[u16], rhs: &[u16], visitor: &mut impl BinaryOperationVisitor) {
    /// De-duplicates `slice` in place, removing _both_ duplicates
    /// Returns the end index of the xor-ed slice.
    /// elements after the return value are not guaranteed to be unique or in order
    #[inline]
    fn xor_slice(slice: &mut [u16]) -> usize {
        let mut pos: usize = 1;
        for i in 1..slice.len() {
            if slice[i] != slice[i - 1] {
                slice[pos] = slice[i];
                pos += 1;
            } else {
                pos -= 1; // it is identical to previous, delete it
            }
        }
        pos
    }

    // returns the vector to write, and a mask of the values to write from it,
    // omitting repeated values assuming that previously written vector was "old"
    #[inline(always)]
    fn handle_vector<S: Simd>(old: u16x8<S>, new: u16x8<S>) -> (u16x8<S>, mask16x8<S>) {
        // `[old[6], old[7], new[0], ..., new[5]]`
        let tmp1: u16x8<S> = old.slide::<6>(new);
        // `[old[7], new[0], ..., new[6]]`
        let tmp2: u16x8<S> = old.slide::<7>(new);
        let ne_l: mask16x8<S> = tmp2.simd_ne(tmp1);
        let ne_r: mask16x8<S> = tmp2.simd_ne(new);
        (tmp2, ne_l & ne_r)
    }

    let (lhs_chunks, lhs_remain) = lhs.as_chunks::<LANES>();
    let (rhs_chunks, rhs_remain) = rhs.as_chunks::<LANES>();
    let ([lhs_first, ..], [rhs_first, ..]) = (lhs_chunks, rhs_chunks) else {
        scalar::xor(lhs, rhs, visitor);
        return;
    };

    let v_a = u16x8::load_array_ref(simd, lhs_first);
    let v_b = u16x8::load_array_ref(simd, rhs_first);
    let (mut v_min, mut v_max) = bitonic_merge(v_a, v_b);

    let mut i = 1;
    let mut j = 1;
    let (v, m) = handle_vector(u16x8::splat(simd, u16::MAX), v_min);
    visitor.visit_vector(v, m);
    let mut v_prev = v_min;
    while let (Some(lhs_chunk), Some(rhs_chunk)) = (lhs_chunks.get(i), rhs_chunks.get(j)) {
        let take_lhs = lhs_chunk[0] <= rhs_chunk[0];
        let (src, side) = select_unpredictable(take_lhs, (lhs_chunk, &mut i), (rhs_chunk, &mut j));
        let v = u16x8::load_array_ref(simd, src);
        *side += 1;
        (v_min, v_max) = bitonic_merge(v_max, v);
        let (v, m) = handle_vector(v_prev, v_min);
        visitor.visit_vector(v, m);
        v_prev = v_min;
    }

    debug_assert!(i == lhs_chunks.len() || j == rhs_chunks.len());

    // we finish the rest off using a scalar algorithm
    // could be improved?
    // conditionally stores the last value of laststore as well as all but the
    // last value of vecMax,
    let mut buffer: [u16; 17] = [0; 17];
    // remaining size
    let (v, m) = handle_vector(v_prev, v_max);
    v.compress(m).store_array(buffer.first_chunk_mut().unwrap());
    let mut rem = count_set_lanes(m);

    // Store `v_max` rather than reading its lanes with indexing, which makes LLVM split
    // `v_max` into pieces in the merge loop above
    let mut arr_max = [0u16; LANES];
    v_max.store_array(&mut arr_max);
    let vec7 = arr_max[7];
    let vec6 = arr_max[6];
    if vec6 != vec7 {
        buffer[rem] = vec7;
        rem += 1;
    }

    let (tail_a, tail_b) = if i == lhs_chunks.len() {
        (lhs_remain, &rhs[LANES * j..])
    } else {
        (rhs_remain, &lhs[LANES * i..])
    };

    buffer[rem..rem + tail_a.len()].copy_from_slice(tail_a);
    rem += tail_a.len();

    if rem == 0 {
        visitor.visit_slice(tail_b)
    } else {
        buffer[..rem].sort_unstable();
        rem = xor_slice(&mut buffer[..rem]);
        scalar::xor(&buffer[..rem], tail_b, visitor);
    }
}

pub fn sub(lhs: &[u16], rhs: &[u16], visitor: &mut impl BinaryOperationVisitor) {
    sub_gate(lhs, rhs, visitor, have_sve2_gate())
}

/// `sub` with the dispatch decision taken out of it.
///
/// `sve` must not be `true` unless the CPU implements SVE2: production callers take it from
/// [`have_sve2_gate`], and the tests that pass it by hand gate on the feature themselves.
fn sub_gate(lhs: &[u16], rhs: &[u16], visitor: &mut impl BinaryOperationVisitor, sve: bool) {
    #[cfg(not(target_arch = "aarch64"))]
    let _ = sve; // the only gate that exists here is the portable one
    #[cfg(target_arch = "aarch64")]
    if sve {
        // The degenerate cases, spelled the same way as in `sub_impl`.
        if lhs.is_empty() {
            return;
        } else if rhs.is_empty() {
            visitor.visit_slice(lhs);
            return;
        }
        // SAFETY: `sve` is the caller's promise that the CPU implements SVE2.
        note_sve2_writer_walk();
        let (i, j, tail) = unsafe { sub_sve2(lhs, rhs, visitor) };
        scalar::sub(&lhs[LANES * i..], &rhs[LANES * j + tail..], visitor);
        return;
    }
    note_portable_walk();
    dispatch!(level(), simd => sub_impl(simd, lhs, rhs, visitor))
}

/// The chunk walk of [`sub_impl`]: `MATCH` accumulates the "already seen in `rhs`" mask in a
/// vector, and a block is retired by packing the lanes that mask left clear.
///
/// Returns the number of whole `lhs` and `rhs` chunks consumed and how far into the leftover
/// `rhs` tail the vectorized part got (on top of `j * LANES`); the caller hands the rest to the
/// scalar path, as [`sub_impl`] does.
///
/// # Safety
///
/// The CPU must implement SVE2.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve2")]
unsafe fn sub_sve2(
    lhs: &[u16],
    rhs: &[u16],
    visitor: &mut impl BinaryOperationVisitor,
) -> (usize, usize, usize) {
    let (lhs_chunks, _) = lhs.as_chunks::<LANES>();
    let (rhs_chunks, _) = rhs.as_chunks::<LANES>();

    let mut i = 0;
    let mut j = 0;
    let mut tail = 0;
    let mut buffer = [0u16; LANES];
    if let ([lhs_first, ..], [rhs_first, ..]) = (lhs_chunks, rhs_chunks) {
        let mut lhs_chunk = lhs_first;
        let mut rhs_chunk = rhs_first;
        let mut found = aarch64::sve2::zero_found_mask();
        loop {
            // SAFETY: same SVE2 precondition as the caller's.
            found =
                unsafe { aarch64::sve2::found_or(found, lhs_chunk.as_ptr(), rhs_chunk.as_ptr()) };

            let a_max = *lhs_chunk.last().unwrap();
            let b_max = *rhs_chunk.last().unwrap();
            if a_max <= b_max {
                // SAFETY: same SVE2 precondition; `buffer` is a whole block.
                let written = unsafe {
                    aarch64::sve2::unmatched_store(lhs_chunk.as_ptr(), found, buffer.as_mut_ptr())
                };
                visitor.visit_packed(&buffer, written);
                i += 1;
                match lhs_chunks.get(i) {
                    Some(next) => lhs_chunk = next,
                    None => break,
                }
                found = aarch64::sve2::zero_found_mask();
            }
            if b_max <= a_max {
                j += 1;
                match rhs_chunks.get(j) {
                    Some(next) => rhs_chunk = next,
                    None => break,
                }
            }
        }

        debug_assert!(i == lhs_chunks.len() || j == rhs_chunks.len());

        if i < lhs_chunks.len() {
            // `rhs` ran out first: the current `lhs` chunk still has to be checked against the
            // fewer than `LANES` values left, padded with a value that is certainly removed.
            let rhs_tail = &rhs[LANES * j..];
            if !rhs_tail.is_empty() {
                let mut padded: [u16; LANES] = [0; LANES];
                padded[..rhs_tail.len()].copy_from_slice(rhs_tail);
                padded[rhs_tail.len()..].fill(rhs_tail[0]);
                // SAFETY: same SVE2 precondition as the caller's.
                found =
                    unsafe { aarch64::sve2::found_or(found, lhs_chunk.as_ptr(), padded.as_ptr()) };
                let max_va = *lhs_chunk.last().unwrap();
                tail = rhs_tail.partition_point(|&b| b <= max_va);
            }
            // SAFETY: same SVE2 precondition; `buffer` is a whole block.
            let written = unsafe {
                aarch64::sve2::unmatched_store(lhs_chunk.as_ptr(), found, buffer.as_mut_ptr())
            };
            visitor.visit_packed(&buffer, written);
            i += 1;
        }
    }

    (i, j, tail)
}

#[simd]
fn sub_impl<S: Simd>(simd: S, lhs: &[u16], rhs: &[u16], visitor: &mut impl BinaryOperationVisitor) {
    // we handle the degenerate cases
    if lhs.is_empty() {
        return;
    } else if rhs.is_empty() {
        visitor.visit_slice(lhs);
        return;
    }

    let (lhs_chunks, _) = lhs.as_chunks::<LANES>();
    let (rhs_chunks, _) = rhs.as_chunks::<LANES>();

    let mut i = 0;
    let mut j = 0;
    let mut rhs_tail = rhs;
    if let ([lhs_first, ..], [rhs_first, ..]) = (lhs_chunks, rhs_chunks) {
        let mut lhs_chunk = lhs_first;
        let mut rhs_chunk = rhs_first;
        let mut v_a = u16x8::load_array_ref(simd, lhs_chunk);
        let mut v_b = u16x8::load_array_ref(simd, rhs_chunk);
        // we have a running mask which indicates which values from a have been
        // spotted in b, these don't get written out.
        let mut runningmask_a_found_in_b = mask16x8::splat(simd, false);
        loop {
            // a_found_in_b will contain a mask indicate for each entry in A
            // whether it is seen in B
            let a_found_in_b = matrix_cmp_mask(v_a, v_b, lhs_chunk[0] == 0 || rhs_chunk[0] == 0);
            runningmask_a_found_in_b |= a_found_in_b;
            // we always compare the last values of A and B
            let a_max = *lhs_chunk.last().unwrap();
            let b_max = *rhs_chunk.last().unwrap();
            if a_max <= b_max {
                // Ok. In this code path, we are ready to write our v_a
                // because there is no need to read more from B, they will
                // all be large values.
                let bitmask_belongs_to_difference = !runningmask_a_found_in_b;
                visitor.visit_vector(v_a, bitmask_belongs_to_difference);
                i += 1;
                match lhs_chunks.get(i) {
                    Some(next) => lhs_chunk = next,
                    None => break,
                }
                runningmask_a_found_in_b = mask16x8::splat(simd, false);
                v_a = u16x8::load_array_ref(simd, lhs_chunk);
            }
            if b_max <= a_max {
                // in this code path, the current v_b has become useless
                j += 1;
                match rhs_chunks.get(j) {
                    Some(next) => rhs_chunk = next,
                    None => break,
                }
                v_b = u16x8::load_array_ref(simd, rhs_chunk);
            }
        }

        debug_assert!(i == lhs_chunks.len() || j == rhs_chunks.len());
        rhs_tail = &rhs[LANES * j..];

        // End of main vectorized loop
        // At this point either all of lhs's chunks are processed, which is the end of the
        // vectorized processing, or all of rhs's chunks are and we are not done processing
        // `lhs_chunk`... so we need to finish it off.
        if i < lhs_chunks.len() {
            if !rhs_tail.is_empty() {
                let mut buffer: [u16; 8] = [0; 8]; // buffer to do a masked load
                buffer[..rhs_tail.len()].copy_from_slice(rhs_tail);
                // Ensure the buffer is filled with a value we should remove: we do not want to
                // end up trying to remove zero values which aren't actually in rhs
                buffer[rhs_tail.len()..].fill(rhs_tail[0]);
                v_b = u16x8::load_array_ref(simd, &buffer);
                let a_found_in_b = matrix_cmp_mask(v_a, v_b, lhs_chunk[0] == 0 || rhs_tail[0] == 0);
                runningmask_a_found_in_b |= a_found_in_b;
                // Read from `lhs_chunk` (which `v_a` was loaded from): reading a lane of `v_a`
                // makes LLVM split `v_a` into pieces in the loop above
                let max_va = *lhs_chunk.last().unwrap();
                let used_rhs = rhs_tail.partition_point(|&b| b <= max_va);
                rhs_tail = &rhs_tail[used_rhs..];
            }
            let bitmask_belongs_to_difference = !runningmask_a_found_in_b;
            visitor.visit_vector(v_a, bitmask_belongs_to_difference);
            i += 1;
        }
    }

    // do the tail using scalar code
    scalar::sub(&lhs[LANES * i..], rhs_tail, visitor);
}

/// Compare all lanes in `a` to all lanes in `b`
///
/// Returns result mask will be set if any lane at `a[i]` is in any lane of `b`
///
/// ### Example
/// ```ignore
/// let a = u16x8::from_slice(simd, &[1, 2, 3, 4, 32, 33, 34, 35]);
/// let b = u16x8::from_slice(simd, &[2, 4, 6, 8, 10, 12, 14, 16]);
/// let result = matrix_cmp_u16(a, b);
/// assert_eq!(result.to_bitmask(), 0b0000_1010);
/// ```
#[inline(always)]
fn matrix_cmp_u16<S: Simd>(a: u16x8<S>, b: u16x8<S>) -> mask16x8<S> {
    a.simd_eq(b)
        | a.simd_eq(b.rotate_elements_left::<1>())
        | a.simd_eq(b.rotate_elements_left::<2>())
        | a.simd_eq(b.rotate_elements_left::<3>())
        | a.simd_eq(b.rotate_elements_left::<4>())
        | a.simd_eq(b.rotate_elements_left::<5>())
        | a.simd_eq(b.rotate_elements_left::<6>())
        | a.simd_eq(b.rotate_elements_left::<7>())
}

/// Like [`matrix_cmp_u16`], with a hint for when PCMPISTRM can be used
///
/// `may_contain_zero` must be true if either vector may contain a zero lane: because the vectors
/// come from sorted arrays, that can only be the first lane of the first vector of either array.
///
/// Uses the SSE4.2 PCMPISTRM instruction where it is available, falling back to the slower
/// PCMPESTRM when there may be a zero (which PCMPISTRM treats as the end of the string).
#[inline(always)]
fn matrix_cmp_mask<S: Simd>(a: u16x8<S>, b: u16x8<S>, may_contain_zero: bool) -> mask16x8<S> {
    if !may_contain_zero {
        debug_assert!(a[0] != 0 && b[0] != 0)
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(sse4_2) = a.token().level().as_sse4_2() {
        return x86::matrix_cmp_mask(sse4_2, a.into(), b.into(), may_contain_zero)
            .simd_into(a.simd);
    }
    matrix_cmp_u16(a, b)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    fearless_simd::kernel!(
        /// Returns a mask with lane `i` set if lane `i` of `a` is equal to any lane of `b`
        #[inline]
        pub(super) fn matrix_cmp_mask(
            sse4_2: Sse4_2,
            a: __m128i,
            b: __m128i,
            may_contain_zero: bool,
        ) -> __m128i {
            const MODE: i32 = _SIDD_UWORD_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_UNIT_MASK;
            if may_contain_zero {
                _mm_cmpestrm::<MODE>(b, 8, a, 8)
            } else {
                _mm_cmpistrm::<MODE>(b, a)
            }
        }
    );
}

/// Returns the number of lanes set in `mask`
#[inline(always)]
pub fn count_set_lanes<S: Simd>(mask: mask16x8<S>) -> usize {
    // Masking off the high bits lets LLVM prove the count is at most `LANES`, but for some
    // `to_bitmask` implementations (e.g. NEON) LLVM can't see that without help.
    (mask.to_bitmask() & 0xff).count_ones() as usize
}

/// Assuming that a and b are sorted, returns an array of the sorted output.
#[inline(always)]
fn bitonic_merge<S: Simd, V: SimdInt<S>>(mut a: V, mut b: V) -> (V, V) {
    const { assert!(V::LEN.is_power_of_two()) }

    // Conceptually, a ++ reverse(b) is a bitonic sequence.
    b = b.reverse();

    // Each bitonic stage compare-exchanges positions that differ in one index
    // bit, from the most significant down. Lane-wise min/max between `a` and
    // `b` handles the top bit (which vector a value is in). Interleaving is a
    // perfect shuffle: it rotates the index bits left by one, moving the next
    // bit to compare into the top position. After log2(2 * LEN) stages, the
    // bits have rotated all the way around, so the lanes are back in
    // ascending order.
    for _ in 0..V::LEN.trailing_zeros() + 1 {
        let lo = a.min(b);
        let hi = a.max(b);
        (a, b) = lo.interleave(hi);
    }

    (a, b)
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::bitmap::store::array_store::visitor::VecWriter;
    // Only the path-identity tests below count through a counter, and those need `std` for the
    // walk counters they read, so this import is `std`-only too - an unconditional one is an
    // unused-import error in the `--no-default-features` legs.
    #[cfg(feature = "std")]
    use crate::bitmap::store::array_store::visitor::CardinalityCounter;
    use alloc::vec::Vec;
    use proptest::prelude::*;

    fn check_bitonic_merge<S: Simd, V: SimdInt<S>>(
        simd: S,
        lhs: &[V::Element],
        rhs: &[V::Element],
    ) {
        let mut expected = [lhs, rhs].concat();
        expected.sort_unstable();

        let (lo, hi) = bitonic_merge(V::from_slice(simd, lhs), V::from_slice(simd, rhs));
        assert_eq!(lo.as_slice(), &expected[..V::LEN], "lhs: {lhs:?}, rhs: {rhs:?}");
        assert_eq!(hi.as_slice(), &expected[V::LEN..], "lhs: {lhs:?}, rhs: {rhs:?}");
    }

    #[test]
    fn bitonic_merge_handles_every_distinct_lane_interleaving() {
        dispatch!(level(), simd => {
            for mask in 0..=u16::MAX {
                if mask.count_ones() as usize != LANES {
                    continue;
                }
                let mut lhs = Vec::with_capacity(LANES);
                let mut rhs = Vec::with_capacity(LANES);
                for value in 0..16 {
                    if mask & (1 << value) != 0 {
                        lhs.push(value);
                    } else {
                        rhs.push(value);
                    }
                }
                check_bitonic_merge::<_, u16x8<_>>(simd, &lhs, &rhs);
            }
        });
    }

    /// Checks the vectorized op produces the same result as the scalar op
    fn check_op(
        vector: impl Fn(&[u16], &[u16], &mut VecWriter),
        scalar: impl Fn(&[u16], &[u16], &mut VecWriter),
        lhs: &[u16],
        rhs: &[u16],
    ) {
        let mut expected = VecWriter::new(lhs.len() + rhs.len());
        scalar(lhs, rhs, &mut expected);
        let mut actual = VecWriter::new(lhs.len() + rhs.len());
        vector(lhs, rhs, &mut actual);
        assert_eq!(actual.into_inner(), expected.into_inner());
    }

    /// Checks all vectorized ops produce the same results as the scalar ops
    fn check_all(lhs: &[u16], rhs: &[u16]) {
        check_op(or, scalar::or, lhs, rhs);
        check_op(and, scalar::and, lhs, rhs);
        check_op(xor, scalar::xor, lhs, rhs);
        check_op(sub, scalar::sub, lhs, rhs);
    }

    proptest! {
        #[test]
        fn bitonic_merge_matches_sorted_concatenation(
            mut lhs in prop::array::uniform8(prop_oneof![any::<u16>(), 0u16..16]),
            mut rhs in prop::array::uniform8(prop_oneof![any::<u16>(), 0u16..16]),
        ) {
            lhs.sort_unstable();
            rhs.sort_unstable();
            dispatch!(level(), simd => {
                check_bitonic_merge::<_, u16x8<_>>(simd, &lhs, &rhs);
            });
        }

        #[test]
        fn vector_ops_match_scalar_dense(
            lhs in prop::collection::btree_set(0u16..256, 0..200),
            rhs in prop::collection::btree_set(0u16..256, 0..200),
        ) {
            check_all(&Vec::from_iter(lhs), &Vec::from_iter(rhs));
        }

        #[test]
        fn vector_ops_match_scalar_sparse(
            lhs in prop::collection::btree_set(any::<u16>(), 0..200),
            rhs in prop::collection::btree_set(any::<u16>(), 0..200),
        ) {
            check_all(&Vec::from_iter(lhs), &Vec::from_iter(rhs));
        }
    }

    #[test]
    fn vector_ops_match_scalar_at_lane_boundaries() {
        // Lengths around multiples of `LANES` exercise the scalar fallback, the vector loops,
        // and the partial vector tails; the offsets give disjoint, interleaved, and equal inputs.
        let lens = [0, 1, 7, 8, 9, 15, 16, 17, 24, 25];
        for len_l in lens {
            for len_r in lens {
                for offset in [0, 1, 4, 8, 64] {
                    let lhs: Vec<u16> = (0..len_l).map(|x| 2 * x).collect();
                    let rhs: Vec<u16> = (0..len_r).map(|x| 2 * x + offset).collect();
                    check_all(&lhs, &rhs);
                }
            }
        }
    }

    #[test]
    fn matrix_cmp_finds_lanes_of_a_in_b() {
        dispatch!(level(), simd => {
            let a = u16x8::from_slice(simd, &[1, 2, 3, 4, 32, 33, 34, 35]);
            let b = u16x8::from_slice(simd, &[2, 4, 6, 8, 10, 12, 14, 35]);
            assert_eq!(matrix_cmp_u16(a, b).to_bitmask(), 0b1000_1010);
            assert_eq!(matrix_cmp_mask(a, b, false).to_bitmask(), 0b1000_1010);
            assert_eq!(matrix_cmp_mask(a, b, true).to_bitmask(), 0b1000_1010);
            let a = u16x8::from_slice(simd, &[0, 2, 3, 4, 32, 33, 34, 35]);
            let b = u16x8::from_slice(simd, &[0, 4, 6, 8, 10, 12, 14, 35]);
            assert_eq!(matrix_cmp_mask(a, b, true).to_bitmask(), 0b1000_1001);
        });
    }

    // The dispatch decides at runtime which walk a call takes, and a suite that only checks
    // outputs cannot tell "the SVE2 walk is correct" from "the SVE2 walk never ran" - on a CPU
    // without the feature the second is simply true, and every test still says ok. So the tests
    // below force the decision both ways and then ask the code which way it went, through the
    // counters next to the dispatch. Together they are the two halves of one claim: the fallback
    // is exercised where the feature is absent, and the kernel is exercised where it is present.

    /// Which walks ran since the last `take_walks`. The SVE2 fields stay zero where no SVE2 walk
    /// is compiled in, which is also what the portable tests expect.
    #[cfg(feature = "std")]
    #[derive(Debug, Default, PartialEq, Eq)]
    struct Walks {
        portable: u32,
        sve2_writer: u32,
        sve2_counter: u32,
    }

    #[cfg(feature = "std")]
    fn take_walks() -> Walks {
        let w = Walks {
            portable: PORTABLE_WALKS.with(|c| {
                let v = c.get();
                c.set(0);
                v
            }),
            ..Walks::default()
        };
        // Rebuilt rather than assigned: on other targets there is nothing to assign, and an
        // unconditional `let mut` would then be an unused-mut warning.
        #[cfg(all(target_arch = "aarch64", feature = "std"))]
        let w = Walks {
            sve2_writer: SVE2_WRITER_WALKS.with(|c| {
                let v = c.get();
                c.set(0);
                v
            }),
            sve2_counter: SVE2_COUNTER_WALKS.with(|c| {
                let v = c.get();
                c.set(0);
                v
            }),
            ..w
        };
        w
    }

    /// A ragged pair on purpose: 131 = 16 * 8 + 3, so the walks run their vectorized loop and hand
    /// a tail to the scalar path, which is where an agreement test at len 64 would prove nothing.
    #[cfg(feature = "std")]
    fn ragged_pair() -> (Vec<u16>, Vec<u16>) {
        let lhs: Vec<u16> = (0..131u16).map(|x| 3 * x).collect();
        let rhs: Vec<u16> = (0..37u16).map(|x| 3 * x + 6).collect();
        (lhs, rhs)
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_closed_gate_walks_the_portable_path() {
        let (lhs, rhs) = ragged_pair();
        let want: Vec<u16> = lhs.iter().copied().filter(|v| rhs.binary_search(v).is_ok()).collect();
        assert!(!want.is_empty(), "the fixture must actually intersect");

        take_walks();
        let mut out = VecWriter::new(lhs.len());
        and_gate(&lhs, &rhs, &mut out, false);
        assert_eq!(
            take_walks(),
            Walks { portable: 1, ..Walks::default() },
            "with the gate closed the portable walk must be the one that runs"
        );
        assert_eq!(out.into_inner(), want);

        take_walks();
        let mut out = VecWriter::new(lhs.len());
        sub_gate(&lhs, &rhs, &mut out, false);
        assert_eq!(
            take_walks(),
            Walks { portable: 1, ..Walks::default() },
            "with the gate closed `sub` must take the portable walk too"
        );
        let want: Vec<u16> =
            lhs.iter().copied().filter(|v| rhs.binary_search(v).is_err()).collect();
        assert_eq!(out.into_inner(), want);
    }

    /// `intersection_len` uses the counter sink, whose walk is a different kernel from the
    /// writer's (`cntp` where the mask is produced, no weights, no swizzle). Asserting the writer
    /// walk alone would let the counter walk fall through to the portable path unnoticed.
    #[cfg(feature = "std")]
    #[test]
    fn a_closed_gate_walks_the_portable_path_for_a_counter() {
        let (lhs, rhs) = ragged_pair();
        let want = lhs.iter().filter(|v| rhs.binary_search(v).is_ok()).count();

        take_walks();
        let mut counter = CardinalityCounter::new();
        and_gate(&lhs, &rhs, &mut counter, false);
        assert_eq!(
            take_walks(),
            Walks { portable: 1, ..Walks::default() },
            "a counter visitor with the gate closed must take the portable walk"
        );
        assert_eq!(counter.into_inner(), want as u64);
    }

    /// The other half: on a CPU that has the feature, the gate being open has to put calls in the
    /// SVE2 walks, and the counters say whether it did. This is the test that fails if the kernel
    /// is compiled out, mis-gated, or dead-stripped - all of which leave the output tests green.
    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    #[test]
    fn an_open_gate_walks_the_sve2_paths() {
        if !aarch64::have_sve2() {
            // Not a pass, and not silent either: a skipped proof has to be findable in the log, or
            // a runner image that loses the feature converts this into a green lie. What is printed
            // is what the detector actually answered, so the line says which CPU this was.
            std::eprintln!(
                "SKIP an_open_gate_walks_the_sve2_paths: is_aarch64_feature_detected says \
                 sve2={} sve={} neon={}, so the SVE2 instructions below are undefined on this CPU \
                 and only the portable walk is reachable; the claim this machine can make is \
                 a_closed_gate_walks_the_portable_path (the machine itself is the `Model name` \
                 line of the `lscpu` step in this job)",
                std::arch::is_aarch64_feature_detected!("sve2"),
                std::arch::is_aarch64_feature_detected!("sve"),
                std::arch::is_aarch64_feature_detected!("neon"),
            );
            return;
        }
        let (lhs, rhs) = ragged_pair();
        let want: Vec<u16> = lhs.iter().copied().filter(|v| rhs.binary_search(v).is_ok()).collect();

        take_walks();
        let mut out = VecWriter::new(lhs.len());
        and_gate(&lhs, &rhs, &mut out, true);
        assert_eq!(
            take_walks(),
            Walks { portable: 1, ..Walks::default() },
            "with the gate open `and` through a writer takes the portable walk: the SVE2 writer \
             walk was deleted as unmeasured, so an open gate may not put this call in it"
        );
        assert_eq!(out.into_inner(), want);

        take_walks();
        let mut counter = CardinalityCounter::new();
        and_gate(&lhs, &rhs, &mut counter, true);
        assert_eq!(
            take_walks(),
            Walks { sve2_counter: 1, ..Walks::default() },
            "with the gate open a counter visitor must take the SVE2 counter walk"
        );
        assert_eq!(counter.into_inner(), want.len() as u64);

        take_walks();
        let mut out = VecWriter::new(lhs.len());
        sub_gate(&lhs, &rhs, &mut out, true);
        assert_eq!(
            take_walks(),
            Walks { sve2_writer: 1, ..Walks::default() },
            "with the gate open `sub` must take the SVE2 walk"
        );
        let want: Vec<u16> =
            lhs.iter().copied().filter(|v| rhs.binary_search(v).is_err()).collect();
        assert_eq!(out.into_inner(), want);
    }

    /// A visitor that writes, and is not a counter: it forwards every call to a [`VecWriter`] and
    /// leaves [`BinaryOperationVisitor::as_counter`] at its default `None`, which is the only thing
    /// [`and_count_sve2`] tests to decide whether it may take the SVE2 walk.
    ///
    /// It exists so the guard below is about *writing visitors* rather than about one type name: a
    /// future change that routes calls by `TypeId::of::<VecWriter>()` instead of by `as_counter()`
    /// would send this visitor into a kernel, and the guard is meant to notice.
    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    struct WritingVisitor(VecWriter);

    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    impl BinaryOperationVisitor for WritingVisitor {
        fn visit_vector<S: Simd>(&mut self, value: u16x8<S>, mask: mask16x8<S>) {
            self.0.visit_vector(value, mask)
        }
        fn visit_scalar(&mut self, value: u16) {
            self.0.visit_scalar(value)
        }
        fn visit_slice(&mut self, values: &[u16]) {
            self.0.visit_slice(values)
        }
        fn visit_packed(&mut self, values: &[u16; LANES], len: usize) {
            self.0.visit_packed(values, len)
        }
        // `as_counter` deliberately not implemented: this visitor wants the values.
    }

    /// The guard that keeps the deleted SVE2 `and` **writer** out of the tree.
    ///
    /// `and_sve2` (the writing walk; the counter walk stayed) was deleted because the sealed campaign
    /// `final9-ad8d0bb` — 30 ids, two legs per arm, printed by `table.py@6d6afb17` — put it at
    /// **flat 19 / win 4 / loss 7**: the wins were 1.3–1.8 ns on 38–44 ns rows at n=8 and n=16, and the
    /// losses were `and/n=4096_overlap=5pct_dist=spread_pool=64` 1937.9 → 2104.3 ns and
    /// `and/n=2048_overlap=5pct_dist=spread_pool=126` 1007.2 → 1088.4 ns, both outside that row's own
    /// null deviation. A kernel that measures flat-to-worse does not get a gate branch kept warm for a
    /// better day, so the walk is gone rather than hidden behind a size or density heuristic — and this
    /// test is what makes "gone" a claim the suite checks instead of a claim the git log remembers.
    ///
    /// **Its own failure mode is the point, so it is shown, not assumed.** `sve2_writer == 0` on its own
    /// is the shape of every check that cannot fail here (RUNBOOK R10): it is equally true if the
    /// counter is dead, if `note_sve2_writer_walk` loses its call, or if this CPU never had SVE2. So the
    /// last block drives the writer counter through the walk that *was* defended by measurement
    /// (`sub_gate`, whose `sub_sve2` walk wins 0.89–0.91 with zero losses in the same campaign) and
    /// requires it to record `1`, and the counter walk through `and_gate` and requires `1` there. Delete
    /// `note_sve2_writer_walk` and this test fails on that block while the first two go green: the zero
    /// above is then demonstrably a measurement and not silence.
    ///
    /// `aarch64`-only, on purpose. On x86 `note_sve2_writer_walk` compiles to nothing and the SVE2
    /// counters do not exist at all, so `sve2_writer == 0` there is true for *every* source, guarded or
    /// not — a check that passes by dying. x86 CI gets `a_closed_gate_walks_the_portable_path`; only a
    /// CPU that can execute the walk can prove it was not entered.
    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    #[test]
    fn a_writing_visitor_enters_no_sve2_writer_walk_because_the_measurement_did_not_defend_it() {
        if !aarch64::have_sve2() {
            // Loud, not green: see an_open_gate_walks_the_sve2_paths for why a skipped proof has to be
            // findable in the log. The claim this machine can make is the closed-gate one.
            std::eprintln!(
                "SKIP a_writing_visitor_enters_no_sve2_writer_walk_because_the_measurement_did_not_\
                 defend_it: is_aarch64_feature_detected says sve2={}, so no SVE2 walk is reachable \
                 here and the writer counter could stay 0 whatever the source says; this proof needs \
                 an SVE2 CPU (the Spark, or CI's aarch64 (SVE2) job)",
                std::arch::is_aarch64_feature_detected!("sve2"),
            );
            return;
        }
        let (lhs, rhs) = ragged_pair();
        let want: Vec<u16> = lhs.iter().copied().filter(|v| rhs.binary_search(v).is_ok()).collect();
        assert!(
            !want.is_empty() && want.len() < lhs.len(),
            "the fixture must both intersect and drop something: {} of {}",
            want.len(),
            lhs.len()
        );

        // 1. A writing visitor with the gate open takes the portable walk, and no SVE2 walk of any
        //    kind. This is the guard.
        take_walks();
        let mut out = WritingVisitor(VecWriter::new(lhs.len()));
        and_gate(&lhs, &rhs, &mut out, true);
        let w = take_walks();
        assert_eq!(
            w,
            Walks { portable: 1, ..Walks::default() },
            "a writing visitor with the gate open must take the portable walk and enter no SVE2 \
             writer walk; the writer was measured flat-to-worse and deleted, so an open gate is not \
             licence to route a writing `and` into one (got {:?})",
            w
        );
        assert_eq!(
            out.0.into_inner(),
            want,
            "the portable walk must still produce the intersection"
        );

        // 2. Same through the shipped writer type, so block 1 is not a property of my wrapper.
        let leaked = take_walks();
        assert_eq!(
            leaked,
            Walks::default(),
            "block 1 must have drained its own counters; a leftover {:?} means a count leaked \
             between blocks and every number below is borrowed from the block before it",
            leaked
        );
        let mut out = VecWriter::new(lhs.len());
        and_gate(&lhs, &rhs, &mut out, true);
        let w = take_walks();
        assert_eq!(
            w,
            Walks { portable: 1, ..Walks::default() },
            "`VecWriter` with the gate open must likewise take the portable walk (got {:?})",
            w
        );
        assert_eq!(out.into_inner(), want);

        // 3. The counters are live: the walks that the measurement *did* defend do register. Without
        //    this, blocks 1 and 2 assert nothing (R10).
        let mut out = VecWriter::new(lhs.len());
        sub_gate(&lhs, &rhs, &mut out, true);
        let w = take_walks();
        assert_eq!(
            w,
            Walks { sve2_writer: 1, ..Walks::default() },
            "`sub`'s defended writer walk must record itself, or the zero in blocks 1-2 is \
             indistinguishable from a dead counter (got {:?})",
            w
        );
        let want_sub: Vec<u16> =
            lhs.iter().copied().filter(|v| rhs.binary_search(v).is_err()).collect();
        assert_eq!(out.into_inner(), want_sub);

        take_walks();
        let mut counter = CardinalityCounter::new();
        and_gate(&lhs, &rhs, &mut counter, true);
        let w = take_walks();
        assert_eq!(
            w,
            Walks { sve2_counter: 1, ..Walks::default() },
            "a counter visitor with the gate open must record the SVE2 counter walk (got {:?})",
            w
        );
        assert_eq!(counter.into_inner(), want.len() as u64);

        // 4. Nothing is left counting: every block above read its own snapshot, so no block's zero was
        //    produced by a previous block's reset.
        assert_eq!(
            take_walks(),
            Walks::default(),
            "the walks must be drained at the end of the test; anything left means a walk was \
             counted twice and the per-block numbers above are not each call's own"
        );
    }

    /// The control aspect, proven to be the same *code* and not merely the same name.
    ///
    /// Every ratio in the campaign's tables is measured against `or`, so the claim has to survive
    /// the objection "both arms run something called `or`" rather than "both arms run the same
    /// thing". Three directions, because each one alone leaves a way to lie:
    ///
    ///   * `or` notes the portable walk itself, so the instrument can speak about it at all — with
    ///     no gate and no kernel, nothing else would ever note it, and silence would look like a
    ///     pass;
    ///   * with the gate open on a CPU that has SVE2 — the strongest position from which to route
    ///     it into a kernel — it still records portable and no SVE2 walk;
    ///   * and the instrument is not simply deaf: the same snapshot, taken the same way, does record
    ///     the two SVE2 walks that exist. Without that the `(0, 0)` above is unfalsifiable.
    ///
    /// What one tree cannot prove is that the HEAD binary reaches this same `or_impl` — that tree
    /// has no kernels module to route through at all. The PR body makes that half from the two bench
    /// binaries' symbol tables, which is the only place both arms exist side by side.
    #[cfg(feature = "std")]
    #[test]
    fn the_control_aspect_walks_the_portable_path() {
        let (lhs, rhs) = ragged_pair();
        take_walks();
        let mut out = VecWriter::new(lhs.len() + rhs.len());
        or(&lhs, &rhs, &mut out);
        let w = take_walks();
        assert_eq!(
            w.portable, 1,
            "`or` must note exactly the portable walk it dispatches to, or the control is unattributed"
        );
        assert!(!out.into_inner().is_empty(), "and the walk must have produced a union");

        #[cfg(target_arch = "aarch64")]
        if aarch64::have_sve2() {
            take_walks();
            let mut out = VecWriter::new(lhs.len() + rhs.len());
            or(&lhs, &rhs, &mut out);
            let w = take_walks();
            assert_eq!(
                (w.portable, w.sve2_writer, w.sve2_counter),
                (1, 0, 0),
                "the control aspect may not reach an SVE2 walk even with the gate open: the arms \
                 would then differ by code, and every ratio in the table would be a property of the \
                 dispatch rather than of the kernels"
            );

            take_walks();
            let mut counter = CardinalityCounter::new();
            and_gate(&lhs, &rhs, &mut counter, true);
            let mut sub_out = VecWriter::new(lhs.len());
            sub_gate(&lhs, &rhs, &mut sub_out, true);
            let w = take_walks();
            assert_eq!(
                (w.sve2_counter, w.sve2_writer),
                (1, 1),
                "the same instrument must still record the SVE2 walks it can see, or `or`'s zeros \
                 above measure the instrument and not the code"
            );
        }
    }

    /// Which walks a degenerate call enters - pinned explicitly, because the agreement proptest
    /// below only reaches these inputs when it happens to draw an empty side. The two early answers
    /// in `sub_gate`'s SVE branch (empty `lhs`, empty `rhs`) return before a walk starts, so nothing
    /// may claim them, while `and_gate`'s SVE branch hands a writer visitor down to the portable
    /// walk, and the portable branch notes itself whether or not the input is empty. That
    /// asymmetry is what the proptest's expectations are written against; asserting it here is what
    /// stops it being an accident either side discovers late.
    #[cfg(feature = "std")]
    #[test]
    fn a_degenerate_call_enters_no_walk() {
        take_walks();
        let mut nothing = VecWriter::new(0);
        sub_gate(&[], &[1, 2, 3], &mut nothing, false);
        let mut all = VecWriter::new(0);
        sub_gate(&[1, 2, 3], &[], &mut all, false);
        let w = take_walks();
        assert_eq!(
            (w.portable, w.sve2_writer, w.sve2_counter),
            (2, 0, 0),
            "the portable branch notes the walk it dispatches to, degenerate input or not"
        );
        assert_eq!(nothing.into_inner(), Vec::<u16>::new());
        assert_eq!(all.into_inner(), vec![1, 2, 3]);

        #[cfg(target_arch = "aarch64")]
        if aarch64::have_sve2() {
            take_walks();
            let mut nothing = VecWriter::new(0);
            sub_gate(&[], &[1, 2, 3], &mut nothing, true);
            let mut all = VecWriter::new(0);
            sub_gate(&[1, 2, 3], &[], &mut all, true);
            let w = take_walks();
            assert_eq!(
                (w.sve2_writer, w.portable),
                (0, 0),
                "an empty side is answered by `sub_gate` before the walk, so no walk may claim it"
            );
            assert_eq!(nothing.into_inner(), Vec::<u16>::new());
            assert_eq!(all.into_inner(), vec![1, 2, 3]);

            take_walks();
            let mut out = VecWriter::new(0);
            and_gate(&[], &[1, 2, 3], &mut out, true);
            let w = take_walks();
            assert_eq!(
                (w.sve2_writer, w.sve2_counter, w.portable),
                (0, 0, 1),
                "an open gate with a writer visitor falls through the counter attempt to the \
                 portable walk, which notes itself even for an empty `lhs` - the SVE2 writer walk \
                 that used to claim this call is deleted"
            );
            assert_eq!(out.into_inner(), Vec::<u16>::new());
        }
    }

    // Needs `std` for the walk counters it attributes with; under `no_std` the same input is still
    // covered for output equality by `check_all` and the kernel proptests in `aarch64.rs`.
    #[cfg(feature = "std")]
    proptest! {
        /// One input through both walks, each attributed to the walk that claims it. Equal outputs
        /// from two walks that both ran is the whole correctness claim for the kernels; equal
        /// outputs where only one ran is the bug this test exists to catch.
        #[test]
        fn both_walks_agree_on_the_same_input(
            lhs_set in prop::collection::btree_set(0u16..2048, 0..600),
            rhs_set in prop::collection::btree_set(0u16..2048, 0..600),
        ) {
            let lhs = Vec::from_iter(lhs_set);
            let rhs = Vec::from_iter(rhs_set);

            take_walks();
            let mut portable_out = VecWriter::new(lhs.len());
            and_gate(&lhs, &rhs, &mut portable_out, false);
            let mut portable_sub = VecWriter::new(lhs.len());
            sub_gate(&lhs, &rhs, &mut portable_sub, false);
            let w = take_walks();
            assert_eq!(
                (w.portable, w.sve2_writer, w.sve2_counter),
                (2, 0, 0),
                "with the gate closed nothing but the portable walk may run"
            );
            // Named for the aarch64 arm below; on other targets nothing compares it.
            let _ = &portable_sub;

            #[cfg(target_arch = "aarch64")]
            if aarch64::have_sve2() {
                take_walks();
                let mut sve_out = VecWriter::new(lhs.len());
                and_gate(&lhs, &rhs, &mut sve_out, true);
                let w = take_walks();
                // A writer visitor is not a counter, so `and_count_sve2` returns `None` and the call
                // falls through to the portable walk. Asserting `sve2_writer == 1` here is what the
                // deleted kernel used to require; asserting `0` is what keeps it deleted, since a
                // resurrected branch would trip this on an open gate.
                assert_eq!((w.sve2_writer, w.portable), (0, 1), "`and` took the walk it was not told to");
                let want_and = portable_out.into_inner();
                assert_eq!(sve_out.into_inner(), want_and);
                let mut sve_sub = VecWriter::new(lhs.len());
                sub_gate(&lhs, &rhs, &mut sve_sub, true);
                let w = take_walks();
                // The two degenerate arms of `sub_gate`'s SVE branch - empty `lhs`, empty `rhs` -
                // answer the call before the walk starts, exactly as `sub_impl` does, so the
                // honest expectation is that no walk is entered for them. Asserting `1` there was
                // this test's own bug: it failed on the CI runner and passed on the Spark, because
                // proptest had to draw an empty side to see it. `a_degenerate_call_enters_no_walk`
                // pins those two arms explicitly instead of leaving them to a draw.
                let sub_walks = !lhs.is_empty() && !rhs.is_empty();
                assert_eq!(
                    (w.sve2_writer, w.portable),
                    (u32::from(sub_walks), 0),
                    "`sub` took the walk it was not told to (lhs {} , rhs {})",
                    lhs.len(),
                    rhs.len(),
                );
                assert_eq!(sve_sub.into_inner(), portable_sub.into_inner());

                take_walks();
                let mut sve_count = CardinalityCounter::new();
                and_gate(&lhs, &rhs, &mut sve_count, true);
                let w = take_walks();
                assert_eq!((w.sve2_counter, w.portable), (1, 0), "a counter took the walk it was not told to");
                assert_eq!(sve_count.into_inner(), want_and.len() as u64);
            }
        }
    }

    /// CI's `Which kernel path the tests took` step greps for this name and prints whatever it
    /// finds, so this is the record - from the code that ran, not from the build flags - of which
    /// walk the suite executed on the machine it ran on.
    ///
    /// It deliberately asserts nothing about the path: the three tests above are what fail when a
    /// path is wrong, and a diagnostic that can turn a green job red for a printing reason gets
    /// ignored by everyone. What it prints is the runtime detector's own answer, the compile-time
    /// facts, and the walk counters after one call of each kind - `and` through a writer, `and`
    /// through a counter, and `sub`. The CPU model itself comes from the `lscpu` line the same
    /// job prints a few steps earlier, so the two lines together say who ran what.
    #[cfg(feature = "std")]
    #[test]
    fn report_cpu_features() {
        println!(
            "kernel path report: target_arch={} std={} gate_sve2={} cfg_sve2={} cfg_neon={}",
            if cfg!(target_arch = "aarch64") {
                "aarch64"
            } else if cfg!(target_arch = "x86_64") {
                "x86_64"
            } else {
                "other"
            },
            cfg!(feature = "std"),
            have_sve2_gate(),
            cfg!(target_feature = "sve2"),
            cfg!(target_feature = "neon"),
        );

        take_walks();
        let (lhs, rhs) = ragged_pair();
        let mut writer = VecWriter::new(lhs.len());
        and(&lhs, &rhs, &mut writer);
        let mut counter = CardinalityCounter::new();
        and(&lhs, &rhs, &mut counter);
        let mut sub_writer = VecWriter::new(lhs.len());
        sub(&lhs, &rhs, &mut sub_writer);
        let w = take_walks();
        println!(
            "kernel path report: n=131/37 sve2_writer={} sve2_counter={} portable={}",
            w.sve2_writer, w.sve2_counter, w.portable
        );
        // The counts are not asserted here, but the work has to have happened for the numbers to
        // mean anything, so the three calls are checked against each other.
        assert_eq!(counter.into_inner(), writer.into_inner().len() as u64);
        assert!(!sub_writer.into_inner().is_empty());
    }
}
