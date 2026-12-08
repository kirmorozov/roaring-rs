//! Searching and scanning the sorted `u16` array behind `ArrayStore`.
//!
//! # What is hand-written here, and what is not
//!
//! `ArrayStore`'s operations are search-dominated: `contains` and `rank` are one search each,
//! `is_subset`/`is_disjoint` walk two sorted arrays, and the skewed intersection searches a large array
//! for four elements of a small one at a time. Two of those shapes are written by hand and one is not,
//! and the split is a measurement rather than a preference.
//!
//! Hand-written: the two scans, [`any_eq`] and [`count_le`], which compare eight `u16`s at a time with
//! the results combined by `|` and `count_ones` so that no comparison becomes a jump; and
//! [`lower_bounds`], which searches four keys in one pass and has no counterpart in the standard library,
//! which searches one key at a time.
//!
//! Not hand-written: every single-key search. This module used to write those too, as data-dependent
//! arithmetic -- `base += (array[mid] < key) * half` -- on the theory that a branchless form pays one L1
//! latency per level but escapes the mispredicts, since probes against a container are effectively random
//! relative to its contents. Two legs of the sealed campaign `a2a3a5` tested that theory by forcing the
//! constant that chose between the two forms to each pole -- always the hand-written search, always the
//! standard library's -- over the same bench file and the same 1024-key pool:
//!
//! ```text
//!   array_contains/absent   len    hand-written   standard library   std is faster by
//!                             64        1331.0            335.4           3.97x
//!                            128        1495.4            383.0           3.90x
//!                            512        1827.6            492.1           3.71x
//!                           2048        2070.2            624.0           3.32x
//!                           4096        2180.3            699.8           3.12x
//! ```
//!
//! (`present` and `array_rank/rank` show the same ratios.) The hand-written kernel lost at *every* length
//! above the scan threshold, by three- to fourfold, and there was no interval in which it won -- which is
//! exactly what a threshold constant exists to find, and the reason both it and the kernel are gone.
//!
//! Those numbers are one leg per arm, so what makes them a fact rather than a bad hour on the box is the
//! control inside the same pair: at the 28 ids where the two arms select *the same shape* -- every length
//! at or below the scan threshold, where both legs scan -- they measure 0.99x to 1.08x of each other
//! (worst 1.175x, `present/8`), while at the 14 ids where the arms differ every one is 2.7x-4.3x. A pair
//! that agrees to 7% on identical code and disagrees by 4x on different code is measuring the difference.
//! (`tmp/pole-ctl.py` prints this split; it is the first thing to run on any pole pair.)
//!
//! What is *not* known is why, and the obvious story is wrong. The obvious story is that a hand-written
//! select gets re-branched by LLVM while core's does not, because core routes its select through
//! [`core::hint::select_unpredictable`], whose stated purpose is that "binary search interacts poorly with
//! branch prediction". An earlier version of this doc said exactly that. It is false, and the disproof is
//! eight lines of assembly: compiled for aarch64 (`tmp/out/asm-probe-aarch64.s`, and the two arms' own
//! `ArrayStore::contains` in `tmp/out/asm-target-{bl0,blhuge}/`), the deleted kernel and core's search are
//! the same branchless loop --
//!
//! ```text
//!   core   lsr / add / sub / ldrh / cmp / csel base / cmp / b.hi        (8 instructions)
//!   deleted lsr / add / sub / ldrh / cmp / csel half / cmp / add base / b.hi   (9, one extra add)
//! ```
//!
//! Both select on `csel`, neither branches on the key, and neither calls anything. The only structural
//! difference is one extra `add` in the deleted kernel's loop-carried chain -- the `(mid < key) * half`
//! form needs a multiply-or-select *and* an add where core's select needs one select -- which is worth
//! maybe 15 % at these lengths, not 300 %. So the gap is real, it is reproducible, and its mechanism is
//! not established; the remaining candidates are front-end (the longer body not staying resident the way
//! core's does) and how well each probe overlaps its neighbours in the OoO window, neither of which has
//! been tested here. Saying "core's search won" is supported. Saying "because branchless" was not, and a
//! future editor should not treat the deleted kernel's shape as the reason: on this box, at these lengths,
//! a hand-written branchless search lost to core's structurally identical one for a reason nobody has
//! pinned down, which is a bad trade for maintaining a second copy of it either way.
//!
//! Two consequences to keep in mind while editing this file. `is_subset`/`is_disjoint`'s skip paths search
//! as well, once per element of the short side, and they now use core's kernel like everything else; the
//! pairwise numbers published for those paths were measured against the deleted kernel, so they are
//! re-measured in this series like anything else. And the scans stay hand-written because they do win:
//! see [`LINEAR_SEARCH_MAX`] for what they beat and by how much.
//!
//! # The vector-length question
//!
//! "Can be" is load-bearing, and where it isn't is measured. A linear scan beats a binary search in a
//! window and loses outside it at *both* ends: too short and there is no vector to compare eight-wide, so
//! the scan is a loop over one or two elements where core's search is a couple of instructions; too long and
//! it is reading the whole container to answer one yes/no. Two constants per operation say where the window
//! is - [`LINEAR_SEARCH_MIN`]..=[`LINEAR_SEARCH_MAX`] for `contains`,
//! [`RANK_LINEAR_MIN`]..=[`RANK_LINEAR_MAX`] for `rank`.
//!
//! All four of those numbers are now measured on both sides of their crossing, each against its own
//! pole pair's identical-code control, and the docs carry the readings, the bands and the round:
//! `contains`' floor 5 (1.09x against at 4, 0.89x ahead at 5, on that pair's 0.20 %-worst control),
//! `rank`'s floor 8 (ties at 5, 6 and 7, clear wins from 8) and `rank`'s ceiling 40 (tie at 48, loss
//! from 56 - on two independent pairs). The fourth, `contains`' ceiling 48, waited longest: the two
//! screening rounds that first read 4 %-ahead at 48 ran on an instrument whose widest same-shape band
//! was 17.5 %, and it moved only when a repeated pair at the acceptance bar - two legs per arm, own
//! control at 0.06-0.08 % median - could see a 4 % difference at all. See its doc for that history.
//! That the two floors landed at different lengths (5 and 8) is the return on having kept them as
//! separate constants: no single floor could have expressed both measurements, and each pole pair keeps
//! ids that are genuinely identical code on both of its arms.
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

/// Elements at or below this length: `contains` scans with [`any_eq`] instead of asking core's search.
///
/// **48, measured at the acceptance bar by a repeated pair carrying its own control.** The round-9 poles
/// (`opt-lin0-r9a`/`opt-linhuge-r9a` and `opt-lin0-r9b`/`opt-linhuge-r9b`, series `aops-r14`, rig `785cde14`,
/// M=20/S=100/settle=75, two independent legs per arm; ratio below = scan-side ns over never-scan-side ns,
/// so a win for the scan is *below* 1 - the `lin0` arm forces this constant to 0, the `linhuge` arm to
/// `ARRAY_LIMIT`) read the scan ahead at every ladder length through 48 - 0.821/0.820 at 36, 0.858/0.859 at
/// 40, **0.957/0.958 at 48** (rep a/rep b) - and behind from 56 on: 1.014/1.019 at 56, 1.021/1.020 at 72,
/// 1.155/1.156 at 88, 1.289/1.290 at 104. The bar was that pair's own identical-code control - 24
/// `array_rank` ids, same code both arms - read per rep (median 0.06 %/max 0.71 %; median 0.08 %/max
/// 1.61 %) and decided on the *worse* rep: 1.61 %. The 48 rows win at 2.7x that bar in both reps, and the
/// rule fixed before the legs ran was "largest ladder length whose ratio beats 1 - band in both reps, else
/// 32 stays" - so 48 it is. Re-derive from disk: `python3 tmp/pole-ctl.py opt-lin0-r9a opt-linhuge-r9a lin`
/// and the same with the `-r9b` pair; take the last `array_threshold/contains` length clearing the worse
/// rep's band.
///
/// The lengths the ladder did not probe - 49..=55 - now scan on the strength of the bracket: 48 wins and 56
/// loses, and the policy boundary is drawn at the last measured win. That is an interpolation and says so;
/// a probe at 52 would be the way to stop guessing inside the bracket.
///
/// History, because this number moved late and a reader should know why it waited. Both screening rounds on
/// the earlier instrument (rig `c557180b`, campaign `a2a3a5`, M=5/S=50) - `opt-lin0-r7`/`opt-linhuge-r7` at
/// `f9209340` and `opt-lin0-r8`/`opt-linhuge-r8` at `897a27f` - already read 0.958 at 48 and 1.014 at 56,
/// the same shape as round 9; it stayed at 32 while that was all there was, because the widest same-shape
/// band measured anywhere in that series was 6.5 % median / 17.5 % worst (the old `bl` legs,
/// `tmp/pole-ctl.py opt-bl0-r6c opt-blhuge-r6c bl`), and a 4 % reading under a 17.5 % ceiling is a coin
/// flip dressed as a crossing. An earlier commit of this branch shipped 48 off that reading and retracted
/// it. What round 9 added was not a bigger number - it is the same 4 % - but a repeated pair at the
/// acceptance bar whose own 24-id control came back at 0.06-0.08 % median, i.e. an instrument that could
/// actually see 4 %. The number did not move; the resolution did.
///
/// The scan's own wins inside the window are not in question - see [`contains`] for those, and note they
/// are 8 %-24 %, an order of magnitude above any band here.
///
/// Setting it to 0 forces core's search everywhere, which is what the crossover measurement does to get the
/// other curve; setting it to `ARRAY_LIMIT` forces the scan everywhere and costs 20.5x at len 4096, which is
/// what the other pole measured.
const LINEAR_SEARCH_MAX: usize = 48;

/// Elements at or above this length: `contains` is allowed to scan at all. Below it, core's search.
///
/// **5, measured on both sides.** The round-8 pole pair (`opt-lin0-r8`/`opt-linhuge-r8` at `897a27f`,
/// campaign `a2a3a5`, rig `c557180b`, M=5/S=50, one leg each) reads the scan 1.09x *slower* at len 4 and
/// 0.89x *faster* at len 5 - the last losing length and the first winning one, an 11 % swing read against
/// that pair's own identical-code control (24 `array_rank` ids, same code both arms: 0.07 % median, 0.20 %
/// worst), and consistent with the ladder's own rows at 4/5/6 (1.090, 0.894, 0.891). This value used to be
/// 7, "the nearest measured neighbour" with 4, 5 and 6 unread; the `array_threshold` rows at those lengths
/// were added precisely to place this boundary, and they put it at 5.
///
/// The shape behind the crossing belongs here because it is what stops the boundary being "tidied" back
/// toward the old value: the scan is *flat* - 133.2 ns at every length below one vector (`any_eq_scalar`'s
/// fold, whose per-call setup dominates whatever the compares cost) - while core's search is a *staircase*
/// of dependent loads: 75.3 ns at len 1, 104 at 2, 122 at 3-4 (two levels), 149 at 5-8 (three). A flat
/// line and a rising staircase cross once, and below the crossing a short trip around an accumulator loop
/// simply costs more than the couple of instructions core spends on a one-to-four element search. This
/// end of the window is not symmetric with the top and it was not assumed to be.
///
/// Nothing in the test suite can tell you whether 5 is the right number here - both shapes are correct at
/// every length, which is the point of a perf threshold - so `scan_and_search_agree_at_every_length` pins
/// the weaker thing that has to hold for the number to be movable at all: that the two shapes never disagree
/// about an answer. The number itself is the bench's business.
const LINEAR_SEARCH_MIN: usize = 5;

/// Like [`LINEAR_SEARCH_MAX`], for `rank`, which counts rather than finds: a scan there is a
/// compare-and-accumulate over the whole array rather than a search for one answer, so it stays ahead of a
/// binary search to a slightly larger length.
///
/// **40, on two independent pairs.** The `rank0`/`rankhuge` poles re-taken on this code - scan-everywhere
/// against search-everywhere at the `array_threshold` lengths - put the last length where the scan still
/// wins at 40 and the first length where it clearly loses at 56. Round 8 (`opt-rank0-r8`/`opt-rankhuge-r8`
/// at `897a27f`, campaign `a2a3a5`, rig `c557180b`, M=5/S=50, one leg each; its identical-code control -
/// 48 `array_contains` ids, same code both arms - reads 0.08 % median, 3.10 % worst): scan ahead at 36
/// (0.89x) and 40 (0.88x), **a tie at 48** (0.99x, inside the band), behind at 56 (1.10x, outside it).
/// Round 7 (`opt-rank0-r7`/`opt-rankhuge-r7` at `f9209340`, a different hour and a different tree; its own
/// 42-id control reads 0.08 % median, 0.66 % worst): 0.92x at 36, 0.91x at 40, 1.03x at 48, 1.14x at 56.
/// Two pairs agreeing on 48-as-tie and 56-as-loss is why this ceiling can be re-derived without rerunning
/// anything: `python3 tmp/pole-ctl.py opt-rank0-r8 opt-rankhuge-r8 rank` and take the last
/// `array_threshold/rank` length whose ratio beats that pair's own control band.
///
/// The pre-existing 64 was not evidence: the round-6 read that put the crossing inside `(31, 64)` ran
/// while the "search" arm was this module's hand-written kernel - the one the same campaign then showed
/// was 2.7x-4.3x slower than core's above the scan threshold. A crossing read against a kernel that is no
/// longer in the comparison is that kernel's crossing, not this one's. And the readings above the ceiling
/// are not marginal: scan-over-search runs 1.10x-1.21x at 56-64 and 1.51x-1.55x at 104 across the two
/// rounds - the same shape as [`LINEAR_SEARCH_MAX`]'s upper side, arriving two lengths later because the
/// counting scan is the cheaper of the two scan shapes at a given length.
const RANK_LINEAR_MAX: usize = 40;

/// [`LINEAR_SEARCH_MIN`]'s counterpart for `rank`.
///
/// **8, measured on `rank`'s own legs - and it is worth knowing this number used to be borrowed.** It was
/// 7, copied from `contains`' crossing because `count_le_scalar` is `any_eq_scalar` with `+` instead of
/// `|`, so the short loop being avoided is the same loop; that analogy was the entire evidence, and the
/// `rank0`/`rankhuge` legs measured it and moved the number. `rank`'s own readings, each against its own
/// pair's control: clearly losing at 1-3 (round 8: 1.86x, 1.56x, 1.23x; round 7 agrees: 2.09x, 1.59x,
/// 1.30x), **a tie at 5, 6 and 7** (1.02x-1.03x, inside round 8's 3.10 %-worst band - and at 7, round 7's
/// tighter 0.66 %-worst band puts it at 1.06x, outside: a loss), then clearly ahead from 8 (0.77x-0.84x
/// through len 16). Last length that is not a win, then first that is: the floor goes at 8.
///
/// That `rank`'s floor is 8 while `contains`' is 5 is the proof this pair of constants had to be
/// separate. A single shared floor could not have expressed both measurements - at 7 it would have shipped
/// `rank` a shape that both pairs read as not-a-win - and keeping them separate is also what keeps each
/// pole pair readable: the `lin` pair controls on `array_rank` ids and the `rank` pair on `array_contains`
/// ids, each of which must be genuinely identical code on both of its arms. They are swept independently
/// too: `rankhuge` forces this one to 0, `linhuge` forces [`LINEAR_SEARCH_MIN`].
const RANK_LINEAR_MIN: usize = 8;

/// If one side is more than this many times longer than the other, `is_subset`/`is_disjoint` binary
/// search the short side's elements in the long one (skipping along it) instead of merging through
/// both: merging costs `|lhs| + |rhs|` steps, searching costs `|lhs| * log(|rhs|)`.
///
/// Same ratio convention as [`super::SKEWED_THRESHOLD`], which picks the same strategy for
/// intersection.
const GALLOP_THRESHOLD: usize = 64;

/// The first index of `array` whose value is >= `key`, or `array.len()`.
///
/// [`slice::partition_point`], not a hand-written search: the module doc has the measurement and the
/// control that backs it, and the asm showing that the two loops were the same shape to within one `add`.
/// The predicate is `<` rather than `<=` because this is the *inclusive* lower bound: the first element
/// that is not less than `key`.
#[inline]
pub(crate) fn lower_bound(array: &[u16], key: u16) -> usize {
    array.partition_point(|&value| value < key)
}

/// The number of elements of `array` that are <= `key`, i.e. the first index whose value is > `key`.
///
/// As [`lower_bound`], with `<=`. A container holds no duplicates, so this is the insertion point plus one
/// when `key` is present -- and unlike computing the insertion point and then testing the element there, it
/// is one search with no second dependent load, which is the point of this function existing.
///
/// What that second load cost, measured on the sealed campaign `a2a3a5`'s `head-r6`/`opt-r6` pair (the
/// pre-`partition_point` code, which searched for the insertion point and then read the element at it), per
/// 64 probes against the same 1024-key pool: **1.231x-1.278x over `head`** for `contains` at len
/// 512/2048/4096, and **1.043x-1.086x** for `rank` at the same lengths. The two differ because `contains`
/// paid the load *and* a compare whose answer it then returned, while `rank` only needed the index; both
/// were pure overhead, and `head` - which asks `binary_search` for a `Result` and reads its discriminant -
/// never paid either. `contains` above the threshold now does exactly what `head` does, and `rank` is one
/// `partition_point`.
#[inline]
pub(crate) fn upper_bound(array: &[u16], key: u16) -> usize {
    array.partition_point(|&value| value <= key)
}

/// Whether `key` occurs in `array`, by scanning.
///
/// Which lengths reach this is [`contains`]'s decision, not this function's: the scan is policy inside
/// [`LINEAR_SEARCH_MIN`]..=[`LINEAR_SEARCH_MAX`] and core's search outside it.
///
/// Dispatched like the rest of this module's vector code: one `Level` lookup, then the generic body
/// compiled for that level's target features. See [`any_eq_impl`] for why the loop is written as lane
/// compares feeding an accumulator rather than as a Rust-level `||`, and [`any_eq_scalar`] for what happens
/// below one vector, where the lookup would be the whole cost.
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
/// Reached only from [`any_eq`], and `any_eq` is reached only from [`contains`], whose window starts at
/// [`LINEAR_SEARCH_MIN`] = 5 - so today this runs at exactly the three lengths 5, 6 and 7, and the rest of
/// it is what a shorter window would put back in. Its measured history is the reason the window has a
/// bottom: as the policy for *every* length below [`LINEAR_SEARCH_MAX`], this fold lost to core's search at
/// the shortest lengths - **1.77x at len 1, 1.28x at 2, 1.09x at 3 and at 4** (133.2 ns against 75.3 at
/// len 1, per 64 probes, the round-8 pole pair with its 0.20 %-worst identical-code control) - and won
/// from 5 up. A fold over one element is a loop; a search over one element is not.
///
/// What it does beat is going through [`dispatch`] to discover there is nothing to vectorize: that lookup
/// alone cost about as much as the scan, which is how `array_contains/present/1` came to read 153.2 ns and
/// `array_rank/rank/1` 216.9 ns on the sealed campaign's committed leg against `head`'s 75.2 and 108.2.
///
/// The fold is `|`, not `||`, for the same reason the vector loop is: the value of each compare is wanted
/// and the control flow is not. The pre-history is that `remainder.contains(&key)` stood here, on the
/// argument that seven scalar compares are cheaper than building a mask, and `array_contains/present` cost
/// **502.3 ns at len 7** against **119.7 ns at len 8** (round-1 screening figures, one leg; the shape is the
/// claim, and it is a time that tracks the tail's length rather than the array's). A fold removes the
/// branch; the overlapping-vector trick that removed it above 8 could not, because below 8 there is no full
/// vector to overlap.
#[inline]
fn any_eq_scalar(array: &[u16], key: u16) -> bool {
    debug_assert!(array.len() < 8);
    array.iter().fold(0u8, |found, &value| found | u8::from(value == key)) != 0
}

/// How many elements of `array` are <= `key`, by scanning and accumulating.
///
/// The window that decides whether this runs at all is [`rank`]'s, through [`RANK_LINEAR_MIN`] and
/// [`RANK_LINEAR_MAX`].
#[inline]
pub(crate) fn count_le(array: &[u16], key: u16) -> usize {
    // Same length gate as [`any_eq`], same reason: below one vector there is nothing to compare eight-wide
    // and the `Level` lookup costs more than the compares it protects. It is a gate on `array.len()`, which
    // the caller's loop does not change, so unlike the branch [`any_eq_impl`] removed it predicts perfectly.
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
/// which is what says the tail was the thing and not the array. `rank` at 7 measured more than at 8
/// because at 7 the whole array is a tail for [`count_le_scalar`] - a sign the two shapes differ below a
/// vector. The floor that keeps this shape off the shipped path is measured, not inferred from it: see
/// [`RANK_LINEAR_MIN`].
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
///
/// Two shapes, chosen by length: the scan inside the window [`LINEAR_SEARCH_MIN`]..=[`LINEAR_SEARCH_MAX`],
/// core's search outside it. The scan is the hand-written part and inside the window it wins - **137.1 ns
/// against 149.0 at len 8 and 165.4 against 180.0 at len 16**, per 64 probes, from the round-7 pole pair
/// whose identical-code control is 0.20 % - and outside it there is nothing to win: below
/// [`LINEAR_SEARCH_MIN`] core's search is 1.09x-1.77x cheaper on a container too short to hold a vector, and
/// above the top `head`'s `binary_search(..).is_ok()` is what runs, because the version that searched for an
/// insertion point and then re-loaded the element to test it cost 1.23x-1.28x over `head` at len 512..4096
/// for one extra `ldr` (see [`upper_bound`]).
#[inline]
pub(crate) fn contains(array: &[u16], key: u16) -> bool {
    if (LINEAR_SEARCH_MIN..=LINEAR_SEARCH_MAX).contains(&array.len()) {
        return any_eq(array, key);
    }
    array.binary_search(&key).is_ok()
}

/// The number of elements of the sorted `array` that are <= `key`.
///
/// Shapes as in [`contains`], with [`count_le`] as the scan inside
/// [`RANK_LINEAR_MIN`]..=[`RANK_LINEAR_MAX`] and [`upper_bound`] (one `partition_point`, no second load)
/// outside it. The window is its own pair of constants rather than `contains`' because the two crossings
/// are measured separately and do not land in the same place; see each constant's doc for what is and is not
/// measured yet.
#[inline]
pub(crate) fn rank(array: &[u16], key: u16) -> u64 {
    if (RANK_LINEAR_MIN..=RANK_LINEAR_MAX).contains(&array.len()) {
        return count_le(array, key) as u64;
    }
    upper_bound(array, key) as u64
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
        let index = lower_bound(large, value);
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
        let index = lower_bound(large, value);
        if large.get(index) == Some(&value) {
            return false;
        }
        // Elements before `index` are < `value`, and the values of `small` only grow, so they can
        // be dropped without another comparison.
        large = &large[index..];
    }
    true
}

/// Which [`lower_bounds`] body runs: 1 = the four-way interleaved kernel, 0 = four [`core`] searches.
///
/// The interleaved kernel is the last hand-written search in this file, and until this constant existed its
/// only defence was a description of itself: four independent searches whose loads the out-of-order window
/// can overlap, where core searches one key at a time. That is a true description of the code and it is not
/// a measurement. This module has already watched one hand-written branchless search lose 2.7x-4.3x to
/// core's *structurally identical* one (module doc, `tmp/out/asm-probe-aarch64.s`), which is precisely the
/// argument for pricing a kernel you decided to keep instead of admiring it.
///
/// The rival is [`core`], per the other half of that retraction: a hand kernel measured against another hand
/// kernel only says which of two authors optimised better. [`lower_bounds_core`] is four [`lower_bound`]s
/// and [`lower_bound`] is [`slice::partition_point`] and nothing else.
///
/// The decision rule was written down before the legs ran, so it could not be negotiated afterwards: on the
/// ids whose time *is* this function - `array_skewed_search`, and the skewed members of
/// `array_intersect_ratio` / `array_intersection_skewed`, i.e. length ratio >= 64 and at least four elements
/// on the short side, since `scalar::and_skewed` runs one call per four elements - **if the interleaved body
/// does not beat core's by more than its own pair's identical-code control (the same legs' merge-path and
/// draw ids, which this switch cannot reach), the kernel is deleted and this file keeps the four
/// `partition_point`s.** Measuring nothing and keeping it is not an outcome. Read with
/// `python3 tmp/pole-ctl.py LEG_INTERLEAVED LEG_CORE lb`.
const LOWER_BOUNDS_INTERLEAVED: usize = 1;

/// Lower bounds of four targets in one sorted array: the four answers to "first index whose value is >=
/// `target`", one per lane of `targets`.
///
/// The body is [`LOWER_BOUNDS_INTERLEAVED`]'s choice, and both bodies are checked against each other by
/// `hand_and_core_lower_bounds_agree`, so the constant is a perf dial and never a correctness one.
///
/// `array` must not be empty.
#[inline(always)]
pub(crate) fn lower_bounds(array: &[u16], targets: [u16; 4]) -> [usize; 4] {
    debug_assert!(!array.is_empty());
    if LOWER_BOUNDS_INTERLEAVED == 1 {
        lower_bounds_interleaved(array, targets)
    } else {
        lower_bounds_core(array, targets)
    }
}

/// The interleaved body: four branchless binary searches advanced in lockstep, one per lane.
///
/// This is the inner loop of the skewed intersection, and the interleaving is its whole claim - the loads of
/// the four lanes are independent, so the pipeline can cover their latency while each lane walks its own
/// path down the array. Whether that claim pays against simply asking [`core`] four times is what
/// [`LOWER_BOUNDS_INTERLEAVED`] exists to measure; the sentence above is the hypothesis, not the result.
#[inline(always)]
fn lower_bounds_interleaved(array: &[u16], targets: [u16; 4]) -> [usize; 4] {
    debug_assert!(!array.is_empty());
    let mut bases = [0usize; 4];
    let mut size = array.len();
    while size > 1 {
        let half = size / 2;
        for (base, target) in bases.iter_mut().zip(targets) {
            // SAFETY: for each lane, `half < size` and `base + size <= array.len()`, so `base +
            // half` is in bounds per lane: `base + size <= array.len()` is the invariant the loop
            // maintains, `half < size`, and `size > 1` gives `half < size`.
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

/// The same four answers, taken one at a time through [`core`]: one [`slice::partition_point`] per target.
///
/// This is the rival [`lower_bounds_interleaved`] is priced against, not a second shape to pick between on
/// taste - see [`LOWER_BOUNDS_INTERLEAVED`] for the margin it has to win by to stay. The four searches are
/// sequential here because that is what a slice offers; the interleaving in the other body is the thing
/// under test, so this function must not grow any cleverness of its own, or the comparison stops being
/// against core.
#[inline(always)]
fn lower_bounds_core(array: &[u16], targets: [u16; 4]) -> [usize; 4] {
    core::array::from_fn(|lane| lower_bound(array, targets[lane]))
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
        let start_i = lower_bound(array, start);
        if array.get(start_i) != Some(&start) {
            return false;
        }
        array.get(start_i + range_count - 1) == Some(&end)
    }

    fn contains_range_reference(array: &[u16], start: u16, end: u16) -> bool {
        (start..=end).all(|v| array.binary_search(&v).is_ok())
    }

    fn interval_len_via_kernels(array: &[u16], start: u16, end: u16) -> usize {
        let start_id = lower_bound(array, start);
        let end_id = upper_bound(array, end);
        end_id.saturating_sub(start_id)
    }

    fn interval_len_reference(array: &[u16], start: u16, end: u16) -> usize {
        array.iter().filter(|&&v| start <= v && v <= end).count()
    }

    /// Lengths every per-length test must cover: around zero, around each vector length, around
    /// each power of two, and around each constant that switches algorithm. The lengths at which a
    /// kernel is most likely to be wrong are the ones where it stops being used - which since the scan
    /// became a window means both ends of it, so the MIN constants are in the list next to the MAX ones.
    fn interesting_lengths() -> Vec<usize> {
        let mut lens =
            vec![0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129];
        for &threshold in &[
            LINEAR_SEARCH_MAX,
            LINEAR_SEARCH_MIN,
            RANK_LINEAR_MAX,
            RANK_LINEAR_MIN,
            GALLOP_THRESHOLD,
        ] {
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

    /// The scan and the search must agree with *each other* at every length, not only with the reference.
    ///
    /// This is the property that makes the scan windows tunable at all. No test can pin the *value* of
    /// [`LINEAR_SEARCH_MIN`], [`LINEAR_SEARCH_MAX`], [`RANK_LINEAR_MIN`] or [`RANK_LINEAR_MAX`]: both shapes
    /// are correct at every length, so deleting a gate changes no assertion and a wrong window is caught by
    /// the bench and nowhere else - which is exactly why those four constants carry measurements instead of
    /// comments. What a test *can* pin is the precondition for letting them move: that choosing between the
    /// two shapes is a choice of speed only. If a refactor ever makes `any_eq` and `contains` disagree about
    /// a key, or `count_le` and `rank` disagree about a count, this dies at the boundary lengths - each
    /// window edge is probed at `e-1`, `e` and `e+1` with `e` derived from the constants themselves, so a
    /// pole pair that moves a window moves this test's coverage with it rather than leaving it pinning
    /// edges that no longer exist - rather than shipping a policy that
    /// answers a `contains` differently depending on how long the container happens to be.
    #[test]
    fn scan_and_search_agree_at_every_length() {
        // Window edges as data, not literals: the constants are what a pole pair moves, and the test has
        // to keep covering the boundary it claims to cover after such a move.
        let mut edge_probes: Vec<u16> = Vec::new();
        for (lo, hi) in [(LINEAR_SEARCH_MIN, LINEAR_SEARCH_MAX), (RANK_LINEAR_MIN, RANK_LINEAR_MAX)]
        {
            for e in [lo, hi] {
                edge_probes.extend([e.saturating_sub(1) as u16, e as u16, (e + 1) as u16]);
            }
        }
        for &len in &interesting_lengths() {
            let array = spread(len, 0);
            let mut probes: Vec<u16> = vec![0, 1, 6, 7, 8, 47, 48, 49, 63, 64, 65, u16::MAX];
            probes.extend_from_slice(&edge_probes);
            if len > 0 {
                probes.extend([array[0], array[len / 2], array[len - 1]]);
                probes.extend([
                    array[0].saturating_sub(1),
                    array[len / 2].saturating_sub(1),
                    array[len - 1].saturating_add(1),
                ]);
            }
            for &probe in &probes {
                assert_eq!(
                    contains(&array, probe),
                    any_eq(&array, probe),
                    "contains and any_eq disagree: len {len}, key {probe}"
                );
                assert_eq!(
                    rank(&array, probe),
                    count_le(&array, probe) as u64,
                    "rank and count_le disagree: len {len}, key {probe}"
                );
            }
        }
    }

    /// Both bodies of [`lower_bounds`] must return the same four indices, always.
    ///
    /// [`LOWER_BOUNDS_INTERLEAVED`] makes that a load-bearing property rather than a nicety: the arm that is
    /// not compiled into the shipped library is the arm a leg runs when the campaign sweeps the constant, so
    /// a wrong `lower_bounds_core` would make the measurement a measurement of a different program - the
    /// oldest failure mode in this campaign, just moved from the linker into a `const`.
    ///
    /// Targets are built from the ends and the middle of each array rather than drawn at random, because the
    /// interesting outputs are the ones at the boundaries: below the first element, above the last, and
    /// exactly on each of them. `[0, 0, 0, 0]`-shaped lanes also matter, since a lane can pin a base and the
    /// interleaved body keeps four bases in one loop-carried state.
    #[test]
    fn hand_and_core_lower_bounds_agree() {
        for &len in &interesting_lengths() {
            if len == 0 {
                continue; // lower_bounds' contract is a non-empty array; `and_skewed` checks it first
            }
            let array = spread(len, 0);
            let mid = array[len / 2];
            let edges = [
                0,
                u16::MIN,
                u16::MAX,
                array[0],
                array[0].saturating_sub(1),
                mid,
                mid.saturating_sub(1),
                array[len - 1],
                array[len - 1].saturating_add(1),
            ];
            for &lo in &edges {
                for &hi in &edges {
                    let targets = [lo, mid, hi, lo.min(hi)];
                    let interleaved = lower_bounds_interleaved(&array, targets);
                    let core_body = lower_bounds_core(&array, targets);
                    for lane in 0..4 {
                        assert_eq!(
                            interleaved[lane], core_body[lane],
                            "bodies disagree: len {len}, targets {targets:?}, lane {lane}"
                        );
                        assert_eq!(
                            interleaved[lane],
                            lower_bound_reference(&array, targets[lane]),
                            "interleaved against reference: len {len}, targets {targets:?}, lane {lane}"
                        );
                    }
                }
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
        /// happily be a whole number of vectors every time, which is the case that cannot fail. The range
        /// also straddles both scan windows (`contains` 5..=48, `rank` 8..=40), and `any_eq`/`count_le` are
        /// called directly as well as through the dispatchers, so a tail wrong by one lane shows up as a
        /// `rank` wrong by one on every key at every length - not as a rare miscount, and not only where
        /// the current policy happens to route. Probes are anchored on the last eight elements - the region
        /// the overlapping final vector re-tests - at the element, one below it, and one above.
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
            // `lower_bound`/`upper_bound` above are the boundary every container call site now uses;
            // the arrays here reach past every threshold in the file, which is what makes the two
            // predicates (`< key` and `<= key`) get exercised on data where they differ.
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
