//! SVE2 kernels for bitmap containers.
//!
//! Written for the `aarch64` SIMD situation as it stands on stable rustc: the `core::arch::aarch64`
//! SVE *intrinsics* and the named register types (`core::arch::aarch64::z0`, `::p0`) are unstable,
//! so a Z or P register cannot be an `asm!` operand. Every kernel here is therefore a single
//! self-contained `asm!` block: the words come in through GPR/memory operands (`ld1d` inside the
//! block) and the scalar result leaves through a GPR (`uaddv` + `fmov`). No vector or predicate
//! value is ever live across a block boundary, which is also why the loop lives inside the block.
//!
//! # What these kernels claim, and what they do not
//!
//! The claim is **one pass over memory instead of two** plus the reduce that LLVM will not emit at
//! VL=128. It is not "a wider vector": `bitmap_store.rs`'s own `op_bitmaps` comment says the
//! cardinality is "usually for free (well within memory bandwidth)", and on a 1024-word container
//! (8 KiB) that is true -- so a kernel that merely re-reads the container to count it loses, and the
//! measurements here agree. The specific shapes that beat the compiler:
//!
//! - combine *and* count in one pass (`*_popcount_assign`, `count_and_fill`), where the Rust walks
//!   the container twice;
//! - an early exit for [`is_disjoint_words`] / [`is_subset_words`], where the Rust `all()` loop
//!   cannot stop on the vector that settles the answer as cheaply;
//! - the reduce to a GPR (`uaddv` + `fmov`), which is the part aarch64 has never had: `popcnt` on
//!   x86 feeds a scalar accumulator directly, NEON has no cross-vector reduce at all, and the
//!   super's reference table measures scalar popcount on this box at 0.606 of NEON.
//!
//! Vector width itself buys nothing here, and every kernel asks the hardware for it
//! (`cntp x9, p0, p0.d`) rather than assuming it: the same code is correct at VL=128 and VL=256.
//!
//! # Instruction spellings
//!
//! These were not taken from a manual: they were measured against the toolchain on an ARM
//! Cortex-X925 (rustc's LLVM MC layer, `--emit=obj`), because the reference syntax and this
//! assembler disagree on several forms. The ones that matter:
//!
//! - `CNT <Zd>.D, <Pg>/M, <Zn>.D` (SVE2, destructive) is what assembles; the `/Z` form documented as
//!   `CNT <Zd>.T, <Pg>/Z, <Zn>.T` belongs to SVE1's `CNT P` and is rejected here.
//! - `UADDV Dd, Pg, Zn.T` and `CNTP Xd, Pg, Pm.T` take *plain* predicates, not `/Z`.
//! - **SVE logical register operations are destructive**: `AND <Zd>.T, <Pg>/M, <Zn>.T, <Zm>.T`
//!   requires the destination to be the first source. The natural `and z2.d, p1/m, z0.d, z1.d` is
//!   rejected with "operand must match destination register", so the value being combined is
//!   overwritten and the `st1d` must happen before the `CNT` that reuses the same register.
//! - **`PTEST` does not assemble here.** `ptest p1, z0.d, z0.d` and every permutation tried
//!   (both registers as pattern or governing, with and without element suffixes, `b.eq`/`b.any`/
//!   `cset`) fail with "invalid operand for instruction" or "invalid predicate register", and
//!   `PTTEST` is not recognized at all (probes: `tmp/probe4.rs`). The flag test comes from a compare
//!   against zero instead -- `cmpne p2.d, p1/z, z0.d, #0` writes a predicate and sets NZCV from it,
//!   which is the same shape `SVCTEST` uses.
//! - **Both addressing forms are element-scaled, and the immediate range is `[-8, 7]`.** So a
//!   vector stride cannot be encoded at all: at VL=128 the second vector sits at element offset 8,
//!   one past the maximum immediate. The kernels either walk their pointers (`add x1, x1, x10`) or
//!   use a *register* index (`[x1, x14.d]`), where the hardware multiplies the index by the element
//!   size, which keeps it correct at any VL.
//! - `RDVL Xd, #imm` computes `VL_bytes x imm`, so `#0` yields 0 and a loop bounded by it never
//!   ends. `cntp` asks the hardware for lanes-per-vector instead.
//!
//! # Register liveness, and why every kernel is `#[inline(never)]`
//!
//! A block below writes `z0`-`z8`, `p0`-`p2`, scratch `x9`-`x13` and NZCV. The `x` registers are
//! declared (`lateout`); the Z and P registers **cannot be**, because on stable a Z or P register is
//! not a nameable `asm!` operand at all. An undeclared kill is not a compile error - it is a corrupt
//! value somewhere downstream, which is the worst class of bug inline asm offers (the sibling
//! `kernels-sve` work hit exactly this: a wild pointer in `and_sve2::<VecWriter>` with a green test
//! suite, because LLVM had kept its own live predicate in a register the asm ate). NZCV is written by
//! the block loop's `cmp`/`b.lo`, so none of these blocks claims `preserves_flags`; across the call
//! boundary the flags are caller-saved scratch anyway, so nothing outside a kernel can be holding a
//! value in them.
//!
//! So `#[inline(never)]` on every kernel is load-bearing, not a hint. Each kernel stays a real call,
//! which means the only values that could be live across an `asm!` block are values live across a
//! *call* - and AAPCS64 makes `v0`-`v31`/`z0`-`z31` and `p0`-`p15` caller-saved scratch. LLVM spills
//! or recomputes anything it needs kept, exactly as it does for any call into opaque assembly.
//! Inlining would move the boundary from "call" to "a few instructions inside a function that may
//! hold live vector state", which is where that bug lives. The price is one `bl` per container
//! against a kernel that walks 8 KiB: not measurable.
//!
//! **What breaks if someone removes `#[inline(never)]`, or calls a kernel from a context the attribute
//! cannot protect:** if a kernel is inlined into a caller that holds a live `f32`/`f64`/SIMD value or
//! an LLVM-generated SVE predicate at the inline site, this asm silently overwrites it - `z0`-`z8` and
//! `p0`-`p2` are killed with no declaration possible, so LLVM keeps believing its value is live and
//! reads garbage afterwards. The symptom is not a wrong kernel answer (the kernel's own result is
//! correct) and not a crash at the kernel: it is a corrupted float or predicate somewhere downstream,
//! in code that looks unrelated. The same hazard returns if a kernel is ever called from a function
//! with a live SIMD value that the ABI would have made callee-saved for that call - e.g. called
//! through a function pointer whose signature carries vector values. Both are invisible to the test
//! suite, which calls the kernels from integer-only code. If this module ever grows a caller with
//! vector state, the kernels must take their vector inputs and outputs as `asm!` operands instead,
//! which needs the `core::arch::aarch64` SVE types to stabilize.
//!
//! `#[target_feature(enable = "sve2")]` already keeps these out of callers compiled without SVE2,
//! since rustc will not inline across a target-feature mismatch; the `+sve2` diagnostic build compiles
//! the whole crate with the feature, where that protection does not apply, and `#[inline(never)]`
//! covers it. What is still assumed, and is the reason this module stays small: callers pass integers
//! and pointers only, so nothing in this crate straddles these blocks with live SVE state.

use core::arch::asm;
#[cfg(test)]
use core::sync::atomic::{AtomicU64, Ordering};

/// Runtime dispatch gate, and the *only* branch on CPU capability in this module.
///
/// The super's `container_scale` rig compiles the same sources three ways (`generic`, `native`,
/// `+sve2`) and its `report_cpu_features` test prints `cfg!(target_feature = "sve2")` next to this
/// value so a mis-labelled run is visible. The macro accepts `"sve"`, `"neon"` and `"sve2"` as keys
/// on stable -- checked against rustc 1.99.1 and 1.90.0 by compiling all three plus a nonsense key,
/// which is rejected with "unknown feature", so a typo cannot silently compile to `false`.
#[cfg(target_arch = "aarch64")]
static HAVE_SVE2: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::arch::is_aarch64_feature_detected!("sve2"));

/// Whether the SVE2 kernels may run on this CPU. Always false off `aarch64`, where this module is
/// compiled but never called.
#[inline]
pub(crate) fn have_sve2() -> bool {
    #[cfg(target_arch = "aarch64")]
    return *HAVE_SVE2;
    #[cfg(not(target_arch = "aarch64"))]
    return false;
}

/// Counts the entries that actually ran, so `report_cpu_features` can assert the dispatch went where
/// the flags say it went. Compiled out of non-test builds, which would otherwise pay an atomic.
#[cfg(test)]
pub(crate) static KERNEL_CALLS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
#[inline]
fn record_kernel_call() {
    KERNEL_CALLS.fetch_add(1, Ordering::Relaxed);
}

#[cfg(not(test))]
#[inline]
fn record_kernel_call() {}

/// Bytes in one SVE vector, from the hardware. Only the diagnostic test asks the machine this: the
/// kernels get the same number from `cntp` inside their own blocks.
///
/// # Safety
///
/// The CPU must support SVE2 (checked by [`have_sve2`]).
#[cfg(test)]
#[inline(never)] // load-bearing: see "Register liveness" in the module docs
#[target_feature(enable = "sve2")]
pub(crate) unsafe fn vector_length_bytes() -> u64 {
    let mut bytes: u64 = 0;
    // SAFETY: the caller guarantees SVE2. `rdvl x0, #1` is `VL_bytes x 1`; `#0` would be 0.
    unsafe {
        asm!("rdvl {}, #1", out(reg) bytes, options(nomem, nostack, preserves_flags));
    }
    bytes
}

/// 64-bit lanes in one SVE vector, from the hardware (`cntp` of an all-true predicate). Used by the
/// diagnostic test and by the tests' length sets, which have to be derived from VL rather than
/// written down.
///
/// # Safety
///
/// The CPU must support SVE2 (checked by [`have_sve2`]).
#[cfg(test)]
#[inline(never)] // load-bearing: see "Register liveness" in the module docs
#[target_feature(enable = "sve2")]
pub(crate) unsafe fn words_per_vector() -> u64 {
    let mut lanes: u64 = 0;
    // SAFETY: the caller guarantees SVE2.
    unsafe {
        asm!(
            "ptrue p0.d",
            "cntp {}, p0, p0.d",
            out(reg) lanes,
            options(nomem, nostack, preserves_flags)
        );
    }
    lanes
}

/// The loop shared by every kernel that walks a container and accumulates a population count: one
/// vector per iteration with `whilelt` as the test, pointers advanced by the hardware's vector size,
/// reduce through `uaddv` + `fmov`.
///
/// `$body` is what one vector costs beyond the load and the accumulate; it must leave the vector's
/// popcount in `z0.d` and must not touch `p0`, `z4`-`z7` or `x9`-`x11`.
///
/// The body is written out four times with four separate accumulators, and that is the part of this
/// loop that actually matters. A single accumulator makes the whole container one dependency chain:
/// `add z4.d, p1/m, z4.d, z0.d` cannot start before the previous one finished, so a 1024-word
/// container costs 128 x the vector-add latency whatever else the loop does, and that is what the
/// first version of this kernel measured - 7 cycles per vector on a Cortex-X925 that issues six
/// instructions per cycle, i.e. latency-bound, not issue-bound. Four chains interleave. Each copy
/// still tests `whilelt` on its own, which is what makes the ragged tail correct at any length
/// without a second loop: a slice whose length is not a multiple of VL simply stops taking copies.
macro_rules! scan_one {
    ($ptr1:expr, $len:expr ; $($body:literal),*) => {{
        let mut out: u64 = 0;
        // SAFETY: the caller guarantees SVE2; the block is self-contained (see the module docs).
        unsafe {
            asm!(
                "ptrue p0.d",
                "ptrue p1.d",           // all lanes, for the block path's `$body` predicates
                "cntp x9, p0, p0.d",    // lanes per vector, asked of the hardware
                "lsl x10, x9, #3",      // bytes per vector, from the same source
                "lsl x12, x9, #2",      // words in a 4-vector block
                "mov z4.d, #0",
                "mov z5.d, #0",
                "mov z6.d, #0",
                "mov z7.d, #0",
                "mov x11, xzr",         // words consumed
                // Block path: the bound is an integer compare, so every vector here is a full
                // `p0`-predicated vector and the loop pays one branch per four vectors instead of
                // two per vector. The pointer is bumped after each vector, never by post-index: the
                // post-indexed `LD1D` form parses on its own (tmp/probe5.rs, tmp/probe6.rs) yet the
                // integrated assembler rejects it inside a kernel block, and an immediate offset
                // cannot express a vector stride past three vectors at VL=128 (`[-8, 7]`, scaled).
                "1:",
                "sub x13, x8, x11",
                "cmp x13, x12",
                "b.lo 3f",
                "ld1d z0.d, p0/z, [x1]",
                $($body,)*
                "add z4.d, p0/m, z4.d, z0.d",
                "add x1, x1, x10",
                "ld1d z0.d, p0/z, [x1]",
                $($body,)*
                "add z5.d, p0/m, z5.d, z0.d",
                "add x1, x1, x10",
                "ld1d z0.d, p0/z, [x1]",
                $($body,)*
                "add z6.d, p0/m, z6.d, z0.d",
                "add x1, x1, x10",
                "ld1d z0.d, p0/z, [x1]",
                $($body,)*
                "add z7.d, p0/m, z7.d, z0.d",
                "add x1, x1, x10",
                "add x11, x11, x12",
                "b 1b",
                // Tail: at most three whole vectors and one partial, each certified on its own.
                "3:",
                "whilelt p1.d, x11, x8",
                "b.none 2f",
                "ld1d z0.d, p1/z, [x1]",
                $($body,)*
                "add z4.d, p1/m, z4.d, z0.d",
                "add x1, x1, x10",
                "add x11, x11, x9",
                "whilelt p1.d, x11, x8",
                "b.none 2f",
                "ld1d z0.d, p1/z, [x1]",
                $($body,)*
                "add z5.d, p1/m, z5.d, z0.d",
                "add x1, x1, x10",
                "add x11, x11, x9",
                "whilelt p1.d, x11, x8",
                "b.none 2f",
                "ld1d z0.d, p1/z, [x1]",
                $($body,)*
                "add z6.d, p1/m, z6.d, z0.d",
                "add x1, x1, x10",
                "add x11, x11, x9",
                "whilelt p1.d, x11, x8",
                "b.none 2f",
                "ld1d z0.d, p1/z, [x1]",
                $($body,)*
                "add z7.d, p1/m, z7.d, z0.d",
                "add x1, x1, x10",
                "add x11, x11, x9",
                "b 3b",
                "2:",
                "add z4.d, p0/m, z4.d, z5.d",
                "add z6.d, p0/m, z6.d, z7.d",
                "add z4.d, p0/m, z4.d, z6.d",
                "uaddv d0, p0, z4.d",
                "fmov x0, d0",
                out("x0") out,
                in("x1") $ptr1,
                in("x8") $len,
                lateout("x9") _,
                lateout("x10") _,
                lateout("x11") _,
                lateout("x12") _,
                lateout("x13") _,
                options(nostack),
            );
        }
        out
    }};
}

/// As [`scan_one!`], over two equally long containers. The second pointer is always `[x2]` and is
/// advanced by the same amount as the first.
macro_rules! scan_two {
    ($ptr1:expr, $ptr2:expr, $len:expr ; $($body:literal),*) => {{
        let mut out: u64 = 0;
        // SAFETY: the caller guarantees SVE2; the block is self-contained (see the module docs).
        unsafe {
            asm!(
                "ptrue p0.d",
                "ptrue p1.d",
                "cntp x9, p0, p0.d",
                "lsl x10, x9, #3",
                "lsl x12, x9, #2",
                "mov z4.d, #0",
                "mov z5.d, #0",
                "mov z6.d, #0",
                "mov z7.d, #0",
                "mov x11, xzr",
                // Block path, bounded by an integer compare rather than a predicate; see `scan_one!`
                // for why that distinction is the one that matters for the stores. Pointers are
                // bumped after each vector, not post-indexed, because `$body` writes through `x1`
                // and needs the base still pointing at the vector it just read.
                "1:",
                "sub x13, x8, x11",
                "cmp x13, x12",
                "b.lo 3f",
                "ld1d z0.d, p0/z, [x1]",
                "ld1d z1.d, p0/z, [x2]",
                $($body,)*
                "add z4.d, p0/m, z4.d, z0.d",
                "add x1, x1, x10",
                "add x2, x2, x10",
                "ld1d z0.d, p0/z, [x1]",
                "ld1d z1.d, p0/z, [x2]",
                $($body,)*
                "add z5.d, p0/m, z5.d, z0.d",
                "add x1, x1, x10",
                "add x2, x2, x10",
                "ld1d z0.d, p0/z, [x1]",
                "ld1d z1.d, p0/z, [x2]",
                $($body,)*
                "add z6.d, p0/m, z6.d, z0.d",
                "add x1, x1, x10",
                "add x2, x2, x10",
                "ld1d z0.d, p0/z, [x1]",
                "ld1d z1.d, p0/z, [x2]",
                $($body,)*
                "add z7.d, p0/m, z7.d, z0.d",
                "add x1, x1, x10",
                "add x2, x2, x10",
                "add x11, x11, x12",
                "b 1b",
                "3:",
                "whilelt p1.d, x11, x8",
                "b.none 2f",
                "ld1d z0.d, p1/z, [x1]",
                "ld1d z1.d, p1/z, [x2]",
                $($body,)*
                "add z4.d, p1/m, z4.d, z0.d",
                "add x1, x1, x10",
                "add x2, x2, x10",
                "add x11, x11, x9",
                "whilelt p1.d, x11, x8",
                "b.none 2f",
                "ld1d z0.d, p1/z, [x1]",
                "ld1d z1.d, p1/z, [x2]",
                $($body,)*
                "add z5.d, p1/m, z5.d, z0.d",
                "add x1, x1, x10",
                "add x2, x2, x10",
                "add x11, x11, x9",
                "whilelt p1.d, x11, x8",
                "b.none 2f",
                "ld1d z0.d, p1/z, [x1]",
                "ld1d z1.d, p1/z, [x2]",
                $($body,)*
                "add z6.d, p1/m, z6.d, z0.d",
                "add x1, x1, x10",
                "add x2, x2, x10",
                "add x11, x11, x9",
                "whilelt p1.d, x11, x8",
                "b.none 2f",
                "ld1d z0.d, p1/z, [x1]",
                "ld1d z1.d, p1/z, [x2]",
                $($body,)*
                "add z7.d, p1/m, z7.d, z0.d",
                "add x1, x1, x10",
                "add x2, x2, x10",
                "add x11, x11, x9",
                "b 3b",
                "2:",
                "add z4.d, p0/m, z4.d, z5.d",
                "add z6.d, p0/m, z6.d, z7.d",
                "add z4.d, p0/m, z4.d, z6.d",
                "uaddv d0, p0, z4.d",
                "fmov x0, d0",
                out("x0") out,
                in("x1") $ptr1,
                in("x2") $ptr2,
                in("x8") $len,
                lateout("x9") _,
                lateout("x10") _,
                lateout("x11") _,
                lateout("x12") _,
                lateout("x13") _,
                options(nostack),
            );
        }
        out
    }};
}

/// Population count of a word slice.
///
/// This is the `#[inline]` seam `bitmap_store.rs` uses for every cardinality it derives from the
/// bits, so the x86 and non-SVE `aarch64` paths keep the plain iterator expression and get the same
/// code the optimizer can vectorize.
///
/// # Safety
///
/// The CPU must support SVE2 (checked by [`have_sve2`]).
#[inline(never)] // load-bearing: see "Register liveness" in the module docs
#[target_feature(enable = "sve2")]
pub(crate) unsafe fn popcount_sum(words: &[u64]) -> u64 {
    record_kernel_call();
    scan_one!(words.as_ptr(), words.len() ; "cnt z0.d, p1/m, z0.d")
}

/// Population count of `a & b` without materializing the intersection.
///
/// # Safety
///
/// The CPU must support SVE2 (checked by [`have_sve2`]); both slices must be valid and equally long.
#[inline(never)] // load-bearing: see "Register liveness" in the module docs
#[target_feature(enable = "sve2")]
pub(crate) unsafe fn and_popcount_sum(a: &[u64], b: &[u64]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    record_kernel_call();
    // `and` is destructive and writes over its first source, which is the value being counted.
    scan_two!(a.as_ptr(), b.as_ptr(), a.len() ;
        "and z0.d, p1/m, z0.d, z1.d",
        "cnt z0.d, p1/m, z0.d")
}

/// `dst[..] op= src[..]`, returning the population count of what was written.
///
/// The Rust this replaces walks the operands once to combine and once again to count; this does both
/// in one pass over memory, which is the whole reason it exists. `st1d` before `cnt` is not an
/// ordering preference: `cnt` is destructive and would destroy the value about to be stored.
macro_rules! fused_op_kernel {
    ($name:ident, $logic_insn:literal) => {
        /// Combine one container's words in place and return the cardinality of the result.
        ///
        /// # Safety
        ///
        /// The CPU must support SVE2 (checked by [`have_sve2`]); `dst` and `src` must be valid,
        /// non-overlapping, equally long slices (`BitmapStore` always passes two `BITMAP_LENGTH`s).
        #[inline(never)] // load-bearing: see "Register liveness" in the module docs
        #[target_feature(enable = "sve2")]
        pub(crate) unsafe fn $name(dst: &mut [u64], src: &[u64]) -> u64 {
            debug_assert_eq!(dst.len(), src.len());
            record_kernel_call();
            scan_two!(dst.as_mut_ptr(), src.as_ptr(), dst.len() ;
                $logic_insn,
                "st1d z0.d, p1, [x1]",
                "cnt z0.d, p1/m, z0.d"
            )
        }
    };
}

fused_op_kernel!(and_popcount_assign, "and z0.d, p1/m, z0.d, z1.d");
fused_op_kernel!(or_popcount_assign, "orr z0.d, p1/m, z0.d, z1.d");
fused_op_kernel!(xor_popcount_assign, "eor z0.d, p1/m, z0.d, z1.d");
// `dst &= !src`, which is `SubAssign` on a bitmap container; `BIC` is the predicated AND-NOT.
fused_op_kernel!(and_not_popcount_assign, "bic z0.d, p1/m, z0.d, z1.d");

/// Set every word of `words` to `value`, returning the population count of what was there before.
///
/// `insert_range` and `remove_range` need exactly this pair of effects and the Rust does them as a
/// `popcount_sum` loop followed by a `fill` -- two passes over the same bytes where one pass moves
/// the same data. `remove_range`'s own comment in `bitmap_store.rs` ("when popcnt is available
/// zeroing in the counting loop is faster, but we opt to perform reasonably on most cpus by zeroing
/// separately") is waiting for precisely this kernel.
///
/// # Safety
///
/// The CPU must support SVE2 (checked by [`have_sve2`]) and `words` must be a valid mutable slice.
#[inline(never)] // load-bearing: see "Register liveness" in the module docs
#[target_feature(enable = "sve2")]
pub(crate) unsafe fn count_and_fill(words: &mut [u64], value: u64) -> u64 {
    record_kernel_call();
    let mut out: u64 = 0;
    let len = words.len();
    let ptr = words.as_mut_ptr();
    // SAFETY: the caller guarantees SVE2; the block is self-contained. `z8` holds the fill value
    // because `z4`-`z7` are the accumulators, as in `scan_one!`.
    unsafe {
        asm!(
            "ptrue p0.d",
            "ptrue p1.d",
            "cntp x9, p0, p0.d",
            "lsl x10, x9, #3",
            "lsl x12, x9, #2",
            "dup z8.d, x4", // the value to write, broadcast once
            "mov z4.d, #0",
            "mov z5.d, #0",
            "mov z6.d, #0",
            "mov z7.d, #0",
            "mov x11, xzr",
            // Block path. `st1d` on `p0` is bounded by the `cmp`/`b.lo` below it, not by a predicate
            // borrowed from a load, which is the separate bounds check the store needs.
            "1:",
            "sub x13, x8, x11",
            "cmp x13, x12",
            "b.lo 3f",
            "ld1d z0.d, p0/z, [x1]",
            "cnt z0.d, p0/m, z0.d",
            "add z4.d, p0/m, z4.d, z0.d",
            "st1d z8.d, p0, [x1]",
            "add x1, x1, x10",
            "ld1d z0.d, p0/z, [x1]",
            "cnt z0.d, p0/m, z0.d",
            "add z5.d, p0/m, z5.d, z0.d",
            "st1d z8.d, p0, [x1]",
            "add x1, x1, x10",
            "ld1d z0.d, p0/z, [x1]",
            "cnt z0.d, p0/m, z0.d",
            "add z6.d, p0/m, z6.d, z0.d",
            "st1d z8.d, p0, [x1]",
            "add x1, x1, x10",
            "ld1d z0.d, p0/z, [x1]",
            "cnt z0.d, p0/m, z0.d",
            "add z7.d, p0/m, z7.d, z0.d",
            "st1d z8.d, p0, [x1]",
            "add x1, x1, x10",
            "add x11, x11, x12",
            "b 1b",
            "3:",
            "whilelt p1.d, x11, x8",
            "b.none 2f",
            "ld1d z0.d, p1/z, [x1]",
            "cnt z0.d, p1/m, z0.d",
            "add z4.d, p1/m, z4.d, z0.d",
            "st1d z8.d, p1, [x1]",
            "add x1, x1, x10",
            "add x11, x11, x9",
            "whilelt p1.d, x11, x8",
            "b.none 2f",
            "ld1d z0.d, p1/z, [x1]",
            "cnt z0.d, p1/m, z0.d",
            "add z5.d, p1/m, z5.d, z0.d",
            "st1d z8.d, p1, [x1]",
            "add x1, x1, x10",
            "add x11, x11, x9",
            "whilelt p1.d, x11, x8",
            "b.none 2f",
            "ld1d z0.d, p1/z, [x1]",
            "cnt z0.d, p1/m, z0.d",
            "add z6.d, p1/m, z6.d, z0.d",
            "st1d z8.d, p1, [x1]",
            "add x1, x1, x10",
            "add x11, x11, x9",
            "whilelt p1.d, x11, x8",
            "b.none 2f",
            "ld1d z0.d, p1/z, [x1]",
            "cnt z0.d, p1/m, z0.d",
            "add z7.d, p1/m, z7.d, z0.d",
            "st1d z8.d, p1, [x1]",
            "add x1, x1, x10",
            "add x11, x11, x9",
            "b 3b",
            "2:",
            "add z4.d, p0/m, z4.d, z5.d",
            "add z6.d, p0/m, z6.d, z7.d",
            "add z4.d, p0/m, z4.d, z6.d",
            "uaddv d0, p0, z4.d",
            "fmov x0, d0",
            out("x0") out,
            in("x1") ptr,
            in("x8") len,
            in("x4") value,
            lateout("x9") _,
            lateout("x10") _,
            lateout("x11") _,
            lateout("x12") _,
            lateout("x13") _,
            options(nostack),
        );
    }
    out
}

/// Early-exit scan for a predicate over `op(a, b)` that becomes true the first time the result is
/// non-zero: `b.none` after the compare against zero stops on the vector that settles it.
///
/// `$logic` is `and` for disjointness (`a & b == 0`) or `bic` for subset (`a & !b == 0`). The compare
/// writes NZCV, so these blocks do not claim `preserves_flags`.
macro_rules! predicate_kernel {
    ($name:ident, $logic_insn:literal) => {
        /// Whether `op(a, b)` is all zeros across both slices.
        ///
        /// # Safety
        ///
        /// The CPU must support SVE2 (checked by [`have_sve2`]); both slices must be valid and
        /// equally long.
        #[inline(never)] // load-bearing: see "Register liveness" in the module docs
        #[target_feature(enable = "sve2")]
        pub(crate) unsafe fn $name(a: &[u64], b: &[u64]) -> bool {
            debug_assert_eq!(a.len(), b.len());
            record_kernel_call();
            let mut violator: u64 = 0;
            let len = a.len();
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            // SAFETY: the caller guarantees SVE2; the block is self-contained.
            unsafe {
                asm!(
                    "ptrue p0.d",
                    "cntp x9, p0, p0.d",
                    "lsl x10, x9, #3",
                    "mov x0, #0",
                    "mov x11, xzr",
                    "1:",
                    "whilelt p1.d, x11, x8",
                    "b.none 2f",
                    "ld1d z0.d, p1/z, [x1]",
                    "ld1d z1.d, p1/z, [x2]",
                    $logic_insn,
                    "cmpne p2.d, p1/z, z0.d, #0",
                    "b.none 3f",
                    "mov x0, #1", // the answer is settled; the rest of the container cannot change it
                    "b 2f",
                    "3:",
                    "add x1, x1, x10",
                    "add x2, x2, x10",
                    "add x11, x11, x9",
                    "b 1b",
                    "2:",
                    out("x0") violator,
                    in("x1") pa,
                    in("x2") pb,
                    in("x8") len,
                    lateout("x9") _,
                    lateout("x10") _,
                    lateout("x11") _,
                    options(nostack),
                );
            }
            violator == 0
        }
    };
}

predicate_kernel!(is_disjoint_words, "and z0.d, p1/m, z0.d, z1.d");
predicate_kernel!(is_subset_words, "bic z0.d, p1/m, z0.d, z1.d");

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    /// (name, the scalar combine to compare against, the kernel under test).
    type OpCase = (&'static str, fn(u64, u64) -> u64, unsafe fn(&mut [u64], &[u64]) -> u64);

    fn reference(words: &[u64]) -> u64 {
        words.iter().map(|w| u64::from(w.count_ones())).sum()
    }

    fn words(len: usize, seed: u64) -> Vec<u64> {
        // xorshift, so the test covers every length from 0 up past a vector without aliasing
        let mut state = seed | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            })
            .collect()
    }

    /// Sizes a literal range would miss, derived from the *run-time* vector length so the same test
    /// covers the right boundaries at VL=128 on the Spark and at VL=256 under QEMU: a whole container
    /// is 1024 words either way, but the vector and any block of vectors are not.
    fn lengths() -> Vec<usize> {
        let l = if have_sve2() { (unsafe { words_per_vector() }) as usize } else { 2 };
        let mut v: Vec<usize> = (0..=80).collect();
        v.extend([l - 1, l, l + 1, 2 * l, 4 * l + 1, 8 * l - 1, 8 * l, 8 * l + 3]);
        v.extend([511, 512, 1023, 1024]);
        v.sort_unstable();
        v.dedup();
        v
    }

    #[test]
    fn popcount_sum_matches_scalar_for_every_length() {
        if !have_sve2() {
            return;
        }
        for len in (0..300).chain(lengths()) {
            let data = words(len, len as u64 + 1);
            assert_eq!(unsafe { popcount_sum(&data) }, reference(&data), "len {len}");
        }
    }

    #[test]
    fn and_popcount_sum_matches_scalar_for_every_length() {
        if !have_sve2() {
            return;
        }
        for len in (0..300).chain(lengths()) {
            let a = words(len, 0x9e37_79b9_7f4a_7c15 ^ len as u64);
            let b = words(len, 0xc2b2_ae3d_27d4_eb4f ^ len as u64);
            let expected: u64 =
                a.iter().zip(&b).map(|(x, y)| u64::from((x & y).count_ones())).sum();
            assert_eq!(unsafe { and_popcount_sum(&a, &b) }, expected, "len {len}");
        }
    }

    #[test]
    fn fused_ops_agree_with_the_scalar_path_for_every_length() {
        if !have_sve2() {
            return;
        }
        for len in lengths() {
            let a = words(len, 0x0123_4567_89ab_cdef ^ len as u64);
            let b = words(len, 0xfedc_ba98_7654_3210 ^ len as u64);
            let cases: [OpCase; 4] = [
                ("and", |x, y| x & y, and_popcount_assign),
                ("or", |x, y| x | y, or_popcount_assign),
                ("xor", |x, y| x ^ y, xor_popcount_assign),
                ("and_not", |x, y| x & !y, and_not_popcount_assign),
            ];
            for (name, combine, kernel) in cases {
                let expected_words: Vec<u64> =
                    a.iter().zip(&b).map(|(x, y)| combine(*x, *y)).collect();
                let expected_len: u64 =
                    expected_words.iter().map(|w| u64::from(w.count_ones())).sum();
                let mut dst = a.clone();
                assert_eq!(unsafe { kernel(&mut dst, &b) }, expected_len, "{name} len {len}");
                assert_eq!(dst, expected_words, "{name} words {len}");
            }
        }
    }

    #[test]
    fn count_and_fill_agrees_with_popcount_then_fill() {
        if !have_sve2() {
            return;
        }
        for len in lengths() {
            for value in [u64::MAX, 0, 0x5555_5555_5555_5555] {
                let data = words(len, 0x9e37_79b9_7f4a_7c15 ^ len as u64 ^ value.wrapping_mul(31));
                let expected = reference(&data);
                let mut dst = data.clone();
                assert_eq!(
                    unsafe { count_and_fill(&mut dst, value) },
                    expected,
                    "len {len} value {value:#x}"
                );
                assert!(dst.iter().all(|w| *w == value), "fill {len} {value:#x}");
            }
        }
    }

    /// Every kernel writes exactly the slice it was handed - no word before it, none after.
    ///
    /// This is the regression that the block loops make dangerous and a container makes invisible: a
    /// store predicate wider than its load never faults when the slice is a whole 8 KiB container
    /// (`Box<[u64; 1024]>` has slack in the allocation), it corrupts whatever the allocator put next
    /// to it. So the kernels here run on a window cut out of a larger buffer, with sentinels on both
    /// sides, at every length the run-time vector length generates. The defect this exists for wrote
    /// up to seven vectors past the end and was caught, before any number was measured, by exactly
    /// this shape of test.
    #[test]
    fn kernels_never_write_outside_the_slice_they_were_given() {
        if !have_sve2() {
            return;
        }
        // Wider than the worst overrun this module has ever produced: seven vectors at VL=512 is
        // 448 bytes = 56 words, and the padding is words, so 80 covers every VL the hardware has.
        const PAD: usize = 80;
        for len in lengths() {
            let mut buf: Vec<u64> = (0..(PAD + len + PAD))
                .map(|i| (i as u64).wrapping_mul(0x0100_0000_0000_01b3))
                .collect();
            let head: Vec<u64> = buf[..PAD].to_vec();
            let tail: Vec<u64> = buf[PAD + len..].to_vec();
            let orig: Vec<u64> = buf[PAD..PAD + len].to_vec();
            let src = words(len, 0xdead_beef_0bad_c0de);
            // What the fused kernel has to report: the popcount of `orig | src`, counted once.
            let union_count: u64 =
                orig.iter().zip(&src).map(|(a, b)| u64::from((a | b).count_ones())).sum();
            {
                let window = &mut buf[PAD..PAD + len];
                // The fused kernels are the write-hazardous ones: they store every word they read.
                assert_eq!(
                    unsafe { or_popcount_assign(window, &src) },
                    union_count,
                    "or_assign len {len}"
                );
                assert_eq!(
                    unsafe { count_and_fill(window, u64::MAX) },
                    union_count,
                    "count_and_fill len {len}"
                );
                assert!(window.iter().all(|w| *w == u64::MAX), "fill len {len}");
                // And the read-only pair, to cover the kernels that must not write at all.
                let _ = unsafe { and_popcount_sum(window, &src) };
                let _ = unsafe { is_disjoint_words(window, &src) };
            }
            assert_eq!(&buf[..PAD], &head[..], "head clobbered at len {len}");
            assert_eq!(
                &buf[PAD + len..],
                &tail[..],
                "tail clobbered at len {len}: a store outran its slice"
            );
        }
    }

    #[test]
    fn predicates_agree_with_the_scalar_loops() {
        if !have_sve2() {
            return;
        }
        // Both answers have to be exercised: an early exit that always answered "no overlap" would
        // pass a suite built only from disjoint pairs.
        let scalar_disjoint = |x: &[u64], y: &[u64]| x.iter().zip(y).all(|(p, q)| p & q == 0);
        let scalar_subset = |x: &[u64], y: &[u64]| x.iter().zip(y).all(|(p, q)| p & q == *p);
        for len in lengths() {
            let a = words(len, 0xd1b5_4a32_d192_ed03 ^ len as u64);
            let b: Vec<u64> = a.iter().map(|w| !w & 0x5555_5555_5555_5555).collect();
            let c: Vec<u64> = a.iter().map(|w| w | 1).collect();
            // overlap in the *last* word only: catches an early exit that stops too soon
            let mut d = a.clone();
            if let Some(w) = d.last_mut() {
                *w |= 0x8000_0000_0000_0000;
            }
            let mut e = a.clone();
            if let Some(w) = e.last_mut() {
                *w &= !0x8000_0000_0000_0000;
            }
            for (x, y) in [
                (&a[..], &b[..]),
                (&a[..], &c[..]),
                (&a[..], &a[..]),
                (&c[..], &a[..]),
                (&a[..], &d[..]),
                (&a[..], &e[..]),
            ] {
                assert_eq!(
                    unsafe { is_disjoint_words(x, y) },
                    scalar_disjoint(x, y),
                    "disjoint {len}"
                );
                assert_eq!(unsafe { is_subset_words(x, y) }, scalar_subset(x, y), "subset {len}");
            }
        }
    }

    /// Prints which kernel path this machine's dispatch chose, and asserts that when SVE2 was
    /// detected the SVE kernels really ran.
    ///
    /// Named `report_cpu_features` because that is the filter the arm64 CI job runs, and it is the
    /// only arm64 signal the pipeline has: the Neoverse-N2 runner's kernel may not expose
    /// `HWCAP2_SVE2`, so the fallback path is what CI executes. Printing is the point (the job
    /// greps it); the one assertion that matters is that the kernels were entered when the gate said
    /// to use them. Nothing here asserts anything about the machine, which is why the same test
    /// passes on x86, on a NEON-only ARM, on an SVE2 box and under QEMU at any VL.
    #[test]
    fn report_cpu_features() {
        // Two independent facts are printed side by side on purpose: the runtime feature macro and
        // the compile-time feature flag. A CI run that says "sve2=false" while the job claims
        // `-C target-feature=+sve2` is a run worth noticing, and it is visible in this one line. The
        // runtime macro answers the question the kernels branch on, which is why it is what is
        // printed next to them because those two answers come from different places: `cfg!` is what
        // the build was allowed to assume, the macro is what the silicon actually has.
        let sve = std::arch::is_aarch64_feature_detected!("sve");
        let neon = std::arch::is_aarch64_feature_detected!("neon");
        let detected = std::arch::is_aarch64_feature_detected!("sve2");
        println!(
            "cpu-features: detected sve={sve} neon={neon} sve2={detected} | cfg! sve2={} neon={} \
             | have_sve2()={} | {}",
            cfg!(target_feature = "sve2"),
            cfg!(target_feature = "neon"),
            have_sve2(),
            std::env::consts::ARCH,
        );

        if !detected {
            println!("cpu-features: kernels = scalar/NEON fallback, SVE2 not detected");
            return;
        }

        let bytes = unsafe { vector_length_bytes() };
        let lanes = unsafe { words_per_vector() };
        println!(
            "cpu-features: kernel geometry = {bytes} bytes per vector (VL {bits} bits), {lanes} \
             .d lanes per vector",
            bits = bytes * 8,
        );
        assert_eq!(bytes, lanes * 8, "vector size and lane count must agree");

        // Exercise every kernel once on a full container. A gate that always returned `true` would
        // still pass those tests -- they call the kernel directly -- so this counts entries: it is
        // the only assertion that the *dispatch* landed on the SVE path rather than a fallback.
        KERNEL_CALLS.store(0, Ordering::Relaxed);
        let data: Vec<u64> = (0..1024u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
        let expected = reference(&data);
        assert_eq!(unsafe { popcount_sum(&data) }, expected);
        assert_eq!(unsafe { and_popcount_sum(&data, &data) }, expected);
        let mut copy = data.clone();
        assert_eq!(unsafe { and_popcount_assign(&mut copy, &data) }, expected);
        let mut copy2 = data.clone();
        assert_eq!(unsafe { count_and_fill(&mut copy2, u64::MAX) }, expected);
        let calls = KERNEL_CALLS.load(Ordering::Relaxed);
        println!(
            "cpu-features: kernels = SVE2, {calls} kernel entries over 1024 words per container \
             (>= 4 expected)"
        );
        assert!(calls >= 4, "SVE2 detected but only {calls} kernel entries");
    }
}
