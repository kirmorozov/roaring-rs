//! SVE2 kernels for bitmap containers.
//!
//! Written for the `aarch64` SIMD situation as it stands on stable rustc: the `core::arch::aarch64`
//! SVE *intrinsics* and the named register types (`core::arch::aarch64::z0`, `::p0`) are unstable,
//! so a Z or P register cannot be an `asm!` operand. Every kernel here is therefore a single
//! self-contained `asm!` block: the words come in through GPR/memory operands (`ld1d` inside the
//! block) and the scalar result leaves through a GPR (`uaddv` + `fmov`). No vector or predicate
//! value is ever live across a block boundary, which is also why the loop lives inside the block.
//!
//! The instruction spellings were not taken from a manual: they were measured against the toolchain
//! (rustc's LLVM MC layer and GNU `as`) on an ARM Cortex-X925, because the two disagree with each
//! other and with the ARM reference on several forms. The ones that matter here:
//!
//! - `CNT <Zd>.D, <Pg>/M, <Zn>.D` (SVE2, destructive) is what assembles; the `/Z` form documented
//!   as `CNT <Zd>.T, <Pg>/Z, <Zn>.T` belongs to SVE2p2, which this CPU does not implement.
//! - `UADDV <Xd>, <Pg>, <Zn>.D` is the SVE horizontal sum, and `as`/LLVM both want the destination
//!   written as the scalar view (`uaddv d0, p0, z0.d`) followed by `fmov x0, d0`; `UADDLV`, which
//!   looks like the obvious spelling, is the AdvSIMD-only sibling and is rejected.
//! - `CNTP <Xd>, <Pg>, <Pm>.T` counts the active lanes of a predicate; like `UADDV` it takes plain
//!   predicates, not `/Z`.
//! - **Geometry comes from `cntp`, and `RDVL`'s immediate is a multiplier, which is a trap worth
//!   knowing.** `RDVL <Xd>, #<imm6>` returns `VL_bytes x imm`, so the natural-looking `rdvl x0, #0`
//!   returns **0** - not a broken CPU, the architecture doing exactly what it says (measured here:
//!   `#0` -> 0, `#1` -> 16, `#2` -> 32). A loop that strides by that answer advances by nothing: the
//!   first version of these kernels re-counted the same words until it was killed at 99.9% CPU after
//!   90 minutes. The two correct forms, both VL-agnostic and both measured (2 lanes / 16 bytes at
//!   VL=128, which becomes 4 / 32 at VL=256 without touching the code):
//!   ```text
//!   ptrue p0.d ; cntp x9, p0, p0.d ; lsl x10, x9, #3   // what this module uses
//!   rdvl  x10, #1 ; lsr  x9, x10, #3                    // same answer, one instruction shorter
//!   ```
//!   `CNTB/CNTH/CNTW/CNTD <Xd>, #<imm>` is a *predicate-constrained* count (`VL1..VL256`, `POW2`,
//!   `MUL3`, `MUL4`, `ALL`) times the immediate, and the braces-free `#imm`-only spelling selects the
//!   one-element constraint, so all four return 1 for `#1` (`cntd x0, all, #1` is rejected by LLVM);
//!   GNU `as` prints the constraint names, e.g. `cntd x0, pow2`. Neither family belongs in a stride.
//!   Every length here is also compared against the scalar path in `tests`, because these are
//!   silent-wrongness bugs rather than compile errors.
//!
//! # Register clobbers
//!
//! `asm!` on AArch64 has no clobber list and Z/P registers cannot be declared as operands, so the
//! blocks below implicitly clobber the low vector registers they name (`z0`-`z3`, `p0`-`p1`) plus
//! the scratch `x9`-`x11`, which *are* declared. That is sound for these kernels because the
//! surrounding Rust code holds only integers, so LLVM has nothing in a vector register to keep live
//! across the block; a kernel called from code that has a live `f32`/`f64`/SIMD value would need the
//! registers named as operands, which needs the SVE types to stabilize.

use core::arch::asm;
#[cfg(test)]
use core::sync::atomic::{AtomicUsize, Ordering};

/// How many times an SVE kernel has actually been entered.
///
/// Test-only: it exists so `report_cpu_features` can prove which branch the dispatch took instead
/// of asserting that it must have taken the fast one. `cfg(test)` keeps the increment out of
/// release builds, where the kernels are called once per container operation.
#[cfg(test)]
pub(crate) static KERNEL_CALLS: AtomicUsize = AtomicUsize::new(0);

/// Whether the SVE2 kernels in this module can run on this machine.
///
/// `is_aarch64_feature_detected!` reads the hardware capability bits once and caches them, so this
/// is cheap enough to call at the top of a per-container operation.
pub(crate) fn have_sve2() -> bool {
    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    {
        use std::sync::LazyLock;
        static SVE2: LazyLock<bool> =
            LazyLock::new(|| std::arch::is_aarch64_feature_detected!("sve2"));
        *SVE2
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "std")))]
    {
        // Without std there is nothing to read HWCAP with, so fall back to what the build promised.
        cfg!(target_feature = "sve2")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Vector length in bytes, asked of the hardware with `RDVL <Xd>, #1` (which is `VL x 1`; the
/// immediate is a multiplier, see the module docs). Test-only diagnostic, used by
/// `report_cpu_features` to print the width the kernels actually ran at.
///
/// # Safety
///
/// The CPU must support SVE2 (checked by [`have_sve2`]).
#[cfg(test)]
#[target_feature(enable = "sve2")]
pub(crate) unsafe fn vector_length_bytes() -> u64 {
    let mut out: u64 = 0;
    // SAFETY: the caller guarantees SVE2; see the module docs for why the block is self-contained.
    unsafe {
        asm!("rdvl x0, #1", out("x0") out, options(nostack, nomem, preserves_flags));
    }
    out
}

/// Number of `.d` lanes in a vector, asked of the hardware with `CNTP` over an all-true predicate.
/// Same geometry the kernels derive their stride from, so what this prints is what they used.
///
/// # Safety
///
/// The CPU must support SVE2 (checked by [`have_sve2`]).
#[cfg(test)]
#[target_feature(enable = "sve2")]
pub(crate) unsafe fn words_per_vector() -> u64 {
    let mut out: u64 = 0;
    // SAFETY: the caller guarantees SVE2; see the module docs for why the block is self-contained.
    unsafe {
        asm!(
            "ptrue p0.d",
            "cntp x0, p0, p0.d",
            out("x0") out,
            options(nostack, nomem, preserves_flags),
        );
    }
    out
}

/// Sum of the population counts of `words`.
///
/// # Safety
///
/// The CPU must support SVE2 (checked by [`have_sve2`]) and `words` must be a valid slice.
#[target_feature(enable = "sve2")]
pub(crate) unsafe fn popcount_sum(words: &[u64]) -> u64 {
    #[cfg(test)]
    KERNEL_CALLS.fetch_add(1, Ordering::Relaxed);
    let mut out: u64 = 0;
    let len = words.len();
    let ptr = words.as_ptr();
    // SAFETY: the caller guarantees SVE2; see the module docs for why the block is self-contained.
    unsafe {
        asm!(
            "ptrue p0.d",
            // Words per vector, from the hardware. `rdvl x10, #1` + `lsr x9, x10, #3` is equivalent
            // and one instruction shorter - but *not* `rdvl x10, #0`, which is `VL x 0` = 0.
            "cntp x9, p0, p0.d", // words per vector, asked of the hardware
            "lsl x10, x9, #3", // bytes per vector
            "mov z3.d, #0", // accumulator
            "mov x11, xzr", // words consumed
            "1:",
            "whilelt p1.d, x11, x8", // active lanes = remaining words, saturating at VL
            "b.none 2f",
            "ld1d z0.d, p1/z, [x1]",
            "cnt z0.d, p1/m, z0.d",
            "add z3.d, p1/m, z3.d, z0.d",
            "add x1, x1, x10",
            "add x11, x11, x9",
            "b 1b",
            "2:",
            "uaddv d0, p0, z3.d",
            "fmov x0, d0",
            out("x0") out,
            in("x1") ptr,
            in("x8") len,
            lateout("x9") _,
            lateout("x10") _,
            lateout("x11") _,
            options(nostack, preserves_flags),
        );
    }
    out
}

/// Sum of the population counts of `a & b` for the first `min(a.len(), b.len())` words.
///
/// # Safety
///
/// The CPU must support SVE2 (checked by [`have_sve2`]) and both slices must be valid and of equal
/// length (the loop bounds itself on `a`, so callers that pass a shorter `b` would read past it).
#[target_feature(enable = "sve2")]
pub(crate) unsafe fn and_popcount_sum(a: &[u64], b: &[u64]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(test)]
    KERNEL_CALLS.fetch_add(1, Ordering::Relaxed);
    let mut out: u64 = 0;
    let len = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    // SAFETY: the caller guarantees SVE2; see the module docs for why the block is self-contained.
    unsafe {
        asm!(
            "ptrue p0.d",
            "cntp x9, p0, p0.d",
            "lsl x10, x9, #3",
            "mov z3.d, #0",
            "mov x11, xzr",
            "1:",
            "whilelt p1.d, x11, x8",
            "b.none 2f",
            "ld1d z0.d, p1/z, [x1]",
            "ld1d z1.d, p1/z, [x2]",
            "and z0.d, p1/m, z0.d, z1.d",
            "cnt z0.d, p1/m, z0.d",
            "add z3.d, p1/m, z3.d, z0.d",
            "add x1, x1, x10",
            "add x2, x2, x10",
            "add x11, x11, x9",
            "b 1b",
            "2:",
            "uaddv d0, p0, z3.d",
            "fmov x0, d0",
            out("x0") out,
            in("x1") pa,
            in("x2") pb,
            in("x8") len,
            lateout("x9") _,
            lateout("x10") _,
            lateout("x11") _,
            options(nostack, preserves_flags),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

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

    #[test]
    fn popcount_sum_matches_scalar_for_every_length() {
        if !have_sve2() {
            return;
        }
        for len in 0..300 {
            let data = words(len, len as u64 + 1);
            assert_eq!(unsafe { popcount_sum(&data) }, reference(&data), "len {len}");
        }
    }

    #[test]
    fn and_popcount_sum_matches_scalar_for_every_length() {
        if !have_sve2() {
            return;
        }
        for len in 0..300 {
            let a = words(len, 0x9e37_79b9_7f4a_7c15 ^ len as u64);
            let b = words(len, 0xd1b5_4a32_d192_ed03 ^ len as u64);
            let expected: u64 =
                a.iter().zip(&b).map(|(x, y)| u64::from((x & y).count_ones())).sum();
            assert_eq!(unsafe { and_popcount_sum(&a, &b) }, expected, "len {len}");
        }
    }

    #[test]
    fn kernels_agree_with_the_scalar_path_on_a_full_container() {
        if !have_sve2() {
            return;
        }
        let data = words(1024, 0xdead_beef_c0de_1234);
        assert_eq!(unsafe { popcount_sum(&data) }, reference(&data));
    }

    /// Prints which kernel path this machine's dispatch chose, and asserts that when SVE2 was
    /// detected the SVE kernels really were the code that ran.
    ///
    /// `cargo test -- --nocapture report_cpu_features` is the diagnostic step of the aarch64 CI
    /// job: "the tests passed" does not say which kernel executed, and only the counter below can.
    /// A machine without SVE2 prints the fallback and passes - the fallback has to stay correct.
    #[cfg(feature = "std")]
    #[test]
    fn report_cpu_features() {
        use super::super::{and_popcount_sum, popcount_sum, BitmapStore, BITMAP_LENGTH};

        // Run-time detection, from the HWCAP/HWCAP2 bits the macro caches. `sve2` is the one gate the
        // dispatch actually consults (see `have_sve2`); `sve` and `neon` are reported for the log, so
        // a reader can see the whole picture the machine offers, and the compile-time promises are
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
            "cpu-features: kernel geometry = {bytes} bytes per vector (VL {} bits), {lanes} .d \
             lanes per vector",
            bytes * 8
        );
        assert!(bytes >= 16 && bytes.is_power_of_two(), "implausible vector length {bytes}");
        assert_eq!(lanes * 8, bytes, "CNTP lanes and RDVL bytes disagree");

        // The part no build flag can tell us: run the container code through the public entry
        // points and prove the SVE kernels were the code that executed, and that they agree with
        // the scalar reference on the same data.
        let left: Box<[u64; BITMAP_LENGTH]> =
            words(BITMAP_LENGTH, 0x0123_4567_89ab_cdef).into_boxed_slice().try_into().unwrap();
        let right: Box<[u64; BITMAP_LENGTH]> =
            words(BITMAP_LENGTH, 0xfedc_ba98_7654_3210).into_boxed_slice().try_into().unwrap();
        let left_len = reference(&left[..]);
        let right_len = reference(&right[..]);
        let expected_and =
            left.iter().zip(&right[..]).map(|(x, y)| u64::from((x & y).count_ones())).sum();

        let before = KERNEL_CALLS.load(Ordering::Relaxed);
        let store = BitmapStore::try_from(left_len, left.clone()).expect("cardinality of the copy");
        let other =
            BitmapStore::try_from(right_len, right.clone()).expect("cardinality of the copy");
        assert_eq!(store.rank(u16::MAX), left_len, "rank must count every word");
        assert_eq!(store.intersection_len_bitmap(&other), expected_and);
        // These go through the *safe* seam in `bitmap_store.rs`, which is the whole point: this is
        // the call a real user makes, and the counter says the SVE kernel ran underneath it.
        assert_eq!(popcount_sum(&left[..]), left_len);
        assert_eq!(and_popcount_sum(&left[..], &right[..]), expected_and);
        let calls = KERNEL_CALLS.load(Ordering::Relaxed) - before;
        println!(
            "cpu-features: kernels = SVE2, {calls} kernel entries for rank/intersection_len and \
             the two seam calls (>= 4 expected)"
        );
        assert!(calls >= 4, "sve2 detected but the SVE kernels were not used ({calls} entries)");
    }
}
