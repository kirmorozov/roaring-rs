//! Hand-written SVE2 kernels for the hot container paths, reached only behind a runtime check.
//!
//! fearless_simd has no SVE backend and does no runtime detection on non-x86, so on arm64 the
//! array containers get the all-pairs `matrix_cmp_u16` (8 rotates + 8 compares + 7 ors per 8x8
//! block, where x86 spends one `PCMPISTRM`) and a compress that has to go through a bitmask and a
//! swizzle table. The kernels here close the first gap with the one SVE2 instruction that has no
//! AdvSIMD equivalent:
//!
//! * `MATCH` is the PCMPISTRM equivalent. It compares each active lane of `Zn` against every lane
//!   of `Zm` *in the same 128-bit segment*, so with a halfword predicate it is exactly the 8x8
//!   all-pairs test this crate needs - and it stays correct at VL=256, where the 8 lanes of a
//!   block are still contained in one segment.
//! * the predicate then has to become a bitmask, because that is the currency the compress (and
//!   the visitors) use. `PMOV` would be the way, and LLVM's inline assembler rejects every
//!   spelling of it, so the lanes are weighted with `SEL` and summed with `UADDV` instead.
//!
//! What is deliberately *not* here, measured rather than assumed on the deployment targets
//! (DGX Spark, Graviton4, Graviton5: all SVE2 at VL=128):
//!
//! * a predicated compress-store. `ST1H <Zt>.H, <Pg>, [<Xn>]` does not compact - it writes active
//!   lane `i` to `dst + i` and skips the inactive ones. The instruction that does compact is
//!   `COMPACT`, and its byte/halfword class needs FEAT_SVE2p2 or FEAT_SME2p2, which none of the
//!   three targets have. So the compaction stays with the swizzle table, which is what ships.
//! * a predicate kept alive across kernels. `PFALSE`, `ORR Pd.T` and `NOT Pd.T` have no form in
//!   LLVM's inline assembler at all, so a running mask is carried as an AdvSIMD vector, whose
//!   type *is* stable, in a `v` operand.
//!
//! Consequences of that last point, followed by every kernel below: each one is a single
//! self-contained `asm!` block that takes pointers and integers in and returns integers (or an
//! AdvSIMD vector) out, so nothing lives in a `z`/`p` register across a block boundary. Loops are
//! written in the caller, which carries the same `#[target_feature]` so the blocks inline into it.
//!
//! Because of that inlining, **every register a block writes has to be declared**, `z` and `p`
//! registers included (`lateout("v2") _`, `lateout("p0") _`): the walk is compiled with SVE
//! enabled, so LLVM's own vectorizer puts live values - and its own predicates, e.g. a `cnt` it
//! generated for a `count_ones` - into exactly those registers. Undeclared, they are silently
//! destroyed; the first symptom was a wild pointer in `VecWriter`, because the predicate of a
//! `cnt` had become the one `MATCH` had just written. rustc has no `clobber()` operand, so
//! `lateout` with `_` is the spelling of "this block kills this register".
//!
//! Vector length is never assumed: the 8 lanes of a block come from `whilelt p1.h, xzr, #8`, and
//! the lane weights are summed in the word domain, where the eight halfwords become four words
//! whose low and high halves hold the even and odd weights without ever carrying into
//! each other.
//!
//! # Safety
//!
//! Every `unsafe fn` here requires the CPU to implement SVE2: call them only under
//! [`have_sve2`], and keep the whole module `#[cfg(target_arch = "aarch64")]`.

use core::arch::asm;

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{uint16x8_t, uint8x16_t, vld1q_u16, vld1q_u8, vqtbl1q_u8, vst1q_u16};

/// The number of `u16` lanes one kernel block processes: `array_store::vector::LANES`.
pub(crate) const LANES: usize = 8;

/// Whether this CPU can run the kernels in this module.
///
/// With `std` this is `is_aarch64_feature_detected!`, cached in a `LazyLock` (the same thing
/// fearless_simd does for its own x86 detection). Under `no_std` there is no way to ask the
/// kernel, so a build that enabled the target feature is the only promise we can honour.
#[inline]
pub(crate) fn have_sve2() -> bool {
    #[cfg(feature = "std")]
    {
        use std::sync::LazyLock;
        static HAVE_SVE2: LazyLock<bool> =
            LazyLock::new(|| std::arch::is_aarch64_feature_detected!("sve2"));
        *HAVE_SVE2
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "sve2")
    }
}

/// The SVE2 kernels. See the module docs for the calling conventions and the safety rules.
pub(crate) mod sve2 {
    use super::{asm, uint16x8_t, uint8x16_t, vld1q_u16, vld1q_u8, vqtbl1q_u8, vst1q_u16, LANES};

    /// Lane weights that turn a membership predicate into a bitmask by summation: lane `i`
    /// contributes `1 << i`, so the sum of the selected lanes *is* the mask.
    const WEIGHTS: [u16; LANES] = [1, 2, 4, 8, 16, 32, 64, 128];

    /// Byte-shuffle control to pack the selected halfwords of a block to the front: `COMPRESS[b]`
    /// is the `TBL` control whose byte pair `2k`/`2k+1` selects source bytes `2j`/`2j+1`, where
    /// lane `j` is the `k`-th set bit of `b`. Don't-care pairs are zeroed.
    const COMPRESS: [[u8; 16]; 256] = {
        let mut table = [[0u8; 16]; 256];
        let mut bits = 0usize;
        while bits < 256 {
            let mut k = 0;
            let mut lane = 0;
            while lane < LANES {
                if bits & (1 << lane) != 0 {
                    table[bits][2 * k] = (2 * lane) as u8;
                    table[bits][2 * k + 1] = (2 * lane + 1) as u8;
                    k += 1;
                }
                lane += 1;
            }
            bits += 1;
        }
        table
    };

    /// Lanes of `a` that also appear in `b`, as a bitmask: bit `i` is set if `a[i]` occurs in `b`.
    ///
    /// Only the low [`LANES`](super::LANES) bits are meaningful. This is the `PCMPISTRM` with a
    /// unit mask: `matrix_cmp_u16` in `array_store::vector` needs eight rotates,
    /// eight compares and seven ors, and `MATCH` does it in one - `MATCH` is segment-based, so
    /// with `.h` each lane is compared against exactly the eight lanes of its own 128-bit segment.
    ///
    /// The predicate is folded to a bitmask with `SEL` (select the weight of each matched lane)
    /// and `UADDV`. `UADDV` is only accepted by the assembler over `.s`/`.d` lanes, which is why
    /// the weights are summed as four words: little-endian, word `k` holds lane `2k` in its low
    /// halfword and lane `2k + 1` in its high one, and since the weights are at most 128 neither
    /// half can carry into the other. The result is then `mask | (mask_odd << 16)`.
    ///
    /// ### Safety
    ///
    /// The CPU must implement SVE2, and `a` and `b` must each be readable for [`LANES`](super::LANES)
    /// `u16`.
    ///
    /// Registers the block kills: `x0`, `z0`-`z3` (as `v0`-`v3`) and `p0`, `p1`. `z4` carries the
    /// lane weights in, `x1`/`x2` the pointers, `x9` the block length.
    // `#[inline]` rather than `#[inline(always)]`: rustc rejects the latter together with
    // `#[target_feature]` (rust-lang/rust#145574). The callers are the `#[target_feature]` walks in
    // `array_store::vector`, where these blocks are the whole body of the loop step.
    #[inline]
    #[target_feature(enable = "sve2")]
    pub(crate) unsafe fn match_bits(a: *const u16, b: *const u16) -> u32 {
        let sum: u64;
        let weights: uint16x8_t = unsafe { vld1q_u16(WEIGHTS.as_ptr()) };
        unsafe {
            asm!(
                "whilelt p1.h, xzr, x9",
                "ld1h {{z0.h}}, p1/z, [x1]",
                "ld1h {{z1.h}}, p1/z, [x2]",
                "match p0.h, p1/z, z0.h, z1.h",
                "eor z3.h, z3.h, z3.h",
                "sel z2.h, p0, z4.h, z3.h",
                "uaddv d2, p1, z2.s",
                "fmov x0, d2",
                out("x0") sum,
                in("x1") a,
                in("x2") b,
                in("x9") LANES as u64,
                in("v4") weights,
                lateout("v0") _,
                lateout("v1") _,
                lateout("v2") _,
                lateout("v3") _,
                lateout("p0") _,
                lateout("p1") _,
                options(nostack, preserves_flags),
            );
        }
        // Undo the even/odd split described above.
        ((sum & 0xff) | ((sum >> 16) & 0xff)) as u32
    }

    /// The number of lanes of `a` that also appear in `b`.
    ///
    /// This is what a [`CardinalityCounter`](super::super::array_store::visitor::CardinalityCounter)
    /// wants, so the membership predicate is counted where `MATCH` produces it: no weights, no
    /// reduce, no compress.
    ///
    /// ### Safety
    ///
    /// The CPU must implement SVE2, and `a` and `b` must each be readable for [`LANES`](super::LANES)
    /// `u16`.
    ///
    /// Registers the block kills: `x0`, `z0`, `z1` (as `v0`, `v1`) and `p0`, `p1`.
    // `#[inline]` rather than `#[inline(always)]`: rustc rejects the latter together with
    // `#[target_feature]` (rust-lang/rust#145574). The callers are the `#[target_feature]` walks in
    // `array_store::vector`, where these blocks are the whole body of the loop step.
    #[inline]
    #[target_feature(enable = "sve2")]
    pub(crate) unsafe fn match_count(a: *const u16, b: *const u16) -> usize {
        let count: u64;
        unsafe {
            asm!(
                "whilelt p1.h, xzr, x9",
                "ld1h {{z0.h}}, p1/z, [x1]",
                "ld1h {{z1.h}}, p1/z, [x2]",
                "match p0.h, p1/z, z0.h, z1.h",
                "cntp x0, p0, p0.h",
                out("x0") count,
                in("x1") a,
                in("x2") b,
                in("x9") LANES as u64,
                lateout("v0") _,
                lateout("v1") _,
                lateout("p0") _,
                lateout("p1") _,
                options(nostack, preserves_flags),
            );
        }
        count as usize
    }

    /// The lanes of `a` that also appear in `b`, packed to the front of `dst`, and how many.
    ///
    /// `dst` must have room for [`LANES`](super::LANES) `u16`; all of them are written, only the
    /// first `n` of which are meaningful.
    ///
    /// The compaction is the swizzle `TBL` does best, because SVE cannot do it here: a predicated
    /// `ST1H` stores each active lane at its own offset, and `COMPACT` needs FEAT_SVE2p2.
    ///
    /// ### Safety
    ///
    /// The CPU must implement SVE2, `a` and `b` must each be readable for [`LANES`](super::LANES)
    /// `u16`, and `dst` writable for the same.
    // `#[inline]` rather than `#[inline(always)]`: rustc rejects the latter together with
    // `#[target_feature]` (rust-lang/rust#145574). The callers are the `#[target_feature]` walks in
    // `array_store::vector`, where these blocks are the whole body of the loop step.
    #[inline]
    #[target_feature(enable = "sve2")]
    pub(crate) unsafe fn intersect_store(a: *const u16, b: *const u16, dst: *mut u16) -> usize {
        let bits = unsafe { match_bits(a, b) };
        // SAFETY: `bits` is masked to 8 bits, so the index is in range for `COMPRESS`.
        let control: uint8x16_t = unsafe { vld1q_u8(COMPRESS[bits as usize & 0xff].as_ptr()) };
        let values: uint16x8_t = unsafe { vld1q_u16(a) };
        // `TBL` over bytes: the control moves both bytes of each selected halfword.
        let packed: uint8x16_t =
            unsafe { vqtbl1q_u8(core::mem::transmute::<uint16x8_t, uint8x16_t>(values), control) };
        unsafe { vst1q_u16(dst, core::mem::transmute::<uint8x16_t, uint16x8_t>(packed)) };
        bits.count_ones() as usize
    }

    /// The lanes of `a` whose `found` lane is still clear, packed to the front of `dst`, and how
    /// many were written.
    ///
    /// `found` is the running "already seen in `rhs`" mask of the difference kernel: one `u16`
    /// per lane, all ones where the lane has been seen. `dst` must have room for
    /// [`LANES`](super::LANES) `u16`, all of which are written.
    ///
    /// ### Safety
    ///
    /// The CPU must implement SVE2, `a` must be readable for [`LANES`](super::LANES) `u16` and
    /// `dst` writable for the same.
    ///
    /// Registers the block kills: `x0`, `z1`-`z3` (as `v1`-`v3`) and `p0`, `p1`. `z0` arrives as
    /// `found` and is only read.
    // `#[inline]` rather than `#[inline(always)]`: rustc rejects the latter together with
    // `#[target_feature]` (rust-lang/rust#145574). The callers are the `#[target_feature]` walks in
    // `array_store::vector`, where these blocks are the whole body of the loop step.
    #[inline]
    #[target_feature(enable = "sve2")]
    pub(crate) unsafe fn unmatched_store(a: *const u16, found: uint16x8_t, dst: *mut u16) -> usize {
        let sum: u64;
        let weights: uint16x8_t = unsafe { vld1q_u16(WEIGHTS.as_ptr()) };
        unsafe {
            asm!(
                "whilelt p1.h, xzr, x9",
                "ld1h {{z1.h}}, p1/z, [x1]",
                // A lane belongs to the difference while its `found` halfword still compares equal
                // to zero. The mnemonic matters: the assembler takes `cmpeq` and rejects `cmeq`.
                "cmpeq p0.h, p1/z, z0.h, #0",
                "eor z3.h, z3.h, z3.h",
                "sel z2.h, p0, z4.h, z3.h",
                "uaddv d2, p1, z2.s",
                "fmov x0, d2",
                out("x0") sum,
                in("x1") a,
                in("v0") found,
                in("x9") LANES as u64,
                in("v4") weights,
                lateout("v1") _,
                lateout("v2") _,
                lateout("v3") _,
                lateout("p0") _,
                lateout("p1") _,
                options(nostack, preserves_flags),
            );
        }
        let bits = ((sum & 0xff) | ((sum >> 16) & 0xff)) as u32;
        // SAFETY: `bits` is masked to 8 bits, so the index is in range for `COMPRESS`.
        let control: uint8x16_t = unsafe { vld1q_u8(COMPRESS[bits as usize & 0xff].as_ptr()) };
        let values: uint16x8_t = unsafe { vld1q_u16(a) };
        let packed: uint8x16_t =
            unsafe { vqtbl1q_u8(core::mem::transmute::<uint16x8_t, uint8x16_t>(values), control) };
        unsafe { vst1q_u16(dst, core::mem::transmute::<uint8x16_t, uint16x8_t>(packed)) };
        bits.count_ones() as usize
    }

    /// Set the lanes of `found` whose value in `a` also appears in `b`, leaving other lanes alone.
    ///
    /// The running mask of the difference kernel, carried as an AdvSIMD vector between blocks
    /// because no predicate can survive a block boundary. `MATCH` sets the predicate, `NOT`
    /// expands it to 0/-1 in a scratch vector, `ORR` merges it into `found` (merge-predicated, so
    /// the lanes outside the block are left alone).
    ///
    /// ### Safety
    ///
    /// The CPU must implement SVE2, and `a` and `b` must each be readable for
    /// [`LANES`](super::LANES) `u16`.
    ///
    /// Registers the block kills: `z1`-`z3` (as `v1`-`v3`) and `p0`, `p1`; `z0` is `found` in and
    /// out (`inout`), merged into by the `ORR`.
    // `#[inline]` rather than `#[inline(always)]`: rustc rejects the latter together with
    // `#[target_feature]` (rust-lang/rust#145574). The callers are the `#[target_feature]` walks in
    // `array_store::vector`, where these blocks are the whole body of the loop step.
    #[inline]
    #[target_feature(enable = "sve2")]
    pub(crate) unsafe fn found_or(found: uint16x8_t, a: *const u16, b: *const u16) -> uint16x8_t {
        let mut found = found;
        unsafe {
            asm!(
                "whilelt p1.h, xzr, x9",
                "ld1h {{z1.h}}, p1/z, [x1]",
                "ld1h {{z2.h}}, p1/z, [x2]",
                "match p0.h, p1/z, z1.h, z2.h",
                "eor z3.h, z3.h, z3.h",
                "not z3.h, p0/m, z3.h",
                "orr z0.h, p1/m, z0.h, z3.h",
                inout("v0") found,
                in("x1") a,
                in("x2") b,
                in("x9") LANES as u64,
                lateout("v1") _,
                lateout("v2") _,
                lateout("v3") _,
                lateout("p0") _,
                lateout("p1") _,
                options(nostack, preserves_flags),
            );
        }
        found
    }

    /// An all-lanes-clear `found` mask, for [`found_or`] and [`unmatched_store`].
    #[inline(always)]
    pub(crate) fn zero_found_mask() -> uint16x8_t {
        // SAFETY: reading a static has no preconditions beyond AdvSIMD, which aarch64 has
        // unconditionally.
        unsafe { vld1q_u16(ZEROES.as_ptr()) }
    }

    static ZEROES: [u16; LANES] = [0; LANES];
}

#[cfg(test)]
mod tests {
    use super::sve2::*;
    use super::vst1q_u16;
    use super::{have_sve2, LANES};
    use alloc::vec::Vec;
    use proptest::prelude::*;

    /// The reference for the membership kernels: every lane of `a` against every lane of `b`.
    fn reference_bits(a: &[u16], b: &[u16]) -> u32 {
        let mut bits = 0u32;
        for (i, &x) in a.iter().enumerate() {
            if b.contains(&x) {
                bits |= 1 << i;
            }
        }
        bits
    }

    fn reference_intersect(a: &[u16], b: &[u16]) -> Vec<u16> {
        a.iter().copied().filter(|x| b.contains(x)).collect()
    }

    fn reference_difference(a: &[u16], b: &[u16]) -> Vec<u16> {
        a.iter().copied().filter(|x| !b.contains(x)).collect()
    }

    /// Blocks of `u16`, biased towards the shapes that break `MATCH`: duplicates, all-equal
    /// lanes, and zeros (which `PCMPISTRM` would treat as a terminator and `MATCH` does not).
    fn blocks() -> impl Strategy<Value = ([u16; LANES], [u16; LANES])> {
        let lane = prop::num::u16::ANY.prop_map(|x| x & 0x1F);
        (prop::collection::vec(lane.clone(), LANES), prop::collection::vec(lane, LANES))
            .prop_map(|(a, b)| (a.try_into().unwrap(), b.try_into().unwrap()))
    }

    proptest! {
        #[test]
        fn match_bits_agrees_with_the_reference((a, b) in blocks()) {
            if !have_sve2() { return Ok(()); }
            let bits = unsafe { match_bits(a.as_ptr(), b.as_ptr()) };
            prop_assert_eq!(bits, reference_bits(&a, &b));
        }

        #[test]
        fn match_count_agrees_with_the_reference((a, b) in blocks()) {
            if !have_sve2() { return Ok(()); }
            let count = unsafe { match_count(a.as_ptr(), b.as_ptr()) };
            prop_assert_eq!(count, reference_intersect(&a, &b).len());
        }

        #[test]
        fn intersect_store_agrees_with_the_reference((a, b) in blocks()) {
            if !have_sve2() { return Ok(()); }
            let mut dst = [0xFFFFu16; LANES];
            let written = unsafe { intersect_store(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr()) };
            let expected = reference_intersect(&a, &b);
            prop_assert_eq!(written, expected.len());
            prop_assert_eq!(&dst[..written], &expected[..]);
        }

        #[test]
        fn unmatched_store_agrees_with_the_reference((a, b) in blocks()) {
            if !have_sve2() { return Ok(()); }
            let found = unsafe { found_or(zero_found_mask(), a.as_ptr(), b.as_ptr()) };
            let mut found_lanes = [0u16; LANES];
            unsafe { vst1q_u16(found_lanes.as_mut_ptr(), found) };
            prop_assert_eq!(found_lanes, reference_mask(&a, &b));
            let mut dst = [0xFFFFu16; LANES];
            let written = unsafe { unmatched_store(a.as_ptr(), found, dst.as_mut_ptr()) };
            let expected = reference_difference(&a, &b);
            prop_assert_eq!(written, expected.len());
            prop_assert_eq!(&dst[..written], &expected[..]);
        }

        #[test]
        fn found_or_accumulates_without_clearing(
            (a, b) in blocks(),
            c in prop::collection::vec(prop::num::u16::ANY.prop_map(|x| x & 0x1F), LANES),
        ) {
            if !have_sve2() { return Ok(()); }
            let c: [u16; LANES] = c.try_into().unwrap();
            let found = unsafe {
                found_or(found_or(zero_found_mask(), a.as_ptr(), b.as_ptr()), a.as_ptr(), c.as_ptr())
            };
            let mut dst = [0xFFFFu16; LANES];
            let written = unsafe { unmatched_store(a.as_ptr(), found, dst.as_mut_ptr()) };
            let both: Vec<u16> = reference_difference(&a, &b)
                .into_iter()
                .filter(|x| !c.contains(x))
                .collect();
            prop_assert_eq!(written, both.len());
            prop_assert_eq!(&dst[..written], &both[..]);
        }
    }

    /// The expected `found` mask: `u16::MAX` in every lane whose value occurs in `b`.
    fn reference_mask(a: &[u16; LANES], b: &[u16]) -> [u16; LANES] {
        let mut mask = [0u16; LANES];
        for (i, &x) in a.iter().enumerate() {
            if b.contains(&x) {
                mask[i] = u16::MAX;
            }
        }
        mask
    }

    #[test]
    fn kernels_agree_with_each_other() {
        if !have_sve2() {
            return;
        }
        let a: [u16; LANES] = [0, 1, 2, 3, 0, 7, 2, 8];
        let b: [u16; LANES] = [8, 0, 7, 4, 5, 6, 7, 2];
        let bits = unsafe { match_bits(a.as_ptr(), b.as_ptr()) };
        assert_eq!(bits, reference_bits(&a, &b));
        assert_eq!(bits.count_ones() as usize, unsafe { match_count(a.as_ptr(), b.as_ptr()) });
        let mut dst = [0u16; LANES];
        let written = unsafe { intersect_store(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr()) };
        assert_eq!(&dst[..written], &reference_intersect(&a, &b)[..]);

        let found = unsafe { found_or(zero_found_mask(), a.as_ptr(), b.as_ptr()) };
        let mut dst = [0u16; LANES];
        let written = unsafe { unmatched_store(a.as_ptr(), found, dst.as_mut_ptr()) };
        assert_eq!(&dst[..written], &reference_difference(&a, &b)[..]);
    }
}
