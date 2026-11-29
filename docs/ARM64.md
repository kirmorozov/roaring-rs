# arm64 / SVE2 notes

Notes for anyone working on the performance of this crate on 64-bit Arm. The point of this file is
that the next person does not spend a week rediscovering what we found. Sections 1–2 are about
*what* we target and *how* it is built; section 3 is a list of traps in hand-written SVE on stable
Rust, each of which cost real hours; section 4 is how to measure a change honestly.

**Every number in this file carries a provenance label.** `measured on the Spark` means it came off
the NVIDIA DGX Spark described in section 1. `expected on Graviton` means it has not been measured
there. Nothing here was benchmarked on Graviton, and a Spark number must never be presented as a
Graviton number. Where a number was never taken at all, it says `TODO(measure)`.

## 1. Which arm64 hardware we write for

The deployment targets are three machines:

| machine | cores | SVE | vector length | clock |
|---|---|---|---|---|
| NVIDIA DGX Spark (GB10) — our bench box | 10× Cortex-X925 @ 3.9 GHz + 10× Cortex-A725 @ 2.8 GHz | SVE2 | **128 bits (16 B)** | 3.9 GHz big |
| AWS Graviton4 (M8g/C8g) | Neoverse-V2 | SVE2 | **128 bits** | ~2.8 GHz |
| AWS Graviton5 (M9g/C9g) | Neoverse-V3 | SVE2 | **128 bits** | ~3.3 GHz |

`measured on the Spark`; the two Graviton rows are from published AWS instance reports and are
**not measured here**. All three report the same SVE2 feature set — `sve2 svei8mm svebf16 i8mm
bf16 svebitperm` — and the same vector length. The Gravitons report `SVE: maximum available vector
length 16 bytes per vector` and `/proc/sys/abi/sve_default_vector_length = 16`.

That identity is what makes the Spark a usable proxy for both Gravitons on this crate's workload:
Roaring work is container-scale, and a container is at most 256 KiB, so the hot kernels are
L1/L2-resident by construction and never reach a memory system where the boxes differ. Section 4
states the limit of that proxying — it is a claim about *instruction-bound* results only.

For context, the rest of the Arm fleet we must stay **correct** on but do not optimise:

| machine | NEON | SVE | SVE2 | SVE VL |
|---|---|---|---|---|
| Graviton2 (Neoverse-N1, Armv8.2) | yes | **no** | no | — |
| Graviton3 (Neoverse-V1, Armv8.4) | yes | yes | **no** | 256b |

Consequences, written as rules because they decide whether a kernel ships:

- **One runtime gate: `sve2`.** `std::arch::is_aarch64_feature_detected!("sve2")` behind a
  `LazyLock`, or `cfg!(target_feature = "sve2")` under `no_std`. There is no separate SVE-1 tier and
  no `AT_HWCAP` bit-parsing. See section 3 for why not libc `getauxval`.
- **Every kernel needs a NEON or scalar fallback**, so a machine without SVE2 keeps working. The
  fallback's bar is *correct*, not fast: it must never `SIGILL`. It gets no optimisation effort, and
  a NEON-vs-SVE comparison is not a decision gate for anything — `native` is (section 2).
- **SVE2 code must be vector-length agnostic.** Loop geometry comes from the hardware at run time —
  `cntp` against an all-true predicate, with `whilelt`-formed tails — never from a literal width and
  never from `rdvl #0` (see the trap below). Staying VL-agnostic costs nothing at VL=128 and is what
  keeps the same source correct on a VL=256 part. Caring about VL=128 licenses *tuning* for it, not
  hardcoding it.
- **At VL=128 an SVE vector is exactly as wide as a NEON vector, so width is never an argument for a
  kernel.** The win has to come from somewhere else: `whilelt` tails with no scalar remainder;
  SVE2-only instructions (`MATCH`, `CNT`, `COMPACT`, `LDFF1*`, `UADDV`, predicate-as-counter
  `INCP`/`DECP`); 32 vector registers, which makes multi-vector unrolling free; and per-lane
  predication instead of mask/blend/or. A kernel that cannot name which of those it is using should
  not be written — LLVM already gets the rest.
- Correctness on SVE2 is covered by two independent SVE2 machines: our Spark, and the aarch64 CI job
  added by this project, whose GitHub runner reports `sve sve2 svei8mm svebf16 i8mm bf16` — a
  **Neoverse-N2 at VL=128**, i.e. the same ISA tier and vector length as the targets but a different
  microarchitecture. Runner hardware is GitHub's to choose, so the fallback rule above holds
  regardless of what CI happens to run on. That job is correctness coverage only; CI timings are never
  numbers (section 4).

**Why hand-write SVE at all.** The SIMD layer this crate uses, `fearless_simd`, has no SVE backend,
and it does no runtime detection on non-x86 — its NEON compress goes through a swizzle table. That is
the gap: on these three targets the useful instructions exist and nothing in the dependency stack will
emit them, so the kernels are ours and we dispatch them ourselves. `#[simd]` kernels added this way
follow the house pattern in `roaring/src/bitmap/store/array_store/vector.rs` and keep a scalar
reference beside them.

## 2. The three build variants, and what each one means

Every measurement in this project is taken at three settings. They are not three attempts at the same
thing; each answers a different question.

```sh
# 1. portable floor — what a plain `cargo build` on a random arm64 box gets
RUSTFLAGS="-C target-cpu=generic"        cargo bench -p benchmarks

# 2. the ceiling of what LLVM already does for this code on this machine
RUSTFLAGS="-C target-cpu=native"         cargo bench -p benchmarks

# 3. compiler SVE2 codegen without pinning a CPU model — how you exercise asm paths
RUSTFLAGS="-C target-cpu=generic -C target-feature=+sve2" cargo bench -p benchmarks
```

**`generic` is the floor.** It is what the crate ships as: no assumptions about the host. Improving
here helps every arm64 user, including the ones on hardware we have never measured.

**`native` is not the goal — it is the upper bound of what LLVM already does for this code.** This
is the single most misread point in the project, so, as a rule: the `generic` → `native` gap is the
codegen that a *portable restructuring* should recover, and hand-written asm is justified only where
`native` still falls short of what the ISA can do. If `-C target-cpu=native` already vectorises your
loop, the deliverable is a loop shape that lets LLVM do it at `generic`, not asm. Ask "does `native`
already have this?" before writing a single instruction.

**`+sve2` (or a runtime check) is how you test asm paths without pinning a CPU model.** It gives
compiler-generated SVE2 on top of the generic baseline, so you can separate "the ISA has the
instruction I wanted" from "my hand kernel used it well".

Related measurement facts about CI, so nobody re-adds a job that does nothing: this crate's CI
already builds every leg with `-C target-cpu=native`, and on GitHub's arm64 pool a *separate*
`native` leg was proven by its own log to be a no-op (the pool's `native` is the pool's default), so
it was dropped. Observed in the fork's CI logs, 2026-11-29.

## 3. Hand-written SVE in stable Rust — the traps

Hand-written SVE2 in `core::arch::asm!` with `#[target_feature(enable = "sve2")]` **compiles on
stable Rust** — no nightly, no `#![feature]` for the asm itself. Everything in this section was
established by assembling candidates against the Spark's rustc/LLVM *and* GNU `as`, and where the two
disagreed, by disassembling the result. Not by reading a manual: the local ISA mirror disagreed with
the toolchain, and it is incomplete (it documents only the SVE2p2 `CNT /Z` form and omits `UADDV`'s
real signature). Treat any spec excerpt, including a senior engineer's notes, as a hypothesis until
it assembles and its value is checked.

The governing rule, from the person who lost the most time here: **an instruction that assembles is
not an instruction whose value you have checked.**

### Intrinsics and the named `z`/`p` register types are unstable

`core::arch::aarch64`'s SVE intrinsics and the named SVE register types (`z0`, `p0`) are unstable
behind `#![feature(stdarch_aarch64_sve)]`. Therefore **a Z or P register cannot be an `asm!`
operand.** Do not make the crate depend on nightly to get around this.

The consequence shapes every kernel: each one is **a single self-contained `asm!` block that contains
its own loop**, with only GPR and memory operands crossing the boundary — data in through `ld1d`-style
loads inside the block, results out through `st1h`/`st1d` inside the block or through `uaddv` + `fmov`
to a GPR. No Z or P value may be live across a block boundary. Two corollaries: AArch64 `asm!` has
**no clobber list**, so keep the vector footprint small (`z0`–`z3`, `p0`–`p1`) and declare every
scratch GPR (`lateout("x9") _` and friends); and call these kernels only from code that holds
integers, so LLVM has nothing in a vector register it needs to keep live across the block.

### Population count: the destructive form, not the `/Z` form

```asm
cnt  z0.d, p0/m, z0.d      // assembles: SVE2 destructive form
cnt  z0.d, p0/z, z0.d      // rejected: this is SVE2p2, not on this hardware
```

Reach for the `/Z` form and the candidate will not assemble. The merge form (`/m`) is the one on SVE2
hardware. `cntp x0, p0, p1.d` takes plain predicates — no `/Z` there either.

### Horizontal reduce: `uaddv`, and `uaddlv` does not exist here

```asm
uaddv d0, p0, z0.d
fmov  x0, d0
```

`uaddlv` is the AdvSIMD-only sibling and **does not assemble**; neither does `mov x0, d0`, nor
`addv d0, p0/z, z0.d`. GNU `as` prints the `uaddv` destination as a scalar view, and that is also the
form LLVM wants (verified by objdump on the Spark, encoding `04c12000`).

### `RDVL` multiplies. `rdvl x0, #0` is zero.

```
RDVL <Xd>, #<imm6>   ==>   Xd = VL_bytes x imm      (multiply, NOT VL_bytes + imm)
```

So the obvious-looking way to ask "how wide is a vector" is wrong in the worst possible way:
`rdvl x0, #0` is `VL x 0` = **0**, which is the architecture behaving correctly. A loop that strides
by that register never advances. Measured on the Spark: `#0` → 0, `#1` → 16, `#2` → 32;
`prctl(PR_SVE_GET_VL)` agrees with `#1`, reporting 16 bytes.

### `CNTB/CNTH/CNTW/CNTD` immediates are a different trap in the same family

```
CNTB|CNTH|CNTW|CNTD <Xd>, #<imm>   ==>   (predicate-constrained count) x imm
```

The predicate constraint is one of `VL1..VL256`, `POW2`, `MUL3`, `MUL4`, `ALL`, and the **braces-free
`#imm`-only spelling silently picks the one-element constraint**. That is why `cntb`, `cnth`, `cntw`
and `cntd` with `#1` all return **1**, regardless of element size, and why GNU `as` disassembles
`cntd x0, #0` as `cntd x0, pow2`. The explicit `cntd x0, all, #1` does not assemble in LLVM
("invalid operand"). Never derive a stride or a count from these.

### The rule that comes out of those two traps

Derive loop geometry from the hardware, one of these two ways — both measured, both VL-agnostic
because neither hardcodes a width:

```asm
ptrue p0.d ; cntp x9, p0, p0.d ; lsl x10, x9, #3   // 2 lanes / 16 bytes at VL=128; 4 / 32 at VL=256
rdvl x10, #1 ; lsr x9, x10, #3                      // bytes first, then .d lanes — same numbers
```

Note the *shape* of the failure these rules prevent, because it is why they are written down: a
"vector-length agnostic" loop built on `rdvl #0` is **silently wrong rather than a compile error**.
Concretely, the first kernel written here ran 90 minutes at 99.9% CPU before anyone killed it; the
only reason it became a visible failure instead of a mystery is that it was compared against a scalar
reference at every length. Hence the project's rule: **every kernel is checked against a scalar
reference for every length**, mirroring the existing house pattern in
`roaring/src/bitmap/store/array_store/vector.rs` (a `dispatch!` over a `Level`, `#[simd]` kernels,
and proptests that say the vector path and the scalar path agree). A per-length
`0..300`-style comparison is cheap and it is the thing that catches a bad stride.

### `match` / `nmatch` are byte and halfword only

```asm
match  p0.h, p1/z, z0.h, z1.h      // assembles
nmatch p0.h, p1/z, z0.h, z1.h      // assembles
match  p0.s, p1/z, z0.s, z1.s      // does not exist; same for .d
```

Worth knowing why `.h` is the useful one: **`MATCH` is 128-bit segment based** — each active lane of
`Zn` is compared only against the `Zm` lanes in its own 128-bit segment. For `.h` at VL=128 that is
exactly the 8 lanes of one vector, which is what makes
`match p0.h, p1/z, z0.h, z1.h` the honest equivalent of x86 `PCMPISTRM` for a `matrix_cmp_u16`-style
membership test (arm64 has no `PCMPISTRM`), and it is why the same code stays correct at VL=256
without extra masking. Correctness at VL=256 is `TODO(verify)` — the Spark's cores are fixed at
VL=128 and `PR_SVE_SET_VL` clamps, so VL=256 coverage has to come from a VL=256 machine.

### Predicates carry an element width, and LLVM checks it

A predicate register has an element width, and LLVM validates it against the instruction. So a
self-contained candidate must `ptrue` its predicate **at the width the instruction expects** before
using it; a predicate `ptrue`'d at the wrong width is rejected even when the mnemonic and operand
order are right.

### Two spellings that are not aliases

Braces-free load spellings are distinct instructions, not variants: `ld1h z0.h, p1/z, [x1]` is the
*contiguous* load (inactive lanes come out zero) while `ld1rh z0.h, p1/z, [x1]` is load-and-**broadcast**.
The `ld1r*` family is therefore the gather side, not a load.

### Braces in `asm!` templates

Double braces only where they are literal template text. Register lists that the assembler needs
braces for (`tbl z0.s, { z1.s }, z2.s`, `ld2`) take them **doubled** inside an `asm!` template and
single when the same text goes through GNU `as`.

### Runtime detection

```rust
static SVE2: LazyLock<bool> = LazyLock::new(|| std::arch::is_aarch64_feature_detected!("sve2"));
```

This works on stable and is cheap. Under `no_std`, fall back to the compile-time promise
`cfg!(target_feature = "sve2")`. **Do not add a libc dependency to read `getauxval`.**
`is_aarch64_feature_detected!` accepts only a fixed list of strings: `sve2` works, and `sve` and
`neon` are not among the accepted names — which is fine, since `sve2` is the only gate this project
has. `#[target_feature(enable = "sve2")]` + `asm!` code must be reachable *only* through that check,
never executed on a CPU that lacks the feature, and the whole thing `#[cfg(target_arch = "aarch64")]`
gated.

## 4. How to measure, honestly

The benchmark rig is deliberately **not in this repository** — keeping scaffolding out of git is an
owner's rule, so the rig lives outside the tree and on the bench machine. What follows is the method,
which is the part that transfers.

### The rules

- **Kernel decisions come from container-scale micro-benches, not from millisecond-scale
  real-dataset benches.** This is the most important line in this section. The dataset benches are
  ms-scale and their run-to-run spread at this sample count is large enough to invent a win or hide
  one (see the numbers under "Repeat" below). So dataset benches can *confirm* a win; they cannot
  *decide* one. Decide on micro-benches at container scale, then confirm on the datasets.
- **Repeat.** Reproduce any table you intend to act on twice, and treat anything inside about ±10% as
  noise until you do. In the one reference table we have, 28 of 128 benchmark ids came out *slower*
  under `native` (`pairwise_xor/assign_ref` 1.283, `pairwise_or/assign_own` 1.251,
  `pairwise_disjoint/is_disjoint` 1.228) while sibling forms of the same group won — and those are
  exactly the ms-scale dataset benchmarks the rule above is about.
- **Pin to the big cores**, and use the `performance` governor. On the Spark that is the Cortex-X925
  cluster: `taskset -c 5-9,15-19`. A result taken across a 3.9 GHz and a 2.8 GHz cluster is not a
  number.
- **Say which kind of measurement you made.** A result transfers to a Graviton only if it came from
  *fewer instructions per set bit*. If it came from this box's LPDDR5x bandwidth, say so and treat it
  as a Spark-only result. This is the precise limit on "the Spark is a Graviton proxy".
- **Never use CI timings as numbers.** CI is correctness coverage (see section 1), nothing else.
- Serialise benchmark jobs machine-wide (a `flock` on a single lock) rather than letting them overlap,
  and let the rig's load guard refuse a run on a busy box — here it refuses above load 6, and there is
  an override (`RIG_NO_GUARD`). Do not use the override for a number you intend to publish, and quote
  the `load=` line the guard printed alongside any table you publish.

### criterion 0.8 traps

- **The bench binary must get `--bench`.** Going through `cargo bench` does this; invoking the
  compiled bench binary directly does not, and criterion 0.8 then silently runs in *test mode* — it
  prints only `Testing x` / `Success`, measures nothing, writes no results, and exits green. The
  symptom is "0 estimates" from a run that looked successful.
- **`--save-baseline` conflicts with `--baseline`** in 0.8, and `--save-baseline <name>` is what
  actually persists `new/{sample,estimates}.json`. So save each variant under its own name and compute
  the ratio table by reading two result trees, rather than asking criterion to diff them.
- **Set `CRITERION_HOME` explicitly.** The fallback location under the cargo target directory is
  unreliable — `cargo metadata`'s target dir wins over it — so never guess the path.
- **One positional filter per invocation**, and it is a substring, not a regex. Several filters mean
  several runs; loop them, ideally under one lock.
- `--sample-size` must be at least 10.
- **Trust `estimates.json`, not the console.** The time lines are TTY-overwrite output and disappear
  when piped.
- The full suite is ~504 benchmarks; a sweep is roughly 40 minutes at 5 s per measurement. Triage with
  a filter. `census-income` reaches 126 ids across every group; `select`, `rank`, `insert_range` and
  `contains` are the cheap non-dataset ones. The dataset benches need the real-roaring-datasets
  archives; `ROARINGRS_BENCH_OFFLINE=true` reads them from `benchmarks/real-roaring-datasets/` instead
  of fetching them.
- `perf` may be unusable (on our box, `perf_event_paranoid=2` with no sudo). Use timings plus
  `rustc --emit=asm` and `objdump` for codegen checks rather than PMU counters.

### Reference table: the `generic` → `native` gap

`measured on the Spark` (big cores, 30 samples at 2 s per benchmark, 128 ids: `census-income` and
`census-income_srt` across every group, plus `insert_range` and `contains`), 2026-11-29. Ratio is
`native / generic`, so **below 1.0 means `native` is already faster**.

| benchmark | `native`/`generic` | reading |
|---|---|---|
| `rank/rank/census-income` | **0.61** | the largest auto-vectorisation gap in the crate: at `generic` the bitmap popcount reduce behind `rank` is not vectorised at all |
| `rank/rank/census-income_srt` | 0.61 | same path |
| `pairwise_xor/assign_own/census-income` | 0.72 | container ops are schedule-model sensitive |
| several `pairwise_or/*`, `pairwise_and/*`, `pairwise_sub/*` | 0.80–0.91 | some forms of each group |
| `pairwise_subset/is_subset/census-income` | 0.89 | array search path |
| `insert_range/pre_populated_100` | 0.90 | bulk insert |

**Read this for what it is: a gap analysis of today's code, not a claim about a finished
optimisation.** It says how much a portable restructuring could recover before any hand-written
instruction is written. It does not say a kernel exists that recovers it, and none of these numbers is
a speedup delivered.

The numbers still owed, so that nobody mistakes them for settled facts:

- `TODO(measure)` the `+sve2` column of this table (only `generic` and `native` have been run).
- `TODO(measure)` the container-scale micro-bench baseline that kernel decisions are supposed to come
  from — it does not exist yet, which is exactly what the first rule above is pointing at.
- `TODO(measure)` a reproduction of this table twice, per the repeatability rule above.
- `TODO(measure)` each candidate improvement: `MATCH`-based membership replacing the
  rotate/compare/or form of `matrix_cmp_u16`; predicated `st1h` compress-store replacing the
  swizzle-table NEON compress; vectorised popcount for bitmap cardinality/rank/select; unrolled and
  LLVM-friendly bitmap and/or/xor/and-not; SIMD array search replacing scalar `partition_point`.
- `TODO(measure)` on Graviton4/5 — same ISA tier and vector length, so the wins are *expected* to
  transfer if they are instruction-bound, but nothing has been measured there.
- `TODO(verify)` VL=256 correctness of the `MATCH`-based kernels.
