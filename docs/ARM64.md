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
  no `AT_HWCAP` bit-parsing. Section 3 covers why not libc `getauxval`.
- **Every kernel needs a NEON or scalar fallback**, so a machine without SVE2 keeps working. The
  fallback's bar is *correct*, not fast: it must never `SIGILL`. It gets no optimisation effort, and
  a NEON-vs-SVE comparison is not a decision gate for anything — `native` is (section 2).
- **SVE2 code must be vector-length agnostic.** Loop geometry comes from the hardware at run time —
  `cntp` against an all-true predicate, with `whilelt`-formed tails — never from a literal width and
  never from `rdvl #0` (see the trap below). This is a coding discipline, not a promise about other
  machines: it costs nothing at VL=128, and hardcoding a width is precisely what hung the first kernel
  written here. Caring about VL=128 licenses *tuning* for it, not hardcoding it. No VL=256 machine is
  an optimisation target, and nothing here has been run at VL=256.
- **At VL=128 an SVE vector is exactly as wide as a NEON vector, so width is never an argument for a
  kernel.** The win has to come from somewhere else: `whilelt` tails with no scalar remainder;
  SVE2-only instructions (`MATCH`, `CNT`, `COMPACT` — word and doubleword element sizes only, it is
  rejected for `.b`/`.h` — `LDFF1*`, `UADDV`, predicate-as-counter `INCP`/`DECP`); 32 vector
  registers, which makes multi-vector unrolling free; and per-lane predication instead of
  mask/blend/or. A kernel that cannot name which of those it is using should not be written — LLVM
  already gets the rest.
- **SVE2 correctness is covered by two independent SVE2 machines**: our Spark, and the aarch64 CI job
  added by this project, whose GitHub runner is a **Neoverse-N2, CPU part `0xd49`, at VL=128** — the
  job prints `SVE vector length = 16 bytes (128 bits)` and a `Flags` line carrying
  `sve … sve2 sveaes svebitperm svesha3 svesm4 … svei8mm svebf16 i8mm bf16`, which is the same ISA tier
  and vector length as the targets on a different microarchitecture. Two caveats on that, both from
  that one log read (job `aarch64 (SVE2, stable)` of run 46597966115, 2026-12-01). `svepmull` is
  **absent** on the runner — it is not in `Flags`, and the job's probe prints `AT_HWCAP2 = 0x73f7`,
  whose bit 3 (`SVEPMULL`) is clear — while the Spark has it, so a kernel that reaches for `svepmull`
  is not covered by CI and must not be the path a test happens to exercise. And the runner pool is
  GitHub's to change, not ours: **"must pass with no SVE at all" stays a design rule** even though
  today's runner has SVE2 — that is why the fallback bullet above is a rule and not a formality. The
  same job does now run the suite with SVE hidden from the guest under qemu (section 2), which
  narrows what review has to hold on its own; it is emulation on an SVE-capable runner, not a third
  machine. Either way that job is correctness coverage only; CI timings are never numbers (section 4).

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

### What CI actually builds, so nobody re-adds a leg that does nothing

Everything below describes `.github/workflows/test.yml` as it stands on `main` at `e1722e7`
(2026-11-30), and every quote is a job-log line from run 46597966115 (2026-12-01). This is the part of
the file that changes most often: re-read the workflow before repeating any of it, and if you quote
CI, say which state of it you read.

- The x86 jobs (`build`, `test`, `fuzz`) build with `RUSTFLAGS: "-C target-cpu=native -C opt-level=3"`
  and `miri` with `-C target-cpu=native`. The `aarch64` job does **not** build every leg with
  `native`: its job default is `-C target-cpu=generic -C opt-level=3`, and it runs the suite at three
  flag settings — that `generic` default, `-C target-cpu=native`, and
  `-C target-cpu=generic -C target-feature=+sve2` — because on the default leg it has to be the
  runtime dispatch, not the build flags, that picks a kernel. An earlier version of this file claimed
  CI "already builds every leg with `-C target-cpu=native`": that is the x86 jobs only, and the
  sentence is gone.
- On GitHub's arm64 pool, `native` is **not** the pool's default, so a `native` leg there is not a
  no-op and none was ever dropped. Every aarch64 run checked, 2026-11-29 through 2026-12-01, prints
  `rustc derives 35 target features from this runner's CPU`, with `target_feature="sve2"` among them,
  and the legs' own tier probes disagree in exactly the way two different builds must:
  `generic (job default flags): cfg!(target_feature = "sve2") = false` against
  `native leg: cfg!(target_feature = "sve2") = true`, both with
  `is_aarch64_feature_detected!("sve2") = true`. The "proven a no-op, so it was dropped" story came
  from a log line printed by a tier probe that ignored `RUSTFLAGS` — plain `rustc` does, and
  `f7329c2` fixed it — so that probe reported the job's default flags for all three legs and made
  `native` look identical to `generic`. It is the same failure as a check that cannot fail: it could
  only ever print one answer. The native leg has been in the job since the commit that added the job
  (`176e41c`) and is on `main` today.
- The job also carries the correctness case no machine in the fleet can produce: a step installs
  `qemu-user-static` and runs the default-feature release suite with SVE hidden from the guest, under
  the first `-cpu` spec whose own probe passes a guard requiring no SVE in either HWCAP register, the
  runtime detector itself false, `PR_SVE_GET_VL` negative, and NEON still present. Observed on the
  runner: qemu 8.2.2, `mechanism chosen by guard A from this runner's answers: -cpu cortex-a53`, and
  `forced-fallback suite: cpu=cortex-a53 binaries=37/37 tests=600 failed_binaries=0 no_result=0`. The
  guard's refusal direction fires too: `-cpu max,sve=off` clears the AT_HWCAP SVE bit and makes
  `prctl_sve_get_vl=-22`, but prints `AT_HWCAP2=0x180000477fff sve2_bit=1`, and the log says
  `guard A: REFUSE` — a dispatch reading that `AT_HWCAP2` bit would believe an SVE the kernel then
  refuses to enable, which is the `SIGILL` this leg exists to catch. Scope, from the step's own
  comment: stable, default features, the job's generic flags — not the `--no-default-features` half,
  not debug, not the benchmarks crate. It is emulation on an SVE-capable runner, so it strengthens the
  fallback's evidence without ever running on a core that lacks SVE.
- Counts quoted from CI are **jobs, not tests**: a green PR run against today's `main` shows 16 checks,
  which are 16 jobs (4 × `build`, 8 × `test`, 2 × `aarch64`, plus `miri` and `fuzz`). For a denominator
  to compare them against: the default-feature release suite is the `binaries=37/37 tests=600` above —
  600 tests sit behind a single one of those 16 numbers. And CI timings are never numbers at all
  (section 4).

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

Every spelling this project has touched falls into one of three buckets, and the second bucket is
where the hours go:

| bucket | meaning | examples |
|---|---|---|
| **assembles** | usable as written | `cnt z0.d, p0/m, z0.d`, `cntp`, `uaddv` + `fmov`, `match`/`nmatch` on `.h`, `ldff1d`, `whilelt`, `incp`/`decp`, `compact` on `.d` |
| **assembles, but does not mean what it looks like** | the danger zone: it passes the assembler, passes review, and is wrong at run time | predicated `st1h` does not compact; `rdvl <Xd>, #<imm>` multiplies; `CNT*.T <Xd>, #<imm>` is a predicate-constrained count |
| **rejected** | will not assemble in LLVM, `as`, or both | `addv`, `uaddlv`, `pmov`, `smov`, `COMPACT` for `.b`/`.h`, the predicate-domain forms of `pfalse`/`orr`/`not`, and **`ptest`** — every probe of it fails with *invalid predicate register*, in `asm!` with and without `-C target-feature=+sve2`, and in GNU `as` |

The middle row is the one to internalise: `addv` failing loudly is a five-minute annoyance, `st1h`
succeeding quietly is the afternoon. When you pick an instruction, check which row it is in before you
build on it, and never promote something from the middle row to the first on the strength of it
assembling. `ptest` earned its place in the third row by having been in the first one: it fails every
probe in the spelling matrix this section was built from, on all three of `asm!` without flags, `asm!`
with `-C target-feature=+sve2`, and GNU `as`. What the fleet uses instead of a `ptest`-style early
exit is `cmpne p2.d, p1/z, z0.d, #0` plus `b.none` — which is **not** in that matrix, so assemble it
yourself before you build on it rather than taking this sentence as its proof.

### Intrinsics and the named `z`/`p` register types are unstable

`core::arch::aarch64`'s SVE intrinsics and the named SVE register types (`z0`, `p0`) are unstable
behind `#![feature(stdarch_aarch64_sve)]`. Therefore **a Z or P register cannot be an `asm!`
operand.** Do not make the crate depend on nightly to get around this.

The consequence shapes every kernel: each one is **a single self-contained `asm!` block that contains
its own loop**, with only GPR and memory operands crossing the boundary — data in through `ld1d`-style
loads inside the block, results out through a predicated store inside the block (`st1h`/`st1d`; see the
store caveat below before reading that as a compress) or through `uaddv` + `fmov`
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

### `match` / `nmatch`: halfwords are measured, bytes are not

```asm
match  p0.h, p1/z, z0.h, z1.h      // assembles
nmatch p0.h, p1/z, z0.h, z1.h      // assembles
match  p0.b, p1/z, z0.b, z1.b      // the ISA's other form: never assembled in this project
match  p0.s, p1/z, z0.s, z1.s      // rejected, "invalid predicate register"; same for .d
```

Worth knowing why `.h` is the useful one: **`MATCH` is 128-bit segment based** — each active lane of
`Zn` is compared only against the `Zm` lanes in its own 128-bit segment. For `.h` at VL=128 that is
exactly the 8 lanes of one vector, which is what makes
`match p0.h, p1/z, z0.h, z1.h` the honest equivalent of x86 `PCMPISTRM` for a `matrix_cmp_u16`-style
membership test (arm64 has no `PCMPISTRM`). The segment rule is also why that code needs no extra
masking at a wider vector length — but no VL=256 machine is a target here and none has been run, so
treat VL=256 behaviour as unverified rather than as covered.

### Predicates carry an element width, and LLVM checks it

A predicate register has an element width, and LLVM validates it against the instruction. So a
self-contained candidate must `ptrue` its predicate **at the width the instruction expects** before
using it; a predicate `ptrue`'d at the wrong width is rejected even when the mnemonic and operand
order are right.

### Two spellings that are not aliases

Braces-free load spellings are distinct instructions, not variants: `ld1h z0.h, p1/z, [x1]` is the
*contiguous* load (inactive lanes come out zero) while `ld1rh z0.h, p1/z, [x1]` is load-and-**broadcast**.
The `ld1r*` family is therefore the gather side, not a load.

Stores carry the same class of trap, and one in particular bites here: **`st1h` is in the
"assembles, but does not mean what it looks like" row — it does not compact.** A predicated store is
not a compress-store for free, so any design that expects a masked vector to land dense in memory has
to prove that behaviour against the scalar reference rather than assume it from the mnemonic.

### Braces in `asm!` templates

Double braces only where they are literal template text. Register lists that the assembler needs
braces for (`tbl z0.s, { z1.s }, z2.s`, `ld2`) take them **doubled** inside an `asm!` template and
single when the same text goes through GNU `as`.

### Runtime detection

```rust
static SVE2: LazyLock<bool> = LazyLock::new(|| std::arch::is_aarch64_feature_detected!("sve2"));
```

This works on stable and is cheap. Under `no_std`, fall back to the compile-time promise
`cfg!(target_feature = "sve2")`. **Do not add a libc dependency to read `getauxval`** — the runtime
gate is this macro and nothing else. `#[target_feature(enable = "sve2")]` + `asm!` code must be
reachable *only* through that check, never executed on a CPU that lacks the feature, and the whole
thing `#[cfg(target_arch = "aarch64")]` gated.

**Which feature keys may be used — "compiles today" is not "may be relied upon".** A probe on rustc
1.99.1 for `aarch64-unknown-linux-musl` found four keys compile: `neon`, `sve`, `sve2` and `i8mm`.
That is an observation about one compiler version, not a permission. The rule is: **code may depend
on `sve2` only.** It is the only key the target platforms need, and CI's 1.90.0 leg — our MSRV —
builds only that one. An earlier note in this project claimed `sve` and `neon` were rejected keys;
that was wrong. The compile error behind it came from a `no_std` context, where `std::arch` does not
exist at all, not from a gated feature name — so a failure to compile `is_aarch64_feature_detected!`
is the first thing to attribute, before anyone concludes a key is unavailable.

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
  and let the rig's load guard refuse a run on a busy box. It refuses at a load **bar**, and the bar is
  the rig's own setting rather than a fact about the box: `RIG_MAX_LOAD`, 3.0 at the time of writing,
  with the reading taken after the run judged at bar + 1 (your own criterion thread is about 1.0 of
  `loadavg` here) and the worst reading taken *during* the run at 2× the bar, because that is the only
  one that can see a co-tenant that arrived mid-measurement. Those three bars come from this box's own
  history rather than from theory — the rig's records of what good and bad legs look like here: good
  legs land at `load=` 1.30-2.69 and bad ones at 4.6-6.9, the box idles near 2.4, and its usual co-tenant
  is somebody else's vLLM job, so the guard waits a burst out instead of stepping over it. Those numbers
  are quoted, not cited, and deliberately so: the rig is this fork's own out-of-tree harness, kept out of
  the repository on purpose so a performance PR can never become a debate about harness code (see the note
  at the top of this section), so there is no file here for a reader to open. Anyone repeating these bars
  should publish their own leg history rather than trust ours. Nobody lowers the bar to make a leg
  passable, and a bar tighter than the measuring thread's own cost kills good legs box-wide: a bar no
  measurement can satisfy is a refusal machine, not rigour.
  There is an override (`RIG_NO_GUARD=1`); it is for bring-up and a row measured under it is never
  quotable. Quote the stamp line the rig printed — `load=`/`load_pre=`/`peak=` and the boot id —
  alongside any table you publish.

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
  archives; `ROARINGRS_BENCH_OFFLINE=true` (read in `benchmarks/benches/datasets/mod.rs`) makes them come
  from a local `benchmarks/real-roaring-datasets/` instead of being fetched — that directory is untracked
  by design, it is the `/real-roaring-datasets` entry in `benchmarks/.gitignore`.
- `perf` may be unusable: on our bench box unprivileged PMU access is refused and there is no sudo to
  change it. Use timings plus `rustc --emit=asm` and `objdump` for codegen checks rather than chasing
  PMU counters.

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
  from. The bench file itself exists now — `benchmarks/benches/container_scale.rs`, on the draft branch
  `bench/container-scale` (fork PR #8) — but no table taken from it is published here, so the rule it
  exists to serve still has no measurement behind it. It is the kernels work's bench, with its own
  `[[bench]]` entry; do not add a competing one.
- `TODO(measure)` a reproduction of this table twice, per the repeatability rule above.
- `TODO(measure)` each candidate improvement: `MATCH`-based membership replacing the
  rotate/compare/or form of `matrix_cmp_u16`; a predicated-store compress for the array containers
  replacing the swizzle-table NEON compress (see the `st1h` caveat in section 3 before building on
  it); vectorised popcount for bitmap cardinality/rank/select; unrolled and LLVM-friendly bitmap
  and/or/xor/and-not; SIMD array search replacing scalar `partition_point`.
- `TODO(measure)` on Graviton4/5 — same ISA tier and vector length, so the wins are *expected* to
  transfer if they are instruction-bound, but nothing has been measured there.

`TODO(verify)`, not owed work: the `MATCH`-based kernels have never been run at VL=256. No VL=256
machine is a target and the Spark cannot be made one (`PR_SVE_SET_VL` clamps), so this is not a gate —
it is the first thing to check if a wider-VL part ever turns up.

**Who fills these in.** A `TODO(measure)` is filled by the worker who owns that kernel, from a rig run,
with the load line the rig printed attached — never by whoever is editing the document next. A number
without its `load=` line is not a number. The first item to land is a table from the container-scale
micro-bench the first rule above depends on; until one is published here, every kernel decision is
being taken without its measurement.
