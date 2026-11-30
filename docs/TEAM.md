# Project roles

Internal team map for the arm64 optimisation work on this fork. **Internal only — this file
names Orca worktrees and agents and is not for upstream.** The upstream-facing notes live in
[ARM64.md](ARM64.md).

The reason this file exists is one sentence: **file ownership is the collision control.** Two
workers editing the same function is the failure this table prevents, so each file has exactly
one owner. If your change needs a call site in somebody else's file, you do not edit their file —
you hand the diff to `roaring-super`, who routes it to the owner.

## Role table

| Role | Agent type | Job | Owns |
|---|---|---|---|
| `roaring-super` | opencode2 (roaring-rs shared server) | Supervises and decides delivery order. Does not write product code (owner directive, 2026-11-29). Staffs workers through the box queue, routes cross-file diffs, rules on design questions, owns the benchmark rig. | `tmp/out/roaring-super/**` (state file, decision docs, runbook — all gitignored), worker briefs in `tmp/in/`, the bench rig in `tmp/rig/` and on the Spark under `~/Projects/roaring-rs` |
| `roaring-rs-kernels-sve` | opencode2 | Hand-written SVE2 `asm!` kernels K0–K4: the container-scale micro-bench baseline (`benchmarks/benches/container_scale.rs`), `MATCH`-based membership (the `matrix_cmp_u16` equivalent of x86 `PCMPISTRM`), the predicated-store compress for the array containers, vectorised popcount, and their supporting loops. | `roaring/src/bitmap/store/aarch64.rs` (new), `roaring/src/bitmap/store/array_store/vector.rs`, `benchmarks/benches/container_scale.rs` (new) |
| `roaring-rs-bitmap-ops` | opencode2 | Bitmap-container operations B0–B5: cardinality/rank/select popcount reduces, 1024×`u64` and/or/xor/and-not, loop shapes LLVM vectorises at `generic`, streaming accesses. | `roaring/src/bitmap/store/bitmap_store.rs`, `roaring/src/bitmap/store/bitmap_store/sve.rs` (new) |
| `roaring-rs-array-ops` | opencode2 | Array-container operations A1–A5: `contains`, `is_subset`, `intersect_with`, `select`, branchless SIMD search / SVE gather replacing scalar `partition_point`. | `roaring/src/bitmap/store/array_store/scalar.rs`, plus any new files it adds under `roaring/src/bitmap/store/array_store/` |
| `roaring-rs-git-keeper` | opencode2 | CI/CD, aarch64 CI job, mergeability of branches against `main`, commits and pushes outside PR branches, releases. Merges PRs that are marked ready and green. | `docs/COMMITTING.md` (the one file in `docs/` the doc-keeper does not own; it arrives on `ci/aarch64`, fork PR #1) |
| `roaring-rs-doc-keeper` | opencode2 | Keeps the documentation current as the work happens, including the measured-vs-expected labelling of every performance claim. | `README.md`, everything in `docs/` except `docs/COMMITTING.md` |

Branches as of 2026-11-29: `arm64/sve-kernels` (kernels-sve), `arm64/bitmap-ops`,
`arm64/array-ops`, `ci/aarch64` (git-keeper, fork PR #1 — the CI vehicle), `docs/arm64`
(doc-keeper). Each worker has its own Orca worktree under
`~/orca/workspaces/roaring-rs/roaring-rs-<role>`.

Orca terminal handles are ephemeral — they change whenever a worker is restarted — so they are
deliberately not listed here. Live handles are in the super's state file,
`tmp/out/roaring-super/state.md`.

Agent type is `opencode2` for every role, attached to roaring-rs' own opencode server. The super
uses Claude agents only where the owner names them for specific work.

## Ownership rules

- **One owner per file.** The table above is authoritative. A kernel that needs a hook in another
  worker's file arrives as a diff via the super.
- **Nobody owns the shared bench harness files.** `benchmarks/benches/lib.rs` and
  `benchmarks/benches/datasets/mod.rs` are read-only to all workers. A worker that wants a bench
  adds a **new** file `benchmarks/benches/<topic>.rs` plus its own `[[bench]]` lines in
  `benchmarks/Cargo.toml` — that one file is the only shared edit, keep it to your own lines.
- **Docs.** Only the doc-keeper edits `README.md` and `docs/`; only the git-keeper edits
  `docs/COMMITTING.md`. Everyone else sends doc changes to the doc-keeper by mail, or writes a
  draft to `tmp/out/<role>/` for it to merge. The README carries a short arm64/SVE2 section pointing at
  `docs/ARM64.md`; beyond that, no performance claim enters the README without a measured number
  behind it and the super's word.
- **No scaffolding in git, ever.** No bench scripts, rig files, dataset archives, scratch crates or
  working notes in commits. That material lives in `tmp/` and on the Spark. **Add files by explicit
  path — never `git add -A` or `git add .`** — because `tmp/` is excluded through the local
  `.git/info/exclude`, not through the committed `.gitignore`, so a wildcard add can commit a probe
  program. Putting `/tmp/` in the committed `.gitignore` is a repo-visible change to an upstream file
  and is the owner's call, not a worker's.
- **PRs.** Workers open their own *fork-internal* draft PRs against `kirmorozov/roaring-rs:main`
  and keep an eye on CI until green. Upstream (`RoaringBitmap/roaring-rs`) is the owner's to open
  — always, and no worktree here has an upstream remote, which is what makes an accidental upstream
  PR impossible. Nobody but the owner requests a reviewer. The git-keeper merges only PRs that are
  marked ready, green, and carry the super's written sign-off; it never merges a draft.
- **Branches pushed must be measured improvements**: correctness tests included, `clippy -D
  warnings` and `fmt --check` clean, before/after numbers in the commit body. An idea that does not
  measure as a win is reported, not pushed.
