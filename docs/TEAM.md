# Project roles

Internal team map for the arm64 optimisation work on this fork. **Internal only — this file
names Orca worktrees and agents and is not for upstream.** The upstream-facing notes live in
[ARM64.md](ARM64.md).

The reason this file exists is one sentence: **file ownership is the collision control.** Two
workers editing the same function is the failure this table prevents, so each file has exactly
one owner. If your change needs a call site in somebody else's file, you do not edit their file —
you hand the diff to `roaring-super`, who routes it to the owner.

The same discipline is why the fleet's other standing rule reads *a claim needs the command that
produced it*. Two of the three worst defects found on 2026-12-01 were checks that could not fail or
could not pass — an assertion no rig could ever satisfy, and a field that printed a containing repo's
HEAD as fact for any export nested inside a checkout. A check that cannot fail is not evidence, and
neither is a document whose citations resolve to nothing: so [ARM64.md](ARM64.md), which is written to
go upstream one day, cites only files tracked at `origin/main`, and what is not in the repo is described
instead of pointed at. This file is the exception by design — it is internal, and its `tmp/...` and
`~/orca/...` pointers are paths on the fleet's own box, not repo content.

## Role table

Roster as it exists on 2026-12-01. "Owns" is about the repository and the shared bench rig; paths under
`tmp/` are untracked working files, not commits. **Role names are `roaring-<role>`** (super's ruling,
2026-12-01, matching the `[project]-[role]` convention with project `roaring`). **Worktree directories
keep the names they have on disk**, several of which are spelled `roaring-rs-*`: renaming them would
invalidate paths pinned inside running campaigns. So the two are separate columns and are never blended —
`roaring-rs-git-keeper` is a correct *directory* and a wrong *role*; a worker titles its terminal with the
role name, not the directory name.

| Role | Worktree on disk | Agent type | Job | Owns |
|---|---|---|---|---|
| `roaring-super` | `improve-for-arm64` (main checkout) | opencode2 (roaring-rs shared server) | Supervises and decides delivery order. Does not write product code (owner directive, 2026-11-29). Staffs workers through the box queue, routes cross-file diffs, rules on design and measurement questions, owns the benchmark rig. | `tmp/out/roaring-super/**` (state file, decision docs, runbook — all untracked), worker briefs in `tmp/in/`, the bench rig in `tmp/rig/` and on the Spark under `~/Projects/roaring-rs`. Nothing in git. |
| `roaring-super-deputy` | `improve-for-arm64` (main checkout) | opencode2 | Stands in for the super while the super is unavailable (a usage limit, a crash, or the owner's word), and acts only while the super does not — there is never a second supervisor. Answers workers following the super's recorded rulings, unblocks queued work, re-binds the super's Orca run. Makes no git or GitHub writes, no local builds that compete with workers, and no owner-level decisions: those become open questions for the owner. | Nothing in git. While acting, its rulings go into `tmp/out/roaring-super/state.md`; at hand-back it writes `tmp/out/roaring-super/deputy-inflight.md`. Its own scripts live under `tmp/roaring-super-deputy-*` — it reads and uses the super's tooling, it never edits it. |
| `roaring-git-keeper` | `roaring-rs-git-keeper` | opencode2 | CI/CD — including the `aarch64` job in `.github/workflows/test.yml` — mergeability of branches against `main`, commits and pushes outside PR branches, CI/CD setup and releases. Merges PRs that are marked ready and green and carry the super's written sign-off; never merges a draft; never opens a PR against upstream (the owner's alone). | `.github/workflows/*` and `docs/COMMITTING.md` — the one file in `docs/` the doc-keeper does not own. Both are on `main` (fork PR #1, merged 2026-11-30). |
| `roaring-doc-keeper` | `roaring-rs-doc-keeper` | opencode2 | Keeps the documentation current as the work happens, including the measured-vs-expected labelling of every performance claim. A claim it cannot point at a log, a file or a rig run for is cut, not softened; a path it cites must be tracked at `origin/main`, or described instead. | `README.md`, everything in `docs/` except `docs/COMMITTING.md` |
| `roaring-worker-kernels-sve` | `roaring-worker-kernels-sve` | opencode2 | Hand-written SVE2 `asm!` kernels (K0–K4): `MATCH`-based membership (the `matrix_cmp_u16` equivalent of x86 `PCMPISTRM`), the predicated-store compress for the array containers, vectorised popcount, their supporting loops, and the container-scale micro-bench kernel decisions are supposed to come from. | `roaring/src/bitmap/store/aarch64.rs` (new), `roaring/src/bitmap/store/array_store/vector.rs`, `roaring/src/bitmap/store/array_store/visitor.rs`, its own `mod` lines in `roaring/src/bitmap/store/mod.rs`, its own `[[bench]]` lines in `benchmarks/Cargo.toml`, `benchmarks/benches/container_scale.rs` (new) |
| `roaring-bitmap-ops` | `roaring-rs-bitmap-ops`, `roaring-rs-bitmap-ops-pra` | opencode2 | Bitmap-container operations (B0–B5): cardinality/rank/select popcount reduces, the 1024×`u64` and/or/xor/and-not loops, `insert_range`/`remove_range` shapes LLVM vectorises at `generic`, streaming accesses. | `roaring/src/bitmap/store/bitmap_store.rs`, `roaring/src/bitmap/store/bitmap_store/sve.rs` (new), `benchmarks/benches/arm64_bitmap.rs` (new), `benchmarks/benches/range_edits.rs` (new), its own `[[bench]]` lines in `benchmarks/Cargo.toml` |
| `roaring-array-ops` | `roaring-rs-array-ops` | opencode2 | Array-container operations (A1–A5): `contains`, `is_subset`, `intersect_with`, `select`, branchless search and the SVE gather side, replacing scalar `partition_point`. | `roaring/src/bitmap/store/array_store/mod.rs`, `roaring/src/bitmap/store/array_store/scalar.rs`, `roaring/src/bitmap/store/array_store/search.rs` (new), `benchmarks/benches/arm64_array.rs` (new), `benchmarks/benches/arm64_gate.rs` (new), its own `[[bench]]` lines in `benchmarks/Cargo.toml` |

Two things the table cannot say, and a worker should not have to guess:

- **There is no reviewer role.** Nobody on this roster reviews a PR before the super sees it, and
  "send it to the reviewer" sends work into a void. A worker with an open PR tells the **super** as
  soon as it is open; the super routes it, and the git-keeper merges only what the super has signed
  off in writing.
- **A worker never guesses an Orca handle.** Handles are ephemeral and change whenever a terminal is
  restarted. If your brief does not name one, the address to use is **the super's terminal**, and the
  live ones are in `tmp/out/roaring-super/state.md` — never a handle you inferred from a name. Role
  names follow `[project]-[role]`, and a worker's terminal is titled that way with
  `orca terminal rename --terminal <handle> --title [project]-[role]` immediately after
  `worker-start`. Do not type `/rename` into a busy terminal: in an active opencode session it starts
  a second agent loop.

## Where each role runs

Orca worktrees under `~/orca/workspaces/roaring-rs/`, branches as of 2026-12-01. The **directory** is the
reliable way to find a checkout, and it is not always the role name: the git-keeper, doc-keeper, bitmap and
array workers' directories still carry the `roaring-rs-` prefix (see the ruling above). Branch and PR
columns are `git branch --show-current` in each worktree plus
`gh pr list --repo kirmorozov/roaring-rs --state all`:

| Worktree | Role | Branch | PR |
|---|---|---|---|
| `improve-for-arm64` (main checkout) | `roaring-super`, `roaring-super-deputy` | `kirmorozov/improve-for-arm64` (local only, not on `origin`); also holds the rig in `tmp/rig/` | — |
| `roaring-rs-git-keeper` | `roaring-git-keeper` | `ci/qemu-forced-fallback`, merged as #7; its `ci/*` work is #1 and #7 | #1, #7 (merged) |
| `roaring-rs-doc-keeper` | `roaring-doc-keeper` | `docs/arm64` | #2 (draft) |
| `roaring-worker-kernels-sve` | `roaring-worker-kernels-sve` | `arm64/sve-kernels` | #6 (draft) |
| — (no worktree has it checked out; the branch is on `origin`) | `roaring-worker-kernels-sve` | `bench/container-scale` | #8 (draft) |
| `roaring-rs-bitmap-ops-pra` (second worktree of one role) | `roaring-bitmap-ops` | `perf/remove-range-fold` | #9 (draft) |
| `roaring-rs-bitmap-ops` | `roaring-bitmap-ops` | `arm64/bitmap-ops` — **superseded**, no PR, do not revive without the super | — |
| `roaring-rs-array-ops` | `roaring-array-ops` | `arm64/array-ops` — **superseded**, no PR, do not revive without the super | — |

Only the branches with a PR in that table are live work. The two marked superseded are earlier snapshots of
the same workers' areas, and the super's ruling (2026-12-01) is that they are history, not queued work:
`arm64/bitmap-ops` predates #9 in time (its tip `78cd85e` is 2026-11-30, #9's `3b1746e` is 2026-12-01) and
its `bitmap_store/sve.rs` word-loop content belongs to the large-bitmap campaign, which the super holds for
the owner's word — no live branch, no measurement. `arm64/array-ops` (tip `f83b404`, 2026-12-01) predates
the array campaign's current branch, and no later `arm64/array-*` branch is on `origin` yet. A third such
branch, `wip/bitmap-ops-snapshot`, is exactly what its name says — a preservation snapshot of the bitmap
worker's tree taken at the super's order — and it is 12 commits behind `arm64/bitmap-ops`. Nobody should
read any of these three as work in progress, and no document should cite them as such.

Merged so far: #1 (`ci/aarch64`, the job plus `docs/COMMITTING.md`), #3 and #5 (both `docs/COMMITTING.md`
corrections), #7 (`ci/qemu-forced-fallback`, the qemu leg). #4, which would have added a `/tmp/` line to
`.gitignore`, was closed unmerged — see the owner ruling under *No scaffolding in git* below. Every PR in
this fork shows the same GitHub author, so the PR list cannot tell you which role opened one; the worktree
path and branch can, which is why the table above is keyed on them.

Of the three live worker branches — `arm64/sve-kernels` (#6), `bench/container-scale` (#8),
`perf/remove-range-fold` (#9) — two edit `benchmarks/Cargo.toml`, each staying inside its own `[[bench]]`
lines, and no two edit the same source file; the shared harness files (`benchmarks/benches/lib.rs`,
`benchmarks/benches/datasets/mod.rs`) are touched by none of them, which is that rule working as intended.
The `roaring/src/bitmap/store/bitmap_store.rs` overlap between the superseded `arm64/bitmap-ops` and live
`perf/remove-range-fold` is not a collision to sequence, because the superseded side is the held campaign,
not queued work. `git status` in a worktree showing `tmp/` is normal and is not a hint to stage it.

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
  behind it and the super's word. And a citation is only a citation if the reader can open it: the
  upstream-facing files (`README.md`, `docs/ARM64.md`) name paths tracked at `origin/main` and describe
  everything else — the out-of-tree rig, a draft branch, a local dataset archive — instead of pointing at
  it. This file may point at box paths, because its reader is an agent on this box.
- **No scaffolding in git, ever.** No bench scripts, rig files, dataset archives, scratch crates or
  working notes in commits. That material lives in `tmp/` and on the Spark. **Add files by explicit
  path — never `git add -A` or `git add .`** — because `tmp/` is not ignored by the repository at all:
  the committed `.gitignore` covers only `/target`, `/Cargo.lock` and `/proptest-regressions`. What
  keeps `tmp/` out of commits on this box is a local, unversioned line in `.git/info/exclude` — see
  `docs/COMMITTING.md`, which owns that story. **Owner ruling: there is no `/tmp/` line in the
  committed `.gitignore` and one does not get added** — `./tmp` and `./tmp/out` stay untracked and
  un-ignored on purpose, and control is by staging explicit paths and reading the diff.
- **PRs.** Workers open their own *fork-internal* draft PRs against `kirmorozov/roaring-rs:main`
  and keep an eye on CI until green (`gh pr checks --watch`, not a sleep loop). Upstream
  (`RoaringBitmap/roaring-rs`) is the owner's to open — always, and no worktree here has an upstream
  remote, which is what makes an accidental upstream PR impossible. Nobody but the owner requests a
  reviewer, and there is no reviewer role to route to in the first place: tell the super. The
  git-keeper merges only PRs that are marked ready, green, and carry the super's written sign-off; it
  never merges a draft, and nobody else runs `gh pr merge`.
- **Branches pushed must be measured improvements**: correctness tests included, `clippy -D
  warnings` and `fmt --check` clean, before/after numbers in the commit body. An idea that does not
  measure as a win is reported, not pushed.
