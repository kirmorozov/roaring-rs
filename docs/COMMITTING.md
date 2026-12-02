# Committing

How a change gets from a worktree to `main` in this repo. Not general git advice: the rules below
are the ones that keep five agents working on one crate without stepping on each other.

This file belongs to `roaring-git-keeper`. Anyone else who wants a rule changed sends it by
mail or drops a draft in `tmp/out/<their-agent>/`; they do not edit it.

## Remotes and who merges what

- `origin` is the fork `kirmorozov/roaring-rs`. There is **no upstream remote**, on purpose.
- **No agent opens a pull request against `RoaringBitmap/roaring-rs`.** Only the owner does that. We
  push branches to `origin` and open pull requests only inside the fork (`<prefix>/<topic>` -> `main`).
- Below the owner, the fork's `main` is where accepted work lands. The owner's rule is *"open up PRs
  to my fork with numbers"*: a branch whose CI is green, whose evidence is in the PR body and which
  the coordinator has signed off in writing **gets merged by the git-keeper** - see "Merging". It does
  not wait for the owner per PR.
- `main` still tracks upstream too: the owner's merges from `RoaringBitmap/roaring-rs` land on it and
  nothing here changes that. Rebasing onto `main` therefore means onto upstream plus whatever has been
  accepted so far.

## Branch naming

| Branch | Owner | Contains |
| --- | --- | --- |
| `arm64/<topic>` | one code author | arch-gated optimisation work, e.g. `arm64/sve-kernels`, `arm64/bitmap-ops`, `arm64/array-ops` |
| `bench/<topic>` | one code author | the new-file benchmark the exception in "What never enters git" allows, e.g. `bench/container-scale` |
| `docs/<topic>` | `roaring-doc-keeper` | `README.md` and `docs/` |
| `ci/<topic>` | `roaring-git-keeper` | `.github/workflows/*` and this file |
| `main` | the owner, plus accepted work | upstream plus what has been merged under "Merging" below |

Roles are named `roaring-<role>`. `roaring-rs-*` is a **worktree directory** name, correct on disk and
wrong in prose: `roaring-rs-git-keeper` is a real directory and not a role. `docs/TEAM.md` carries the
"Worktree on disk" column that keeps the two apart.

Name a branch after the work, not the person. One author per branch: the author creates it, rebases
it onto `main`, pushes it and opens and updates its own pull request (`gh pr create --draft`).
Nobody else pushes to it, and nobody force-pushes or rewrites a branch they do not own.

## What never enters git

Scaffolding stays out of every commit, on every branch:

- bench drivers, rig scripts, helper or dispatch scripts, probe programs;
- dataset archives, criterion output, `*.json` result trees, logs, screenshots;
- scratch crates, work-in-progress patches, notes and decision docs.

All of that lives in `tmp/` in a worktree, or on the Spark under `~/Projects/roaring-rs`. If a file
only exists to make somebody's measurement run, it is not a commit candidate. The one exception is a
benchmark a reviewer can run: it goes in a **new** file `benchmarks/benches/<topic>.rs` plus that
topic's own `[[bench]]` entry in `benchmarks/Cargo.toml`, never by editing
`benchmarks/benches/lib.rs` or `benchmarks/benches/datasets/mod.rs` - those are shared and cause
conflicts.

One warning while committing that: **do not stage with `git add -A` or `git add .`, stage file names.**
`tmp/` is not in the repo's `.gitignore`, which only covers `/target`, `/Cargo.lock` and
`/proptest-regressions` — nothing in the repository keeps rig scripts, probe programs and criterion
leftovers out of a commit. What does hide it on this box is a line in a file that is not versioned:
line 7 (`/tmp/`) of `/home/dev/Projects/rust/roaring-rs/roaring-rs/.git/info/exclude`. Linked worktrees
share `$GIT_COMMON_DIR/info/exclude`, so every worktree of that clone inherits the line; on 2026-11-30
`git worktree list` shows all seven linked, and `git check-ignore -v tmp/probe` resolves to that line in
each of them. A clone made from the repository rather than from that directory has no such line, and
there `tmp/` is simply untracked: `git status` lists it and `git add -A` commits it.

The protection is therefore real but it is not the repository's, and it does not travel with a clone.
`git status` on its own cannot tell you which situation you are in, because "nothing to report" and
"nothing to see" look identical; `git check-ignore -v tmp/` can, because it prints the matching pattern
*and the file it came from*. No output means nothing is protecting you. The rule is the same in both
cases: stage file names.

A repo-level ignore rule for `tmp/` was proposed and refused by the owner: `tmp/` appearing in
`git status` is the alarm for the very thing being guarded against, and ignoring it would hide
scaffolding from the one place both keepers look before merging - the PR diff. Do not re-propose it.

## Before you commit

The author runs, from its own worktree, and gets them green locally first:

```sh
cargo fmt --all -- --check
cargo clippy -p roaring --all-targets -- -D warnings
cargo clippy -p roaring --all-targets --no-default-features -- -D warnings
cargo test -p roaring
cargo test -p roaring --no-default-features
cargo check -p roaring --no-default-features   # the no_std path, for shared signature changes
```

On this box every build goes through the queue's cargo shim (first on `PATH`). Never prepend
`~/.cargo/bin` to `PATH` in front of `cargo`: that skips the memory gate and can OOM the box.

Then push, open the draft PR, and watch CI (`gh pr checks --watch`) until it is green. CI is
`x86_64` (stable/beta/nightly/1.90, `serde` and `no_std`, miri, fuzz) plus a native `aarch64` job on
GitHub's ARM runners - the arm64 job runs the suite at `-C target-cpu=generic`, at `native` and at an
explicit `+sve2`, and prints the runner's `AT_HWCAP`/`AT_HWCAP2` and SVE vector length first, so the
log says which kernel tier it actually covered. Arm64-specific code must be additive and
`#[cfg(target_arch = "aarch64")]`-gated: x86, the scalar path and `no_std` never break. Any
`#[target_feature]` / `asm!` kernel is reachable only through a runtime check and is never executed
on a CPU that lacks the feature. CI says nothing about speed - its timings come from shared runners,
so the only numbers that count are the Spark rig's.

Keep the PR a **draft** while it is being worked on, and do not request a reviewer: only the owner
requests reviewers. Marking a PR ready for review comes from its **author**, and only once CI is green,
the evidence the next section lists is in the body, and the coordinator has signed off on it in
writing. The git-keeper never marks your PR ready and never merges a draft.

## A measured performance commit says how it was measured

A commit that claims a speedup is not a commit until its message body carries the numbers, and the
**pull request body carries the same evidence above the code** - the owner's acceptance criterion is
"open up PRs to my fork with numbers", so a reviewer should never have to ask how it was measured. The
body must contain:

1. **What changed**, in one or two sentences, and which kernels or call sites it touches.
2. **The before/after table**: one row per benchmark id, with the `baseline`, `native` and `sve2`
   point estimates and the ratio you are claiming (ratio < 1 is faster). Take it from the rig
   (`rig.sh build` per variant, `rig.sh run`, `rig.sh compare`).
3. **The criterion filters** that produced the table, exactly as passed, e.g.
   `rank/rank/census-income select insert_range` - a table without its filters cannot be repeated,
   and 504 ids is a 40-minute sweep nobody re-runs on a hunch.
4. **The variant flags** on both sides, e.g. `baseline = -C target-cpu=generic` vs
   `sve2 = -C target-cpu=generic -C target-feature=+sve2`, plus sample count and measurement time
   (`RIG_SAMPLES`, `RIG_MEASURE`) if they were not the defaults.
5. **The `load=` line the rig's guard printed**, and that the run was not `RIG_NO_GUARD=1`. A number
   taken while the model server was loaded is not a number; a whole evening of them once was noise.
6. **That the table was reproduced twice**, with the sample count and repetitions. A single 1.10x on
   this box is noise until it appears twice; anything inside about ±10% on a dataset-scale benchmark
   is noise, full stop.
7. **The correctness lines**: `cargo test -p roaring --release` on the Spark as
   `N passed; 0 failed`, plus the `cargo clippy -p roaring --all-targets -- -D warnings` and
   `cargo fmt --check` results.
8. **Where the win should transfer**: one sentence naming the targets it is expected to reach and
   why. Fewer instructions per set bit transfers to Graviton4/5; something that only wins because
   this box streams LPDDR5x differently does not - say so plainly rather than let someone discover
   it on a cluster.
9. **What did not pay off.** Negative results are part of the measurement, and a row that got slower
   is the honest way to show a kernel is a trade and not a free win.

Baseline means the `baseline` variant **of the same worktree, re-measured after the rebase** - not
a number from a branch that has since moved. A shape like this:

```
baseline: -C target-cpu=generic    native: -C target-cpu=native    sve2: -C target-cpu=generic -C target-feature=+sve2
filters: rank/rank/census-income insert_range/pre_populated_100    (RIG_SAMPLES=100, 20s, load=1.4, no RIG_NO_GUARD)
reproduced twice; cargo test -p roaring --release: 1338 passed; 0 failed; clippy and fmt clean

benchmark                              baseline      native       sve2    ratio
rank/rank/census-income                  1.20 ms     0.73 ms     0.61 ms    0.51x
insert_range/pre_populated_100          18.40 us     16.50 us     9.10 us    0.49x
```

If the measurement does not show a win on the Spark, **do not push it** - report it instead. A
branch the owner has to benchmark themselves to find out whether it is worth merging has cost more
than it saved. Work that is not a performance claim - CI, docs, a refactor - carries no table; what it
carries instead is what it proves.

## Merging

Work lands on the fork's `main` when **all three** of these are true. They are the whole rule; a PR
that meets them gets merged, and one that does not is not a maybe.

1. **CI is green on the current head of the branch** - not on an older commit that has since been
   followed by a push.
2. **The evidence is in the pull request body**, above the code: for performance work, everything the
   section above lists (the table, the filters, the variant flags, the `load=` line, the reproduction,
   the correctness lines, where the win should transfer, what did not pay off). For work that makes no
   performance claim, what it proves instead. The owner reads the body before the diff.
3. **The coordinator has signed that PR off, in writing** - an Orca message naming the PR. No sign-off,
   no merge, however green it is.

Then, and only then:

- The **author** marks the PR ready (`gh pr ready`). Never the git-keeper, and never on your own
  initiative ahead of the sign-off. Only the owner ever requests a reviewer.
- The git-keeper merges ready, green, signed-off PRs into the fork's `main`, and merges nothing else.
  It does not merge drafts, does not merge on its own initiative, does not merge an `arm64/*` branch
  it decided was good enough, and does not resolve a conflict by choosing one side.
- The merge is clean, or the conflict is the simple both-sides-additions kind: both sides appended
  entries to the same list, enum, match arm, `[[bench]]` section or import block, or edited
  neighbouring lines, with neither side changing what the other wrote. The git-keeper resolves
  those, keeps both sides exactly as written, runs the project checks, pushes to the PR branch and
  tells the author.
- **Merge with a merge commit: never squash, never rebase-merge.** The three conditions above are
  evidence about *the branch as it was pushed* - CI ran on `headRefOid` and the body's table was
  measured on that commit. Squash and rebase-merge both write a fresh SHA that CI never ran, so the
  commit that lands on `main` is one nobody tested, and the merge-commit body this section closes with
  has nowhere to live. Squashing also collapses an author's separate measured commits into one, which
  makes "which commit produced this number" unanswerable afterwards.
- **Prove "clean" with a real three-way merge, not with an API field.** `mergeable` and
  `mergeStateStatus` from `gh pr view --json mergeable,mergeStateStatus` are GitHub's cached verdict,
  and a branch that is a strict descendant of `main` merges by fast-forward, so it reads CLEAN whatever
  it contains. Run the merge without touching a worktree:

  ```sh
  git merge-tree --write-tree --no-messages origin/main origin/<branch>; echo $?   # 0 clean, 1 conflict
  ```

  It has been watched failing, on branches that are in this repo, so the control is reproducible and
  not an assertion:

  ```sh
  git merge-tree --write-tree --no-messages origin/main origin/bench/container-scale; echo $?                 # 0, a real merge: 8 behind / 2 ahead
  git merge-tree --write-tree --no-messages origin/docs/arm64 origin/bench/container-scale; echo $?           # 0, two candidates queued together
  git merge-tree --write-tree --no-messages origin/perf/remove-range-fold origin/arm64/bitmap-ops; echo $?    # 1, both edit bitmap_store.rs
  ```

  The third line is the one that pays. Those two branches both edit
  `roaring/src/bitmap/store/bitmap_store.rs`, and the command returns `1` with the conflicted stages
  listed. A prescribed check whose failure mode nobody has demonstrated is the failure mode this repo
  keeps hitting, so the check ships with its control attached.

  If `git merge-base` says `main` is the branch point, report *"ahead of main, nothing behind -
  fast-forward"* and not *"no conflicts"*, which is a claim about a merge that never happened. When two
  PRs are queued to land together, run the merge that does exist: candidate against candidate, the
  second line above.

Everything else - the same lines changed differently, logic or tests that would have to change,
vendored or copied files, or any doubt at all - goes back to the author to update the branch.

A merge commit body says what the merge proved. For arm64 work that means the runner identity from the
CI log - the CPU, its `CPU part`, the SVE vector length, and any feature the bench box has and the
runner does not, because that asymmetry is how a kernel quietly stops being covered.
