# Committing

How a change gets from a worktree to `main` in this repo. Not general git advice: the rules below
are the ones that keep five agents working on one crate without stepping on each other.

This file belongs to `roaring-rs-git-keeper`. Anyone else who wants a rule changed sends it by
mail or drops a draft in `tmp/out/<their-agent>/`; they do not edit it.

## Remotes and who merges what

- `origin` is the fork `kirmorozov/roaring-rs`. There is **no upstream remote**, on purpose.
- **No agent opens a pull request against `RoaringBitmap/roaring-rs`.** The owner does. We push
  branches to `origin` and open pull requests only inside the fork (`<prefix>/<topic>` -> `main`).
- `main` tracks upstream. Nothing lands there without the owner's decision. The git-keeper keeps
  branches green and mergeable onto it; it does not merge `arm64/*` branches itself.

## Branch naming

| Branch | Owner | Contains |
| --- | --- | --- |
| `arm64/<topic>` | one code author | arch-gated optimisation work, e.g. `arm64/sve-kernels`, `arm64/bitmap-ops`, `arm64/array-ops` |
| `docs/<topic>` | `roaring-rs-doc-keeper` | `README.md` and `docs/` |
| `ci/<topic>` | `roaring-rs-git-keeper` | `.github/workflows/*` and this file |
| `main` | the owner | upstream plus whatever the owner has landed |

Name a branch after the work, not the person. One author per branch: the author creates it, rebases
it onto `main`, pushes it and opens and updates its own pull request (`gh pr create --draft`).
Nobody else pushes to it, and nobody force-pushes or rewrites a branch they do not own.

## What never enters git

Scaffolding stays out of every commit, on every branch:

- bench drivers, rig scripts, helper or dispatch scripts, probe programs;
- dataset archives, criterion output, `*.json` result trees, logs, screenshots;
- scratch crates, work-in-progress patches, notes and decision docs.

All of that lives in `tmp/` (gitignored) in a worktree, or on the Spark under
`~/Projects/roaring-rs`. If a file only exists to make somebody's measurement run, it is not a
commit candidate. The one exception is a benchmark a reviewer can run: it goes in a **new** file
`benchmarks/benches/<topic>.rs` plus that topic's own `[[bench]]` entry in
`benchmarks/Cargo.toml`, never by editing `benchmarks/benches/lib.rs` or
`benchmarks/benches/datasets/mod.rs` - those are shared and cause conflicts.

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
`x86_64` (stable/beta/nightly/1.90, `serde` and `no_std`, miri, fuzz) plus a native `aarch64` job -
see `.github/workflows/test.yml`. Arm64-specific code must be additive and
`#[cfg(target_arch = "aarch64")]`-gated: x86, the scalar path and `no_std` never break. Any
`#[target_feature]` / `asm!` kernel is reachable only through a runtime check and is never executed
on a CPU that lacks the feature.

When CI is green and review feedback is addressed, mark the PR ready (`gh pr ready`) and tell the
git-keeper.

## A measured performance commit says how it was measured

A commit that claims a speedup is not a commit until its message body carries the numbers. The body
must contain:

1. **What changed**, in one or two sentences, and which kernels or call sites it touches.
2. **The before/after table**: one row per benchmark id, with the baseline measurement, the variant
   measurement and the ratio (ratio < 1 is faster). Take it from the rig's `compare.py` output.
3. **The criterion filters** that produced the table, exactly as passed, e.g.
   `rank/rank/census-income select insert_range` - a table without its filters cannot be repeated,
   and 504 ids is a 40-minute sweep nobody re-runs on a hunch.
4. **The variant flags** on both sides, e.g. `baseline = -C target-cpu=generic` vs
   `sve2 = -C target-cpu=generic -C target-feature=+sve2`, plus sample count and measurement time
   (`RIG_SAMPLES`, `RIG_MEASURE`) if they were not the defaults.
5. **What did not pay off.** Negative results are part of the measurement, and a row that got
   slower is the honest way to show a kernel is a trade and not a free win. Anything inside about
   ±10% on a dataset-scale benchmark is noise until reproduced.

Baseline means the `baseline` variant **of the same worktree, re-measured after the rebase** - not
a number from a branch that has since moved. A shape like this:

```
baseline: -C target-cpu=generic    variant: -C target-cpu=generic -C target-feature=+sve2
filters: rank/rank/census-income insert_range/pre_populated_100    (RIG_SAMPLES=100, 20s)

benchmark                              baseline      variant    ratio
rank/rank/census-income                  1.20 ms     0.73 ms    0.61x
insert_range/pre_populated_100          18.40 us      9.10 us    0.49x
```

If the measurement does not show a win on the Spark, **do not push it** - report it instead. A
branch the owner has to benchmark themselves to find out whether it is worth merging has cost more
than it saved.

## Merging

The git-keeper merges a pull request when **both** are true:

- it is marked **ready for review** (not a draft) and its CI is **green**;
- the merge is clean, or the conflict is the simple both-sides-additions kind: both sides appended
  entries to the same list, enum, match arm, `[[bench]]` section or import block, or edited
  neighbouring lines, with neither side changing what the other wrote. The git-keeper resolves
  those, keeps both sides exactly as written, runs the project checks, pushes to the PR branch and
  tells the author.

Everything else - the same lines changed differently, logic or tests that would have to change,
vendored or copied files, or any doubt at all - goes back to the author to update the branch. The
git-keeper does not merge drafts, does not merge `arm64/*` into `main` on its own initiative, and
does not resolve a conflict by choosing one side.
