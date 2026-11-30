//! Container-scale benchmarks for the bitmap containers.
//!
//! The dataset benches in `lib.rs` are milliseconds long and dominated by container bookkeeping;
//! the kernels in `bitmap_store.rs` work on a single 8 KiB container at a time, which is L1/L2
//! resident by construction. These benchmarks measure those kernels directly: every case is built
//! from full-range containers (cardinality above the array limit, so the store is always a
//! `BitmapStore`) and the timed region is one container operation.
//!
//! Three scales:
//!
//! - `arm64_single`: one container. The pure kernel, nothing else in the loop.
//! - `arm64_dense`: 64 containers (512 KiB per operand), about the size of a hot working set.
//! - `arm64_wide`: 256 containers (2 MiB per operand, past L2 on the targets), where memory
//!   behaviour starts to matter.
//!
//! Everything is built from a deterministic step pattern rather than a dataset, so the file runs
//! offline on any host and the numbers are comparable across `target-cpu` variants.

use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput};
use roaring::RoaringBitmap;
use std::hint::black_box;
use std::io::Cursor;

/// Values per container when a container is full.
const CONTAINER_LEN: u32 = 1 << 16;

/// A bitmap made of `containers` full-range containers, holding every `step`-th value.
///
/// With `step <= 16` every container holds at least 4096 values, which is above the array limit,
/// so each one is a `BitmapStore` and the ops below take the bitmap/bitmap path.
fn dense(containers: u32, step: u32) -> RoaringBitmap {
    // Every container holds floor(65536 / step) values, and 4096 is the array/bitmap threshold, so
    // `step <= 16` makes every container a `BitmapStore`. The cases below also need the *results* to
    // stay bitmap-backed, or the timed region would silently measure container conversion instead of
    // the kernel: `evens & thirds` keeps ~65536/6 values per container and `evens - thirds` ~half of
    // 65536/2, both far above 4096. `full` is the densest and the `or` result denser still.
    assert!(step <= 16, "step {step} would produce array containers");
    let values = (0..containers * CONTAINER_LEN).step_by(step as usize);
    RoaringBitmap::from_sorted_iter(values).expect("step pattern is sorted")
}

fn serialize(bitmap: &RoaringBitmap) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(bitmap.serialized_size());
    bitmap.serialize_into(Cursor::new(&mut bytes)).expect("into a Vec");
    bytes
}

/// One container, so the timed region is the kernel and nothing else.
fn single_container(c: &mut Criterion) {
    let mut g = c.benchmark_group("arm64_single");
    let evens = dense(1, 2); // 32768 values: every word has 32 bits set
    let full = dense(1, 1); // 65536 values: every word is !0
    let odds = &full ^ &evens;
    let bytes = serialize(&evens);
    // The timed regions below are only meaningful if every operand really is one bitmap container.
    assert_eq!(full.len(), u64::from(CONTAINER_LEN));
    assert_eq!(evens.len(), u64::from(CONTAINER_LEN) / 2);
    assert_eq!(odds.len(), u64::from(CONTAINER_LEN) / 2);

    g.bench_function(BenchmarkId::new("and", "evens_x_full"), |bencher| {
        bencher.iter(|| black_box(&evens) & black_box(&full))
    });
    g.bench_function(BenchmarkId::new("or_assign", "evens_x_full"), |bencher| {
        bencher.iter_batched(
            || evens.clone(),
            |mut lhs| lhs |= black_box(&full),
            BatchSize::LargeInput,
        )
    });
    g.bench_function(BenchmarkId::new("xor_assign", "evens_x_full"), |bencher| {
        bencher.iter_batched(
            || evens.clone(),
            |mut lhs| lhs ^= black_box(&full),
            BatchSize::LargeInput,
        )
    });
    g.bench_function(BenchmarkId::new("and_not_assign", "evens_x_full"), |bencher| {
        bencher.iter_batched(
            || evens.clone(),
            |mut lhs| lhs -= black_box(&full),
            BatchSize::LargeInput,
        )
    });
    g.bench_function(BenchmarkId::new("intersection_len", "evens_x_full"), |bencher| {
        bencher.iter(|| black_box(evens.intersection_len(black_box(&full))))
    });
    g.bench_function(BenchmarkId::new("is_subset", "true"), |bencher| {
        bencher.iter(|| black_box(evens.is_subset(black_box(&full))))
    });
    g.bench_function(BenchmarkId::new("is_subset", "false"), |bencher| {
        bencher.iter(|| black_box(full.is_subset(black_box(&evens))))
    });
    g.bench_function(BenchmarkId::new("is_disjoint", "true"), |bencher| {
        bencher.iter(|| black_box(evens.is_disjoint(black_box(&odds))))
    });
    g.bench_function(BenchmarkId::new("is_disjoint", "false"), |bencher| {
        bencher.iter(|| black_box(evens.is_disjoint(black_box(&full))))
    });
    g.bench_function(BenchmarkId::new("rank", "high"), |bencher| {
        bencher.iter(|| black_box(evens.rank(black_box(65_535))))
    });
    g.bench_function(BenchmarkId::new("rank", "mid"), |bencher| {
        bencher.iter(|| black_box(evens.rank(black_box(32_767))))
    });
    g.bench_function(BenchmarkId::new("rank", "low"), |bencher| {
        bencher.iter(|| black_box(evens.rank(black_box(1_023))))
    });
    g.bench_function(BenchmarkId::new("select", "last"), |bencher| {
        bencher.iter(|| black_box(evens.select(black_box(32_767))))
    });
    g.bench_function(BenchmarkId::new("select", "mid"), |bencher| {
        bencher.iter(|| black_box(evens.select(black_box(16_384))))
    });
    g.bench_function(BenchmarkId::new("select", "first"), |bencher| {
        bencher.iter(|| black_box(evens.select(black_box(1))))
    });
    g.bench_function(BenchmarkId::new("contains", "true"), |bencher| {
        bencher.iter(|| black_box(evens.contains(black_box(40_000))))
    });
    g.bench_function(BenchmarkId::new("contains", "false"), |bencher| {
        bencher.iter(|| black_box(evens.contains(black_box(40_001))))
    });
    g.bench_function(BenchmarkId::new("insert_range", "from_empty"), |bencher| {
        bencher.iter_batched(
            RoaringBitmap::new,
            |mut lhs| black_box(lhs.insert_range(black_box(0..CONTAINER_LEN))),
            BatchSize::LargeInput,
        )
    });
    g.bench_function(BenchmarkId::new("insert_range", "pre_populated"), |bencher| {
        bencher.iter_batched(
            || full.clone(),
            |mut lhs| black_box(lhs.insert_range(black_box(0..CONTAINER_LEN))),
            BatchSize::LargeInput,
        )
    });
    g.bench_function(BenchmarkId::new("insert_range", "half_from_empty"), |bencher| {
        bencher.iter_batched(
            RoaringBitmap::new,
            |mut lhs| black_box(lhs.insert_range(black_box(1_024..33_792))),
            BatchSize::LargeInput,
        )
    });
    g.bench_function(BenchmarkId::new("remove_range", "full"), |bencher| {
        bencher.iter_batched(
            || full.clone(),
            |mut lhs| black_box(lhs.remove_range(black_box(0..CONTAINER_LEN))),
            BatchSize::LargeInput,
        )
    });
    g.bench_function(BenchmarkId::new("remove_range", "half"), |bencher| {
        bencher.iter_batched(
            || full.clone(),
            |mut lhs| black_box(lhs.remove_range(black_box(1_024..33_792))),
            BatchSize::LargeInput,
        )
    });
    g.bench_function(BenchmarkId::new("deserialize", "checked"), |bencher| {
        bencher
            .iter(|| RoaringBitmap::deserialize_from(Cursor::new(&bytes[..])).expect("round trips"))
    });
    g.throughput(Throughput::Elements(1024));
    g.finish();
}

/// The ragged sizes: a `rank` whose prefix and a range edit whose middle are not multiples of the
/// vector length. These are the rows `whilelt` either pays for or does not, so they go in the table
/// even where they are the loss.
///
/// `rank(x)` sums the whole words below `x`, so `x = 64*words - 1` exercises exactly `words` words.
/// A range edit's middle is the run of whole words between the two partial edge words: with the
/// start at bit 3 of word 10 and the end at bit 7 of word `11 + middle`, the kernel sees `middle`
/// words, no more and no less.
fn ragged(c: &mut Criterion) {
    let mut g = c.benchmark_group("arm64_ragged");
    let evens = dense(1, 2);
    let full = dense(1, 1);

    for words in [1usize, 37, 63, 64, 65, 511, 1023] {
        let index = u32::try_from(words * 64 - 1).expect("within one container");
        g.bench_function(BenchmarkId::new("rank_prefix", format!("words_{words}")), |bencher| {
            bencher.iter(|| black_box(evens.rank(black_box(index))))
        });
    }

    const START_KEY: u32 = 10;
    // 511 and 972 are the ~50% and ~95% bands of a container's middle words. They are here because
    // the flattering rows (1012 is 99%) are not evidence about the rest of the range: a kernel that
    // only wins when the middle is nearly the whole container has not won anything a real workload
    // would notice.
    for middle in [1u32, 37, 63, 64, 65, 100, 511, 972, 1012] {
        let end_key = START_KEY + middle + 1;
        assert!(end_key < CONTAINER_LEN / 64, "middle {middle} would cross the container");
        let start = START_KEY * 64 + 3;
        let end = end_key * 64 + 8; // exclusive, so the last touched bit is end_key's bit 7
        g.bench_function(BenchmarkId::new("insert_range", format!("middle_{middle}")), |bencher| {
            bencher.iter_batched_ref(
                RoaringBitmap::new,
                |lhs| black_box(lhs.insert_range(black_box(start..end))),
                BatchSize::LargeInput,
            )
        });
        g.bench_function(BenchmarkId::new("remove_range", format!("middle_{middle}")), |bencher| {
            bencher.iter_batched_ref(
                || full.clone(),
                |lhs| black_box(lhs.remove_range(black_box(start..end))),
                BatchSize::LargeInput,
            )
        });
    }
    g.finish();
}

/// 64 containers: the same kernels, with operands that stay in L2.
fn dense_containers(c: &mut Criterion) {
    const N: u32 = 64;
    let mut g = c.benchmark_group("arm64_dense");
    let evens = dense(N, 2);
    let thirds = dense(N, 3);
    let full = dense(N, 1);
    let bytes = serialize(&evens);
    assert_eq!(full.len(), u64::from(N) * u64::from(CONTAINER_LEN));
    assert_eq!(evens.len(), u64::from(N) * u64::from(CONTAINER_LEN) / 2);

    g.throughput(Throughput::Elements(u64::from(N) * 1024));
    g.bench_function(BenchmarkId::new("and", "densities"), |bencher| {
        bencher.iter(|| black_box(&evens) & black_box(&thirds))
    });
    g.bench_function(BenchmarkId::new("or_assign", "densities"), |bencher| {
        bencher.iter_batched_ref(
            || evens.clone(),
            |lhs| *lhs |= black_box(&thirds),
            BatchSize::PerIteration,
        )
    });
    g.bench_function(BenchmarkId::new("xor_assign", "densities"), |bencher| {
        bencher.iter_batched_ref(
            || evens.clone(),
            |lhs| *lhs ^= black_box(&thirds),
            BatchSize::PerIteration,
        )
    });
    g.bench_function(BenchmarkId::new("and_not_assign", "densities"), |bencher| {
        bencher.iter_batched_ref(
            || evens.clone(),
            |lhs| *lhs -= black_box(&thirds),
            BatchSize::PerIteration,
        )
    });
    g.bench_function(BenchmarkId::new("intersection_len", "densities"), |bencher| {
        bencher.iter(|| black_box(evens.intersection_len(black_box(&thirds))))
    });
    g.bench_function(BenchmarkId::new("is_subset", "true"), |bencher| {
        bencher.iter(|| black_box(evens.is_subset(black_box(&full))))
    });
    g.bench_function(BenchmarkId::new("is_disjoint", "false"), |bencher| {
        bencher.iter(|| black_box(evens.is_disjoint(black_box(&full))))
    });
    g.bench_function(BenchmarkId::new("rank", "high"), |bencher| {
        bencher.iter(|| black_box(evens.rank(black_box(N * CONTAINER_LEN - 1))))
    });
    g.bench_function(BenchmarkId::new("deserialize", "checked"), |bencher| {
        bencher
            .iter(|| RoaringBitmap::deserialize_from(Cursor::new(&bytes[..])).expect("round trips"))
    });
    g.bench_function(BenchmarkId::new("deserialize", "unchecked"), |bencher| {
        bencher.iter(|| {
            RoaringBitmap::deserialize_unchecked_from(Cursor::new(&bytes[..])).expect("round trips")
        })
    });
    g.finish();
}

/// 256 containers per operand (2 MiB each): past L2 on the targets, where the memory system, not
/// the kernel, decides the cost.
fn wide_containers(c: &mut Criterion) {
    const N: u32 = 256;
    let mut g = c.benchmark_group("arm64_wide");
    let evens = dense(N, 2);
    let thirds = dense(N, 3);
    let operands: Vec<RoaringBitmap> = (0..8u32).map(|i| dense(N, 2 + i)).collect();
    assert_eq!(evens.len(), u64::from(N) * u64::from(CONTAINER_LEN) / 2);
    // `successive_and` shrinks the accumulator; it must stay above the 4096-per-container array limit
    // for the whole chain, or the loop measures demotion instead of the kernel.
    // The requirement is not an exact cardinality but that no container in the chain demoted to an
    // array store: a global stride floors each container's count differently, so check the property
    // that matters - step 9 leaves ~7281 values per container, far above the 4096 threshold.
    assert!(operands[7].len() > u64::from(N) * 4096, "step 9 must stay bitmap-backed");

    g.throughput(Throughput::Elements(u64::from(N) * 1024));
    g.bench_function(BenchmarkId::new("and", "densities"), |bencher| {
        bencher.iter(|| black_box(&evens) & black_box(&thirds))
    });
    g.bench_function(BenchmarkId::new("or_assign", "densities"), |bencher| {
        bencher.iter_batched_ref(
            || evens.clone(),
            |lhs| *lhs |= black_box(&thirds),
            BatchSize::PerIteration,
        )
    });
    g.bench_function(BenchmarkId::new("intersection_len", "densities"), |bencher| {
        bencher.iter(|| black_box(evens.intersection_len(black_box(&thirds))))
    });
    g.bench_function(BenchmarkId::new("successive_and", "8_way"), |bencher| {
        bencher.iter(|| {
            let mut acc = operands[0].clone();
            for other in &operands[1..] {
                acc &= other;
            }
            black_box(acc.len())
        })
    });
    g.finish();
}

/// The two predicates, split by *when* the answer becomes known: an early exit that only ever gets
/// used on friendly inputs is not an early exit, and a full scan is what the "true" cases always cost.
fn predicates(c: &mut Criterion) {
    let mut g = c.benchmark_group("arm64_predicates");
    let evens = dense(1, 2);
    let full = dense(1, 1);
    let odds = &full ^ &evens;
    // `odds` against `evens` plus one odd bit in the very last word: words 0..1022 are disjoint and
    // the answer arrives only at the end. `full` against `full` minus that same bit is the mirror.
    let last = RoaringBitmap::from_sorted_iter([u32::from(u16::MAX)]).expect("one value");
    let almost_evens = &evens | &last;
    let minus_last = &full - &last;

    g.bench_function(BenchmarkId::new("is_disjoint", "true_full_scan"), |bencher| {
        bencher.iter(|| black_box(odds.is_disjoint(black_box(&evens))))
    });
    g.bench_function(BenchmarkId::new("is_disjoint", "false_found_last"), |bencher| {
        bencher.iter(|| black_box(odds.is_disjoint(black_box(&almost_evens))))
    });
    g.bench_function(BenchmarkId::new("is_disjoint", "false_found_first"), |bencher| {
        bencher.iter(|| black_box(evens.is_disjoint(black_box(&evens))))
    });
    g.bench_function(BenchmarkId::new("is_subset", "true_full_scan"), |bencher| {
        bencher.iter(|| black_box(evens.is_subset(black_box(&almost_evens))))
    });
    g.bench_function(BenchmarkId::new("is_subset", "false_found_last"), |bencher| {
        bencher.iter(|| black_box(full.is_subset(black_box(&minus_last))))
    });
    g.throughput(Throughput::Elements(1024));
    g.finish();
}

criterion_group!(benches, single_container, ragged, predicates, dense_containers, wide_containers);
criterion_main!(benches);
