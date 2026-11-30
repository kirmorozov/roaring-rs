//! Range-edit benches for bitmap containers: `insert_range` and `remove_range` over a single
//! container, with the run of whole middle words varied independently of the edges.
//!
//! Why a separate file: these two operations are the ones whose cost is dominated by what happens to
//! the *middle* words - the partial edge words are a constant, and the middle is a run of whole
//! 64-bit words that gets counted and then overwritten. Whether that is one pass over memory or two
//! is the whole question, and it is answerable without any of the shared bench files.
//!
//! The lengths are chosen around a vector, not around a round number: 37 and 63 and 65 are the
//! ragged cases where a loop that assumes a multiple of the vector length would show up, and 1012 is
//! a near-full container. Each iteration starts from a fresh bitmap (`iter_batched_ref`), because a
//! `BitmapStore` is 8 KiB and keeping a batch of clones alive, as `BatchSize::SmallInput` does, makes
//! the timed region include allocator work.
//!
//! Run with:
//!
//! ```sh
//! cargo bench -p benchmarks --bench range_edits
//! ```

use criterion::{black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion};
use roaring::RoaringBitmap;

/// Values per container when a container is full.
const CONTAINER_LEN: u32 = 1 << 16;

/// First middle word of every edited range, so all the ids below share one edge shape.
const START_KEY: u32 = 10;

/// A bitmap holding every `step`-th value across `containers` containers. With `step <= 16` each
/// container holds at least 4096 values, so every one of them is a bitmap container and the ops take
/// the bitmap/bitmap path rather than converting stores.
fn dense(containers: u32, step: u32) -> RoaringBitmap {
    assert!(step <= 16, "step {step} would produce array containers");
    let values = (0..containers * CONTAINER_LEN).step_by(step as usize);
    RoaringBitmap::from_sorted_iter(values).expect("step pattern is sorted")
}

/// The range that touches `middle` whole words: bit 3 of word `START_KEY` through bit 7 of word
/// `START_KEY + middle`, so the words strictly between those two are exactly `middle` long.
fn range_with_middle(middle: u32) -> std::ops::RangeInclusive<u32> {
    let end_key = START_KEY + middle + 1;
    assert!(
        usize::try_from(end_key).unwrap() < (CONTAINER_LEN / 64) as usize,
        "middle {middle} would run past the container"
    );
    (START_KEY * 64 + 3)..=(end_key * 64 + 8)
}

fn range_edits(c: &mut Criterion) {
    let mut g = c.benchmark_group("range_edits");
    // The ragged ones are not decoration: they are where a loop that assumes a whole vector either
    // pays or does not, and they go in the table even where they are the loss. 511 and 972 are the
    // ~50% and ~95% bands of the middle words, so the table cannot be read as the flattering subset.
    const MIDDLES: [u32; 9] = [1, 37, 63, 64, 65, 100, 511, 972, 1012];

    for middle in MIDDLES {
        let range = range_with_middle(middle);
        // Inserting into a container that does not have the bits yet: the counting pass sees zeros,
        // so this row is mostly the write.
        g.bench_function(BenchmarkId::new("insert_range", format!("middle_{middle}")), |bencher| {
            bencher.iter_batched_ref(
                RoaringBitmap::new,
                |lhs| black_box(lhs.insert_range(black_box(range.clone()))),
                BatchSize::LargeInput,
            )
        });
        // Removing from a full container: every middle word is !0, so the count is the maximum and
        // the counting pass has real work to do. This is the row the single-pass form wins.
        g.bench_function(BenchmarkId::new("remove_range", format!("middle_{middle}")), |bencher| {
            bencher.iter_batched_ref(
                || dense(1, 1),
                |lhs| black_box(lhs.remove_range(black_box(range.clone()))),
                BatchSize::PerIteration,
            )
        });
        // And the half-full case, which is what a container in a real bitmap tends to look like.
        g.bench_function(
            BenchmarkId::new("remove_range", format!("half_middle_{middle}")),
            |bencher| {
                bencher.iter_batched_ref(
                    || dense(1, 2),
                    |lhs| black_box(lhs.remove_range(black_box(range.clone()))),
                    BatchSize::PerIteration,
                )
            },
        );
    }

    // The two whole-container cases, as a scale check against the middle-length rows.
    g.bench_function(BenchmarkId::new("remove_range", "full"), |bencher| {
        bencher.iter_batched_ref(
            || dense(1, 1),
            |lhs| black_box(lhs.remove_range(black_box(0..=u32::from(u16::MAX)))),
            BatchSize::PerIteration,
        )
    });
    g.bench_function(BenchmarkId::new("remove_range", "half"), |bencher| {
        bencher.iter_batched_ref(
            || dense(1, 2),
            |lhs| black_box(lhs.remove_range(black_box(0..=u32::from(u16::MAX)))),
            BatchSize::PerIteration,
        )
    });
    g.finish();
}

criterion_group!(benches, range_edits);
criterion_main!(benches);
