//! Deterministic mutation workloads used for stability measurements.

use core::ops::Range;

use crate::rng::Rng;

/// One derived version of a base file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variant {
    /// Workload name (also used as the report column).
    pub name: &'static str,
    /// Variant bytes.
    pub data: Vec<u8>,
    /// Regions that still contain base-file bytes, in variant coordinates.
    pub unchanged: Vec<Range<usize>>,
    /// Start of the changed region in variant coordinates.
    pub mutation_start: usize,
    /// End of the changed region in variant coordinates.
    pub mutation_end: usize,
}

/// Derives a stable per-file seed.
pub fn seed_for(id: &str, seed: u64) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in id.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    seed ^ hash
}

fn kept(mut ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    ranges.retain(|r| !r.is_empty());
    ranges.sort_by_key(|r| r.start);
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        if let Some(last) = merged.last_mut() {
            if range.start <= last.end {
                if range.end > last.end {
                    last.end = range.end;
                }
                continue;
            }
        }
        merged.push(range);
    }
    merged
}

/// Builds the standard workload set for one base file.
///
/// The order is fixed so that reports are reproducible.
#[allow(clippy::single_range_in_vec_init)] // these are single byte ranges, not ranges of usize
pub fn build_variants(base: &[u8], seed: u64) -> Vec<Variant> {
    let n = base.len();
    let mut rng = Rng::new(seed);
    let mut variants = Vec::new();

    variants.push(Variant {
        name: "unchanged",
        data: base.to_vec(),
        unchanged: kept(vec![0..n]),
        mutation_start: 0,
        mutation_end: 0,
    });

    if n == 0 {
        return variants;
    }

    let unit = (n / 16).clamp(64, 65_536);
    let mid = (n / 8).clamp(64, 65_536);
    let big = (n / 4).clamp(128, 262_144);

    // Prepend.
    let insert = rng.bytes(unit);
    let mut data = Vec::with_capacity(n + unit);
    data.extend_from_slice(&insert);
    data.extend_from_slice(base);
    variants.push(Variant {
        name: "prepend",
        data,
        unchanged: kept(vec![unit..unit + n]),
        mutation_start: 0,
        mutation_end: unit,
    });

    // Middle insert.
    let p = n / 2;
    let insert = rng.bytes(unit);
    let mut data = Vec::with_capacity(n + unit);
    data.extend_from_slice(&base[..p]);
    data.extend_from_slice(&insert);
    data.extend_from_slice(&base[p..]);
    variants.push(Variant {
        name: "insert-mid",
        data,
        unchanged: kept(vec![0..p, p + unit..n + unit]),
        mutation_start: p,
        mutation_end: p + unit,
    });

    // Append.
    let insert = rng.bytes(unit);
    let mut data = Vec::with_capacity(n + unit);
    data.extend_from_slice(base);
    data.extend_from_slice(&insert);
    variants.push(Variant {
        name: "append",
        data,
        unchanged: kept(vec![0..n]),
        mutation_start: n,
        mutation_end: n + unit,
    });

    if n > 1 {
        // Delete at the head.
        let d = unit.min(n - 1).max(1);
        variants.push(Variant {
            name: "delete-head",
            data: base[d..].to_vec(),
            unchanged: kept(vec![0..n - d]),
            mutation_start: 0,
            mutation_end: 0,
        });

        // Delete in the middle.
        let p = n / 2;
        if n - p > 1 {
            let d = mid.min(n - p - 1).max(1);
            let mut data = Vec::with_capacity(n - d);
            data.extend_from_slice(&base[..p]);
            data.extend_from_slice(&base[p + d..]);
            variants.push(Variant {
                name: "delete-mid",
                data,
                unchanged: kept(vec![0..p, p..n - d]),
                mutation_start: p,
                mutation_end: p,
            });
        }

        // Delete at the tail.
        let d = unit.min(n - 1).max(1);
        variants.push(Variant {
            name: "delete-tail",
            data: base[..n - d].to_vec(),
            unchanged: kept(vec![0..n - d]),
            mutation_start: n - d,
            mutation_end: n - d,
        });
    }

    // Small in-place overwrite.
    let p = n / 3;
    let k = unit.min(n - p).max(1);
    let patch = rng.bytes(k);
    let mut data = base.to_vec();
    data[p..p + k].copy_from_slice(&patch);
    variants.push(Variant {
        name: "overwrite",
        data,
        unchanged: kept(vec![0..p, p + k..n]),
        mutation_start: p,
        mutation_end: p + k,
    });

    // Large in-place change.
    let p = n / 4;
    let k = big.min(n - p).max(1);
    let patch = rng.bytes(k);
    let mut data = base.to_vec();
    data[p..p + k].copy_from_slice(&patch);
    variants.push(Variant {
        name: "large-change",
        data,
        unchanged: kept(vec![0..p, p + k..n]),
        mutation_start: p,
        mutation_end: p + k,
    });

    // Repeated content (tests frequency bias and cross-position reuse).
    let mut data = Vec::with_capacity(n * 2);
    data.extend_from_slice(base);
    data.extend_from_slice(base);
    variants.push(Variant {
        name: "repeat",
        data,
        unchanged: kept(vec![0..n * 2]),
        mutation_start: 0,
        mutation_end: 0,
    });

    // Relocated copy (cross-file reuse without content change).
    variants.push(Variant {
        name: "relocated",
        data: base.to_vec(),
        unchanged: kept(vec![0..n]),
        mutation_start: 0,
        mutation_end: 0,
    });

    variants
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variants_are_well_formed() {
        let base: Vec<u8> = (0..10_000).map(|i| (i % 251) as u8).collect();
        let variants = build_variants(&base, 123);
        assert!(variants.len() >= 9);
        for variant in &variants {
            assert!(!variant.name.is_empty());
            assert!(variant.mutation_start <= variant.mutation_end);
            assert!(variant.mutation_end <= variant.data.len());
            for range in &variant.unchanged {
                assert!(range.start <= range.end);
                assert!(range.end <= variant.data.len());
            }
        }
    }

    #[test]
    fn adjacent_unchanged_ranges_merge() {
        let base: Vec<u8> = (0..10_000).map(|i| (i % 251) as u8).collect();
        let variants = build_variants(&base, 5);
        let delete_mid = variants
            .iter()
            .find(|variant| variant.name == "delete-mid")
            .unwrap();
        assert_eq!(delete_mid.unchanged.len(), 1);
        assert_eq!(delete_mid.unchanged[0].start, 0);
        assert_eq!(delete_mid.unchanged[0].end, delete_mid.data.len());
    }

    #[test]
    fn empty_base() {
        let variants = build_variants(b"", 1);
        assert_eq!(variants.len(), 1);
        assert_eq!(variants[0].name, "unchanged");
    }

    #[test]
    fn deterministic() {
        let base = vec![7u8; 4096];
        assert_eq!(build_variants(&base, 9), build_variants(&base, 9));
    }
}
