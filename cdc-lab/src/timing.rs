//! Repeated timing statistics.

/// Summary of repeated wall-clock measurements.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TimingStats {
    /// Number of samples.
    pub samples: u64,
    /// Minimum milliseconds.
    pub min_ms: f64,
    /// Median milliseconds.
    pub median_ms: f64,
    /// Mean milliseconds.
    pub mean_ms: f64,
    /// 95th percentile milliseconds.
    pub p95_ms: f64,
    /// Population standard deviation in milliseconds.
    pub stddev_ms: f64,
}

impl TimingStats {
    /// Builds statistics from millisecond samples.
    pub fn from_samples(samples: &[f64]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let count = samples.len();
        let mut sorted = samples.to_vec();
        sorted.sort_by(|left, right| left.total_cmp(right));
        let sum: f64 = sorted.iter().sum();
        let mean = sum / count as f64;
        let variance = sorted
            .iter()
            .map(|value| {
                let delta = value - mean;
                delta * delta
            })
            .sum::<f64>()
            / count as f64;
        Self {
            samples: count as u64,
            min_ms: sorted[0],
            median_ms: Self::percentile(&sorted, 50),
            mean_ms: mean,
            p95_ms: Self::percentile(&sorted, 95),
            stddev_ms: variance.sqrt(),
        }
    }

    /// Nearest-rank percentile.
    fn percentile(sorted: &[f64], percent: usize) -> f64 {
        let rank = (sorted.len() * percent).div_ceil(100);
        sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
    }

    /// Throughput from the median time.
    pub fn throughput_mib_s(&self, input_bytes: u64) -> f64 {
        if self.median_ms <= 0.0 {
            return 0.0;
        }
        input_bytes as f64 / (1024.0 * 1024.0) / (self.median_ms / 1000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_statistics() {
        let stats = TimingStats::from_samples(&[10.0, 20.0, 30.0, 40.0, 50.0]);
        assert_eq!(stats.samples, 5);
        assert_eq!(stats.min_ms, 10.0);
        assert_eq!(stats.median_ms, 30.0);
        assert_eq!(stats.p95_ms, 50.0);
        assert!((stats.mean_ms - 30.0).abs() < 1e-12);
    }

    #[test]
    fn empty_is_zero() {
        let stats = TimingStats::from_samples(&[]);
        assert_eq!(stats.samples, 0);
        assert_eq!(stats.throughput_mib_s(100), 0.0);
    }
}
