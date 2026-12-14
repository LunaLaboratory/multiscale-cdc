//! Content-defined chunking experiment harness (Phase 0/1).
//!
//! The crate compares chunking algorithms under identical conditions:
//! the same corpus, the same mutation workloads, the same chunk hash
//! (BLAKE3 from [`hashpotato`]), and the same deduplication store model.
//!
//! ```
//! use cdc_lab::{FixedChunker, Chunker};
//!
//! let chunker = FixedChunker::new(4);
//! let chunks = chunker.split(b"abcdefgh");
//! assert_eq!(chunks.len(), 2);
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod bpe;
pub mod byte_bpe;
pub mod calibrate;
pub mod candidates;
pub mod change_pattern;
pub mod chunker;
pub mod dataset;
pub mod evaluate;
pub mod fastcdc;
pub mod feature_bpe;
pub mod features;
pub mod fixed;
pub mod fragmentation;
pub mod gear;
pub mod git;
pub mod harness;
pub mod history;
pub mod journal;
pub mod metrics;
pub mod pareto;
pub mod phase2;
pub mod phase3;
pub mod rabin;
pub mod report;
mod rng;
pub mod store;
pub mod sweep;
pub mod timing;
pub mod workload;

pub use bpe::{BpeChunker, BpeModel, BpeScore, MicroBase};
pub use calibrate::{calibrate_all, CalibrationOptions, CalibrationResult};
pub use chunker::{Chunk, ChunkConfig, Chunker, ChunkerSpec};
pub use dataset::{Category, CorpusFile, Scale};
pub use evaluate::{EvaluationPoint, RawPoint, ScoreOptions};
pub use fastcdc::FastCdcChunker;
pub use fixed::FixedChunker;
pub use fragmentation::{evaluate_fragmentation, FragmentationStats};
pub use gear::GearChunker;
pub use harness::{AlgorithmReport, Experiment, ExperimentConfig};
pub use history::{evaluate_history, extract_version_pairs, HistoryOptions, HistoryReport};
pub use journal::{ModelId, ModelJournal};
pub use pareto::{ParetoConfig, ParetoReport};
pub use phase2::{Phase2Config, Phase2Report};
pub use phase3::{Phase3Config, Phase3Report};
pub use rabin::RabinChunker;
pub use store::{DedupStore, MetadataModel};
pub use sweep::{SweepAlgorithm, SweepConfig, SweepReport, SweepRow};
pub use timing::TimingStats;
