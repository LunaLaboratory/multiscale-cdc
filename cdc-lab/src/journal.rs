//! Phase 3-A model journal: deterministic snapshots, updates, prequential
//! records, validation gates, and rollback events.

use hashpotato::blake3;

use crate::bpe::{BpeModel, MicroBase};

/// Deterministic model identifier (BLAKE3 prefix).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelId(pub u64);

/// One immutable model snapshot.
#[derive(Clone, Debug)]
pub struct ModelSnapshot {
    /// Deterministic id.
    pub id: ModelId,
    /// Monotonic version in this journal.
    pub version: u64,
    /// Parent snapshot, if this model was derived from another.
    pub parent: Option<ModelId>,
    /// Base micro-unit design.
    pub base: String,
    /// Target mean.
    pub target_avg: usize,
    /// Number of merge rules.
    pub rules: usize,
    /// Full model hash.
    pub hash: [u8; 32],
    /// The model itself (kept for rollback and inspection).
    pub model: BpeModel,
}

/// A candidate update attempt.
#[derive(Clone, Debug)]
pub struct UpdateEvent {
    /// Step number.
    pub step: u64,
    /// Model before the attempt.
    pub from: ModelId,
    /// Accepted model, if any.
    pub to: Option<ModelId>,
    /// Whether the candidate passed the validation gate.
    pub accepted: bool,
    /// Input/batch id.
    pub input_id: String,
    /// Recent validation score before the update.
    pub recent_before: f64,
    /// Recent validation score after training the candidate.
    pub recent_after: f64,
}

/// Prequential record collected before an update.
#[derive(Clone, Debug)]
pub struct PrequentialRecord {
    /// Step number.
    pub step: u64,
    /// Current model used for prediction.
    pub model: ModelId,
    /// Score on recent validation data.
    pub recent: f64,
    /// Score on historical validation data.
    pub historical: f64,
    /// `|recent - historical|`.
    pub drift: f64,
}

/// Rollback / rejected-update event.
#[derive(Clone, Debug)]
pub struct RollbackEvent {
    /// Step number.
    pub step: u64,
    /// Rejected candidate origin.
    pub from: ModelId,
    /// Model kept after rollback.
    pub to: ModelId,
    /// Reason.
    pub reason: String,
    /// Recent score before.
    pub recent_before: f64,
    /// Recent score of rejected candidate.
    pub recent_after: f64,
}

/// Append-only model journal.
#[derive(Clone, Debug, Default)]
pub struct ModelJournal {
    /// Snapshots in creation order.
    pub snapshots: Vec<ModelSnapshot>,
    /// Update attempts.
    pub updates: Vec<UpdateEvent>,
    /// Prequential records.
    pub prequential: Vec<PrequentialRecord>,
    /// Rollbacks / rejected updates.
    pub rollbacks: Vec<RollbackEvent>,
    /// Current accepted model.
    pub current: Option<ModelId>,
}

impl ModelJournal {
    /// Creates an empty journal.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a model and returns its deterministic id.
    pub fn register(&mut self, model: BpeModel, parent: Option<ModelId>) -> ModelId {
        let hash = model_hash(&model);
        if let Some(existing) = self.snapshots.iter().find(|snapshot| snapshot.hash == hash) {
            return existing.id;
        }
        let id = ModelId(u64::from_le_bytes(hash[..8].try_into().expect("prefix")));
        let version = self.snapshots.len() as u64;
        let base = match model.base {
            MicroBase::Fixed { size } => format!("fixed:{size}"),
            MicroBase::Rabin { min, avg, max } => {
                format!("rabin:{min}/{avg}/{max}")
            }
        };
        self.snapshots.push(ModelSnapshot {
            id,
            version,
            parent,
            base,
            target_avg: model.target_avg,
            rules: model.rules.len(),
            hash,
            model,
        });
        if self.current.is_none() {
            self.current = Some(id);
        }
        id
    }

    /// Returns the current model.
    pub fn current_model(&self) -> Option<&BpeModel> {
        self.current
            .and_then(|id| self.snapshots.iter().find(|snapshot| snapshot.id == id))
            .map(|snapshot| &snapshot.model)
    }

    /// Records a prequential prediction.
    pub fn record_prequential(&mut self, record: PrequentialRecord) {
        self.prequential.push(record);
    }

    /// Applies a candidate if it does not degrade recent validation beyond
    /// `min_delta`; otherwise records a rejected update.
    pub fn consider_update(
        &mut self,
        step: u64,
        input_id: String,
        candidate: BpeModel,
        recent_before: f64,
        recent_after: f64,
        min_delta: f64,
    ) -> bool {
        let Some(from) = self.current else {
            let id = self.register(candidate, None);
            self.updates.push(UpdateEvent {
                step,
                from: id,
                to: Some(id),
                accepted: true,
                input_id,
                recent_before,
                recent_after,
            });
            return true;
        };

        if recent_after + min_delta < recent_before {
            self.updates.push(UpdateEvent {
                step,
                from,
                to: None,
                accepted: false,
                input_id,
                recent_before,
                recent_after,
            });
            self.rollbacks.push(RollbackEvent {
                step,
                from,
                to: from,
                reason: "recent validation degraded".to_string(),
                recent_before,
                recent_after,
            });
            return false;
        }

        let id = self.register(candidate, Some(from));
        self.current = Some(id);
        self.updates.push(UpdateEvent {
            step,
            from,
            to: Some(id),
            accepted: true,
            input_id,
            recent_before,
            recent_after,
        });
        true
    }

    /// Commits a candidate after an external validation gate accepted it.
    pub fn commit_update(
        &mut self,
        step: u64,
        input_id: String,
        candidate: BpeModel,
        recent_before: f64,
        recent_after: f64,
    ) -> ModelId {
        let parent = self.current;
        let id = self.register(candidate, parent);
        self.current = Some(id);
        if let Some(from) = parent {
            self.updates.push(UpdateEvent {
                step,
                from,
                to: Some(id),
                accepted: true,
                input_id,
                recent_before,
                recent_after,
            });
        }
        id
    }

    /// Records a candidate rejected by an external validation gate.
    pub fn reject_update(
        &mut self,
        step: u64,
        input_id: String,
        reason: String,
        recent_before: f64,
        recent_after: f64,
    ) {
        let Some(current) = self.current else {
            return;
        };
        self.updates.push(UpdateEvent {
            step,
            from: current,
            to: None,
            accepted: false,
            input_id,
            recent_before,
            recent_after,
        });
        self.rollbacks.push(RollbackEvent {
            step,
            from: current,
            to: current,
            reason,
            recent_before,
            recent_after,
        });
    }

    /// Explicitly rolls back to a previous snapshot.
    pub fn rollback_to(&mut self, step: u64, target: ModelId, reason: String) {
        let Some(from) = self.current else {
            return;
        };
        if self.snapshots.iter().any(|snapshot| snapshot.id == target) {
            self.current = Some(target);
            self.rollbacks.push(RollbackEvent {
                step,
                from,
                to: target,
                reason,
                recent_before: 0.0,
                recent_after: 0.0,
            });
        }
    }
}

/// Deterministic hash of a model (base, target, and ordered rules).
pub fn model_hash(model: &BpeModel) -> [u8; 32] {
    let mut hasher = blake3::Blake3::new();
    match model.base {
        MicroBase::Fixed { size } => {
            hasher.update(&[0]);
            hasher.update(&(size as u64).to_le_bytes());
        }
        MicroBase::Rabin { min, avg, max } => {
            hasher.update(&[1]);
            hasher.update(&(min as u64).to_le_bytes());
            hasher.update(&(avg as u64).to_le_bytes());
            hasher.update(&(max as u64).to_le_bytes());
        }
    }
    hasher.update(&(model.target_avg as u64).to_le_bytes());
    hasher.update(&(model.rules.len() as u64).to_le_bytes());
    for rule in &model.rules {
        hasher.update(&rule.left.to_le_bytes());
        hasher.update(&rule.right.to_le_bytes());
        hasher.update(&rule.merged.to_le_bytes());
    }
    hasher.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpe::BpeScore;
    use crate::chunker::ChunkConfig;
    use crate::dataset::{synthetic_corpus, Scale};

    fn model() -> BpeModel {
        let corpus = synthetic_corpus(1, Scale::Tiny);
        let config = Scale::Tiny.chunk_config();
        let micro = crate::bpe::rabin_micro(config);
        crate::bpe::train_bpe(
            &corpus,
            MicroBase::Rabin {
                min: micro.min,
                avg: micro.avg,
                max: micro.max,
            },
            BpeScore::Frequency,
            config.avg,
            16,
            1,
        )
    }

    #[test]
    fn same_model_gets_same_id() {
        let mut journal = ModelJournal::new();
        let first = journal.register(model(), None);
        let second = journal.register(model(), None);
        assert_eq!(first, second);
        assert_eq!(journal.snapshots.len(), 1);
    }

    #[test]
    fn rejected_update_keeps_current() {
        let mut journal = ModelJournal::new();
        let id = journal.register(model(), None);
        let accepted = journal.consider_update(0, "batch".to_string(), model(), 0.5, 0.2, 0.0);
        assert!(!accepted);
        assert_eq!(journal.current, Some(id));
        assert_eq!(journal.rollbacks.len(), 1);
    }

    #[test]
    fn accepted_update_advances_current() {
        let mut journal = ModelJournal::new();
        journal.register(model(), None);
        let accepted = journal.consider_update(1, "batch".to_string(), model(), 0.2, 0.3, 0.0);
        assert!(accepted);
        assert_eq!(journal.snapshots.len(), 1);
        assert!(journal.current.is_some());
    }

    #[test]
    fn chunk_config_is_valid_for_tests() {
        assert!(ChunkConfig::new(1, 1, 1).is_ok());
    }
}
