//! Change-pattern classification for real version pairs.
//!
//! Classification is heuristic and deterministic. It is used only to stratify
//! evaluation; it does not modify chunkers or metrics.

use crate::store::content_hash;

/// Kind of change between two versions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ChangePattern {
    /// Byte-identical versions.
    Unchanged,
    /// Bytes added at the end.
    Append,
    /// Bytes added at the front.
    Prepend,
    /// Local insertion/deletion with a large unchanged prefix and suffix.
    InsertDelete,
    /// Changed region covers more than half of the larger version.
    LargeChange,
    /// Changed region is strongly repetitive.
    Repeat,
    /// Old block hashes reappear at different offsets.
    Relocated,
    /// Local byte replacement.
    Overwrite,
    /// Ambiguous evidence; no confident single class.
    Unknown,
    /// Strong evidence for more than one pattern.
    Compound,
}

impl ChangePattern {
    /// Stable report name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Unchanged => "unchanged",
            Self::Append => "append",
            Self::Prepend => "prepend",
            Self::InsertDelete => "insert_delete",
            Self::LargeChange => "large_change",
            Self::Repeat => "repeat",
            Self::Relocated => "relocated",
            Self::Overwrite => "overwrite",
            Self::Unknown => "unknown",
            Self::Compound => "compound",
        }
    }

    /// All patterns in a stable order.
    pub const ALL: [Self; 10] = [
        Self::Unchanged,
        Self::Append,
        Self::Prepend,
        Self::InsertDelete,
        Self::LargeChange,
        Self::Repeat,
        Self::Relocated,
        Self::Overwrite,
        Self::Unknown,
        Self::Compound,
    ];
}

fn block_hashes(data: &[u8], size: usize) -> Vec<[u8; 32]> {
    data.chunks(size.max(1)).map(content_hash).collect()
}

fn distinct_byte_ratio(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut seen = [false; 256];
    let mut distinct = 0usize;
    for byte in data {
        let index = *byte as usize;
        if !seen[index] {
            seen[index] = true;
            distinct += 1;
        }
    }
    distinct as f64 / 256.0
}

/// Classifies the change from `old` to `new`.
pub fn classify(old: &[u8], new: &[u8]) -> ChangePattern {
    if old == new {
        return ChangePattern::Unchanged;
    }
    if old.is_empty() || new.is_empty() {
        return ChangePattern::LargeChange;
    }

    let prefix = old
        .iter()
        .zip(new)
        .take_while(|(left, right)| left == right)
        .count();
    let suffix = old
        .iter()
        .rev()
        .zip(new.iter().rev())
        .take_while(|(left, right)| left == right)
        .count()
        .min(old.len().saturating_sub(prefix))
        .min(new.len().saturating_sub(prefix));

    if prefix == old.len() && new.len() > old.len() {
        return ChangePattern::Append;
    }
    if suffix == old.len() && new.len() > old.len() && prefix == 0 {
        return ChangePattern::Prepend;
    }

    let larger = old.len().max(new.len());
    let unchanged_ratio = (prefix + suffix) as f64 / larger as f64;
    let old_mid = &old[prefix..old.len() - suffix];
    let new_mid = &new[prefix..new.len() - suffix];
    let changed = old_mid.len().max(new_mid.len());
    let changed_ratio = changed as f64 / larger as f64;

    let mut signals: Vec<ChangePattern> = Vec::new();
    if old_mid.is_empty() || new_mid.is_empty() || unchanged_ratio >= 0.8 {
        signals.push(ChangePattern::InsertDelete);
    }
    if changed_ratio > 0.7 {
        signals.push(ChangePattern::LargeChange);
    }
    if !new_mid.is_empty() && distinct_byte_ratio(new_mid) < 0.05 {
        signals.push(ChangePattern::Repeat);
    }

    let size = 1024usize;
    let old_blocks = block_hashes(old, size);
    let new_blocks = block_hashes(new, size);
    if !old_blocks.is_empty() && !new_blocks.is_empty() {
        let mut moved = 0usize;
        for (index, hash) in old_blocks.iter().enumerate() {
            if new_blocks.contains(hash) && new_blocks.get(index) != Some(hash) {
                moved += 1;
            }
        }
        if moved as f64 / old_blocks.len() as f64 > 0.2 && (prefix as f64) / (larger as f64) < 0.2 {
            signals.push(ChangePattern::Relocated);
        }
    }

    if (0.3..0.8).contains(&unchanged_ratio) {
        signals.push(ChangePattern::Overwrite);
    }

    signals.dedup();

    // Strong single-cause signals take precedence over a generic compound
    // verdict caused by a large changed span.
    if signals.contains(&ChangePattern::Repeat) {
        return ChangePattern::Repeat;
    }
    if signals.contains(&ChangePattern::Relocated) {
        return ChangePattern::Relocated;
    }
    // Old content embedded in the middle with extra bytes on both sides is
    // a compound prepend+append change.
    let probe_len = old.len().min(64);
    if probe_len > 0 && new.len() > old.len() {
        if let Some(offset) = new
            .windows(probe_len)
            .position(|window| window == &old[..probe_len])
        {
            if offset > 0 && offset + old.len() < new.len() {
                return ChangePattern::Compound;
            }
        }
    }

    match signals.len() {
        0 => ChangePattern::Unknown,
        1 => signals[0],
        _ => ChangePattern::Compound,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_patterns_are_classified() {
        let base: Vec<u8> = (0..100_000).map(|index| (index % 251) as u8).collect();
        let mut appended = base.clone();
        appended.extend_from_slice(b"tail");
        assert_eq!(classify(&base, &appended), ChangePattern::Append);
        let mut prepended = b"head".to_vec();
        prepended.extend_from_slice(&base);
        assert_eq!(classify(&base, &prepended), ChangePattern::Prepend);
        assert_eq!(classify(&base, &base), ChangePattern::Unchanged);
        let mut overwritten = base.clone();
        for byte in &mut overwritten[50_000..51_000] {
            *byte ^= 0xff;
        }
        assert_ne!(classify(&base, &overwritten), ChangePattern::Unchanged);
    }
}
