//! Deterministic synthetic corpora and optional external corpus loading.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::chunker::ChunkConfig;
use crate::rng::Rng;

/// Dataset category.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Category {
    /// Prose and documentation.
    Text,
    /// Source-code files.
    Source,
    /// Git object/index files.
    Git,
    /// Executables and binary blobs with structure.
    Binary,
    /// Record-oriented / database-like data.
    Structured,
    /// Image- or media-like blocks.
    Media,
    /// Incompressible random bytes.
    Random,
    /// Zero padding and repeated runs.
    LowEntropy,
    /// Simulated compressed data.
    Archive,
    /// Repeated blocks with occasional changes.
    Repetitive,
    /// Large files that fit no more specific category.
    Large,
    /// Files loaded from an external directory.
    External,
}

impl Category {
    /// Categories produced by the synthetic corpus.
    pub const ALL: [Category; 8] = [
        Category::Text,
        Category::Binary,
        Category::Structured,
        Category::Media,
        Category::Random,
        Category::LowEntropy,
        Category::Archive,
        Category::Repetitive,
    ];

    /// Stable report name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Category::Text => "text",
            Category::Source => "source",
            Category::Git => "git",
            Category::Binary => "binary",
            Category::Structured => "structured",
            Category::Media => "media",
            Category::Random => "random",
            Category::LowEntropy => "low-entropy",
            Category::Archive => "archive",
            Category::Repetitive => "repetitive",
            Category::Large => "large",
            Category::External => "external",
        }
    }
}

/// Corpus size preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scale {
    /// Small input for unit tests and smoke runs.
    Tiny,
    /// Default experiment scale (spec bounds: 32 KiB .. 4 MiB).
    Small,
    /// Larger corpus for longer runs.
    Medium,
}

impl Scale {
    /// Parses a CLI value.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "tiny" => Some(Scale::Tiny),
            "small" => Some(Scale::Small),
            "medium" => Some(Scale::Medium),
            _ => None,
        }
    }

    /// Stable report name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Scale::Tiny => "tiny",
            Scale::Small => "small",
            Scale::Medium => "medium",
        }
    }

    /// Chunk-size bounds for this scale.
    pub fn chunk_config(&self) -> ChunkConfig {
        match self {
            Scale::Tiny => ChunkConfig::new(4 * 1024, 8 * 1024, 64 * 1024).unwrap(),
            Scale::Small | Scale::Medium => {
                ChunkConfig::new(32 * 1024, 64 * 1024, 4 * 1024 * 1024).unwrap()
            }
        }
    }

    /// Base file size for a category.
    pub fn file_size(&self, category: Category) -> usize {
        let (text, binary, structured, media, small, repetitive) = match self {
            Scale::Tiny => (96, 64, 64, 96, 48, 96),
            Scale::Small => (1024, 768, 768, 1024, 512, 1024),
            Scale::Medium => (8192, 4096, 4096, 8192, 2048, 8192),
        };
        let kib = match category {
            Category::Text => text,
            Category::Binary => binary,
            Category::Structured => structured,
            Category::Media => media,
            Category::Random | Category::LowEntropy | Category::Archive => small,
            Category::Repetitive => repetitive,
            Category::Source | Category::Git | Category::Large | Category::External => small,
        };
        kib * 1024
    }
}

/// One base file in the corpus.
#[derive(Clone, Debug)]
pub struct CorpusFile {
    /// Stable identifier (never an absolute path).
    pub id: String,
    /// Dataset category.
    pub category: Category,
    /// File bytes.
    pub data: Vec<u8>,
}

/// Builds the deterministic synthetic corpus.
pub fn synthetic_corpus(seed: u64, scale: Scale) -> Vec<CorpusFile> {
    let mut files = Vec::new();
    for (index, category) in Category::ALL.iter().enumerate() {
        let size = scale.file_size(*category);
        let mut rng = Rng::new(seed ^ (0x9e37_79b9_7f4a_7c15u64.wrapping_mul(index as u64 + 1)));
        let data = generate(*category, size, &mut rng);
        files.push(CorpusFile {
            id: format!("{}-{index:02}", category.as_str()),
            category: *category,
            data,
        });
    }
    files
}

fn generate(category: Category, size: usize, rng: &mut Rng) -> Vec<u8> {
    let mut data = match category {
        Category::Text => gen_text(size, rng),
        Category::Binary => gen_binary(size, rng),
        Category::Structured => gen_structured(size, rng),
        Category::Media => gen_media(size, rng),
        Category::Random => rng.bytes(size),
        Category::LowEntropy => gen_low_entropy(size, rng),
        Category::Archive => gen_archive(size, rng),
        Category::Repetitive => gen_repetitive(size, rng),
        Category::Source | Category::Git | Category::Large | Category::External => rng.bytes(size),
    };
    data.truncate(size);
    data
}

const WORDS: &[&str] = &[
    "fn",
    "let",
    "mut",
    "struct",
    "impl",
    "return",
    "match",
    "self",
    "data",
    "chunk",
    "hash",
    "file",
    "index",
    "store",
    "value",
    "error",
    "result",
    "config",
    "boundary",
    "merge",
    "learn",
    "model",
    "pattern",
    "dedup",
    "window",
    "buffer",
    "stream",
    "offset",
    "length",
    "compute",
    "update",
    "build",
    "test",
    "record",
    "segment",
    "fingerprint",
    "anchor",
    "candidate",
];

const SHARED_BLOCK: &str = "\
// Shared helper reproduced in many files for cross-file reuse experiments.
fn normalize_chunk_range(start: usize, end: usize) -> (usize, usize) {
    let start = start.min(end);
    let end = end.max(start);
    (start, end)
}

";

fn gen_text(size: usize, rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::with_capacity(size);
    let mut line = 0u64;
    while out.len() < size {
        line += 1;
        match line % 5 {
            0 => {
                let _ = writeln!(out, "// SPDX-License-Identifier: MIT");
            }
            1 => {
                let _ = writeln!(out, "// module: chunk pipeline {line:06}");
            }
            _ => {
                let _ = writeln!(out, "// note: boundary candidate {line:06}");
            }
        }
        let _ = writeln!(out, "fn item_{line:06}() {{");
        let words = 3 + rng.below(8);
        for _ in 0..words {
            let _ = write!(out, "{} ", WORDS[rng.below(WORDS.len())]);
        }
        let _ = writeln!(out, "\n    // checksum={:08x}", rng.next_u64() as u32);
        let _ = writeln!(out, "}}");
        if line % 13 == 0 {
            out.extend_from_slice(SHARED_BLOCK.as_bytes());
        }
    }
    out
}

fn gen_binary(size: usize, rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(b"\x7fELF\x02\x01\x01\x00coffee");
    let mut pattern = [0u8; 16];
    rng.fill(&mut pattern);
    while out.len() < size {
        let kind = rng.below(5);
        let len = 64 + rng.below(4096);
        out.extend_from_slice(b"SEC0");
        out.extend_from_slice(&(len as u32).to_le_bytes());
        match kind {
            0 => {
                let mut payload = vec![0u8; len];
                rng.fill(&mut payload);
                out.extend_from_slice(&payload);
            }
            1 => out.extend(std::iter::repeat_n(0, len)),
            2 => {
                for i in 0..len {
                    out.push(pattern[i % pattern.len()]);
                }
            }
            3 => {
                for i in 0..len {
                    out.push((i % 256) as u8);
                }
            }
            _ => {
                let mut payload = vec![0u8; len];
                rng.fill(&mut payload);
                for (i, byte) in payload.iter_mut().enumerate().take(len / 8) {
                    *byte = (i % 256) as u8;
                }
                out.extend_from_slice(&payload);
            }
        }
    }
    out
}

fn gen_structured(size: usize, rng: &mut Rng) -> Vec<u8> {
    const NAMES: &[&str] = &[
        "alice", "bob", "carol", "dave", "erin", "frank", "grace", "heidi", "ivan", "judy",
    ];
    let mut out = Vec::with_capacity(size);
    let mut id = 0u64;
    while out.len() < size {
        id += 1;
        let name = NAMES[rng.below(NAMES.len())];
        let flags = rng.below(4);
        let value = rng.next_u64();
        let _ = writeln!(
            out,
            "{{\"id\":{id:08x},\"user\":\"{name}\",\"flags\":{flags},\"value\":{value}}}"
        );
    }
    out
}

fn gen_media(size: usize, rng: &mut Rng) -> Vec<u8> {
    const BLOCK: usize = 512;
    let mut out = Vec::with_capacity(size);
    let mut block = vec![0u8; BLOCK];
    let mut index = 0u64;
    while out.len() < size {
        if index == 0 || index % 4 != 0 {
            rng.fill(&mut block);
            block[..4].copy_from_slice(b"IMG0");
            block[4..12].copy_from_slice(&index.to_le_bytes());
            for (i, byte) in block.iter_mut().enumerate().skip(12) {
                if i % 3 == 0 {
                    *byte = (i % 251) as u8;
                }
            }
        }
        out.extend_from_slice(&block);
        index += 1;
    }
    out
}

fn gen_low_entropy(size: usize, rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::with_capacity(size);
    while out.len() < size {
        out.extend(std::iter::repeat_n(0, 4096));
        match rng.below(4) {
            0 => {
                let byte = rng.next_u64() as u8;
                out.extend(std::iter::repeat_n(byte, 64 + rng.below(960)));
            }
            1 => out.extend(rng.bytes(32)),
            _ => {}
        }
    }
    out
}

fn gen_archive(size: usize, rng: &mut Rng) -> Vec<u8> {
    let mut out = rng.bytes(size);
    // A short archive-like header keeps the category visually distinct.
    if out.len() >= 8 {
        out[..8].copy_from_slice(b"ZIP\x03\x04\x14\x00\x00");
    }
    out
}

fn gen_repetitive(size: usize, rng: &mut Rng) -> Vec<u8> {
    let block = rng.bytes(4096);
    let mut out = Vec::with_capacity(size);
    let mut copy = 0u64;
    while out.len() < size {
        let mut current = block.clone();
        if copy % 7 == 0 {
            let index = rng.below(current.len());
            current[index] ^= 0xff;
        }
        out.extend_from_slice(&current);
        copy += 1;
    }
    out
}

/// Loads every regular file under `root` (sorted, skipping dotfiles and
/// `target/`) and classifies it by path and size.
pub fn load_corpus_dir(root: &Path, max_file_bytes: u64) -> Result<Vec<CorpusFile>, String> {
    load_corpus_dir_with_options(root, max_file_bytes, false)
}

/// Like [`load_corpus_dir`], with an option to include `.git` contents.
pub fn load_corpus_dir_with_options(
    root: &Path,
    max_file_bytes: u64,
    include_git: bool,
) -> Result<Vec<CorpusFile>, String> {
    let mut paths = Vec::new();
    walk(root, &mut paths, include_git).map_err(|error| format!("{}: {error}", root.display()))?;
    paths.sort();

    let mut files = Vec::new();
    for path in paths {
        let metadata =
            fs::metadata(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        if !metadata.is_file() || metadata.len() > max_file_bytes {
            continue;
        }
        let data = fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        let id = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        files.push(CorpusFile {
            id,
            category: classify_path(&path, metadata.len()),
            data,
        });
    }
    Ok(files)
}

/// Classifies an external file for category-separated reporting.
pub fn classify_path(path: &Path, size: u64) -> Category {
    let normalized = path.to_string_lossy().replace('\\', "/");
    if normalized.contains("/.git/") || normalized.starts_with(".git/") {
        return Category::Git;
    }

    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match extension.as_str() {
        "rs" | "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" | "py" | "c" | "h" | "cc" | "cpp"
        | "hpp" | "go" | "java" | "kt" | "kts" | "rb" | "php" | "cs" | "swift" | "m" | "mm"
        | "sh" | "bash" | "zsh" | "ps1" | "lua" | "zig" | "nim" | "ex" | "exs" | "hs" | "ml"
        | "mli" | "scala" | "clj" | "cljs" | "vue" | "svelte" | "html" | "htm" | "css" | "scss"
        | "sass" | "less" | "json" | "jsonc" | "toml" | "yaml" | "yml" | "ini" | "cfg" | "sql"
        | "proto" | "graphql" | "gql" | "lock" | "cmake" | "gradle" => Category::Source,
        "md" | "rst" | "txt" | "adoc" => Category::Text,
        "zip" | "tar" | "gz" | "tgz" | "xz" | "zst" | "7z" | "rar" | "bz2" | "lz4" | "cab"
        | "deb" | "rpm" | "apk" | "jar" | "war" => Category::Archive,
        "exe" | "dll" | "so" | "dylib" | "a" | "o" | "obj" | "lib" | "bin" | "elf" | "wasm"
        | "class" | "pyc" | "pyd" => Category::Binary,
        "png" | "jpg" | "jpeg" | "gif" | "bmp" | "webp" | "tiff" | "tif" | "ico" | "svg"
        | "mp3" | "mp4" | "mkv" | "avi" | "mov" | "flac" | "wav" | "ogg" | "webm" => {
            Category::Media
        }
        _ if size >= 4 * 1024 * 1024 => Category::Large,
        _ => Category::External,
    }
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>, include_git: bool) -> std::io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name == "target" {
            continue;
        }
        let is_git = name == ".git";
        if name.starts_with('.') && !(include_git && is_git) {
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            walk(&path, out, include_git)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_corpus_is_deterministic() {
        let a = synthetic_corpus(42, Scale::Tiny);
        let b = synthetic_corpus(42, Scale::Tiny);
        assert_eq!(a.len(), b.len());
        for (left, right) in a.iter().zip(&b) {
            assert_eq!(left.id, right.id);
            assert_eq!(left.data, right.data);
            assert_eq!(left.data.len(), Scale::Tiny.file_size(left.category));
        }
    }

    #[test]
    fn classifies_external_paths() {
        assert_eq!(classify_path(Path::new("src/lib.rs"), 10), Category::Source);
        assert_eq!(classify_path(Path::new("README.md"), 10), Category::Text);
        assert_eq!(
            classify_path(Path::new("archive.zip"), 10),
            Category::Archive
        );
        assert_eq!(classify_path(Path::new("tool.exe"), 10), Category::Binary);
        assert_eq!(classify_path(Path::new("photo.png"), 10), Category::Media);
        assert_eq!(
            classify_path(Path::new(".git/objects/ab/cdef"), 10),
            Category::Git
        );
        assert_eq!(
            classify_path(Path::new("blob.dat"), 5 * 1024 * 1024),
            Category::Large
        );
        assert_eq!(classify_path(Path::new("blob.dat"), 10), Category::External);
    }

    #[test]
    fn scale_parsing() {
        assert_eq!(Scale::parse("tiny"), Some(Scale::Tiny));
        assert_eq!(Scale::parse("small"), Some(Scale::Small));
        assert_eq!(Scale::parse("medium"), Some(Scale::Medium));
        assert_eq!(Scale::parse("huge"), None);
    }
}
