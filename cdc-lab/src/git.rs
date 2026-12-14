//! Loads historical Git blobs as a real version corpus.
//!
//! This reads blob contents directly from the object database, so the corpus
//! contains every stored version rather than only the current working tree.
//! Blob paths are recovered with `git rev-list --objects --all` and used for
//! category classification and stable report ids.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use crate::dataset::{classify_path, Category, CorpusFile};

/// Limits for a Git blob corpus.
#[derive(Clone, Copy, Debug)]
pub struct GitCorpusOptions {
    /// Maximum size of one blob.
    pub max_file_bytes: u64,
    /// Maximum total bytes across all selected blobs.
    pub max_total_bytes: u64,
    /// Maximum number of blobs.
    pub max_blobs: usize,
    /// Maximum number of versions selected per path.
    pub max_versions_per_path: usize,
}

impl Default for GitCorpusOptions {
    fn default() -> Self {
        Self {
            max_file_bytes: 4 * 1024 * 1024,
            max_total_bytes: 512 * 1024 * 1024,
            max_blobs: 50_000,
            max_versions_per_path: 16,
        }
    }
}

/// Returns `HEAD` of `repo` when available.
pub fn head_commit(repo: &Path) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let value = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if value.is_empty() {
        None
    } else {
        Some(value)
    }
}

/// Loads reachable blobs from `repo`'s object database.
///
/// When path information is unavailable, all objects are used as a fallback.
/// Selection prioritises paths with the most stored versions, then takes up
/// to `max_versions_per_path` versions from each path. This gives the
/// version-deduplication experiment multiple comparable versions while the
/// byte limit keeps the corpus bounded.
pub fn load_git_blobs(repo: &Path, options: &GitCorpusOptions) -> Result<Vec<CorpusFile>, String> {
    let check = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args([
            "cat-file",
            "--batch-all-objects",
            "--batch-check=%(objectname) %(objecttype) %(objectsize)",
        ])
        .output()
        .map_err(|error| format!("git cat-file: {error}"))?;
    if !check.status.success() {
        return Err(format!(
            "git cat-file failed in {}: {}",
            repo.display(),
            String::from_utf8_lossy(&check.stderr).trim()
        ));
    }

    let mut blob_sizes: HashMap<String, u64> = HashMap::new();
    for line in String::from_utf8_lossy(&check.stdout).lines() {
        let mut parts = line.split_whitespace();
        let (Some(id), Some(kind), Some(size)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        if kind != "blob" {
            continue;
        }
        let Ok(size) = size.parse::<u64>() else {
            continue;
        };
        if size == 0 || size > options.max_file_bytes {
            continue;
        }
        blob_sizes.insert(id.to_string(), size);
    }

    let paths = blob_paths(repo);

    let has_paths = !paths.is_empty();
    let mut groups: BTreeMap<String, Vec<(String, u64)>> = BTreeMap::new();
    for (id, size) in blob_sizes {
        let path = paths
            .get(&id)
            .and_then(|set| set.iter().next())
            .cloned()
            .unwrap_or_default();
        if has_paths && path.is_empty() {
            continue;
        }
        groups.entry(path).or_default().push((id, size));
    }
    for group in groups.values_mut() {
        group.sort_by(|left, right| left.0.cmp(&right.0));
    }

    let max_versions = options.max_versions_per_path.max(1);
    let mut ordered: Vec<(&String, &Vec<(String, u64)>)> = groups.iter().collect();
    ordered.sort_by(|left, right| {
        right
            .1
            .len()
            .cmp(&left.1.len())
            .then_with(|| left.0.cmp(right.0))
    });

    let mut selected: Vec<(String, u64, String)> = Vec::new();
    let mut total = 0u64;
    'outer: for (path, group) in ordered {
        for (id, size) in group.iter().take(max_versions) {
            if selected.len() >= options.max_blobs {
                break 'outer;
            }
            if total + size > options.max_total_bytes {
                continue;
            }
            total += size;
            selected.push((id.clone(), *size, path.clone()));
        }
    }
    if selected.is_empty() {
        return Ok(Vec::new());
    }

    let ids: Vec<String> = selected.iter().map(|(id, _, _)| id.clone()).collect();
    let blobs = read_blob_objects(repo, &ids)?;

    let mut files = Vec::with_capacity(selected.len());
    for (id, size, path) in selected {
        let data = blobs
            .get(&id)
            .ok_or_else(|| format!("git blob {id} missing from batch output"))?
            .clone();
        let mut category = classify_path(Path::new(&path), size);
        if category == Category::External {
            category = Category::Git;
        }
        let file_id = if path.is_empty() {
            format!("git/{id}")
        } else {
            format!("git/{path}@{id}")
        };
        files.push(CorpusFile {
            id: file_id,
            category,
            data,
        });
    }

    Ok(files)
}

/// Reads blob contents by object id using a single `git cat-file --batch`.
pub(crate) fn read_blob_objects(
    repo: &Path,
    ids: &[String],
) -> Result<HashMap<String, Vec<u8>>, String> {
    if ids.is_empty() {
        return Ok(HashMap::new());
    }

    let mut child = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["cat-file", "--batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| format!("git cat-file --batch: {error}"))?;

    // Feed object ids from a separate thread. Writing synchronously before
    // `wait_with_output` deadlocks once the child fills its stdout pipe.
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "git stdin unavailable".to_string())?;
    let request = ids.to_vec();
    let writer = std::thread::spawn(move || -> Result<(), String> {
        for id in request {
            writeln!(stdin, "{id}").map_err(|error| format!("git stdin: {error}"))?;
        }
        Ok(())
    });

    let output = child
        .wait_with_output()
        .map_err(|error| format!("git cat-file wait: {error}"))?;
    writer
        .join()
        .map_err(|_| "git stdin writer panicked".to_string())??;
    if !output.status.success() {
        return Err(format!(
            "git cat-file --batch failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }

    let mut cursor = &output.stdout[..];
    let mut blobs = HashMap::with_capacity(ids.len());
    for _ in 0..ids.len() {
        let header_end = cursor
            .iter()
            .position(|&byte| byte == b'\n')
            .ok_or_else(|| "truncated git cat-file header".to_string())?;
        let header = String::from_utf8_lossy(&cursor[..header_end]);
        cursor = &cursor[header_end + 1..];
        let mut parts = header.split_whitespace();
        let (Some(id), Some(kind), Some(size)) = (parts.next(), parts.next(), parts.next()) else {
            return Err(format!("unexpected git cat-file header: {header}"));
        };
        let size = size
            .parse::<usize>()
            .map_err(|_| format!("invalid git object size: {size}"))?;
        if cursor.len() < size {
            return Err(format!("truncated git object {id}"));
        }
        let data = cursor[..size].to_vec();
        cursor = &cursor[size..];
        if cursor.first() == Some(&b'\n') {
            cursor = &cursor[1..];
        }
        if kind == "blob" {
            blobs.insert(id.to_string(), data);
        }
    }

    Ok(blobs)
}

/// Maps blob object ids to all paths where they appear.
fn blob_paths(repo: &Path) -> HashMap<String, BTreeSet<String>> {
    let Ok(output) = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["rev-list", "--objects", "--all"])
        .output()
    else {
        return HashMap::new();
    };
    if !output.status.success() {
        return HashMap::new();
    }

    let mut paths: HashMap<String, BTreeSet<String>> = HashMap::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let Some((id, path)) = line.split_once(' ') else {
            continue;
        };
        if path.is_empty() {
            continue;
        }
        paths
            .entry(id.to_string())
            .or_default()
            .insert(path.to_string());
    }
    paths
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn git(dir: &Path, args: &[&str]) -> bool {
        Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .output()
            .map(|output| output.status.success())
            .unwrap_or(false)
    }

    fn git_available() -> bool {
        Command::new("git")
            .arg("--version")
            .output()
            .map(|output| output.status.success())
            .unwrap_or(false)
    }

    #[test]
    fn loads_many_blobs_without_deadlock() {
        if !git_available() {
            return;
        }

        let dir = std::env::temp_dir().join(format!("cdc-lab-git-many-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert!(git(&dir, &["init", "--quiet"]));
        assert!(git(&dir, &["config", "user.email", "cdc@example.invalid"]));
        assert!(git(&dir, &["config", "user.name", "cdc-lab"]));
        for index in 0..300 {
            let mut data = vec![b'x'; 1024];
            data[0] = index as u8;
            data[1] = (index >> 8) as u8;
            fs::write(dir.join(format!("file-{index:03}.txt")), data).unwrap();
        }
        assert!(git(&dir, &["add", "."]));
        assert!(git(&dir, &["commit", "--quiet", "-m", "many"]));

        let files = load_git_blobs(&dir, &GitCorpusOptions::default()).unwrap();
        assert_eq!(files.len(), 300);
        assert!(files.iter().all(|file| file.category == Category::Text));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_historical_blobs() {
        if !git_available() {
            return;
        }

        let dir = std::env::temp_dir().join(format!("cdc-lab-git-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert!(git(&dir, &["init", "--quiet"]));
        assert!(git(&dir, &["config", "user.email", "cdc@example.invalid"]));
        assert!(git(&dir, &["config", "user.name", "cdc-lab"]));
        fs::write(dir.join("file.txt"), b"first version").unwrap();
        assert!(git(&dir, &["add", "file.txt"]));
        assert!(git(&dir, &["commit", "--quiet", "-m", "first"]));
        fs::write(dir.join("file.txt"), b"second version with more bytes").unwrap();
        assert!(git(&dir, &["add", "file.txt"]));
        assert!(git(&dir, &["commit", "--quiet", "-m", "second"]));

        let files = load_git_blobs(&dir, &GitCorpusOptions::default()).unwrap();
        let joined: Vec<Vec<u8>> = files.iter().map(|file| file.data.clone()).collect();
        assert!(joined.iter().any(|data| data == b"first version"));
        assert!(joined
            .iter()
            .any(|data| data == b"second version with more bytes"));
        assert!(files.iter().all(|file| file.category == Category::Text));
        assert!(files.iter().all(|file| file.id.contains("file.txt@")));
        let _ = fs::remove_dir_all(&dir);
    }
}
