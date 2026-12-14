//! Deterministic safety gates: SHA-256 read-before-write registry and workspace containment.
//!
//! Enforces two hard invariants on every file mutation:
//! 1. **Workspace containment**: delegates path resolution and symlink escape checks to
//!    [`gorgon_tools::WorkspaceRoot`] across Linux, macOS, and Windows.
//! 2. **Read-before-write**: tracks every file read in the active session by its canonical
//!    workspace-relative POSIX path and SHA-256 content digest, rejecting blind edits to
//!    existing unread files.
//!
//! Zero live LSP primitives (`tsserver`, `tsc`, `diagnostics`) are invoked here.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use gorgon_tools::WorkspaceRoot;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::AgentError;

/// Record of a workspace file read or written during an active agent session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileReadRecord {
    /// Workspace-relative POSIX path (e.g. `"src/lib.rs"`).
    pub path: String,
    /// Lowercase hex SHA-256 digest of the file content at last read/write.
    pub sha256: String,
    /// Unix timestamp in seconds when the record was captured.
    pub read_at: f64,
    /// Content size in bytes.
    pub size_bytes: usize,
}

/// Computes the lowercase hex SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn unix_timestamp_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn normalize_key(rel_path: &str) -> String {
    let replaced = rel_path.trim().replace('\\', "/");
    let parts: Vec<&str> = replaced
        .split('/')
        .filter(|seg| !seg.is_empty() && *seg != ".")
        .collect();
    parts.join("/")
}

/// Session-scoped registry tracking read files and their SHA-256 content digests.
#[derive(Debug, Default, Clone)]
pub struct FileReadRegistry {
    records: BTreeMap<String, FileReadRecord>,
}

impl FileReadRegistry {
    /// Creates an empty session read registry.
    pub fn new() -> Self {
        Self {
            records: BTreeMap::new(),
        }
    }

    /// Registers a file read operation and records its SHA-256 digest.
    pub fn register_read(&mut self, rel_path: &str, content: &[u8]) -> FileReadRecord {
        let key = normalize_key(rel_path);
        let rec = FileReadRecord {
            path: key.clone(),
            sha256: sha256_hex(content),
            read_at: unix_timestamp_secs(),
            size_bytes: content.len(),
        };
        self.records.insert(key, rec.clone());
        rec
    }

    /// Registers a completed file write/edit mutation and updates its SHA-256 digest.
    pub fn register_write(&mut self, rel_path: &str, content: &[u8]) -> FileReadRecord {
        let key = normalize_key(rel_path);
        let rec = FileReadRecord {
            path: key.clone(),
            sha256: sha256_hex(content),
            read_at: unix_timestamp_secs(),
            size_bytes: content.len(),
        };
        self.records.insert(key, rec.clone());
        rec
    }

    /// Returns `true` if `rel_path` has been read (or written) in the current session.
    pub fn is_read(&self, rel_path: &str) -> bool {
        self.records.contains_key(&normalize_key(rel_path))
    }

    /// Returns the recorded SHA-256 digest for `rel_path`, if present.
    pub fn get_hash(&self, rel_path: &str) -> Option<&str> {
        self.records
            .get(&normalize_key(rel_path))
            .map(|r| r.sha256.as_str())
    }

    /// Returns the full [`FileReadRecord`] for `rel_path`, if present.
    pub fn get_record(&self, rel_path: &str) -> Option<&FileReadRecord> {
        self.records.get(&normalize_key(rel_path))
    }

    /// Enforces read-before-write for an existing file path.
    ///
    /// Returns `Ok(())` if the file has already been read in this session, or
    /// [`AgentError::Safety`] rejecting the blind edit.
    pub fn require_read_before_write(&self, rel_path: &str) -> Result<(), AgentError> {
        let key = normalize_key(rel_path);
        if self.records.contains_key(&key) {
            Ok(())
        } else {
            Err(AgentError::Safety(format!(
                "read-before-write violation: file `{key}` must be read in this session before editing"
            )))
        }
    }

    /// Enforces both read-before-write and SHA-256 content freshness for an existing file.
    ///
    /// Rejects the edit if the file has not been read in this session OR if its on-disk
    /// bytes have changed externally since the last recorded read/write.
    pub fn verify_read_and_unchanged(
        &self,
        rel_path: &str,
        current_content: &[u8],
    ) -> Result<(), AgentError> {
        let key = normalize_key(rel_path);
        let Some(rec) = self.records.get(&key) else {
            return Err(AgentError::Safety(format!(
                "read-before-write violation: file `{key}` must be read in this session before editing"
            )));
        };
        let actual_hash = sha256_hex(current_content);
        if actual_hash != rec.sha256 {
            return Err(AgentError::Safety(format!(
                "stale file hash: `{key}` was modified externally since last read (expected sha256 {}, found {actual_hash}); re-read before editing",
                rec.sha256
            )));
        }
        Ok(())
    }

    /// Clears all session read records.
    pub fn clear(&mut self) {
        self.records.clear();
    }

    /// Returns the number of tracked files.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Returns `true` when no files have been tracked.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Returns a snapshot of all active read records keyed by normalized POSIX path.
    pub fn all_records(&self) -> &BTreeMap<String, FileReadRecord> {
        &self.records
    }
}

/// Validates that `requested` resolves inside `workspace` (existing file/dir) and returns
/// `(canonical_path, workspace_relative_posix_path)`.
pub fn resolve_contained_existing(
    workspace: &WorkspaceRoot,
    requested: impl AsRef<Path>,
) -> Result<(PathBuf, String), AgentError> {
    let resolved = workspace
        .resolve_existing(requested.as_ref())
        .map_err(|err| AgentError::Safety(err.to_string()))?;
    let rel = workspace
        .to_relative_posix(&resolved)
        .map_err(|err| AgentError::Safety(err.to_string()))?;
    Ok((resolved, rel))
}

/// Validates that `requested` resolves inside `workspace` for writing (existing or new file)
/// and returns `(resolved_path, workspace_relative_posix_path)`.
pub fn resolve_contained_for_write(
    workspace: &WorkspaceRoot,
    requested: impl AsRef<Path>,
) -> Result<(PathBuf, String), AgentError> {
    let resolved = workspace
        .resolve_for_write(requested.as_ref())
        .map_err(|err| AgentError::Safety(err.to_string()))?;
    let rel = workspace
        .to_relative_posix(&resolved)
        .map_err(|err| AgentError::Safety(err.to_string()))?;
    Ok((resolved, rel))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn unread_existing_file_is_rejected_until_read_and_hash_updates_on_write() {
        let mut reg = FileReadRegistry::new();
        assert!(reg.is_empty());
        assert!(!reg.is_read("src/app.py"));

        let err = reg.require_read_before_write("src/app.py").unwrap_err();
        assert!(
            err.to_string().contains("read-before-write"),
            "unexpected error: {err}"
        );

        let initial = b"def add(a, b):\n    return a - b\n";
        let r1 = reg.register_read("./src\\app.py", initial);
        assert_eq!(r1.path, "src/app.py");
        assert_eq!(r1.size_bytes, initial.len());
        assert_eq!(r1.sha256, sha256_hex(initial));
        assert!(reg.is_read("src/app.py"));
        assert!(reg.require_read_before_write("src/app.py").is_ok());

        let updated = b"def add(a, b):\n    return a + b\n";
        let r2 = reg.register_write("src/app.py", updated);
        assert_ne!(r1.sha256, r2.sha256);
        assert_eq!(reg.get_hash("src/app.py"), Some(r2.sha256.as_str()));
        assert_eq!(reg.len(), 1);
    }

    #[test]
    fn containment_rejects_traversal_and_external_absolute_paths() {
        let dir = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        fs::write(dir.path().join("inside.txt"), "ok").unwrap();
        let outside_file = outside.path().join("secret.txt");
        fs::write(&outside_file, "nope").unwrap();

        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let (resolved, rel) = resolve_contained_existing(&ws, "inside.txt").unwrap();
        assert!(resolved.ends_with("inside.txt"));
        assert_eq!(rel, "inside.txt");

        assert!(resolve_contained_existing(&ws, "../secret.txt").is_err());
        assert!(resolve_contained_existing(&ws, &outside_file).is_err());
        assert!(resolve_contained_for_write(&ws, "../../escape.txt").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn containment_rejects_external_symlink() {
        use std::os::unix::fs::symlink;

        let dir = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let outside_file = outside.path().join("secret.txt");
        fs::write(&outside_file, "secret").unwrap();

        let link_path = dir.path().join("escape_link.txt");
        symlink(&outside_file, &link_path).unwrap();

        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        assert!(resolve_contained_existing(&ws, "escape_link.txt").is_err());
        assert!(resolve_contained_for_write(&ws, "escape_link.txt").is_err());
    }

    #[test]
    fn external_modification_detected_via_sha256_and_path_variants_normalize_consistently() {
        let mut reg = FileReadRegistry::new();
        let original = b"fn main() { println!(\"v1\"); }\n";
        reg.register_read("././src\\./nested//main.rs", original);

        // Equivalent Windows/POSIX path representations must hit the same registry entry.
        for variant in [
            "src/nested/main.rs",
            "./src/nested/main.rs",
            "src\\nested\\main.rs",
            ".\\src\\./nested//main.rs",
        ] {
            assert!(reg.is_read(variant), "variant `{variant}` not recognized");
            assert!(reg.verify_read_and_unchanged(variant, original).is_ok());
        }

        // External modification must be rejected with stale_file_hash / sha256 mismatch.
        let externally_modified = b"fn main() { println!(\"external\"); }\n";
        let err = reg
            .verify_read_and_unchanged("src/nested/main.rs", externally_modified)
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("stale file hash") && msg.contains("sha256"),
            "unexpected error: {msg}"
        );

        // Re-reading refreshes the digest and unlocks editing again.
        reg.register_read("src/nested/main.rs", externally_modified);
        assert!(reg
            .verify_read_and_unchanged("./src\\nested/main.rs", externally_modified)
            .is_ok());
    }

    #[test]
    fn randomized_file_read_registry_state_machine_preserves_invariants() {
        // Deterministic LCG PRNG (no external crate needed).
        let mut seed: u64 = 0x5EED_CAFE_1234_5678;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let canonical_paths = ["a.rs", "src/lib.rs", "src/deep/mod.rs", "README.md"];
        let mut reg = FileReadRegistry::new();
        let mut oracle_hashes: BTreeMap<String, String> = BTreeMap::new();
        let mut disk_contents: BTreeMap<String, Vec<u8>> = canonical_paths
            .iter()
            .map(|p| (p.to_string(), format!("init-{p}").into_bytes()))
            .collect();

        for step in 0..200u64 {
            let idx = (next_u64() as usize) % canonical_paths.len();
            let canon = canonical_paths[idx];
            // Randomly decorate path with Windows/POSIX/dot segments.
            let variant = match next_u64() % 5 {
                0 => canon.to_string(),
                1 => format!("./{canon}"),
                2 => format!("././{}", canon.replace('/', "\\")),
                3 => canon.replace('/', "//./"),
                _ => format!("  .\\{}  ", canon.replace('/', "\\")),
            };

            match next_u64() % 5 {
                0 => {
                    // Read current disk content.
                    let bytes = disk_contents[canon].clone();
                    reg.register_read(&variant, &bytes);
                    oracle_hashes.insert(canon.to_string(), sha256_hex(&bytes));
                }
                1 => {
                    // External modification on disk (registry NOT updated).
                    let new_bytes = format!("ext-{step}-{}", next_u64()).into_bytes();
                    disk_contents.insert(canon.to_string(), new_bytes);
                }
                2 => {
                    // Verify read + unchanged against oracle.
                    let cur = &disk_contents[canon];
                    let res = reg.verify_read_and_unchanged(&variant, cur);
                    let expected_ok = oracle_hashes
                        .get(canon)
                        .map(|h| *h == sha256_hex(cur))
                        .unwrap_or(false);
                    assert_eq!(
                        res.is_ok(),
                        expected_ok,
                        "mismatch at step {step} on {variant}"
                    );
                }
                3 => {
                    // Simulated write (updates both disk and registry).
                    let new_bytes = format!("write-{step}").into_bytes();
                    disk_contents.insert(canon.to_string(), new_bytes.clone());
                    reg.register_write(&variant, &new_bytes);
                    oracle_hashes.insert(canon.to_string(), sha256_hex(&new_bytes));
                }
                _ => {
                    // Occasional reset.
                    if step % 37 == 0 {
                        reg.clear();
                        oracle_hashes.clear();
                    }
                }
            }

            assert_eq!(reg.len(), oracle_hashes.len());
            for (k, h) in &oracle_hashes {
                assert_eq!(reg.get_hash(k), Some(h.as_str()));
            }
        }
    }
}
