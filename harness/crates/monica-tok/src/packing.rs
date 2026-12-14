//! uint16 little-endian binary shard packer and repository-DAG context packer.
//!
//! Emits the exact `src/data/shard.py` layout:
//! - `part-NNNNN.bin`    uint16 little-endian token ids
//! - `part-NNNNN.bounds` uint8 document-start flags (`1` at start, else `0`)
//! - `manifest.json`     canonical sorted-key LF JSON metadata

use crate::fim::{transform as fim_transform, FimOptions, FimStats};
use crate::tokenizer::Tokenizer;
use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PackingError {
    #[error("invalid pack argument: {0}")]
    InvalidArgument(String),
    #[error("token id {0} out of uint16 range [0, 65535] (is the tokenizer artifact consistent with this data?)")]
    TokenOutOfRange(usize),
    #[error("pack I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("pack JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Per-shard metadata. Field order is ASCII-alphabetical (`n_sequences`, `n_tokens`, `name`)
/// for canonical sorted-key JSON output matching Swift's `.sortedKeys`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardInfo {
    pub n_sequences: usize,
    pub n_tokens: usize,
    pub name: String,
}

/// Pack output manifest. Field order is ASCII-alphabetical for canonical sorted-key LF JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub dtype: String,
    pub n_documents: usize,
    pub n_sequences: usize,
    pub n_tokens: usize,
    pub seq_len: usize,
    pub shards: Vec<ShardInfo>,
    pub tokenizer: String,
}

/// Single file entry inside a repository manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoFileEntry {
    pub path: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub tokens: Option<Vec<usize>>,
}

impl RepoFileEntry {
    pub fn file_text(&self) -> &str {
        self.content
            .as_deref()
            .or(self.text.as_deref())
            .unwrap_or("")
    }
}

/// Multi-file repository project manifest (#359).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RepoProject {
    pub repo: String,
    pub files: Vec<RepoFileEntry>,
}

impl<'de> Deserialize<'de> for RepoProject {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Raw {
            repo: Option<String>,
            repo_name: Option<String>,
            files: Vec<RepoFileEntry>,
        }
        let raw = Raw::deserialize(deserializer)?;
        let repo = raw
            .repo
            .or(raw.repo_name)
            .unwrap_or_else(|| "repo".to_string());
        Ok(Self {
            repo,
            files: raw.files,
        })
    }
}

/// Document token stream with explicit boundary-reset control.
#[derive(Debug, Clone)]
pub struct PackedDoc {
    pub tokens: Vec<usize>,
    pub is_boundary: bool,
}

impl PackedDoc {
    pub fn new(tokens: Vec<usize>, is_boundary: bool) -> Self {
        Self {
            tokens,
            is_boundary,
        }
    }
}

/// Pack per-document token id lists (EOS already appended by caller) into uint16 shards.
pub fn pack(
    docs: &[Vec<usize>],
    out_dir: &Path,
    seq_len: usize,
    shard_size_mb: usize,
    tokenizer: &str,
    chunk_align: Option<usize>,
    pad_id: usize,
) -> Result<Manifest, PackingError> {
    let packed: Vec<PackedDoc> = docs
        .iter()
        .map(|t| PackedDoc::new(t.clone(), true))
        .collect();
    pack_documents(
        &packed,
        out_dir,
        seq_len,
        shard_size_mb,
        tokenizer,
        chunk_align,
        pad_id,
    )
}

/// Core packing engine with per-document boundary reset control.
pub fn pack_documents(
    documents: &[PackedDoc],
    out_dir: &Path,
    seq_len: usize,
    shard_size_mb: usize,
    tokenizer: &str,
    chunk_align: Option<usize>,
    pad_id: usize,
) -> Result<Manifest, PackingError> {
    if seq_len == 0 {
        return Err(PackingError::InvalidArgument(format!(
            "seqLen must be positive, got {seq_len}"
        )));
    }
    if let Some(ca) = chunk_align {
        if ca == 0 {
            return Err(PackingError::InvalidArgument(format!(
                "chunkAlign must be positive, got {ca}"
            )));
        }
        if !seq_len.is_multiple_of(ca) {
            return Err(PackingError::InvalidArgument(format!(
                "seqLen {seq_len} must be a multiple of chunkAlign {ca}"
            )));
        }
    }
    if shard_size_mb == 0 {
        return Err(PackingError::InvalidArgument(format!(
            "shardSizeMB must be positive, got {shard_size_mb}"
        )));
    }
    let byte_budget = shard_size_mb.checked_mul(1usize << 20).ok_or_else(|| {
        PackingError::InvalidArgument(format!("shardSizeMB {shard_size_mb} is too large"))
    })?;

    std::fs::create_dir_all(out_dir)?;

    let bytes_per_token = 2usize;
    let mut budget = (byte_budget / bytes_per_token).max(seq_len);
    budget -= budget % seq_len;

    let mut tok_buf: Vec<u16> = Vec::new();
    let mut bnd_buf: Vec<u8> = Vec::new();
    let mut shards: Vec<ShardInfo> = Vec::new();
    let mut idx = 0usize;
    let mut n_docs = 0usize;
    let mut n_seqs = 0usize;
    let mut n_tokens = 0usize;

    let mut emit = |count: usize,
                    tok_buf: &mut Vec<u16>,
                    bnd_buf: &mut Vec<u8>,
                    shards: &mut Vec<ShardInfo>|
     -> Result<(), PackingError> {
        let name = format!("part-{idx:05}");
        let bin_path = out_dir.join(format!("{name}.bin"));
        let bounds_path = out_dir.join(format!("{name}.bounds"));

        let mut bin_bytes = Vec::with_capacity(count * bytes_per_token);
        for &tok in &tok_buf[..count] {
            bin_bytes.extend_from_slice(&tok.to_le_bytes());
        }
        std::fs::write(&bin_path, &bin_bytes)?;
        std::fs::write(&bounds_path, &bnd_buf[..count])?;

        let seq = count / seq_len;
        shards.push(ShardInfo {
            n_sequences: seq,
            n_tokens: count,
            name,
        });
        idx += 1;
        n_seqs += seq;
        n_tokens += count;
        n_docs += bnd_buf[..count]
            .iter()
            .map(|&b| usize::from(b))
            .sum::<usize>();
        tok_buf.drain(..count);
        bnd_buf.drain(..count);
        Ok(())
    };

    for doc in documents {
        if doc.tokens.is_empty() {
            continue;
        }
        let mut ids = doc.tokens.clone();
        if let Some(ca) = chunk_align {
            let rem = ids.len() % ca;
            if rem != 0 {
                ids.resize(ids.len() + (ca - rem), pad_id);
            }
        }
        for &v in &ids {
            let u = u16::try_from(v).map_err(|_| PackingError::TokenOutOfRange(v))?;
            tok_buf.push(u);
        }
        bnd_buf.push(u8::from(doc.is_boundary));
        if ids.len() > 1 {
            bnd_buf.resize(bnd_buf.len() + ids.len() - 1, 0);
        }
        while tok_buf.len() >= budget {
            emit(budget, &mut tok_buf, &mut bnd_buf, &mut shards)?;
        }
    }

    let full = (tok_buf.len() / seq_len) * seq_len;
    if full > 0 {
        emit(full, &mut tok_buf, &mut bnd_buf, &mut shards)?;
    }

    let manifest = Manifest {
        dtype: "uint16".to_string(),
        n_documents: n_docs,
        n_sequences: n_seqs,
        n_tokens,
        seq_len,
        shards,
        tokenizer: tokenizer.to_string(),
    };
    let json = serde_json::to_string_pretty(&manifest)?.replace("\r\n", "\n");
    std::fs::write(out_dir.join("manifest.json"), json.as_bytes())?;
    Ok(manifest)
}

/// Pack topologically sorted files from repository manifests contiguously into large windows.
///
/// `.bounds = 1` is placed ONLY at the start of each repository, suppressing boundary resets
/// between dependent files in the same repository.
#[allow(clippy::too_many_arguments)]
pub fn pack_repos(
    repos: &[RepoProject],
    tokenizer: &Tokenizer,
    out_dir: &Path,
    seq_len: usize,
    shard_size_mb: usize,
    chunk_align: Option<usize>,
    pad_id: usize,
    fim_options: Option<&FimOptions>,
) -> Result<Manifest, PackingError> {
    if seq_len == 0 {
        return Err(PackingError::InvalidArgument(format!(
            "seqLen must be positive, got {seq_len}"
        )));
    }
    let mut docs: Vec<PackedDoc> = Vec::new();
    let eos = tokenizer.eos_token_id;
    let mut fim_stats = FimStats::default();
    let mut doc_index = 0usize;

    for repo in repos {
        if repo.files.is_empty() {
            continue;
        }
        let mut repo_tokens = tokenizer.encode_repo_header(&repo.repo);
        for file in &repo.files {
            repo_tokens.extend(tokenizer.encode_file_separator(&file.path));
            if let Some(toks) = &file.tokens {
                repo_tokens.extend_from_slice(toks);
            } else if let Some(opts) = fim_options.filter(|o| o.is_enabled()) {
                let f_tokens =
                    fim_transform(file.file_text(), doc_index, tokenizer, opts, &mut fim_stats);
                repo_tokens.extend(f_tokens);
            } else {
                tokenizer.encode_into(file.file_text(), &mut repo_tokens);
            }
            doc_index += 1;
        }
        repo_tokens.push(eos);
        docs.push(PackedDoc::new(repo_tokens, true));
    }

    pack_documents(
        &docs,
        out_dir,
        seq_len,
        shard_size_mb,
        "code",
        chunk_align,
        pad_id,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trainer::train;
    use tempfile::TempDir;

    fn test_tokenizer() -> Tokenizer {
        let base = [
            "function add(a: number, b: number): number { return a + b; }",
            "const greet = (name: string): string => `hello ${name}`;",
            "interface Point { x: number; y: number; }",
            "export class Vec { constructor(public x: number, public y: number) {} }",
            "for (let i = 0; i < 1000; i++) { total += values[i]; }",
        ];
        let corpus: Vec<String> = (0..40)
            .flat_map(|_| base.iter().map(|s| (*s).to_string()))
            .collect();
        let specials: Vec<String> = [
            "<|endoftext|>",
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
            "<|fim_pad|>",
            "<mask|>",
            "<|repo_name|>",
            "<|file_sep|>",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let fmt = train(&corpus, 1000, &specials, 1);
        Tokenizer::from_format(&fmt).unwrap()
    }

    #[test]
    fn standard_packing_and_error_paths() {
        let tok = test_tokenizer();
        let docs = ["function f(x: number) { return x + 1; }", "const y = f(2);"];
        let tokenized: Vec<Vec<usize>> = docs
            .iter()
            .map(|d| {
                let mut ids = tok.encode(d);
                ids.push(tok.eos_token_id);
                ids
            })
            .collect();

        let dir = TempDir::new().unwrap();
        let m = pack(&tokenized, dir.path(), 16, 1, "code", None, 0).unwrap();
        assert_eq!(m.dtype, "uint16");
        assert_eq!(m.n_tokens % 16, 0);
        assert_eq!(m.n_sequences, m.n_tokens / 16);
        let mut total_bytes = 0usize;
        for s in &m.shards {
            let bin = std::fs::read(dir.path().join(format!("{}.bin", s.name))).unwrap();
            let bounds = std::fs::read(dir.path().join(format!("{}.bounds", s.name))).unwrap();
            assert_eq!(bin.len(), s.n_tokens * 2);
            assert_eq!(bounds.len(), s.n_tokens);
            total_bytes += bin.len();
        }
        assert_eq!(total_bytes, m.n_tokens * 2);
        assert!(dir.path().join("manifest.json").exists());

        // Error paths
        assert!(pack(&[vec![1]], dir.path(), 0, 1, "code", None, 0).is_err());
        assert!(pack(&[vec![70000]], dir.path(), 8, 1, "code", None, 0).is_err());
        assert!(pack(&[vec![1]], dir.path(), 8, 0, "code", None, 0).is_err());
        assert!(pack(&[vec![1]], dir.path(), 8, usize::MAX, "code", None, 0).is_err());
        assert!(pack(&[vec![1]], dir.path(), 16, 1, "code", Some(6), 0).is_err());
    }

    #[test]
    fn repo_dag_packing_suppresses_internal_boundaries() {
        let tok = test_tokenizer();
        let repo = RepoProject {
            repo: "test-repo".to_string(),
            files: vec![
                RepoFileEntry {
                    path: "src/types.ts".to_string(),
                    content: Some("export interface Config { timeout: number; }".to_string()),
                    text: None,
                    tokens: None,
                },
                RepoFileEntry {
                    path: "src/client.ts".to_string(),
                    content: Some(
                        "import { Config } from \"./types\"; export function connect() {}"
                            .to_string(),
                    ),
                    text: None,
                    tokens: None,
                },
            ],
        };

        let dir = TempDir::new().unwrap();
        let m = pack_repos(&[repo], &tok, dir.path(), 32, 1, None, 0, None).unwrap();
        assert!(m.n_sequences >= 1);

        let bin = std::fs::read(dir.path().join("part-00000.bin")).unwrap();
        let bounds = std::fs::read(dir.path().join("part-00000.bounds")).unwrap();
        assert_eq!(bin.len() / 2, bounds.len());
        assert_eq!(bounds[0], 1, "repository must start with boundary 1");
        assert_eq!(
            bounds[1..].iter().filter(|&&b| b == 1).count(),
            0,
            "internal boundaries must be suppressed"
        );
    }

    #[test]
    fn alignment_bounds_monotonicity_pad_overflow_and_repo_determinism() {
        let tok = test_tokenizer();
        let dir = TempDir::new().unwrap();

        // pad_id > 65535 with chunk_align must fail with TokenOutOfRange.
        assert!(matches!(
            pack(&[vec![1, 2, 3]], dir.path(), 16, 1, "code", Some(8), 70000),
            Err(PackingError::TokenOutOfRange(70000))
        ));

        // chunk_align pads each document to a multiple of 4 and preserves binary/bounds invariants.
        let docs: Vec<Vec<usize>> = (0..12)
            .map(|i| vec![10 + i, 20 + i, 30 + i, 40 + i, 0])
            .collect();
        let aligned_dir = TempDir::new().unwrap();
        let m = pack(&docs, aligned_dir.path(), 16, 1, "code", Some(4), 0).unwrap();
        assert_eq!(m.n_tokens % 16, 0);
        let manifest_raw = std::fs::read(aligned_dir.path().join("manifest.json")).unwrap();
        assert!(
            !manifest_raw.contains(&b'\r'),
            "manifest.json must use LF line endings"
        );

        let mut cumulative_docs = 0usize;
        for s in &m.shards {
            assert_eq!(s.n_tokens % 16, 0);
            let bounds =
                std::fs::read(aligned_dir.path().join(format!("{}.bounds", s.name))).unwrap();
            assert_eq!(bounds.len(), s.n_tokens);
            let prev = cumulative_docs;
            for &b in &bounds {
                assert!(b <= 1, "bounds byte must be 0 or 1, got {b}");
                cumulative_docs += usize::from(b);
            }
            assert!(cumulative_docs >= prev);
        }
        assert_eq!(cumulative_docs, m.n_documents);

        // Multi-repo packing with cyclic-import files is bit-identical across runs.
        let cyclic_repos = vec![
            RepoProject {
                repo: "acme/cyclic-a".to_string(),
                files: vec![
                    RepoFileEntry {
                        path: "a.ts".to_string(),
                        content: Some(
                            "import { b } from './b'; export const a = () => b();\n".into(),
                        ),
                        text: None,
                        tokens: None,
                    },
                    RepoFileEntry {
                        path: "b.ts".to_string(),
                        content: Some(
                            "import { a } from './a'; export const b = () => a();\n".into(),
                        ),
                        text: None,
                        tokens: None,
                    },
                ],
            },
            RepoProject {
                repo: "acme/cyclic-b".to_string(),
                files: vec![RepoFileEntry {
                    path: "index.ts".to_string(),
                    content: Some("export const ok = true;\n".into()),
                    text: None,
                    tokens: None,
                }],
            },
        ];
        let r1 = TempDir::new().unwrap();
        let r2 = TempDir::new().unwrap();
        let m1 = pack_repos(&cyclic_repos, &tok, r1.path(), 32, 1, None, 0, None).unwrap();
        let m2 = pack_repos(&cyclic_repos, &tok, r2.path(), 32, 1, None, 0, None).unwrap();
        assert_eq!(m1, m2);
        assert_eq!(
            std::fs::read(r1.path().join("part-00000.bin")).unwrap(),
            std::fs::read(r2.path().join("part-00000.bin")).unwrap()
        );
        assert_eq!(
            std::fs::read(r1.path().join("part-00000.bounds")).unwrap(),
            std::fs::read(r2.path().join("part-00000.bounds")).unwrap()
        );
        assert_eq!(
            std::fs::read(r1.path().join("manifest.json")).unwrap(),
            std::fs::read(r2.path().join("manifest.json")).unwrap()
        );
    }
}
