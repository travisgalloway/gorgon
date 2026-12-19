//! `gorgon-tokenize` — cross-platform CLI for the Gorgon code tokenizer and shard packer.
//!
//! Subcommands:
//!   gorgon-tokenize train  --in <corpus> --out <tokenizer.json> [--vocab-size 49152]
//!   gorgon-tokenize encode --tokenizer <tokenizer.json> [--in <file>] [--json]
//!   gorgon-tokenize decode --tokenizer <tokenizer.json> [--in <file>]
//!   gorgon-tokenize pack   --tokenizer <tokenizer.json> --in <parquet|jsonl|txt|dir> --out <dir>
//!                          [--seq-len 8192] [--shard-size-mb 512] [--chunk-align N]
//!                          [--fim-rate 0.0] [--fim-seed 0] [--fim-mode psm|spm|joint|off]
//!                          [--repo-manifest <path>] [--repo <name>]
//!   gorgon-tokenize stats  --tokenizer <tokenizer.json> --in <jsonl> [--json]

use gorgon_tok::fim::{transform as fim_transform, FimMode, FimOptions, FimStats};
use gorgon_tok::format::DEFAULT_SPECIAL_TOKENS;
use gorgon_tok::packing::{pack, pack_repos, RepoFileEntry, RepoProject};
use gorgon_tok::parquet::read_string_column;
use gorgon_tok::pretokenizer::pretokenize;
use gorgon_tok::tokenizer::Tokenizer;
use gorgon_tok::trainer::train_with_options;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::io::{self, BufRead, Read};
use std::path::{Path, PathBuf};
use std::process;
use std::str::FromStr;
use walkdir::WalkDir;

const SPECIAL_TOKENS: &[&str] = &DEFAULT_SPECIAL_TOKENS;
const DEFAULT_VOCAB_SIZE: usize = 49152;
const DEFAULT_DIGIT_GROUP: usize = 1;

fn fail(msg: &str) -> ! {
    eprintln!("error: {msg}");
    process::exit(1);
}

fn warn(msg: &str) {
    eprintln!("warning: {msg}");
}

/// Minimal `--flag value` parser matching the original Swift CLI. Bare flags map to `""`.
fn parse_flags(args: &[String]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let Some(key) = a.strip_prefix("--") else {
            i += 1;
            continue;
        };
        if i + 1 < args.len() && !args[i + 1].starts_with("--") {
            out.insert(key.to_string(), args[i + 1].clone());
            i += 2;
        } else {
            out.insert(key.to_string(), String::new());
            i += 1;
        }
    }
    out
}

fn read_stdin() -> String {
    let mut buf = Vec::new();
    if let Err(e) = io::stdin().read_to_end(&mut buf) {
        fail(&format!("cannot read stdin: {e}"));
    }
    String::from_utf8_lossy(&buf).into_owned()
}

fn usize_flag(flags: &HashMap<String, String>, name: &str, default: usize) -> usize {
    let Some(raw) = flags.get(name).filter(|s| !s.is_empty()) else {
        return default;
    };
    match raw.parse::<usize>() {
        Ok(v) => v,
        Err(_) => fail(&format!("--{name} must be an integer, got '{raw}'")),
    }
}

fn u64_flag(flags: &HashMap<String, String>, name: &str, default: u64) -> u64 {
    let Some(raw) = flags.get(name).filter(|s| !s.is_empty()) else {
        return default;
    };
    match raw.parse::<u64>() {
        Ok(v) => v,
        Err(_) => fail(&format!(
            "--{name} must be a non-negative integer in [0, {}], got '{raw}'",
            u64::MAX
        )),
    }
}

fn rate_basis_points(flags: &HashMap<String, String>, name: &str) -> u32 {
    let Some(raw) = flags.get(name).filter(|s| !s.is_empty()) else {
        return 0;
    };
    let v: f64 = match raw.parse::<f64>() {
        Ok(v) if v.is_finite() => v,
        _ => fail(&format!("--{name} must be a number in [0, 1], got '{raw}'")),
    };
    if !(0.0..=1.0).contains(&v) {
        fail(&format!("--{name} must be in [0, 1], got '{raw}'"));
    }
    let bp = (v * 10000.0).round() as u32;
    if bp > 0 && !(4000..=5000).contains(&bp) {
        warn(&format!(
            "--{name} {raw} is outside the intended 0.4–0.5 FIM band (#215); proceeding"
        ));
    }
    bp
}

fn read_input(flags: &HashMap<String, String>) -> String {
    let Some(path) = flags.get("in") else {
        return read_stdin();
    };
    match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(_) => fail(&format!("cannot read --in file {path}")),
    }
}

/// Normalize a path to POSIX `/` separators for deterministic cross-OS sorting and repo headers.
fn posix_path(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

fn read_docs(path_str: &str) -> Vec<String> {
    let path = Path::new(path_str);
    if path.is_dir() {
        let exts = [
            "ts", "tsx", "js", "jsx", "py", "txt", "md", "json", "swift", "parquet",
        ];
        let mut files: Vec<(String, PathBuf)> = WalkDir::new(path)
            .into_iter()
            .filter_map(Result::ok)
            .filter(|e| e.file_type().is_file())
            .filter(|e| {
                e.path()
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| exts.contains(&ext))
            })
            .map(|e| {
                let rel = e.path().strip_prefix(path).unwrap_or(e.path());
                (posix_path(rel), e.into_path())
            })
            .collect();
        files.sort_by(|a, b| a.0.cmp(&b.0));

        let parquet_files: Vec<&PathBuf> = files
            .iter()
            .filter(|(_, p)| p.extension().and_then(|s| s.to_str()) == Some("parquet"))
            .map(|(_, p)| p)
            .collect();

        if !parquet_files.is_empty() {
            let mut docs = Vec::new();
            let mut total_nulls = 0usize;
            for f in parquet_files {
                match read_string_column(f, "text") {
                    Ok((d, nulls)) => {
                        docs.extend(d);
                        total_nulls += nulls;
                    }
                    Err(e) => fail(&format!("cannot read Parquet {}: {e}", f.display())),
                }
            }
            if total_nulls > 0 {
                warn(&format!(
                    "skipped {total_nulls} null `text` row(s) under {path_str}"
                ));
            }
            return docs;
        }

        let mut docs = Vec::new();
        let mut skipped = 0usize;
        for (_, f) in files {
            match std::fs::read_to_string(&f) {
                Ok(t) => docs.push(t),
                Err(_) => skipped += 1,
            }
        }
        if skipped > 0 {
            warn(&format!(
                "skipped {skipped} unreadable file(s) under {path_str}"
            ));
        }
        return docs;
    }

    if path_str.ends_with(".parquet") {
        match read_string_column(path, "text") {
            Ok((docs, nulls)) => {
                if nulls > 0 {
                    warn(&format!("skipped {nulls} null `text` row(s) in {path_str}"));
                }
                return docs;
            }
            Err(e) => fail(&format!("cannot read Parquet {path_str}: {e}")),
        }
    }

    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => fail(&format!("cannot read {path_str}")),
    };

    if path_str.ends_with(".jsonl") {
        let mut docs = Vec::new();
        let mut skipped = 0usize;
        for line in content.lines() {
            if line.is_empty() {
                continue;
            }
            if let Ok(serde_json::Value::Object(map)) = serde_json::from_str(line) {
                if let Some(serde_json::Value::String(text)) = map.get("text") {
                    docs.push(text.clone());
                    continue;
                }
            }
            skipped += 1;
        }
        if skipped > 0 {
            warn(&format!(
                "skipped {skipped} malformed/text-less JSONL line(s) in {path_str}"
            ));
        }
        return docs;
    }

    vec![content]
}

fn load_tokenizer(flags: &HashMap<String, String>) -> Tokenizer {
    let Some(path) = flags.get("tokenizer") else {
        fail("--tokenizer <tokenizer.json> is required");
    };
    match Tokenizer::from_file(Path::new(path)) {
        Ok(t) => t,
        Err(e) => fail(&format!("failed to load tokenizer {path}: {e}")),
    }
}

fn parse_picky_ios(flags: &HashMap<String, String>) -> Result<Option<f64>, String> {
    let Some(raw) = flags.get("picky-ios") else {
        return Ok(None);
    };
    if raw.is_empty() {
        return Err("--picky-ios requires a float value in (0.0, 1.0]".to_string());
    }
    let v = raw
        .parse::<f64>()
        .map_err(|_| format!("--picky-ios must be a finite number in (0.0, 1.0], got '{raw}'"))?;
    if !v.is_finite() || v <= 0.0 || v > 1.0 {
        return Err(format!(
            "--picky-ios must be a finite number in (0.0, 1.0], got '{raw}'"
        ));
    }
    Ok(Some(v))
}

fn cmd_train(flags: &HashMap<String, String>) {
    let Some(in_path) = flags.get("in") else {
        fail("train: --in <corpus> is required");
    };
    let Some(out_path) = flags.get("out") else {
        fail("train: --out <tokenizer.json> is required");
    };
    let vocab = usize_flag(flags, "vocab-size", DEFAULT_VOCAB_SIZE);
    let min_vocab = SPECIAL_TOKENS.len() + 256;
    if vocab < min_vocab {
        fail(&format!(
            "--vocab-size must be >= {min_vocab} (specials + 256 base bytes), got {vocab}"
        ));
    }
    if vocab > 65536 {
        fail(&format!(
            "--vocab-size must be <= 65536 for the uint16 packing path, got {vocab}"
        ));
    }
    let picky_ios = match parse_picky_ios(flags) {
        Ok(v) => v,
        Err(msg) => fail(&msg),
    };
    let docs = read_docs(in_path);
    if docs.is_empty() {
        fail(&format!("train: no documents read from {in_path}"));
    }
    let specials: Vec<String> = SPECIAL_TOKENS.iter().map(|s| (*s).to_string()).collect();
    let fmt = match train_with_options(&docs, vocab, &specials, DEFAULT_DIGIT_GROUP, picky_ios) {
        Ok(f) => f,
        Err(e) => fail(&format!("train: {e}")),
    };
    if let Err(e) = fmt.save_with_config(Path::new(out_path)) {
        fail(&format!("train: cannot write {out_path}: {e}"));
    }
    let vocab_size = fmt.vocab_size();
    println!(
        "trained {vocab_size} tokens ({} merges, {} special) -> {out_path}",
        fmt.model.merges.len(),
        SPECIAL_TOKENS.len()
    );
}

fn cmd_encode(flags: &HashMap<String, String>) {
    let tok = load_tokenizer(flags);
    let ids = tok.encode(&read_input(flags));
    if flags.contains_key("json") {
        let joined = ids
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        println!("[{joined}]");
    } else {
        let joined = ids
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(" ");
        println!("{joined}");
    }
}

fn cmd_decode(flags: &HashMap<String, String>) {
    let tok = load_tokenizer(flags);
    let input = read_input(flags);
    let mut ids = Vec::new();
    for field in input.split([' ', '\n', '\r', ',']) {
        if field.is_empty() {
            continue;
        }
        match field.parse::<usize>() {
            Ok(id) => ids.push(id),
            Err(_) => fail(&format!("decode: non-integer token id '{field}'")),
        }
    }
    print!("{}", tok.decode(&ids));
}

fn try_load_repo_manifest(
    path_str: &str,
    flags: &HashMap<String, String>,
    explicit_manifest: bool,
) -> Option<Vec<RepoProject>> {
    let path = Path::new(path_str);

    if let Some(repo_name) = flags.get("repo").filter(|s| !s.is_empty()) {
        if path.is_dir() {
            let exts = ["ts", "tsx", "js", "jsx", "py", "txt", "md", "swift"];
            let mut files: Vec<RepoFileEntry> = Vec::new();
            for entry in WalkDir::new(path).into_iter().filter_map(Result::ok) {
                if !entry.file_type().is_file() {
                    continue;
                }
                let p = entry.path();
                if !p
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| exts.contains(&ext))
                {
                    continue;
                }
                if let Ok(content) = std::fs::read_to_string(p) {
                    let rel = p.strip_prefix(path).unwrap_or(p);
                    files.push(RepoFileEntry {
                        path: posix_path(rel),
                        content: Some(content),
                        text: None,
                        tokens: None,
                    });
                }
            }
            files.sort_by(|a, b| a.path.cmp(&b.path));
            if !files.is_empty() {
                return Some(vec![RepoProject {
                    repo: repo_name.clone(),
                    files,
                }]);
            }
        }
    }

    if path.is_dir() {
        return None;
    }

    let ext = path.extension().and_then(|s| s.to_str());
    let is_jsonl = ext == Some("jsonl");
    let is_json = matches!(ext, Some("json" | "jsonl"));

    if !explicit_manifest && !is_json {
        return None;
    }

    if is_jsonl {
        let file = std::fs::File::open(path).ok()?;
        let reader = io::BufReader::new(file);
        let mut lines = reader.lines();
        let first_project = loop {
            let line = lines.next()?.ok()?;
            if line.trim().is_empty() {
                continue;
            }
            match serde_json::from_str::<RepoProject>(&line) {
                Ok(project) => break project,
                Err(_) => return None,
            }
        };
        let mut repos = vec![first_project];
        for line in lines {
            let line = line.ok()?;
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(project) = serde_json::from_str::<RepoProject>(&line) {
                repos.push(project);
            }
        }
        return Some(repos);
    }

    let data = std::fs::read(path).ok()?;
    if let Ok(single) = serde_json::from_slice::<RepoProject>(&data) {
        return Some(vec![single]);
    }
    if let Ok(list) = serde_json::from_slice::<Vec<RepoProject>>(&data) {
        return Some(list);
    }
    if is_json || explicit_manifest {
        let text = String::from_utf8(data).ok()?;
        let mut repos = Vec::new();
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(project) = serde_json::from_str::<RepoProject>(line) {
                repos.push(project);
            }
        }
        if !repos.is_empty() {
            return Some(repos);
        }
    }
    None
}

fn cmd_pack(flags: &HashMap<String, String>) {
    let tok = load_tokenizer(flags);
    let manifest_flag = flags.get("repo-manifest");
    let Some(in_path) = flags.get("in").or(manifest_flag) else {
        fail("pack: --in <jsonl|txt> or --repo-manifest <path> is required");
    };
    let Some(out_path) = flags.get("out") else {
        fail("pack: --out <dir> is required");
    };

    let fim_mode_raw = flags.get("fim-mode").map(String::as_str).unwrap_or("psm");
    let fim_mode = match FimMode::from_str(fim_mode_raw) {
        Ok(m) => m,
        Err(msg) => fail(&msg),
    };
    let fim_options = FimOptions {
        rate_basis_points: rate_basis_points(flags, "fim-rate"),
        seed: u64_flag(flags, "fim-seed", 0),
        mode: fim_mode,
        ..Default::default()
    };

    let chunk_align = match flags.get("chunk-align").filter(|s| !s.is_empty()) {
        Some(raw) => match raw.parse::<usize>() {
            Ok(v) => Some(v),
            Err(_) => fail(&format!("--chunk-align must be an integer, got '{raw}'")),
        },
        None => None,
    };

    let repo_projects = match manifest_flag {
        Some(mp) => match try_load_repo_manifest(mp, flags, true) {
            Some(repos) if !repos.is_empty() => Some(repos),
            _ => fail(&format!("pack: failed to load --repo-manifest {mp}")),
        },
        None => try_load_repo_manifest(in_path, flags, false),
    };

    if let Some(repos) = repo_projects.filter(|r| !r.is_empty()) {
        let seq_len = usize_flag(flags, "seq-len", 32768);
        let shard_mb = usize_flag(flags, "shard-size-mb", 512);
        match pack_repos(
            &repos,
            &tok,
            Path::new(out_path),
            seq_len,
            shard_mb,
            chunk_align,
            0,
            Some(&fim_options),
        ) {
            Ok(m) => {
                let total_files: usize = repos.iter().map(|r| r.files.len()).sum();
                println!(
                    "packed repository DAG: {} repo(s), {total_files} file(s), {} seq x {seq_len} ({} tokens, {} shard(s)) -> {out_path}",
                    repos.len(),
                    m.n_sequences,
                    m.n_tokens,
                    m.shards.len()
                );
                return;
            }
            Err(e) => fail(&format!("pack repos: {e}")),
        }
    }

    let seq_len = usize_flag(flags, "seq-len", 8192);
    let shard_mb = usize_flag(flags, "shard-size-mb", 512);

    let docs = read_docs(in_path);
    let eos = tok.eos_token_id;

    let results: Vec<(Vec<usize>, FimStats)> = docs
        .par_iter()
        .enumerate()
        .map(|(i, doc)| {
            let mut local_stats = FimStats::default();
            let mut ids = fim_transform(doc, i, &tok, &fim_options, &mut local_stats);
            ids.push(eos);
            (ids, local_stats)
        })
        .collect();

    let mut tokenized = Vec::with_capacity(results.len());
    let mut fim_stats = FimStats::default();
    for (ids, s) in results {
        tokenized.push(ids);
        fim_stats.add(&s);
    }

    match pack(
        &tokenized,
        Path::new(out_path),
        seq_len,
        shard_mb,
        "code",
        chunk_align,
        0,
    ) {
        Ok(m) => {
            println!(
                "packed {} seq x {seq_len} ({} tokens, {} shard(s)) -> {out_path}",
                m.n_sequences,
                m.n_tokens,
                m.shards.len()
            );
            if fim_options.is_enabled() {
                let rate = f64::from(fim_options.rate_basis_points) / 10000.0;
                println!(
                    "fim: {}/{} docs transformed (rate {:.4}, seed {}, mode {}; {} eligible, skipped {} short, {} sentinel-bearing)",
                    fim_stats.transformed,
                    docs.len(),
                    rate,
                    fim_options.seed,
                    fim_options.mode.as_str(),
                    fim_stats.eligible,
                    fim_stats.skipped_short,
                    fim_stats.skipped_sentinel
                );
            }
        }
        Err(e) => fail(&format!("pack: {e}")),
    }
}

#[derive(Default, Serialize)]
struct LangStatsJson {
    bytes: usize,
    bytes_per_token: f64,
    docs: usize,
    max_token_id: usize,
    pretokens: usize,
    tokens: usize,
}

#[derive(Default)]
struct LangStats {
    docs: usize,
    bytes: usize,
    tokens: usize,
    pretokens: usize,
    max_token_id: usize,
}

impl LangStats {
    fn add(&mut self, bytes: usize, ids: &[usize], pretokens: usize) {
        self.docs += 1;
        self.bytes += bytes;
        self.tokens += ids.len() + 1; // + EOS
        self.pretokens += pretokens;
        for &id in ids {
            if id > self.max_token_id {
                self.max_token_id = id;
            }
        }
    }

    fn to_json(&self) -> LangStatsJson {
        LangStatsJson {
            bytes: self.bytes,
            bytes_per_token: if self.tokens > 0 {
                self.bytes as f64 / self.tokens as f64
            } else {
                0.0
            },
            docs: self.docs,
            max_token_id: self.max_token_id,
            pretokens: self.pretokens,
            tokens: self.tokens,
        }
    }
}

#[derive(Serialize)]
struct StatsPayload {
    by_lang: BTreeMap<String, LangStatsJson>,
    overall: LangStatsJson,
    vocab_size: usize,
}

fn read_tagged_docs(path: &str) -> Vec<(String, String)> {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => fail(&format!("stats: cannot read --in file {path}")),
    };
    let mut docs = Vec::new();
    let mut skipped = 0usize;
    for line in content.lines() {
        if line.is_empty() {
            continue;
        }
        if let Ok(serde_json::Value::Object(map)) = serde_json::from_str(line) {
            if let Some(serde_json::Value::String(text)) = map.get("text") {
                let lang = map
                    .get("lang")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("untagged")
                    .to_string();
                docs.push((text.clone(), lang));
                continue;
            }
        }
        skipped += 1;
    }
    if skipped > 0 {
        warn(&format!(
            "skipped {skipped} malformed/text-less JSONL line(s) in {path}"
        ));
    }
    docs
}

fn cmd_stats(flags: &HashMap<String, String>) {
    let tok = load_tokenizer(flags);
    let Some(in_path) = flags.get("in") else {
        fail("stats: --in <jsonl> is required");
    };
    let tagged = read_tagged_docs(in_path);
    if tagged.is_empty() {
        fail(&format!("stats: no documents read from {in_path}"));
    }

    let texts: Vec<String> = tagged.iter().map(|(t, _)| t.clone()).collect();
    let ids_per_doc = tok.batch_encode(&texts);
    let digit_group = tok.digit_group;
    let pretoks: Vec<usize> = texts
        .par_iter()
        .map(|t| pretokenize(t, digit_group).len())
        .collect();

    let mut by_lang: BTreeMap<String, LangStats> = BTreeMap::new();
    let mut overall = LangStats::default();
    for (i, (text, lang)) in tagged.iter().enumerate() {
        let b = text.len();
        by_lang
            .entry(lang.clone())
            .or_default()
            .add(b, &ids_per_doc[i], pretoks[i]);
        overall.add(b, &ids_per_doc[i], pretoks[i]);
    }

    if flags.contains_key("json") {
        let payload = StatsPayload {
            by_lang: by_lang.into_iter().map(|(k, v)| (k, v.to_json())).collect(),
            overall: overall.to_json(),
            vocab_size: tok.vocab_size(),
        };
        match serde_json::to_string_pretty(&payload) {
            Ok(s) => println!("{}", s.replace("\r\n", "\n")),
            Err(_) => fail("stats: could not serialize results"),
        }
    } else {
        let fmt_line = |name: &str, s: &LangStats| {
            let bpt = if s.tokens > 0 {
                s.bytes as f64 / s.tokens as f64
            } else {
                0.0
            };
            format!(
                "  {name:<12} {} docs, {} bytes, {} tokens, {bpt:.4} bytes/token",
                s.docs, s.bytes, s.tokens
            )
        };
        println!("vocab_size {}", tok.vocab_size());
        for (lang, stats) in &by_lang {
            println!("{}", fmt_line(lang, stats));
        }
        println!("{}", fmt_line("overall", &overall));
        println!(
            "  max_token_id {}, pretokens {}",
            overall.max_token_id, overall.pretokens
        );
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = argv.first().map(String::as_str) else {
        fail("usage: gorgon-tokenize <train|encode|decode|pack|stats> [flags]");
    };
    let flags = parse_flags(&argv[1..]);
    match cmd {
        "train" => cmd_train(&flags),
        "encode" => cmd_encode(&flags),
        "decode" => cmd_decode(&flags),
        "pack" => cmd_pack(&flags),
        "stats" => cmd_stats(&flags),
        other => fail(&format!(
            "unknown subcommand '{other}' (train|encode|decode|pack|stats)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_tokens_table_has_16_reserved_entries() {
        assert_eq!(SPECIAL_TOKENS.len(), 16);
        assert_eq!(SPECIAL_TOKENS[0], "<|endoftext|>");
        assert_eq!(SPECIAL_TOKENS[9], "<|im_end|>");
        assert_eq!(SPECIAL_TOKENS[15], "</tool_response>");
    }

    #[test]
    fn parse_picky_ios_validates_bounds() {
        let empty = HashMap::new();
        assert_eq!(parse_picky_ios(&empty).unwrap(), None);

        let mut ok = HashMap::new();
        ok.insert("picky-ios".to_string(), "0.9".to_string());
        assert_eq!(parse_picky_ios(&ok).unwrap(), Some(0.9));

        for bad in ["", "0", "0.0", "-0.1", "1.1", "NaN", "inf", "abc"] {
            let mut m = HashMap::new();
            m.insert("picky-ios".to_string(), bad.to_string());
            assert!(
                parse_picky_ios(&m).is_err(),
                "expected error for --picky-ios {bad}"
            );
        }
    }
}
