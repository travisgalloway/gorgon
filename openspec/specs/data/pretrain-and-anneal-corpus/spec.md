# pretrain-and-anneal-corpus Specification

## Purpose

Provides clean-license 2026 Base Pretraining and WSD Annealing corpus ingestion, weighted multi-source blending, M12 49,152-vocab tokenization, and per-token domain sidecar generation for packed training shards.

## Requirements

### Requirement: Multi-Crawl Essential-Web Taxonomy Ingestion
The Essential-Web reader SHALL support multi-crawl discovery across the 2013–2024 taxonomy rather than pinning to a single 2013 crawl directory, and SHALL allow filtering by taxonomy categories.

#### Scenario: Multi-crawl shard discovery spans configured crawls
- **WHEN** the Essential-Web reader is invoked without a single-file override
- **THEN** it MUST discover parquet shards across the configured multi-crawl 2013–2024 directories rather than restricting discovery to `CC-MAIN-2013-20`

#### Scenario: Taxonomy category filtering retains matching rows
- **WHEN** taxonomy category filters (such as STEM or reference slices) are specified on the Essential-Web reader
- **THEN** only documents matching the requested taxonomy categories MUST be yielded

### Requirement: Multi-Language Stack-v2 Ingestion with Unified SWH Authentication
The Stack-v2 ingestion pipeline SHALL support TypeScript as the anchor language alongside Python, Rust, Go, Java, C++, SQL, and Bash, and SHALL use consistent Software Heritage S3 authentication across both standalone and datatrove readers.

#### Scenario: Multi-language Stack-v2 records are tagged accurately
- **WHEN** Stack-v2 ingestion is configured for multiple languages including TypeScript, Python, Rust, Go, Java, C++, SQL, and Bash
- **THEN** every emitted record MUST carry the matching normalized language tag and pass permissive-license pre-filtering before content download

#### Scenario: Unified SWH S3 resolution uses authenticated credentials consistently
- **WHEN** AWS credentials are configured in the environment or an S3 client is injected
- **THEN** both the standalone Stack-v2 loader and the datatrove Stack-v2 reader MUST resolve Software Heritage blobs through the same authenticated client path without falling back to incompatible anonymous requests

### Requirement: Weighted 2026 Base Pretraining and WSD Annealing Blends
The corpus pipeline SHALL provide configurable weighted blends for Stage A Base Pretraining (~85–88% token budget) and Stage B WSD Annealing (final 12–15% token budget) using versioned, Hub-resolvable 2026 clean-license sources with accurate per-source license metadata.

#### Scenario: Base Pretraining blend streams all four curriculum slices
- **WHEN** a Base Pretraining corpus build is executed over mocked or fixture shards or validated against the registry
- **THEN** the pipeline MUST read and blend records across filtered/repo code, code web/docs/architecture, recent web/English prose (pinning `allenai/dolma3_mix-6T-1025`), and math/logic/reasoning sources according to configured slice weights

#### Scenario: WSD Annealing blend builds dedicated high-purity shards
- **WHEN** a WSD Annealing corpus build is executed over mocked or fixture shards or validated against the registry
- **THEN** the pipeline MUST assemble the high-purity anneal mixture (including `HuggingFaceTB/smoltalk2` configured with subset `"SFT"` and an approved Qwen3 split) into a separate anneal shard output with its own manifest

#### Scenario: Upstream official documentation sources carry accurate per-source licenses
- **WHEN** the registry defines upstream official documentation sources and references `upstream/official-docs` in pretrain or anneal blends
- **THEN** each upstream documentation source MUST carry its accurate individual license tag (rather than a blanket `"mit"` tag on the aggregate blend entry)

### Requirement: Default M12 49,152-Vocab Tokenization
The corpus build driver SHALL default to the M12 49,152-vocabulary tokenizer rather than the legacy 32,768 vocabulary size and pack token IDs as `uint16`.

#### Scenario: Default tokenizer discovery prefers 49,152 vocabulary
- **WHEN** the corpus build driver resolves a default tokenizer without an explicit path override
- **THEN** it MUST prefer `vocab-49152.json` and train fallback sample tokenizers at vocabulary size `49152`

### Requirement: Per-Token Domain Sidecar Emission on Packed Shards
Packed shard writers SHALL emit a uint8 `.domains` sidecar alongside every `.bin` and `.bounds` shard and record the domain-to-ID mapping in `manifest.json`.

#### Scenario: Packed shard emits aligned bin, bounds, and domains files
- **WHEN** documents tagged with domain labels are tokenized and packed into shards
- **THEN** each emitted shard `part-XXXXX` MUST have `.bin`, `.bounds`, and `.domains` files of identical token length, and `manifest.json` MUST record the `domain_map` mapping domain names to uint8 IDs

#### Scenario: End-to-end sample slice passes decontamination and sidecar checks
- **WHEN** the end-to-end sample corpus build runs for both Base Pretraining and WSD Annealing slices
- **THEN** both output directories MUST contain valid `.bin`, `.bounds`, `.domains`, and `manifest.json` files with zero decontamination overlap against the blocklist
