# ast-fim-packing Specification

## Purpose

Defines deterministic Tree-sitter AST-FIM (arXiv:2506.00204) code span masking mixed with UTF-8/line-level structural fallback cuts and integrated into shard packing manifests.

## ADDED Requirements

### Requirement: Deterministic Tree-sitter AST-FIM and structural fallback cuts
The AST-FIM transformer SHALL select code documents at the configured rate (default `0.50`) using a seeded deterministic PRNG and mask either a complete parse-error-free AST subtree (when a language grammar is available) or a line-level/structural span fallback, producing identical PSM/SPM FIM text across macOS and Linux.

#### Scenario: Supported language masks a complete AST node deterministically
- **WHEN** a TypeScript or Python source document is transformed twice with the same seed and `ast_rate=1.0` with `tree-sitter` installed
- **THEN** both runs MUST emit byte-identical FIM text whose middle span corresponds to a complete AST node (never splitting mid-statement or mid-token)

#### Scenario: Unavailable grammar falls back cleanly to structural line-level cuts
- **WHEN** an arbitrary language without an installed Tree-sitter grammar (such as Zig or Rust) is transformed with `fim_rate=1.0`
- **THEN** the transformer MUST fall back to deterministic line-level/character-boundary cuts without raising an import or parser error

### Requirement: Zero sub-token or UTF-8 mid-codepoint cut corruption
Every FIM cut boundary produced by the AST-FIM transformer MUST align to valid UTF-8 character boundaries and preserve exact round-trip reconstruction (`prefix + middle + suffix == original`) for both ASCII and multi-byte Unicode source files.

#### Scenario: Multi-byte Unicode source files preserve exact round-trip text
- **WHEN** a code file containing multi-byte UTF-8 characters (comments, strings, identifiers) is transformed into `<|fim_prefix|>`, `<|fim_suffix|>`, and `<|fim_middle|>`
- **THEN** concatenating the extracted prefix, middle, and suffix MUST equal the original source string verbatim with zero UTF-8 decoding errors

### Requirement: Deterministic shard packing integration and FIM manifest provenance
The shard packing pipeline SHALL support applying AST-FIM to code-tagged documents before tokenization and packing, producing byte-identical `.bin`, `.bounds`, and `.domains` shards for a fixed seed and recording FIM mode, rate, AST ratio, and seed in `manifest.json`.

#### Scenario: Repeated AST-FIM shard packing runs produce identical SHA-256 digests
- **WHEN** the same set of code and prose documents is packed twice with `fim_mode="ast"`, `fim_rate=0.50`, and `fim_seed=42`
- **THEN** both runs MUST produce identical shard SHA-256 checksums, leave non-code documents unmasked, and record `fim_mode`, `fim_rate`, `ast_node_rate`, and `fim_seed` in `manifest.json`
