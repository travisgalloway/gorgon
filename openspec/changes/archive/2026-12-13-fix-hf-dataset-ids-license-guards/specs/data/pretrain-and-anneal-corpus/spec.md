## MODIFIED Requirements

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
