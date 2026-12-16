## ADDED Requirements

### Requirement: Elastic shard-cursor persistence on the portable uint16 shard loader
The portable `uint16` shard loader MUST expose explicit, JSON-serializable elastic cursor state recording `(shard_idx, sample_offset, rng_state)` — alongside epoch and data-parallel topology metadata — and MUST restore that cursor state cleanly across spot pod restarts without duplicating or skipping samples and without importing `torch`, `mlx`, or `bitsandbytes` into `src/data/`.

#### Scenario: Mid-epoch spot restart restores exact shard_idx, sample_offset, and rng_state
- **WHEN** `R2ShardStreamLoader` iterates partway through a multi-shard `uint16` corpus, exports its cursor state (`shard_idx`, `sample_offset`, `rng_state`), closes, and a fresh loader instance on a new cache directory restores that cursor state
- **THEN** the remaining batches yielded by the restored loader are bit-identical to the remaining batches of an uninterrupted reference loader from the exact same point
- **AND** zero batches are duplicated or skipped across the restart boundary

#### Scenario: MicroBatchStream persists and validates shard cursor metadata across restarts
- **WHEN** `MicroBatchStream` wraps a shard loader exposing elastic cursor state and `state_dict()` is saved and restored into a fresh `MicroBatchStream` instance
- **THEN** `state_dict()` includes the loader's `shard_cursor` (`shard_idx`, `sample_offset`, `rng_state`)
- **AND** `load_state_dict()` restores the exact stream and shard cursor position, raising a descriptive `ValueError` if the cursor references an out-of-range shard or mismatched corpus fingerprint

#### Scenario: Portable seam remains free of hardware backend imports
- **WHEN** `tests/test_import_guard.py` imports all `src.data.*` and `src.train.*` portable modules in a fresh Python interpreter
- **THEN** zero forbidden hardware backend roots (`mlx`, `torch`, `bitsandbytes`) appear in `sys.modules`
