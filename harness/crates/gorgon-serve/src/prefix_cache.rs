//! Turn-boundary LRU prefix state cache storing `StateSnapshot` values keyed by
//! token-ID prefixes, paired with `Engine::prefill_with_state` over uncached suffixes.

use crate::engine::StateSnapshot;

#[derive(Debug, Clone)]
struct CacheEntry {
    tokens: Vec<u32>,
    snapshot: StateSnapshot,
    last_used: u64,
}

/// Bounded LRU prefix cache for turn-boundary `StateSnapshot`s.
#[derive(Debug)]
pub struct PrefixStateCache {
    max_entries: usize,
    tick: u64,
    entries: Vec<CacheEntry>,
    hits: u64,
    misses: u64,
}

impl PrefixStateCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            tick: 0,
            entries: Vec::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// Evict all cached prefix snapshots (mandatory on policy weight reload or sleep).
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Insert or update a turn-boundary snapshot, evicting the least-recently-used entry
    /// if `max_entries` is exceeded.
    pub fn insert(&mut self, tokens: Vec<u32>, snapshot: StateSnapshot) {
        if self.max_entries == 0 || tokens.is_empty() {
            return;
        }
        self.tick += 1;
        let now = self.tick;

        if let Some(existing) = self.entries.iter_mut().find(|e| e.tokens == tokens) {
            existing.snapshot = snapshot;
            existing.last_used = now;
            return;
        }

        if self.entries.len() >= self.max_entries {
            if let Some((lru_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                self.entries.swap_remove(lru_idx);
            }
        }

        self.entries.push(CacheEntry {
            tokens,
            snapshot,
            last_used: now,
        });
    }

    /// Find the longest cached prefix of `tokens` whose length is at most `max_prefix_len`.
    ///
    /// Typically called with `max_prefix_len = tokens.len().saturating_sub(1)` so at least
    /// one suffix token remains to run through `prefill_with_state` and yield next-token logits.
    pub fn longest_prefix_up_to(
        &mut self,
        tokens: &[u32],
        max_prefix_len: usize,
    ) -> Option<(usize, StateSnapshot)> {
        if tokens.is_empty() || max_prefix_len == 0 {
            self.misses += 1;
            return None;
        }
        let limit = max_prefix_len.min(tokens.len());
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;

        for (i, entry) in self.entries.iter().enumerate() {
            let elen = entry.tokens.len();
            if elen <= limit && elen > best_len && tokens[..elen] == entry.tokens[..] {
                best_len = elen;
                best_idx = Some(i);
            }
        }

        if let Some(idx) = best_idx {
            self.tick += 1;
            self.entries[idx].last_used = self.tick;
            self.hits += 1;
            Some((best_len, self.entries[idx].snapshot.clone()))
        } else {
            self.misses += 1;
            None
        }
    }

    /// Find the longest cached prefix of `tokens` (including exact match).
    pub fn longest_prefix(&mut self, tokens: &[u32]) -> Option<(usize, StateSnapshot)> {
        self.longest_prefix_up_to(tokens, tokens.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::config::ModelConfig;
    use crate::engine::{CandleGorgonEngine, Engine};

    fn test_config() -> ModelConfig {
        serde_json::from_str(
            r#"{
                "d_model": 32,
                "n_layers": 4,
                "d_state": 8,
                "expand": 2,
                "d_conv": 4,
                "head_dim": 16,
                "vocab_size": 128,
                "chunk_size": 4,
                "block_mode": "paired",
                "attn_layers": [3],
                "n_attn_heads": 4,
                "n_kv_heads": 2,
                "attn_qk_norm": true,
                "attn_output_gate": true,
                "n_experts": 4,
                "top_k": 2,
                "n_shared_experts": 1,
                "use_engram": true,
                "engram_layers": [1],
                "engram_orders": [2, 3],
                "engram_n_heads": 2,
                "engram_head_dim": 8,
                "engram_table_size": 61,
                "engram_conv_width": 4
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn prefix_cache_multi_turn_suffix_prefill_matches_fresh_prefill() {
        let mut engine = CandleGorgonEngine::new_random_for_test(test_config(), 77).unwrap();
        let mut cache = PrefixStateCache::new(4);

        let turn1 = vec![4u32, 19, 27, 8, 51];
        let turn2 = vec![4u32, 19, 27, 8, 51, 93, 12, 6, 40];

        // Turn 1: fresh prefill and cache snapshot.
        let (_, st1) = engine.prefill(&turn1).unwrap();
        cache.insert(turn1.clone(), engine.snapshot(&st1));

        // Turn 2: hit cache, restore, and run prefill_with_state over uncached suffix only.
        let (matched, snap) = cache
            .longest_prefix_up_to(&turn2, turn2.len() - 1)
            .expect("expected prefix cache hit");
        assert_eq!(matched, turn1.len());
        let mut restored = engine.restore(&snap);
        let cached_suffix_logits = engine
            .prefill_with_state(&turn2[matched..], &mut restored)
            .unwrap();

        // Oracle: fresh full-prompt prefill on turn2.
        let (fresh_logits, _) = engine.prefill(&turn2).unwrap();
        let fresh_suffix = fresh_logits
            .narrow(1, matched, turn2.len() - matched)
            .unwrap();

        let a = cached_suffix_logits
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let b = fresh_suffix
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let max_diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let max_ref = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| x.abs().max(y.abs()))
            .fold(1e-6f32, f32::max);
        assert!(
            max_diff / max_ref < 1e-4,
            "suffix prefill parity failed: rel_err={}",
            max_diff / max_ref
        );
    }

    #[test]
    fn prefix_cache_lru_eviction_respects_capacity() {
        let mut engine = CandleGorgonEngine::new_random_for_test(test_config(), 88).unwrap();
        let mut cache = PrefixStateCache::new(2);

        let (_, s1) = engine.prefill(&[1, 2]).unwrap();
        let (_, s2) = engine.prefill(&[3, 4]).unwrap();
        let (_, s3) = engine.prefill(&[5, 6]).unwrap();

        cache.insert(vec![1, 2], engine.snapshot(&s1));
        cache.insert(vec![3, 4], engine.snapshot(&s2));
        // Touch [1, 2] so [3, 4] becomes LRU.
        assert!(cache.longest_prefix(&[1, 2, 9]).is_some());
        cache.insert(vec![5, 6], engine.snapshot(&s3));

        assert_eq!(cache.len(), 2);
        assert!(cache.longest_prefix(&[1, 2, 9]).is_some());
        assert!(cache.longest_prefix(&[5, 6, 9]).is_some());
        assert!(cache.longest_prefix(&[3, 4, 9]).is_none());
    }
}
