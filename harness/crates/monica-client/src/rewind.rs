//! Generic LRU-capped turn-boundary rewind tree mirroring `src/serve/rewind.py`.
//!
//! Supports $O(1)$ turn-boundary branching, LRU eviction with child reparenting so deeper
//! branches survive the cap, non-eviction of the current node, and relative `rewind_turns(k)`.

use std::collections::{BTreeMap, VecDeque};

use crate::error::ClientError;

#[derive(Debug, Clone)]
struct Node<T> {
    parent_id: Option<u64>,
    payload: T,
    children: Vec<u64>,
}

/// LRU-capped tree of turn-boundary snapshots for a single conversation session.
#[derive(Debug, Clone)]
pub struct RewindTree<T> {
    max_depth: usize,
    nodes: BTreeMap<u64, Node<T>>,
    lru: VecDeque<u64>,
    next_id: u64,
    current_id: Option<u64>,
}

impl<T> RewindTree<T> {
    /// Creates a new `RewindTree` retaining at most `max_depth` snapshots (`>= 1`).
    pub fn new(max_depth: usize) -> Result<Self, ClientError> {
        if max_depth < 1 {
            return Err(ClientError::InvalidRewind(
                "max_depth must be >= 1".to_string(),
            ));
        }
        Ok(Self {
            max_depth,
            nodes: BTreeMap::new(),
            lru: VecDeque::new(),
            next_id: 0,
            current_id: None,
        })
    }

    /// Commits a turn-boundary snapshot as a child of the current node and returns its ID.
    pub fn commit(&mut self, payload: T) -> u64 {
        let node_id = self.next_id;
        self.next_id += 1;
        let parent_id = self.current_id;

        self.nodes.insert(
            node_id,
            Node {
                parent_id,
                payload,
                children: Vec::new(),
            },
        );
        if let Some(pid) = parent_id {
            if let Some(parent) = self.nodes.get_mut(&pid) {
                parent.children.push(node_id);
            }
        }
        self.current_id = Some(node_id);
        self.touch(node_id);
        self.evict();
        node_id
    }

    /// Rewinds to `node_id`, touching it for LRU recency, and returns a reference to its payload.
    pub fn rewind(&mut self, node_id: u64) -> Result<&T, ClientError> {
        if !self.nodes.contains_key(&node_id) {
            return Err(ClientError::SnapshotNotFound(node_id));
        }
        self.current_id = Some(node_id);
        self.touch(node_id);
        Ok(&self.nodes[&node_id].payload)
    }

    /// Rewinds `turns` ancestors back from `current()`.
    ///
    /// Returns [`ClientError::InvalidRewind`] without mutating `current()` when `turns == 0`,
    /// when the tree is empty, or when `turns` exceeds the current node's ancestor depth.
    pub fn rewind_turns(&mut self, turns: usize) -> Result<(u64, &T), ClientError> {
        if turns == 0 {
            return Err(ClientError::InvalidRewind("turns must be >= 1".to_string()));
        }
        let Some(mut cursor) = self.current_id else {
            return Err(ClientError::InvalidRewind(
                "cannot rewind an empty tree".to_string(),
            ));
        };

        for hop in 0..turns {
            let Some(parent_id) = self.nodes.get(&cursor).and_then(|n| n.parent_id) else {
                return Err(ClientError::InvalidRewind(format!(
                    "cannot rewind {turns} turns (only {hop} ancestor(s) retained)"
                )));
            };
            cursor = parent_id;
        }

        self.current_id = Some(cursor);
        self.touch(cursor);
        Ok((cursor, &self.nodes[&cursor].payload))
    }

    /// Returns the ID of the current active snapshot, if any.
    pub fn current(&self) -> Option<u64> {
        self.current_id
    }

    /// Returns the payload of the current active snapshot, if any.
    pub fn current_payload(&self) -> Option<&T> {
        self.current_id
            .and_then(|id| self.nodes.get(&id).map(|n| &n.payload))
    }

    /// Returns the parent ID of `node_id` (or `None` if root or unknown).
    pub fn parent(&self, node_id: u64) -> Option<u64> {
        self.nodes.get(&node_id).and_then(|n| n.parent_id)
    }

    /// Returns the children IDs of `node_id`, if retained.
    pub fn children(&self, node_id: u64) -> Option<&[u64]> {
        self.nodes.get(&node_id).map(|n| n.children.as_slice())
    }

    /// Returns `true` if `node_id` is currently retained in the tree.
    pub fn contains(&self, node_id: u64) -> bool {
        self.nodes.contains_key(&node_id)
    }

    /// Returns the number of retained snapshots.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` when no snapshots are retained.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Returns all currently retained snapshot IDs in LRU order (oldest first).
    pub fn retained_ids(&self) -> Vec<u64> {
        self.lru.iter().copied().collect()
    }

    /// Returns the maximum capacity (`max_depth`) of this tree.
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    fn touch(&mut self, node_id: u64) {
        if let Some(pos) = self.lru.iter().position(|&id| id == node_id) {
            self.lru.remove(pos);
        }
        self.lru.push_back(node_id);
    }

    fn evict(&mut self) {
        while self.nodes.len() > self.max_depth {
            let victim = self
                .lru
                .iter()
                .copied()
                .find(|&id| Some(id) != self.current_id);
            let Some(victim_id) = victim else {
                break;
            };
            self.detach(victim_id);
        }
    }

    fn detach(&mut self, victim_id: u64) {
        if let Some(pos) = self.lru.iter().position(|&id| id == victim_id) {
            self.lru.remove(pos);
        }
        let Some(victim) = self.nodes.remove(&victim_id) else {
            return;
        };
        let parent_id = victim.parent_id;
        if let Some(pid) = parent_id {
            if let Some(parent) = self.nodes.get_mut(&pid) {
                parent.children.retain(|&c| c != victim_id);
                parent.children.extend(victim.children.iter().copied());
            }
        }
        for child_id in victim.children {
            if let Some(child) = self.nodes.get_mut(&child_id) {
                child.parent_id = parent_id;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn commit_branch_and_rewind_preserve_topology() {
        let mut tree = RewindTree::new(16).unwrap();
        let n0 = tree.commit("s0");
        let n1 = tree.commit("s1");
        let n2 = tree.commit("s2");

        assert_eq!(*tree.rewind(n1).unwrap(), "s1");
        let n3 = tree.commit("s3");

        assert_eq!(tree.current(), Some(n3));
        assert_eq!(tree.children(n1), Some(&[n2, n3][..]));
        assert_eq!(*tree.rewind(n2).unwrap(), "s2");
        assert_eq!(*tree.rewind(n0).unwrap(), "s0");
    }

    #[test]
    fn lru_eviction_reparents_children_and_protects_current() {
        let mut tree = RewindTree::new(3).unwrap();
        let n0 = tree.commit("s0");
        let n1 = tree.commit("s1");
        let n2 = tree.commit("s2");

        // Touch n0 so n1 becomes the least-recently-used non-current node.
        assert_eq!(*tree.rewind(n0).unwrap(), "s0");
        let n3 = tree.commit("s3"); // child of n0; n1 is evicted and n2 reparented to n0!

        assert_eq!(tree.len(), 3);
        assert!(tree.contains(n0));
        assert!(!tree.contains(n1));
        assert!(tree.contains(n2));
        assert!(tree.contains(n3));
        assert_eq!(tree.parent(n2), Some(n0));
        assert_eq!(tree.children(n0), Some(&[n3, n2][..]));

        assert!(matches!(
            tree.rewind(n1),
            Err(ClientError::SnapshotNotFound(id)) if id == n1
        ));
    }

    #[test]
    fn rewind_turns_validates_bounds_without_mutating_current() {
        let mut tree = RewindTree::new(8).unwrap();
        assert!(matches!(
            tree.rewind_turns(1),
            Err(ClientError::InvalidRewind(_))
        ));

        let n0 = tree.commit("s0");
        let n1 = tree.commit("s1");
        let n2 = tree.commit("s2");

        assert!(matches!(
            tree.rewind_turns(0),
            Err(ClientError::InvalidRewind(_))
        ));
        assert_eq!(tree.current(), Some(n2));

        assert!(matches!(
            tree.rewind_turns(3),
            Err(ClientError::InvalidRewind(_))
        ));
        assert_eq!(tree.current(), Some(n2));

        let (landed, payload) = tree.rewind_turns(2).unwrap();
        assert_eq!(landed, n0);
        assert_eq!(*payload, "s0");
        assert_eq!(tree.current(), Some(n0));

        // Re-verify n1 is still reachable directly.
        assert_eq!(*tree.rewind(n1).unwrap(), "s1");
    }

    fn assert_tree_invariants<T>(tree: &RewindTree<T>) {
        use std::collections::HashSet;

        // 1. Capacity & bijection between nodes and LRU queue.
        assert!(tree.len() <= tree.max_depth());
        let retained = tree.retained_ids();
        assert_eq!(retained.len(), tree.len());
        let unique: HashSet<u64> = retained.iter().copied().collect();
        assert_eq!(unique.len(), retained.len());
        for &id in &retained {
            assert!(tree.contains(id));
        }

        // 2. Current node must exist iff tree is non-empty.
        if tree.is_empty() {
            assert_eq!(tree.current(), None);
        } else {
            let cur = tree.current().expect("non-empty tree must have current");
            assert!(tree.contains(cur));
            // Current node must never be evicted.
            assert!(unique.contains(&cur));
        }

        // 3. Parent-child bidirectionality, uniqueness, and acyclicity.
        for &id in &retained {
            if let Some(pid) = tree.parent(id) {
                assert!(tree.contains(pid), "parent {pid} of {id} missing");
                let parent_children = tree.children(pid).unwrap();
                assert!(
                    parent_children.contains(&id),
                    "parent {pid} missing child {id}"
                );
            }
            let children = tree.children(id).unwrap();
            let child_set: HashSet<u64> = children.iter().copied().collect();
            assert_eq!(
                child_set.len(),
                children.len(),
                "duplicate children on {id}"
            );
            for &cid in children {
                assert!(tree.contains(cid), "child {cid} of {id} missing");
                assert_eq!(tree.parent(cid), Some(id));
            }

            // Walk ancestors to verify acyclicity.
            let mut cursor = Some(id);
            let mut steps = 0;
            while let Some(nid) = cursor {
                steps += 1;
                assert!(steps <= tree.len(), "cycle detected from node {id}");
                cursor = tree.parent(nid);
            }
        }
    }

    #[test]
    fn randomized_state_machine_preserves_all_rewind_tree_invariants() {
        let mut seed: u64 = 0xCAFE_BABE_1337_0001;
        let mut next_rand = || -> u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed >> 33
        };

        for max_depth in [1usize, 2, 3, 5, 16] {
            let mut tree = RewindTree::<u64>::new(max_depth).unwrap();
            let mut expected_payloads = HashMap::<u64, u64>::new();
            assert_tree_invariants(&tree);

            for step in 0..500u64 {
                match next_rand() % 4 {
                    0 | 1 => {
                        // Commit new snapshot.
                        let payload = step * 1000 + max_depth as u64;
                        let id = tree.commit(payload);
                        expected_payloads.insert(id, payload);
                        assert_eq!(tree.current(), Some(id));
                        assert_eq!(tree.current_payload(), Some(&payload));
                    }
                    2 => {
                        // Rewind to a retained or evicted ID.
                        let retained = tree.retained_ids();
                        if !retained.is_empty() && next_rand() % 3 != 0 {
                            let target = retained[(next_rand() as usize) % retained.len()];
                            let payload = *tree.rewind(target).unwrap();
                            assert_eq!(payload, expected_payloads[&target]);
                            assert_eq!(tree.current(), Some(target));
                        } else {
                            let unknown = step + 10_000;
                            let prev = tree.current();
                            assert!(matches!(
                                tree.rewind(unknown),
                                Err(ClientError::SnapshotNotFound(id)) if id == unknown
                            ));
                            assert_eq!(tree.current(), prev);
                        }
                    }
                    _ => {
                        // Rewind relative turns.
                        let turns = (next_rand() as usize) % (max_depth + 2);
                        let prev = tree.current();
                        match tree.rewind_turns(turns) {
                            Ok((landed, payload)) => {
                                assert!(turns >= 1);
                                assert_eq!(*payload, expected_payloads[&landed]);
                                assert_eq!(tree.current(), Some(landed));
                            }
                            Err(ClientError::InvalidRewind(_)) => {
                                // Current must remain unchanged on invalid rewind.
                                assert_eq!(tree.current(), prev);
                            }
                            Err(other) => panic!("unexpected error: {other:?}"),
                        }
                    }
                }
                assert_tree_invariants(&tree);
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn assert_kani_tree_invariants(tree: &RewindTree<u8>) {
        assert!(tree.len() <= tree.max_depth());
        assert_eq!(tree.lru.len(), tree.len());
        assert_eq!(tree.current().is_some(), !tree.is_empty());

        if let Some(cur) = tree.current() {
            assert!(tree.contains(cur));
        }

        for &id in &tree.lru {
            assert!(tree.contains(id));
            if let Some(pid) = tree.parent(id) {
                assert!(tree.contains(pid));
                let p_kids = tree.children(pid).unwrap();
                assert!(p_kids.contains(&id));
            }
            let kids = tree.children(id).unwrap();
            for &cid in kids {
                assert!(tree.contains(cid));
                assert_eq!(tree.parent(cid), Some(id));
            }
            // Acyclicity: walking parents terminates within `tree.len()` hops.
            let mut cursor = Some(id);
            let mut hops = 0usize;
            while let Some(nid) = cursor {
                hops += 1;
                assert!(hops <= tree.len());
                cursor = tree.parent(nid);
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn proof_rewind_tree_rejects_zero_max_depth() {
        assert!(matches!(
            RewindTree::<u8>::new(0),
            Err(ClientError::InvalidRewind(_))
        ));
    }

    #[kani::proof]
    #[kani::unwind(14)]
    fn proof_rewind_tree_bounded_transitions_preserve_invariants() {
        let max_depth: usize = kani::any();
        kani::assume((1..=2).contains(&max_depth));
        let mut tree = RewindTree::<u8>::new(max_depth).unwrap();

        for _ in 0..3 {
            let op: u8 = kani::any();
            kani::assume(op <= 2);
            let prev_cur = tree.current();
            match op {
                0 => {
                    let payload: u8 = kani::any();
                    let id = tree.commit(payload);
                    assert_eq!(tree.current(), Some(id));
                    assert_eq!(tree.current_payload(), Some(&payload));
                }
                1 => {
                    let target: u64 = kani::any();
                    kani::assume(target <= 3);
                    match tree.rewind(target) {
                        Ok(_) => assert_eq!(tree.current(), Some(target)),
                        Err(_) => assert_eq!(tree.current(), prev_cur),
                    }
                }
                _ => {
                    let turns: usize = kani::any();
                    kani::assume(turns <= 2);
                    match tree.rewind_turns(turns) {
                        Ok((landed, _)) => {
                            assert!(turns >= 1);
                            assert_eq!(tree.current(), Some(landed));
                        }
                        Err(_) => assert_eq!(tree.current(), prev_cur),
                    }
                }
            }
            assert!(tree.len() <= tree.max_depth());
            assert_eq!(tree.current().is_some(), !tree.is_empty());
        }
        assert_kani_tree_invariants(&tree);
    }

    #[kani::proof]
    #[kani::unwind(14)]
    fn proof_rewind_tree_eviction_reparents_child_preserving_invariants() {
        let p0: u8 = kani::any();
        let p1: u8 = kani::any();
        let p2: u8 = kani::any();
        let p3: u8 = kani::any();

        let mut tree = RewindTree::<u8>::new(3).unwrap();
        let n0 = tree.commit(p0);
        let n1 = tree.commit(p1);
        let n2 = tree.commit(p2);
        // Touch n0 so n1 is evicted when n3 is committed, reparenting n2 -> n0.
        assert_eq!(*tree.rewind(n0).unwrap(), p0);
        let n3 = tree.commit(p3);

        assert_eq!(tree.len(), 3);
        assert!(!tree.contains(n1));
        assert_eq!(tree.parent(n2), Some(n0));
        assert_eq!(tree.parent(n3), Some(n0));
        assert_eq!(*tree.rewind(n2).unwrap(), p2);
        let (landed, payload) = tree.rewind_turns(1).unwrap();
        assert_eq!(landed, n0);
        assert_eq!(*payload, p0);
        assert_kani_tree_invariants(&tree);
    }
}
