//! Generic LRU-capped turn-boundary rewind tree mirroring `src/serve/rewind.py`.
//!
//! Supports $O(1)$ turn-boundary branching, LRU eviction with child reparenting so deeper
//! branches survive the cap, non-eviction of the current node, and relative `rewind_turns(k)`.

use crate::error::ClientError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RewindRejection {
    ZeroMaxDepth,
    ZeroTurns,
    EmptyTree,
    InsufficientAncestors { requested: usize, available: usize },
    SnapshotNotFound(u64),
}

impl RewindRejection {
    fn into_client_error(self) -> ClientError {
        match self {
            Self::ZeroMaxDepth => ClientError::InvalidRewind("max_depth must be >= 1".to_string()),
            Self::ZeroTurns => ClientError::InvalidRewind("turns must be >= 1".to_string()),
            Self::EmptyTree => {
                ClientError::InvalidRewind("cannot rewind an empty tree".to_string())
            }
            Self::InsufficientAncestors {
                requested,
                available,
            } => ClientError::InvalidRewind(format!(
                "cannot rewind {requested} turns (only {available} ancestor(s) retained)"
            )),
            Self::SnapshotNotFound(id) => ClientError::SnapshotNotFound(id),
        }
    }
}

#[cfg(not(kani))]
type IdList = Vec<u64>;

#[cfg(not(kani))]
type NodeList<T> = Vec<(u64, Node<T>)>;

/// Bounded stack-allocated `u64` list used only under `#[cfg(kani)]` so CBMC verifies
/// the exact production `RewindTree` logic without `Vec`/`RawVec` heap-aliasing blowup.
#[cfg(kani)]
const KANI_MAX_NODES: usize = 4;

#[cfg(kani)]
#[derive(Debug, Clone)]
struct IdList {
    data: [u64; KANI_MAX_NODES],
    len: usize,
}

#[cfg(kani)]
impl IdList {
    fn with_capacity(_cap: usize) -> Self {
        Self {
            data: [0; KANI_MAX_NODES],
            len: 0,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn push(&mut self, value: u64) {
        assert!(self.len < KANI_MAX_NODES);
        self.data[self.len] = value;
        self.len += 1;
    }

    fn remove(&mut self, idx: usize) -> u64 {
        assert!(idx < self.len);
        let removed = self.data[idx];
        let mut i = idx;
        while i + 1 < self.len {
            self.data[i] = self.data[i + 1];
            i += 1;
        }
        self.len -= 1;
        removed
    }

    fn as_slice(&self) -> &[u64] {
        &self.data[..self.len]
    }
}

#[cfg(kani)]
impl std::ops::Index<usize> for IdList {
    type Output = u64;

    fn index(&self, idx: usize) -> &Self::Output {
        assert!(idx < self.len);
        &self.data[idx]
    }
}

/// Bounded stack-allocated node list used only under `#[cfg(kani)]` so CBMC avoids
/// nested `Vec<(u64, Node<T>)>` `ptr::copy` and `drop_glue` symbolic-pointer explosion.
#[cfg(kani)]
#[derive(Debug, Clone)]
struct NodeList<T> {
    data: [Option<(u64, Node<T>)>; KANI_MAX_NODES],
    len: usize,
}

#[cfg(kani)]
impl<T> NodeList<T> {
    fn with_capacity(_cap: usize) -> Self {
        Self {
            data: [None, None, None, None],
            len: 0,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn push(&mut self, value: (u64, Node<T>)) {
        assert!(self.len < KANI_MAX_NODES);
        self.data[self.len] = Some(value);
        self.len += 1;
    }

    fn remove(&mut self, idx: usize) -> (u64, Node<T>) {
        assert!(idx < self.len);
        let removed = self.data[idx].take().unwrap();
        let mut i = idx;
        while i + 1 < self.len {
            self.data[i] = self.data[i + 1].take();
            i += 1;
        }
        self.len -= 1;
        removed
    }
}

#[cfg(kani)]
impl<T> std::ops::Index<usize> for NodeList<T> {
    type Output = (u64, Node<T>);

    fn index(&self, idx: usize) -> &Self::Output {
        assert!(idx < self.len);
        self.data[idx].as_ref().unwrap()
    }
}

#[cfg(kani)]
impl<T> std::ops::IndexMut<usize> for NodeList<T> {
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        assert!(idx < self.len);
        self.data[idx].as_mut().unwrap()
    }
}

#[derive(Debug, Clone)]
struct Node<T> {
    parent_id: Option<u64>,
    payload: T,
    children: IdList,
}

/// LRU-capped tree of turn-boundary snapshots for a single conversation session.
#[derive(Debug, Clone)]
pub struct RewindTree<T> {
    max_depth: usize,
    /// Retained nodes kept strictly sorted by monotonically increasing snapshot ID.
    nodes: NodeList<T>,
    /// Retained snapshot IDs ordered from least-recently used (front) to most-recently used (back).
    lru: IdList,
    next_id: u64,
    current_id: Option<u64>,
}

impl<T> RewindTree<T> {
    /// Creates a new `RewindTree` retaining at most `max_depth` snapshots (`>= 1`).
    pub fn new(max_depth: usize) -> Result<Self, ClientError> {
        Self::try_new(max_depth).map_err(RewindRejection::into_client_error)
    }

    fn try_new(max_depth: usize) -> Result<Self, RewindRejection> {
        if max_depth < 1 {
            return Err(RewindRejection::ZeroMaxDepth);
        }
        let initial_cap = max_depth.min(64) + 1;
        Ok(Self {
            max_depth,
            nodes: NodeList::with_capacity(initial_cap),
            lru: IdList::with_capacity(initial_cap),
            next_id: 0,
            current_id: None,
        })
    }

    fn find_idx(&self, node_id: u64) -> Option<usize> {
        let mut i = 0;
        while i < self.nodes.len() {
            if self.nodes[i].0 == node_id {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn get_node(&self, node_id: u64) -> Option<&Node<T>> {
        self.find_idx(node_id).map(|idx| &self.nodes[idx].1)
    }

    fn get_node_mut(&mut self, node_id: u64) -> Option<&mut Node<T>> {
        self.find_idx(node_id).map(|idx| &mut self.nodes[idx].1)
    }

    /// Commits a turn-boundary snapshot as a child of the current node and returns its ID.
    pub fn commit(&mut self, payload: T) -> u64 {
        let node_id = self.next_id;
        self.next_id += 1;
        let parent_id = self.current_id;

        // `next_id` is strictly increasing, so appending preserves sorted order in O(1).
        self.nodes.push((
            node_id,
            Node {
                parent_id,
                payload,
                children: IdList::with_capacity(0),
            },
        ));
        if let Some(pid) = parent_id {
            if let Some(parent) = self.get_node_mut(pid) {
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
        self.try_rewind(node_id)
            .map_err(RewindRejection::into_client_error)
    }

    fn try_rewind(&mut self, node_id: u64) -> Result<&T, RewindRejection> {
        let Some(idx) = self.find_idx(node_id) else {
            return Err(RewindRejection::SnapshotNotFound(node_id));
        };
        self.current_id = Some(node_id);
        self.touch(node_id);
        Ok(&self.nodes[idx].1.payload)
    }

    /// Rewinds `turns` ancestors back from `current()`.
    ///
    /// Returns [`ClientError::InvalidRewind`] without mutating `current()` when `turns == 0`,
    /// when the tree is empty, or when `turns` exceeds the current node's ancestor depth.
    pub fn rewind_turns(&mut self, turns: usize) -> Result<(u64, &T), ClientError> {
        self.try_rewind_turns(turns)
            .map_err(RewindRejection::into_client_error)
    }

    fn try_rewind_turns(&mut self, turns: usize) -> Result<(u64, &T), RewindRejection> {
        if turns == 0 {
            return Err(RewindRejection::ZeroTurns);
        }
        let Some(mut cursor) = self.current_id else {
            return Err(RewindRejection::EmptyTree);
        };

        for hop in 0..turns {
            let Some(parent_id) = self.get_node(cursor).and_then(|n| n.parent_id) else {
                return Err(RewindRejection::InsufficientAncestors {
                    requested: turns,
                    available: hop,
                });
            };
            cursor = parent_id;
        }

        self.current_id = Some(cursor);
        self.touch(cursor);
        let idx = self
            .find_idx(cursor)
            .ok_or(RewindRejection::SnapshotNotFound(cursor))?;
        Ok((cursor, &self.nodes[idx].1.payload))
    }

    /// Returns the ID of the current active snapshot, if any.
    pub fn current(&self) -> Option<u64> {
        self.current_id
    }

    /// Returns the payload of the current active snapshot, if any.
    pub fn current_payload(&self) -> Option<&T> {
        self.current_id
            .and_then(|id| self.get_node(id).map(|n| &n.payload))
    }

    /// Returns the parent ID of `node_id` (or `None` if root or unknown).
    pub fn parent(&self, node_id: u64) -> Option<u64> {
        self.get_node(node_id).and_then(|n| n.parent_id)
    }

    /// Returns the children IDs of `node_id`, if retained.
    pub fn children(&self, node_id: u64) -> Option<&[u64]> {
        self.get_node(node_id).map(|n| n.children.as_slice())
    }

    /// Returns `true` if `node_id` is currently retained in the tree.
    pub fn contains(&self, node_id: u64) -> bool {
        self.find_idx(node_id).is_some()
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
        #[cfg(kani)]
        {
            self.lru.as_slice().to_vec()
        }
        #[cfg(not(kani))]
        {
            self.lru.clone()
        }
    }

    /// Returns the maximum capacity (`max_depth`) of this tree.
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    fn touch(&mut self, node_id: u64) {
        let mut pos = None;
        let mut i = 0;
        while i < self.lru.len() {
            if self.lru[i] == node_id {
                pos = Some(i);
                break;
            }
            i += 1;
        }
        if let Some(idx) = pos {
            self.lru.remove(idx);
        }
        self.lru.push(node_id);
    }

    fn evict(&mut self) {
        // `commit` inserts one node at a time into a tree with `len <= max_depth`, so
        // `nodes.len()` exceeds `max_depth` by at most 1 and at most one victim is evicted.
        if self.nodes.len() > self.max_depth {
            let mut victim_id = None;
            let mut i = 0;
            while i < self.lru.len() {
                let id = self.lru[i];
                if Some(id) != self.current_id {
                    victim_id = Some(id);
                    break;
                }
                i += 1;
            }
            if let Some(vid) = victim_id {
                self.detach(vid);
            }
        }
    }

    fn detach(&mut self, victim_id: u64) {
        let mut lru_pos = None;
        let mut i = 0;
        while i < self.lru.len() {
            if self.lru[i] == victim_id {
                lru_pos = Some(i);
                break;
            }
            i += 1;
        }
        if let Some(pos) = lru_pos {
            self.lru.remove(pos);
        }
        let Some(idx) = self.find_idx(victim_id) else {
            return;
        };
        let (_, victim) = self.nodes.remove(idx);
        let parent_id = victim.parent_id;
        if let Some(pid) = parent_id {
            if let Some(parent) = self.get_node_mut(pid) {
                let mut child_pos = None;
                let mut j = 0;
                while j < parent.children.len() {
                    if parent.children[j] == victim_id {
                        child_pos = Some(j);
                        break;
                    }
                    j += 1;
                }
                if let Some(pos) = child_pos {
                    parent.children.remove(pos);
                }
                let mut k = 0;
                while k < victim.children.len() {
                    parent.children.push(victim.children[k]);
                    k += 1;
                }
            }
        }
        let mut c = 0;
        while c < victim.children.len() {
            let child_id = victim.children[c];
            if let Some(child) = self.get_node_mut(child_id) {
                child.parent_id = parent_id;
            }
            c += 1;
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

    fn slice_contains_u64(slice: &[u64], target: u64) -> bool {
        let mut i = 0;
        while i < slice.len() {
            if slice[i] == target {
                return true;
            }
            i += 1;
        }
        false
    }

    fn assert_kani_tree_invariants(tree: &RewindTree<u8>) {
        assert!(tree.len() <= tree.max_depth());
        assert_eq!(tree.lru.len(), tree.len());
        assert_eq!(tree.current().is_some(), !tree.is_empty());

        if let Some(cur) = tree.current() {
            assert!(tree.contains(cur));
        }

        let mut li = 0;
        while li < tree.lru.len() {
            assert!(tree.contains(tree.lru[li]));
            li += 1;
        }

        let mut ni = 0;
        while ni < tree.nodes.len() {
            let id = tree.nodes[ni].0;
            let node = &tree.nodes[ni].1;
            if let Some(pid) = node.parent_id {
                let p_idx = tree.find_idx(pid).unwrap();
                assert!(slice_contains_u64(
                    tree.nodes[p_idx].1.children.as_slice(),
                    id
                ));
            }
            let mut ci = 0;
            while ci < node.children.len() {
                let cid = node.children[ci];
                let c_idx = tree.find_idx(cid).unwrap();
                assert_eq!(tree.nodes[c_idx].1.parent_id, Some(id));
                ci += 1;
            }
            // Acyclicity: walking parents terminates within `tree.len()` hops.
            let mut cursor = node.parent_id;
            let mut hops = 0usize;
            while let Some(nid) = cursor {
                hops += 1;
                assert!(hops < tree.len());
                cursor = tree.parent(nid);
            }
            ni += 1;
        }
    }

    #[kani::proof]
    #[kani::unwind(2)]
    fn proof_rewind_tree_rejects_zero_max_depth() {
        assert_eq!(
            RewindTree::<u8>::try_new(0).unwrap_err(),
            RewindRejection::ZeroMaxDepth
        );
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn proof_rewind_tree_bounded_transitions_preserve_invariants() {
        let max_depth: usize = kani::any();
        kani::assume((1..=2).contains(&max_depth));
        let mut tree = RewindTree::<u8>::try_new(max_depth).unwrap();

        for _ in 0..2 {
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
                    kani::assume(target <= 2);
                    match tree.try_rewind(target) {
                        Ok(_) => assert_eq!(tree.current(), Some(target)),
                        Err(_) => assert_eq!(tree.current(), prev_cur),
                    }
                }
                _ => {
                    let turns: usize = kani::any();
                    kani::assume(turns <= 2);
                    match tree.try_rewind_turns(turns) {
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
    #[kani::unwind(6)]
    fn proof_rewind_tree_eviction_reparents_child_preserving_invariants() {
        let p0: u8 = kani::any();
        let p1: u8 = kani::any();
        let p2: u8 = kani::any();
        let p3: u8 = kani::any();

        let mut tree = RewindTree::<u8>::try_new(3).unwrap();
        let n0 = tree.commit(p0);
        let n1 = tree.commit(p1);
        let n2 = tree.commit(p2);
        // Touch n0 so n1 is evicted when n3 is committed, reparenting n2 -> n0.
        assert_eq!(*tree.try_rewind(n0).unwrap(), p0);
        let n3 = tree.commit(p3);

        assert_eq!(tree.len(), 3);
        assert!(!tree.contains(n1));
        assert_eq!(tree.parent(n2), Some(n0));
        assert_eq!(tree.parent(n3), Some(n0));
        assert_eq!(*tree.try_rewind(n2).unwrap(), p2);
        let (landed, payload) = tree.try_rewind_turns(1).unwrap();
        assert_eq!(landed, n0);
        assert_eq!(*payload, p0);
        assert_kani_tree_invariants(&tree);
    }
}
