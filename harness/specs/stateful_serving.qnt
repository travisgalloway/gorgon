// Formal Quint specification of Gorgon's stateful HTTP/SSE model server seam
// (`src/serve/server.py`, `src/serve/sessions.py`, `src/serve/rewind.py`, #485).
//
// Models all 5 endpoints + DELETE:
//   - GET    /v1/model/info
//   - POST   /v1/sessions
//   - DELETE /v1/sessions/{id}
//   - POST   /v1/sessions/{id}/stream
//   - POST   /v1/sessions/{id}/snapshot
//   - POST   /v1/sessions/{id}/rewind  (by snapshot_id or by turns)
//
// Key modeling choice (non-vacuous aliasing proof):
//   Quint values are immutable, so storing `ModelState` directly inside sessions and
//   snapshots would make aliasing impossible by construction. Instead, we model a
//   heap-style `slot_store: int -> ModelState` where each live session holds a
//   `live_slot: int` pointer and each RewindTree node holds a `snap_slot: int` pointer.
//   `stream` mutates `slot_store.get(live_slot)` IN PLACE (mirroring an in-place
//   CUDA/NumPy recurrent backend), whereas `snapshot` (`SessionStore.get_state`) and
//   `rewind` (`SessionStore.set_state`) allocate fresh slot IDs via `clone_state`.
//   `allInvariants` proves live-vs-snapshot and snapshot-vs-snapshot slot disjointness,
//   exact snapshot value immutability across all 6 recurrent/cache slots, exact
//   turn-boundary rewind restoration, LRU capacity bounds, and RewindTree invariants.

module stateful_serving {
  // ── Bounded domain constants (tuned for fast Apalache bounded verification) ──
  pure val SESSION_IDS: Set[str] = Set("s1", "s2", "s3")
  pure val MAX_CONCURRENT: int = 2
  pure val TOKENS: Set[int] = Set(1, 2, 3)
  pure val MAX_REWIND_DEPTH: int = 3
  pure val MAX_DEPTH_CHOICES: Set[int] = Set(0, 2, 3)
  pure val REWIND_TURN_CHOICES: Set[int] = Set(0, 1, 2, 3)
  pure val NONE_ID: int = -1

  // ── Types ────────────────────────────────────────────────────────────────────

  // Explicit 6-slot hybrid recurrent/cache state:
  //   - Mamba-2 / SSM recurrent state (`ssm_state`)
  //   - Hybrid attention KV cache (`kv_cache`)
  //   - Engram conditional-memory history & depthwise conv state
  //   - Option C GDN-2 trapezoidal `prev_v` & `pos_offset`
  type ModelState = {
    ssm_state: int,
    kv_cache: List[int],
    engram_token_history: List[int],
    engram_conv_state: int,
    gdn_prev_v: int,
    gdn_pos_offset: int,
  }

  type TreeNode = {
    node_id: int,
    parent_id: int,       // NONE_ID (-1) if root
    snap_slot: int,       // handle into `slot_store`
    children: List[int],
  }

  type RewindTreeState = {
    max_depth: int,
    nodes: int -> TreeNode,
    lru: List[int],       // least-recently-used first
    next_id: int,
    current_id: int,      // NONE_ID (-1) if empty
  }

  type SessionRecord = {
    live_slot: int,       // handle into `slot_store`
    is_fresh: bool,
    rewind_depth: int,    // 0 => rewind disabled
    tokens: List[int],
    tree: RewindTreeState,
    snap_expected: int -> ModelState,
    snap_tokens: int -> List[int],
  }

  // Recorded per-step operation metadata so ITF traces replay directly against
  // `src/serve/server.py` (both `StatefulModelService` and loopback HTTP/SSE).
  type OpRecord = {
    op: str,              // "init" | "model_info" | "create_session" | "delete_session"
                          // | "stream" | "snapshot" | "rewind_to" | "rewind_turns"
    session_id: str,
    arg_int: int,         // rewind_depth | token | snapshot_id | turns | 0
    status: int,          // 200 | 201 | 400 | 404 | 409
    error_code: str,      // "" on success
    prefill_used: bool,
    landed_id: int,       // snapshot_id returned on snapshot/rewind, else -1
    evicted_ids: List[str],
  }

  // ── Pure helpers ─────────────────────────────────────────────────────────────

  pure val ZERO_STATE: ModelState = {
    ssm_state: 0,
    kv_cache: List(),
    engram_token_history: List(),
    engram_conv_state: 0,
    gdn_prev_v: 0,
    gdn_pos_offset: 0,
  }

  pure def advanceState(st: ModelState, tok: int): ModelState = {
    ssm_state: st.ssm_state * 3 + tok + 1,
    kv_cache: st.kv_cache.append(tok * 10 + st.gdn_pos_offset),
    engram_token_history: st.engram_token_history.append(tok),
    engram_conv_state: st.engram_conv_state * 2 + tok,
    gdn_prev_v: tok * 5 + st.gdn_pos_offset,
    gdn_pos_offset: st.gdn_pos_offset + 1,
  }

  pure def emptyTree(depth: int): RewindTreeState = {
    max_depth: depth,
    nodes: Map(),
    lru: List(),
    next_id: 0,
    current_id: NONE_ID,
  }

  pure def listRemoveStr(xs: List[str], target: str): List[str] =
    xs.foldl(List(), (acc, x) => if (x == target) acc else acc.append(x))

  pure def listRemoveInt(xs: List[int], target: int): List[int] =
    xs.foldl(List(), (acc, x) => if (x == target) acc else acc.append(x))

  pure def listContainsInt(xs: List[int], target: int): bool =
    xs.foldl(false, (acc, x) => acc or x == target)

  pure def listContainsStr(xs: List[str], target: str): bool =
    xs.foldl(false, (acc, x) => acc or x == target)

  pure def listMoveToEndStr(xs: List[str], target: str): List[str] =
    listRemoveStr(xs, target).append(target)

  pure def listMoveToEndInt(xs: List[int], target: int): List[int] =
    listRemoveInt(xs, target).append(target)

  // Picks the first LRU node ID != current_id, or NONE_ID if none exists.
  pure def pickVictim(lru: List[int], current_id: int): int =
    lru.foldl(NONE_ID, (chosen, nid) =>
      if (chosen != NONE_ID) chosen
      else if (nid != current_id) nid
      else NONE_ID
    )

  // Detaches `victim_id` from `tree`, reparenting its children onto `victim.parent_id`.
  pure def detachNode(tree: RewindTreeState, victim_id: int): RewindTreeState = {
    val victim = tree.nodes.get(victim_id)
    val pid = victim.parent_id
    val kids = victim.children
    val remainingKeys = tree.nodes.keys().exclude(Set(victim_id))
    val updatedNodes = remainingKeys.mapBy(nid => {
      val n = tree.nodes.get(nid)
      if (nid == pid) {
        val withoutVictim = listRemoveInt(n.children, victim_id)
        val mergedKids = kids.foldl(withoutVictim, (acc, c) => acc.append(c))
        { ...n, children: mergedKids }
      } else if (listContainsInt(kids, nid)) {
        { ...n, parent_id: pid }
      } else {
        n
      }
    })
    {
      ...tree,
      nodes: updatedNodes,
      lru: listRemoveInt(tree.lru, victim_id),
    }
  }

  // Commits a new snapshot node pointing to `snap_slot` into `tree` with LRU eviction.
  pure def commitTreeNode(tree: RewindTreeState, snap_slot: int): RewindTreeState = {
    val nid = tree.next_id
    val pid = tree.current_id
    val newNode: TreeNode = {
      node_id: nid,
      parent_id: pid,
      snap_slot: snap_slot,
      children: List(),
    }
    val nodesWithParentUpdated =
      if (pid != NONE_ID and tree.nodes.keys().contains(pid)) {
        val p = tree.nodes.get(pid)
        tree.nodes.set(pid, { ...p, children: p.children.append(nid) })
      } else {
        tree.nodes
      }
    val afterInsert: RewindTreeState = {
      max_depth: tree.max_depth,
      nodes: nodesWithParentUpdated.put(nid, newNode),
      lru: listMoveToEndInt(tree.lru, nid),
      next_id: nid + 1,
      current_id: nid,
    }
    // At most one node is added per commit, so at most one victim is evicted.
    if (afterInsert.nodes.keys().size() > afterInsert.max_depth) {
      val victim = pickVictim(afterInsert.lru, afterInsert.current_id)
      if (victim != NONE_ID) detachNode(afterInsert, victim) else afterInsert
    } else {
      afterInsert
    }
  }

  // Walks `hops` parent edges from `start_id` using a constant `range` bound for
  // Apalache compatibility (`hops <= MAX_REWIND_DEPTH`).
  // Returns NONE_ID if `hops > MAX_REWIND_DEPTH` or any hop reaches root / an absent node.
  pure def walkParents(nodes: int -> TreeNode, start_id: int, hops: int): int =
    if (hops > MAX_REWIND_DEPTH) NONE_ID
    else range(0, MAX_REWIND_DEPTH).foldl(start_id, (cur, step_i) =>
      if (step_i >= hops) cur
      else if (cur == NONE_ID or not(nodes.keys().contains(cur))) NONE_ID
      else nodes.get(cur).parent_id
    )

  // Computes ancestor chain length from `start_id` using a constant `range` bound
  // (`MAX_REWIND_DEPTH + 1`) for Apalache compatibility.
  // Returns `MAX_REWIND_DEPTH + 1` if a cycle ever existed (caught by `rewindTreeInvariants`).
  pure def ancestorDepth(nodes: int -> TreeNode, start_id: int): int = {
    val res = range(0, MAX_REWIND_DEPTH + 1).foldl({ cur: start_id, steps: 0 }, (acc, _) =>
      if (acc.cur == NONE_ID or not(nodes.keys().contains(acc.cur))) acc
      else { cur: nodes.get(acc.cur).parent_id, steps: acc.steps + 1 }
    )
    res.steps
  }

  pure def pruneExpected(m: int -> ModelState, keep: Set[int]): int -> ModelState =
    m.keys().intersect(keep).mapBy(k => m.get(k))

  pure def pruneSnapTokens(m: int -> List[int], keep: Set[int]): int -> List[int] =
    m.keys().intersect(keep).mapBy(k => m.get(k))

  // ── State variables ──────────────────────────────────────────────────────────

  var sessions: str -> SessionRecord
  var session_lru: List[str]          // least-recently-used session ID first
  var slot_store: int -> ModelState   // heap table of mutable state buffers
  var next_slot_id: int
  var last_op: OpRecord

  // ── Initialization ───────────────────────────────────────────────────────────

  action init = all {
    sessions' = Map(),
    session_lru' = List(),
    slot_store' = Map(),
    next_slot_id' = 0,
    last_op' = {
      op: "init",
      session_id: "",
      arg_int: 0,
      status: 200,
      error_code: "",
      prefill_used: false,
      landed_id: NONE_ID,
      evicted_ids: List(),
    },
  }

  // ── Actions (5 endpoints + DELETE) ───────────────────────────────────────────

  // GET /v1/model/info (read-only)
  action modelInfo = all {
    sessions' = sessions,
    session_lru' = session_lru,
    slot_store' = slot_store,
    next_slot_id' = next_slot_id,
    last_op' = {
      op: "model_info",
      session_id: "",
      arg_int: 0,
      status: 200,
      error_code: "",
      prefill_used: false,
      landed_id: NONE_ID,
      evicted_ids: List(),
    },
  }

  // POST /v1/sessions
  action createSession(sid: str, depth: int): bool =
    if (sessions.keys().contains(sid)) all {
      // 409 session_already_exists (no state mutation)
      sessions' = sessions,
      session_lru' = session_lru,
      slot_store' = slot_store,
      next_slot_id' = next_slot_id,
      last_op' = {
        op: "create_session",
        session_id: sid,
        arg_int: depth,
        status: 409,
        error_code: "session_already_exists",
        prefill_used: false,
        landed_id: NONE_ID,
        evicted_ids: List(),
      },
    } else {
      val needsEvict = session_lru.length() >= MAX_CONCURRENT
      val evList = if (needsEvict) List(session_lru.head()) else List()
      val baseLru = if (needsEvict) session_lru.tail() else session_lru
      val baseKeys =
        if (needsEvict) sessions.keys().exclude(Set(session_lru.head()))
        else sessions.keys()
      val baseSessions = baseKeys.mapBy(k => sessions.get(k))
      val freshSlot = next_slot_id
      val newRec: SessionRecord = {
        live_slot: freshSlot,
        is_fresh: true,
        rewind_depth: depth,
        tokens: List(),
        tree: emptyTree(depth),
        snap_expected: Map(),
        snap_tokens: Map(),
      }
      all {
        sessions' = baseSessions.put(sid, newRec),
        session_lru' = baseLru.append(sid),
        slot_store' = slot_store.put(freshSlot, ZERO_STATE),
        next_slot_id' = freshSlot + 1,
        last_op' = {
          op: "create_session",
          session_id: sid,
          arg_int: depth,
          status: 201,
          error_code: "",
          prefill_used: false,
          landed_id: NONE_ID,
          evicted_ids: evList,
        },
      }
    }

  // DELETE /v1/sessions/{id}
  action deleteSession(sid: str): bool =
    if (not(sessions.keys().contains(sid))) all {
      sessions' = sessions,
      session_lru' = session_lru,
      slot_store' = slot_store,
      next_slot_id' = next_slot_id,
      last_op' = {
        op: "delete_session",
        session_id: sid,
        arg_int: 0,
        status: 404,
        error_code: "session_not_found",
        prefill_used: false,
        landed_id: NONE_ID,
        evicted_ids: List(),
      },
    } else {
      val remaining = sessions.keys().exclude(Set(sid))
      all {
        sessions' = remaining.mapBy(k => sessions.get(k)),
        session_lru' = listRemoveStr(session_lru, sid),
        slot_store' = slot_store,
        next_slot_id' = next_slot_id,
        last_op' = {
          op: "delete_session",
          session_id: sid,
          arg_int: 0,
          status: 200,
          error_code: "",
          prefill_used: false,
          landed_id: NONE_ID,
          evicted_ids: List(),
        },
      }
    }

  // POST /v1/sessions/{id}/stream (delta token ingestion with in-place mutation of live_slot)
  action streamToken(sid: str, tok: int): bool =
    if (not(sessions.keys().contains(sid))) all {
      sessions' = sessions,
      session_lru' = session_lru,
      slot_store' = slot_store,
      next_slot_id' = next_slot_id,
      last_op' = {
        op: "stream",
        session_id: sid,
        arg_int: tok,
        status: 404,
        error_code: "session_not_found",
        prefill_used: false,
        landed_id: NONE_ID,
        evicted_ids: List(),
      },
    } else {
      val rec = sessions.get(sid)
      val usedPrefill = rec.is_fresh
      val curState = slot_store.get(rec.live_slot)
      val nextState = advanceState(curState, tok)
      // On fresh prefill, SessionStore.prefill clones a new state into the store;
      // on subsequent step, an in-place backend mutates `live_slot` directly!
      val targetSlot = if (usedPrefill) next_slot_id else rec.live_slot
      val nextNextSlot = if (usedPrefill) next_slot_id + 1 else next_slot_id
      val updatedRec: SessionRecord = {
        ...rec,
        live_slot: targetSlot,
        is_fresh: false,
        tokens: rec.tokens.append(tok),
      }
      all {
        sessions' = sessions.set(sid, updatedRec),
        session_lru' = listMoveToEndStr(session_lru, sid),
        slot_store' = slot_store.put(targetSlot, nextState),
        next_slot_id' = nextNextSlot,
        last_op' = {
          op: "stream",
          session_id: sid,
          arg_int: tok,
          status: 200,
          error_code: "",
          prefill_used: usedPrefill,
          landed_id: NONE_ID,
          evicted_ids: List(),
        },
      }
    }

  // POST /v1/sessions/{id}/snapshot
  // Allocates a fresh slot via `clone_state` (`SessionStore.get_state`).
  // Note: `SessionStore.get_state` does NOT touch `session_lru`.
  action snapshotSession(sid: str): bool =
    if (not(sessions.keys().contains(sid))) all {
      sessions' = sessions,
      session_lru' = session_lru,
      slot_store' = slot_store,
      next_slot_id' = next_slot_id,
      last_op' = {
        op: "snapshot",
        session_id: sid,
        arg_int: 0,
        status: 404,
        error_code: "session_not_found",
        prefill_used: false,
        landed_id: NONE_ID,
        evicted_ids: List(),
      },
    } else {
      val rec = sessions.get(sid)
      if (rec.rewind_depth == 0) all {
        sessions' = sessions,
        session_lru' = session_lru,
        slot_store' = slot_store,
        next_slot_id' = next_slot_id,
        last_op' = {
          op: "snapshot",
          session_id: sid,
          arg_int: 0,
          status: 400,
          error_code: "rewind_disabled",
          prefill_used: false,
          landed_id: NONE_ID,
          evicted_ids: List(),
        },
      } else {
        val snapSlot = next_slot_id
        val clonedState = slot_store.get(rec.live_slot)
        val snapId = rec.tree.next_id
        val newTree = commitTreeNode(rec.tree, snapSlot)
        val retained = newTree.nodes.keys()
        val newExpected = pruneExpected(rec.snap_expected.put(snapId, clonedState), retained)
        val newSnapTokens = pruneSnapTokens(rec.snap_tokens.put(snapId, rec.tokens), retained)
        val updatedRec: SessionRecord = {
          ...rec,
          tree: newTree,
          snap_expected: newExpected,
          snap_tokens: newSnapTokens,
        }
        all {
          sessions' = sessions.set(sid, updatedRec),
          session_lru' = session_lru,
          slot_store' = slot_store.put(snapSlot, clonedState),
          next_slot_id' = snapSlot + 1,
          last_op' = {
            op: "snapshot",
            session_id: sid,
            arg_int: 0,
            status: 200,
            error_code: "",
            prefill_used: false,
            landed_id: snapId,
            evicted_ids: List(),
          },
        }
      }
    }

  // POST /v1/sessions/{id}/rewind (by absolute snapshot_id)
  // Clones snapshot into a fresh live_slot via `SessionStore.set_state`, touches
  // both tree LRU and session LRU, sets is_fresh = false, and restores tokens.
  action rewindTo(sid: str, target_id: int): bool =
    if (not(sessions.keys().contains(sid))) all {
      sessions' = sessions,
      session_lru' = session_lru,
      slot_store' = slot_store,
      next_slot_id' = next_slot_id,
      last_op' = {
        op: "rewind_to",
        session_id: sid,
        arg_int: target_id,
        status: 404,
        error_code: "session_not_found",
        prefill_used: false,
        landed_id: NONE_ID,
        evicted_ids: List(),
      },
    } else {
      val rec = sessions.get(sid)
      if (rec.rewind_depth == 0) all {
        sessions' = sessions,
        session_lru' = session_lru,
        slot_store' = slot_store,
        next_slot_id' = next_slot_id,
        last_op' = {
          op: "rewind_to",
          session_id: sid,
          arg_int: target_id,
          status: 400,
          error_code: "rewind_disabled",
          prefill_used: false,
          landed_id: NONE_ID,
          evicted_ids: List(),
        },
      } else if (not(rec.tree.nodes.keys().contains(target_id))) all {
        sessions' = sessions,
        session_lru' = session_lru,
        slot_store' = slot_store,
        next_slot_id' = next_slot_id,
        last_op' = {
          op: "rewind_to",
          session_id: sid,
          arg_int: target_id,
          status: 404,
          error_code: "snapshot_not_found",
          prefill_used: false,
          landed_id: NONE_ID,
          evicted_ids: List(),
        },
      } else {
        val node = rec.tree.nodes.get(target_id)
        val restoredState = slot_store.get(node.snap_slot)
        val freshLiveSlot = next_slot_id
        val newTree: RewindTreeState = {
          ...rec.tree,
          current_id: target_id,
          lru: listMoveToEndInt(rec.tree.lru, target_id),
        }
        val updatedRec: SessionRecord = {
          ...rec,
          live_slot: freshLiveSlot,
          is_fresh: false,
          tokens: rec.snap_tokens.get(target_id),
          tree: newTree,
        }
        all {
          sessions' = sessions.set(sid, updatedRec),
          session_lru' = listMoveToEndStr(session_lru, sid),
          slot_store' = slot_store.put(freshLiveSlot, restoredState),
          next_slot_id' = freshLiveSlot + 1,
          last_op' = {
            op: "rewind_to",
            session_id: sid,
            arg_int: target_id,
            status: 200,
            error_code: "",
            prefill_used: false,
            landed_id: target_id,
            evicted_ids: List(),
          },
        }
      }
    }

  // POST /v1/sessions/{id}/rewind (by relative turns)
  action rewindTurns(sid: str, turns: int): bool =
    if (not(sessions.keys().contains(sid))) all {
      sessions' = sessions,
      session_lru' = session_lru,
      slot_store' = slot_store,
      next_slot_id' = next_slot_id,
      last_op' = {
        op: "rewind_turns",
        session_id: sid,
        arg_int: turns,
        status: 404,
        error_code: "session_not_found",
        prefill_used: false,
        landed_id: NONE_ID,
        evicted_ids: List(),
      },
    } else if (turns < 1) all {
      sessions' = sessions,
      session_lru' = session_lru,
      slot_store' = slot_store,
      next_slot_id' = next_slot_id,
      last_op' = {
        op: "rewind_turns",
        session_id: sid,
        arg_int: turns,
        status: 400,
        error_code: "invalid_rewind",
        prefill_used: false,
        landed_id: NONE_ID,
        evicted_ids: List(),
      },
    } else {
      val rec = sessions.get(sid)
      if (rec.rewind_depth == 0) all {
        sessions' = sessions,
        session_lru' = session_lru,
        slot_store' = slot_store,
        next_slot_id' = next_slot_id,
        last_op' = {
          op: "rewind_turns",
          session_id: sid,
          arg_int: turns,
          status: 400,
          error_code: "rewind_disabled",
          prefill_used: false,
          landed_id: NONE_ID,
          evicted_ids: List(),
        },
      } else {
        val target =
          if (rec.tree.current_id == NONE_ID) NONE_ID
          else walkParents(rec.tree.nodes, rec.tree.current_id, turns)
        if (target == NONE_ID or not(rec.tree.nodes.keys().contains(target))) all {
          sessions' = sessions,
          session_lru' = session_lru,
          slot_store' = slot_store,
          next_slot_id' = next_slot_id,
          last_op' = {
            op: "rewind_turns",
            session_id: sid,
            arg_int: turns,
            status: 400,
            error_code: "invalid_rewind",
            prefill_used: false,
            landed_id: NONE_ID,
            evicted_ids: List(),
          },
        } else {
          val node = rec.tree.nodes.get(target)
          val restoredState = slot_store.get(node.snap_slot)
          val freshLiveSlot = next_slot_id
          val newTree: RewindTreeState = {
            ...rec.tree,
            current_id: target,
            lru: listMoveToEndInt(rec.tree.lru, target),
          }
          val updatedRec: SessionRecord = {
            ...rec,
            live_slot: freshLiveSlot,
            is_fresh: false,
            tokens: rec.snap_tokens.get(target),
            tree: newTree,
          }
          all {
            sessions' = sessions.set(sid, updatedRec),
            session_lru' = listMoveToEndStr(session_lru, sid),
            slot_store' = slot_store.put(freshLiveSlot, restoredState),
            next_slot_id' = freshLiveSlot + 1,
            last_op' = {
              op: "rewind_turns",
              session_id: sid,
              arg_int: turns,
              status: 200,
              error_code: "",
              prefill_used: false,
              landed_id: target,
              evicted_ids: List(),
            },
          }
        }
      }
    }

  // ── Non-deterministic step relation ──────────────────────────────────────────

  action step = any {
    modelInfo,
    nondet sid = oneOf(SESSION_IDS)
    nondet depth = oneOf(MAX_DEPTH_CHOICES)
    createSession(sid, depth),
    nondet sid = oneOf(SESSION_IDS)
    deleteSession(sid),
    nondet sid = oneOf(SESSION_IDS)
    nondet tok = oneOf(TOKENS)
    streamToken(sid, tok),
    nondet sid = oneOf(SESSION_IDS)
    snapshotSession(sid),
    nondet sid = oneOf(SESSION_IDS)
    nondet target = oneOf(Set(0, 1, 2, 3, 4))
    rewindTo(sid, target),
    nondet sid = oneOf(SESSION_IDS)
    nondet turns = oneOf(REWIND_TURN_CHOICES)
    rewindTurns(sid, turns),
  }

  // ── Safety Invariants ────────────────────────────────────────────────────────

  // 1. SessionStore LRU capacity and bijection between `sessions` and `session_lru`.
  val sessionStoreBounded: bool = all {
    sessions.keys().size() <= MAX_CONCURRENT,
    session_lru.length() == sessions.keys().size(),
    sessions.keys().forall(sid => listContainsStr(session_lru, sid)),
    session_lru.indices().forall(i =>
      session_lru.indices().forall(j =>
        i == j or session_lru[i] != session_lru[j]
      )
    ),
  }

  // 2. Non-aliasing across all live session slots and all retained snapshot slots.
  val allLiveAndSnapshotSlotsDisjoint: bool = all {
    // Every live slot and retained snapshot slot exists in `slot_store`.
    sessions.keys().forall(sid => {
      val rec = sessions.get(sid)
      all {
        slot_store.keys().contains(rec.live_slot),
        rec.tree.nodes.keys().forall(nid =>
          slot_store.keys().contains(rec.tree.nodes.get(nid).snap_slot)
        ),
      }
    }),
    // Distinct live sessions never share a live_slot.
    sessions.keys().forall(s1 =>
      sessions.keys().forall(s2 =>
        s1 == s2 or sessions.get(s1).live_slot != sessions.get(s2).live_slot
      )
    ),
    // No live session's live_slot aliases ANY retained snapshot's snap_slot.
    sessions.keys().forall(s1 =>
      sessions.keys().forall(s2 =>
        sessions.get(s2).tree.nodes.keys().forall(nid =>
          sessions.get(s1).live_slot != sessions.get(s2).tree.nodes.get(nid).snap_slot
        )
      )
    ),
    // Distinct retained snapshots never share a snap_slot.
    sessions.keys().forall(s1 =>
      sessions.keys().forall(s2 =>
        sessions.get(s1).tree.nodes.keys().forall(n1 =>
          sessions.get(s2).tree.nodes.keys().forall(n2 =>
            (s1 == s2 and n1 == n2) or
            sessions.get(s1).tree.nodes.get(n1).snap_slot !=
              sessions.get(s2).tree.nodes.get(n2).snap_slot
          )
        )
      )
    ),
  }

  // 3. Every retained snapshot's 6-slot ModelState in `slot_store` equals its exact
  //    committed value (`snap_expected`), proving zero mutation after commit.
  val snapshotValuesImmutable: bool =
    sessions.keys().forall(sid => {
      val rec = sessions.get(sid)
      rec.tree.nodes.keys().forall(nid => {
        val snapSlot = rec.tree.nodes.get(nid).snap_slot
        and {
          rec.snap_expected.keys().contains(nid),
          rec.snap_tokens.keys().contains(nid),
          slot_store.get(snapSlot) == rec.snap_expected.get(nid),
        }
      })
    })

  // 4. Exact state-to-token-history consistency for every live session:
  //    replaying `rec.tokens` from `ZERO_STATE` yields `slot_store.get(rec.live_slot)`.
  val liveStateMatchesTokenHistory: bool =
    sessions.keys().forall(sid => {
      val rec = sessions.get(sid)
      val replayed = rec.tokens.foldl(ZERO_STATE, (st, tok) => advanceState(st, tok))
      all {
        slot_store.get(rec.live_slot) == replayed,
        not(rec.is_fresh) or rec.tokens.length() == 0,
      }
    })

  // 5. RewindTree capacity, current-node non-eviction, LRU bijection, parent-child
  //    bidirectionality, acyclicity, and rewind_depth == 0 emptiness.
  val rewindTreeInvariants: bool =
    sessions.keys().forall(sid => {
      val rec = sessions.get(sid)
      val tree = rec.tree
      val nkeys = tree.nodes.keys()
      all {
        tree.max_depth == rec.rewind_depth,
        nkeys.size() <= tree.max_depth,
        tree.lru.length() == nkeys.size(),
        nkeys.forall(nid => listContainsInt(tree.lru, nid)),
        // Current node exists iff tree is non-empty, and is never evicted.
        if (nkeys.size() == 0) tree.current_id == NONE_ID
        else nkeys.contains(tree.current_id),
        // Parent-child bidirectionality & acyclicity.
        nkeys.forall(nid => {
          val n = tree.nodes.get(nid)
          all {
            n.node_id == nid,
            if (n.parent_id == NONE_ID) true
            else and {
              nkeys.contains(n.parent_id),
              listContainsInt(tree.nodes.get(n.parent_id).children, nid),
            },
            n.children.indices().forall(i => {
              val cid = n.children[i]
              and {
                nkeys.contains(cid),
                tree.nodes.get(cid).parent_id == nid,
              }
            }),
            // Acyclic: walking parents terminates within `nkeys.size()` steps.
            ancestorDepth(tree.nodes, nid) <= nkeys.size(),
          }
        }),
      }
    })

  // 6. Fresh-session prefill vs live/rewound step contract on `last_op`.
  val prefillProtocolContract: bool =
    if (last_op.op == "stream" and last_op.status == 200)
      sessions.keys().contains(last_op.session_id) and
      not(sessions.get(last_op.session_id).is_fresh)
    else
      not(last_op.prefill_used)

  // Combined safety invariant verified by `quint run` and `quint verify` (Apalache).
  val allInvariants: bool = all {
    sessionStoreBounded,
    allLiveAndSnapshotSlotsDisjoint,
    snapshotValuesImmutable,
    liveStateMatchesTokenHistory,
    rewindTreeInvariants,
    prefillProtocolContract,
  }

  // ── Deterministic trace-generation runs (used for checked-in ITF fixtures) ──

  run linearSnapshotRewindTest = {
    init
      .then(modelInfo)
      .then(createSession("s1", 3))
      .then(streamToken("s1", 1))
      .then(snapshotSession("s1"))
      .then(streamToken("s1", 2))
      .then(snapshotSession("s1"))
      .then(streamToken("s1", 3))
      .then(rewindTurns("s1", 1))
      .then(streamToken("s1", 1))
      .then(rewindTo("s1", 0))
      .then(streamToken("s1", 2))
      .then(deleteSession("s1"))
      .expect(allInvariants)
  }

  run branchingAndEvictionTest = {
    init
      .then(createSession("s1", 3))
      .then(streamToken("s1", 1))
      .then(snapshotSession("s1"))   // id 0 (root)
      .then(streamToken("s1", 2))
      .then(snapshotSession("s1"))   // id 1 (child of 0)
      .then(streamToken("s1", 3))
      .then(snapshotSession("s1"))   // id 2 (child of 1)
      .then(rewindTo("s1", 0))       // touch id 0 -> LRU order is [1, 2, 0]
      .then(streamToken("s1", 3))
      .then(snapshotSession("s1"))   // id 3 (child of 0); evicts id 1 and reparents id 2 -> parent 0!
      .then(rewindTo("s1", 1))       // 404 snapshot_not_found (evicted)
      .then(rewindTo("s1", 2))       // lands on reparented id 2 (parent is now 0!)
      .then(rewindTurns("s1", 1))    // 1 hop from reparented id 2 lands directly on id 0!
      .then(rewindTurns("s1", 2))    // 400 invalid_rewind (depth exceeded at root)
      .then(streamToken("s1", 2))
      .then(snapshotSession("s1"))   // id 4 (child of 0); evicts id 3
      .then(rewindTo("s1", 0))
      .then(streamToken("s1", 1))
      .expect(allInvariants)
  }

  run multiSessionLruAndErrorsTest = {
    init
      .then(createSession("s1", 0))  // rewind disabled
      .then(createSession("s1", 2))  // 409 session_already_exists
      .then(streamToken("s1", 1))
      .then(snapshotSession("s1"))   // 400 rewind_disabled
      .then(rewindTurns("s1", 1))    // 400 rewind_disabled
      .then(createSession("s2", 2))
      .then(streamToken("s2", 2))
      .then(snapshotSession("s2"))   // id 0
      .then(streamToken("s1", 3))    // touch s1 -> s2 becomes LRU
      .then(createSession("s3", 2))  // evicts s2!
      .then(streamToken("s2", 1))    // 404 session_not_found (evicted)
      .then(streamToken("s3", 2))
      .then(snapshotSession("s3"))   // id 0
      .then(streamToken("s3", 3))
      .then(rewindTo("s3", 0))
      .then(deleteSession("s1"))
      .then(deleteSession("s1"))     // 404 session_not_found
      .then(modelInfo)
      .expect(allInvariants)
  }
}
