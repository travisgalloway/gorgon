"""Multi-session state map: session_id -> that session's fixed-size recurrent state.

Multi-session serving is the easy regime for Mamba: constant memory per session, so
`max_concurrent = memory_budget / per_session_state`. We serialize within a session
(the recurrence is a sequential dependency) and parallelize across sessions — each
session's state is an independent value, so there is no cross-session coupling. No
batching at POC scale; this is single-threaded bookkeeping over the seam's functional
`step(token, state) -> (logits, new_state)` primitive.

Portable (no `mlx`/`torch`): state is an opaque blob from the seam; we only ever pass
it back into `model.step`, snapshot it via `model.clone_state`, and key it by id. The
per-session byte size is pure config arithmetic, so the memory budget is computable
here without a backend.

Usage::

    store = SessionStore(model, memory_budget_bytes=2 * 1024**3)
    store.create("s1")
    logits = store.prefill("s1", prompt_ids)   # whole prompt in ONE parallel scan
    logits = store.step("s1", next_id)         # then one token at a time

    history = SessionHistory(store, "s1")      # composes the store with serve.rewind
    history.commit_turn()                      # snapshot this turn boundary into the tree
    history.rewind_turns(1)                    # ... and restore it later, in place

`SessionHistory` (below) is the composition point between this module and
`serve.rewind.RewindTree`; `scripts/generate.py --interactive` is the entry point that
drives it (#305).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional, Sequence

import numpy as np

from ..model.blocks import MambaConfig
from ..model.interface import Array, ModelInterface, State
from .rewind import RewindTree

# Bytes per state element by declared precision. Note the conservative default below:
# the MLX backend keeps the SSM state in fp32 even when precision is fp16, so a naive
# `floats * _BYTES_PER[precision]` under-counts. Budgeting must not under-count.
_BYTES_PER = {"fp32": 4, "fp16": 2, "bf16": 2}


def per_session_state_floats(config: MambaConfig) -> int:
    """Element count of one session's recurrent state (batch=1), from config alone.

    For Mamba-2 (`recurrent_mixer == "mamba2"`): per layer, a conv window
    ``(d_conv-1, d_inner)`` plus an SSM state ``(n_heads, head_dim, d_state)``.
    For GDN-2 (`recurrent_mixer == "gdn2"`): per recurrent layer, a QKV conv window
    ``(gdn_conv_width-1, 3*gdn_d_inner)``, matrix state ``(gdn_n_heads, D, D)``,
    optional trapezoidal ``prev_v`` ``(gdn_d_inner,)``, and scalar ``pos_offset``.
    In paired mode (`block_mode == "paired"`), `n_layers - n_attention_layers`
    layers hold recurrent state (attention layers hold KV caches instead).
    """
    block_mode = getattr(config, "block_mode", "sequential")
    if getattr(config, "recurrent_mixer", "mamba2") == "gdn2":
        if block_mode == "paired":
            n_rec = config.n_layers - config.n_attention_layers
        else:
            n_rec = config.n_layers - config.n_attention_layers - config.n_moe_layers
        d_gdn = config.gdn_d_inner
        H, D = config.gdn_n_heads_resolved, config.gdn_head_dim
        per_layer = (
            (config.gdn_conv_width - 1) * 3 * d_gdn
            + H * D * D
            + (d_gdn if config.gdn_use_trapezoidal else 0)
            + 1
        )
        return n_rec * per_layer
    per_layer = (config.d_conv - 1) * config.d_inner \
        + config.n_heads * config.head_dim * config.d_state
    if block_mode == "paired":
        n_rec = config.n_layers - config.n_attention_layers
        return n_rec * per_layer
    return config.n_layers * per_layer


def engram_state_bytes(config: MambaConfig) -> int:
    """Fixed per-session Engram state bytes (batch=1): int64 token history + fp32 conv states (#555).

    Returns 0 when Engram is disabled (`use_engram=False` or no `engram_layers`).
    """
    if not getattr(config, "use_engram", False):
        return 0
    engram_layers = getattr(config, "engram_layers", None) or ()
    if not engram_layers:
        return 0
    max_order = getattr(config, "engram_max_order", None)
    if max_order is None:
        orders = getattr(config, "engram_orders", (2, 3)) or ()
        max_order = max(orders, default=1)
    hist_bytes = max(int(max_order) - 1, 0) * 8
    conv_width = int(getattr(config, "engram_conv_width", 0) or 0)
    d_model = int(getattr(config, "d_model", 0) or 0)
    conv_bytes = len(engram_layers) * max(conv_width - 1, 0) * d_model * 4
    return hist_bytes + conv_bytes


def kv_cache_elements_per_token(config: MambaConfig) -> int:
    """Number of elements stored in the key-value cache per token across all attention layers.

    With MLA enabled (#355), each attention layer caches only the low-rank latent vector
    c^{KV} (mla_latent_dim) and decoupled rotary key k^R (mla_rope_dim).
    Otherwise (MHA or GQA #489), each layer stores keys and values for `n_kv_heads_resolved`
    heads (2 * n_kv_heads_resolved * attn_head_dim).
    """
    n_attn = getattr(config, "n_attention_layers", 0)
    if not n_attn:
        return 0
    if getattr(config, "use_mla", False):
        per_layer = config.mla_latent_dim_resolved + config.mla_rope_dim_resolved
    else:
        per_layer = 2 * config.n_kv_heads_resolved * config.attn_head_dim
    return n_attn * per_layer


def kv_cache_memory_bytes(config: MambaConfig, seq_len: int, *, precision: Optional[str] = None) -> int:
    """Key-value cache memory consumption in bytes at sequence length `seq_len`."""
    prec = precision or getattr(config, "precision", "fp32")
    bytes_per = 4 if prec == "fp32" else 2
    return kv_cache_elements_per_token(config) * seq_len * bytes_per


def per_session_state_bytes(config: MambaConfig, *, conservative_fp32: bool = True) -> int:
    """Fixed bytes for one session's recurrent + Engram state. Defaults to fp32 upper bound.

    `conservative_fp32=True` charges 4 bytes/element regardless of precision. This
    over-budgets slightly for fp16/bf16 conv state but never under-counts — the right
    failure direction for an admission gate (over-budget = refuse a session; under-budget
    = OOM). Pass `conservative_fp32=False` for the precision-accurate (optimistic) number
    when reporting rather than gating.
    """
    bytes_per = 4 if conservative_fp32 else _BYTES_PER[config.precision]
    return per_session_state_floats(config) * bytes_per + engram_state_bytes(config)


class SessionStore:
    """A bounded, LRU-evicting map from session id to opaque recurrent + KV state.

    Admission is gated either by an explicit `max_concurrent` or by a `memory_budget_bytes`
    ceiling accounting for both fixed recurrent/Engram state and dynamic per-token
    attention KV cache bytes (#555). When the live set would exceed the cap, the
    least-recently-used other session(s) are evicted (never the currently active session).
    """

    def __init__(self, model: ModelInterface, memory_budget_bytes: Optional[int] = None,
                 max_concurrent: Optional[int] = None):
        self.model = model
        self._states: "OrderedDict[str, State]" = OrderedDict()
        # Tokens consumed per session (used for prefill fresh vs suffix dispatch and
        # dynamic attention KV cache byte accounting). `None` means unknown position.
        self._positions: "dict[str, Optional[int]]" = {}
        self._pinned: "dict[str, int]" = {}
        self.memory_budget_bytes: Optional[int] = memory_budget_bytes
        self._per_session_bytes = per_session_state_bytes(model.config)
        self._kv_bytes_per_token = kv_cache_memory_bytes(model.config, 1, precision="fp32")
        self._explicit_max_concurrent = max_concurrent is not None
        self.last_evicted: list[str] = []
        self.last_prefill_used_parallel: bool = False

        if max_concurrent is not None:
            if max_concurrent < 1:
                raise ValueError(f"max_concurrent={max_concurrent} must be >= 1")
            self.max_concurrent: Optional[int] = max_concurrent
        elif memory_budget_bytes is not None:
            self.max_concurrent = memory_budget_bytes // self._per_session_bytes
            if self.max_concurrent < 1:
                raise ValueError(
                    f"memory_budget_bytes={memory_budget_bytes} cannot hold even one "
                    f"session (needs {self._per_session_bytes} bytes)."
                )
        else:
            self.max_concurrent = None  # unbounded

    # --- lifecycle ---
    def create(self, session_id: str) -> list[str]:
        """Start a fresh session. Returns the ids evicted to admit it (LRU first)."""
        if session_id in self._states:
            raise ValueError(f"session {session_id!r} already exists")
        self._states[session_id] = self.model.init_state(batch_size=1)
        self._positions[session_id] = 0
        return self._maybe_evict(protect=session_id)

    def remove(self, session_id: str) -> None:
        del self._states[session_id]  # KeyError if absent — explicit
        self._positions.pop(session_id, None)
        self._pinned.pop(session_id, None)

    def pin(self, session_id: str) -> None:
        """Pin an active session so LRU eviction never drops it while streaming (#555)."""
        if session_id not in self._states:
            raise KeyError(session_id)
        self._pinned[session_id] = self._pinned.get(session_id, 0) + 1

    def unpin(self, session_id: str) -> None:
        """Release one pin reference on `session_id` (no-op if already removed/unpinned)."""
        count = self._pinned.get(session_id, 0)
        if count <= 1:
            self._pinned.pop(session_id, None)
        else:
            self._pinned[session_id] = count - 1

    def is_pinned(self, session_id: str) -> bool:
        """True if `session_id` currently has an active eviction pin."""
        return self._pinned.get(session_id, 0) > 0

    # --- advance ---
    def prefill(self, session_id: str, prompt_ids: Sequence[int]) -> Array:
        """Consume a prompt/suffix in ONE parallel scan; return the last position's logits.

        - Fresh session (`pos == 0`): dispatches to `model.prefill(ids, last_only=True)`.
        - Live or rewound session (`pos != 0` or `pos is None`): dispatches to
          `model.prefill_with_state(ids, state, last_only=True)` (#555). Falls back to
          token-by-token `step()` only if a legacy model does not implement
          `prefill_with_state`.
        """
        if len(prompt_ids) == 0:
            raise ValueError("prompt_ids must be non-empty")
        if session_id not in self._states:
            raise KeyError(session_id)
        pos = self._positions.get(session_id)
        ids = np.asarray(prompt_ids, dtype=np.int64)[None]                 # (1, L)
        used_parallel = False
        if pos == 0:
            logits, state = self.model.prefill(ids, last_only=True)        # logits (1, V)
            used_parallel = True
        else:
            pws = getattr(self.model, "prefill_with_state", None)
            state = None
            logits = None
            if callable(pws):
                try:
                    logits, state = pws(ids, self._states[session_id], last_only=True)
                    used_parallel = True
                except NotImplementedError:
                    used_parallel = False
            if not used_parallel:
                cur_state = self._states[session_id]
                for tok_id in prompt_ids:
                    tok = np.asarray([int(tok_id)], dtype=np.int64)
                    logits, cur_state = self.model.step(tok, cur_state)
                state = cur_state

        self.last_prefill_used_parallel = used_parallel
        # Clone on the way in, mirroring `set_state`'s discipline: the store must own an
        # independent copy that a later in-place `step` cannot alias.
        cloned = self.model.clone_state(state)
        self._states[session_id] = cloned
        self._states.move_to_end(session_id)
        if pos is not None:
            self._positions[session_id] = pos + len(prompt_ids)
        else:
            self._positions[session_id] = self._infer_kv_len(cloned)
        self._maybe_evict(protect=session_id)
        return logits

    def step(self, session_id: str, token: int) -> Array:
        """Feed one token to a session; return its logits. Marks it most-recently-used."""
        tok = np.asarray([token], dtype=np.int64)  # (1,) — batch=1; backend casts at seam
        logits, new_state = self.model.step(tok, self._states[session_id])
        self._states[session_id] = new_state
        self._states.move_to_end(session_id)
        pos = self._positions.get(session_id)
        if pos is not None:
            self._positions[session_id] = pos + 1
        else:
            inferred = self._infer_kv_len(new_state)
            if inferred is not None:
                self._positions[session_id] = inferred
        self._maybe_evict(protect=session_id)
        return logits

    # --- snapshot / restore (the bridge to serve.rewind) ---
    def get_state(self, session_id: str) -> State:
        """An independent snapshot of a session's state, safe to retain (cloned).

        `SessionHistory.commit_turn` (below) is the caller: it hands the clone straight to
        `RewindTree.commit`, which retains it as a turn-boundary node.
        """
        return self.model.clone_state(self._states[session_id])

    def set_state(
        self,
        session_id: str,
        state: State,
        *,
        position: Optional[int] = None,
    ) -> None:
        """Restore a session to a previously captured snapshot (e.g. a rewind target).

        Clones on the way in — symmetric with `get_state` — so the store owns an
        independent copy. When `position` is omitted, infers token position from any
        attention KV cache leaf if present, else marks it `None`.
        """
        cloned = self.model.clone_state(state)
        self._states[session_id] = cloned
        self._states.move_to_end(session_id)
        if position is not None:
            self._positions[session_id] = int(position)
        else:
            self._positions[session_id] = self._infer_kv_len(cloned)
        self._maybe_evict(protect=session_id)

    # --- introspection ---
    @property
    def kv_cache_bytes_per_token(self) -> int:
        return self._kv_bytes_per_token

    def session_position(self, session_id: str) -> Optional[int]:
        if session_id not in self._states:
            raise KeyError(session_id)
        return self._positions.get(session_id)

    def session_memory_bytes(self, session_id: str) -> int:
        """Live memory bytes for `session_id`: fixed recurrent/Engram state + attention KV."""
        if session_id not in self._states:
            raise KeyError(session_id)
        pos = self._positions.get(session_id)
        kv_len = pos if (pos is not None and pos > 0) else 0
        return self._per_session_bytes + kv_len * self._kv_bytes_per_token

    def total_memory_bytes(self) -> int:
        """Total live memory bytes across all active sessions."""
        return sum(self.session_memory_bytes(sid) for sid in self._states)

    def __contains__(self, session_id: str) -> bool:
        return session_id in self._states

    def __len__(self) -> int:
        return len(self._states)

    def session_ids(self) -> list[str]:
        """Live session ids, least- to most-recently-stepped."""
        return list(self._states)

    # --- internal ---
    def _infer_kv_len(self, state: State) -> Optional[int]:
        """Best-effort KV cache length inference from an opaque state for attention layers."""
        if self._kv_bytes_per_token == 0:
            return None
        cfg = getattr(self.model, "config", None)
        is_attn = getattr(cfg, "is_attention_layer", None)
        if not callable(is_attn):
            return None
        layer_states = state
        if getattr(cfg, "use_engram", False) and isinstance(state, tuple) and len(state) == 3:
            layer_states = state[0]
        if not isinstance(layer_states, (list, tuple)):
            return None
        for idx, st in enumerate(layer_states):
            if is_attn(idx) and isinstance(st, (list, tuple)) and len(st) >= 1:
                leaf = st[0]
                shape = getattr(leaf, "shape", None)
                if shape is not None and len(shape) == 4:
                    return int(shape[2])
        return None

    def _maybe_evict(self, *, protect: Optional[str] = None) -> list[str]:
        evicted: list[str] = []
        while len(self._states) > 1:
            over_count = (
                self.max_concurrent is not None and len(self._states) > self.max_concurrent
            )
            over_mem = (
                not self._explicit_max_concurrent
                and self.memory_budget_bytes is not None
                and self.total_memory_bytes() > self.memory_budget_bytes
            )
            if not over_count and not over_mem:
                break
            victim = None
            for sid in self._states:
                if sid != protect and self._pinned.get(sid, 0) == 0:
                    victim = sid
                    break
            if victim is None:
                break
            del self._states[victim]
            self._positions.pop(victim, None)
            self._pinned.pop(victim, None)
            evicted.append(victim)
        self.last_evicted = evicted
        return evicted


class SessionHistory:
    """Turn-boundary history for ONE session: the composition of `SessionStore` and
    `serve.rewind.RewindTree`.

    `SessionStore` owns the live state and `RewindTree` owns the retained snapshots;
    neither knows about the other. This class is the join: `commit_turn` snapshots the
    live session (`store.get_state`, which clones at the seam) into the tree, and
    `rewind_to` pulls a snapshot back out (`tree.rewind`) and reinstalls it
    (`store.set_state`). It never touches the model and never inspects a `State` — above
    the seam `State` is opaque, so the blob is only ever passed through.

    **Rewinds count RETAINED boundaries, not wall-clock turns.** The tree is LRU-capped at
    `max_depth`, and `RewindTree._detach` reparents an evicted node's children onto its
    grandparent so deeper branches outlive the cap. One "parent hop" therefore skips any
    turn that has already been evicted. `rewind_turns(n)` walks `n` retained parents; if
    the run is long enough for eviction, that is not the same as "n turns ago", and the
    caller is told the retained depth when it asks for more than exists.

    Guards **reject**; none clamps and none silently no-ops. Asking to rewind further than
    the retained history raises rather than landing on the root, because a rewind that
    quietly lands somewhere else is indistinguishable from one that worked.
    """

    def __init__(self, store: SessionStore, session_id: str, max_depth: int = 32) -> None:
        if session_id not in store:
            raise KeyError(
                f"session {session_id!r} does not exist in the store; create it before "
                "attaching a SessionHistory")
        self.store = store
        self.session_id = session_id
        self.tree = RewindTree(max_depth=max_depth)   # raises if max_depth < 1
        # Ids in commit order. The tree evicts, so this is a superset of what is retained;
        # `retained_ids` filters it through the tree's own membership test rather than
        # reaching into `RewindTree._nodes`.
        self._committed: list[int] = []
        self._node_positions: dict[int, Optional[int]] = {}

    # --- the composition ---
    def commit_turn(self) -> int:
        """Snapshot the live session as a turn boundary. Returns the new node id."""
        pos = self.store.session_position(self.session_id)
        node_id = self.tree.commit(self.store.get_state(self.session_id))
        # Drop ids the tree has already evicted before appending the new one, so `_committed`
        # stays bounded by `max_depth` too. The tree is LRU-capped; without this the id list
        # would grow without bound over a long-lived session even though the tree itself
        # never does — `retained_ids()` masked the leak by filtering on every read, but never
        # freed the stale entries themselves.
        self._committed = self.retained_ids()
        self._committed.append(node_id)
        retained_set = set(self._committed)
        for stale in [nid for nid in self._node_positions if nid not in retained_set]:
            del self._node_positions[stale]
        self._node_positions[node_id] = pos
        return node_id

    def rewind_turns(self, n: int) -> int:
        """Walk `n` retained parents from the current node and restore that snapshot.

        Returns the node id landed on. Raises `ValueError` — without touching the session
        — if `n < 1`, if nothing has been committed, or if fewer than `n` retained
        ancestors exist (the message names both `n` and the available depth).
        """
        if n < 1:
            raise ValueError(f"n must be >= 1 (got {n})")
        current = self.tree.current()
        if current is None:
            raise ValueError(
                f"session {self.session_id!r} has no committed turn boundaries; "
                "call commit_turn() before rewinding")
        target = current
        for _ in range(n):
            parent = self.tree.parent(target)
            if parent is None:
                available = self.depth() - 1
                raise ValueError(
                    f"cannot rewind {n} turn(s): session {self.session_id!r} retains "
                    f"{self.depth()} boundary/boundaries including the current one, so at "
                    f"most {available} rewind hop(s) are possible "
                    f"(retained ids: {self.retained_ids()})")
            target = parent
        return self.rewind_to(target)

    def rewind_to(self, node_id: int) -> int:
        """Restore an absolute node id. Raises `LookupError` if it is unknown or evicted."""
        try:
            state = self.tree.rewind(node_id)
        except KeyError:
            raise LookupError(
                f"node {node_id} is not retained by session {self.session_id!r}'s rewind "
                f"tree (retained ids: {self.retained_ids()})") from None
        self.store.set_state(
            self.session_id, state, position=self._node_positions.get(node_id)
        )
        return node_id

    # --- introspection ---
    def current(self) -> Optional[int]:
        return self.tree.current()

    def __len__(self) -> int:
        """Retained nodes, as the tree itself counts them (the LRU cap's own view)."""
        return len(self.tree)

    def retained_ids(self) -> list[int]:
        """Committed ids that survived eviction, in commit order."""
        return [i for i in self._committed if i in self.tree]

    def depth(self) -> int:
        """Retained ancestors of the current node, inclusive. 0 if nothing is committed."""
        node = self.tree.current()
        n = 0
        while node is not None:
            n += 1
            node = self.tree.parent(node)
        return n

    def nodes(self) -> list[tuple[int, Optional[int], list[int]]]:
        """`(id, parent_id, children)` for every retained node, in commit order."""
        return [(i, self.tree.parent(i), self.tree.children(i)) for i in self.retained_ids()]

    @property
    def max_depth(self) -> int:
        return self.tree.max_depth

    def per_node_bytes(self) -> int:
        """Conservative bytes for ONE retained snapshot — pure config arithmetic."""
        return per_session_state_bytes(self.store.model.config)

    def budget_bytes(self) -> int:
        """Ceiling on what the retained tree can cost: `max_depth x per_node_bytes()`.

        Conservative (fp32-charged) and exact in shape: snapshots are uniform because the
        recurrent state is fixed-size, which is what makes a flat node count the right
        budget in the first place.
        """
        return self.max_depth * self.per_node_bytes()


# --- SessionStoreLMAdapter (#201) ----------------------------------------------------

class SessionStoreLMAdapter:
    """Implements `LMAdapter` and `SnapshotCapable` on `SessionStore` (#201).

    Bridges Gorgon's native recurrent serving stack to the LSP harness, supporting:
    - `reset(context)`: prefill prompt via `store.prefill`
    - `step(token_id)`: advance via `store.step`
    - `rollback(n_tokens)`: roll back state via `RewindTree` state snapshot restoration
      when available, or full re-prefill of `context + kept_tokens`
    - `checkpoint()` / `restore()`: snapshot/restore recurrent state directly
    """

    def __init__(
        self,
        store: SessionStore,
        *,
        tokenizer: Optional[object] = None,
        encode: Optional[Callable[[str], list[int]]] = None,
        decode: Optional[Callable[[Sequence[int]], str]] = None,
        session_id: str = "harness_session",
        rollback_strategy: str = "auto",
        use_rewind_tree: bool = True,
        max_depth: int = 64,
    ) -> None:
        self.store = store
        self.session_id = session_id
        self._rollback_strategy = rollback_strategy
        self.use_rewind_tree = use_rewind_tree
        self.history: Optional[SessionHistory] = None
        self.max_depth = max_depth

        if encode is not None:
            self._encode = encode
        elif hasattr(tokenizer, "encode"):
            self._encode = tokenizer.encode
        else:
            self._encode = lambda text: [ord(c) for c in text]

        if decode is not None:
            self._decode = decode
        elif hasattr(tokenizer, "decode"):
            self._decode = tokenizer.decode
        else:
            self._decode = lambda ids: "".join(chr(i) for i in ids)

        self._context_ids: list[int] = []
        self._gen_ids: list[int] = []
        self._last_logits: Optional[np.ndarray] = None
        self._step_snapshots: list[int] = []

        self.n_forward_tokens = 0
        self.n_forward_tokens_nocache = 0
        self.n_trim_rollbacks = 0
        self.n_reprefill_rollbacks = 0
        self.n_snapshot_rollbacks = 0
        self.n_reprefill_tokens = 0

    @property
    def rollback_strategy(self) -> str:
        return self._rollback_strategy

    def encode(self, text: str) -> list[int]:
        return list(self._encode(text))

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._decode(list(token_ids))

    def reset(self, context: str) -> np.ndarray:
        if self.session_id in self.store:
            self.store.remove(self.session_id)
        self.store.create(self.session_id)
        if self.use_rewind_tree:
            self.history = SessionHistory(self.store, self.session_id, max_depth=self.max_depth)
            self._step_snapshots = []
        else:
            self.history = None

        self._context_ids = self.encode(context)
        self._gen_ids = []
        if len(self._context_ids) == 0:
            raise ValueError("context must not tokenize to empty")

        logits = self.store.prefill(self.session_id, self._context_ids)
        self._last_logits = np.asarray(logits, dtype=np.float64)[0]
        self.n_forward_tokens += len(self._context_ids)
        self.n_forward_tokens_nocache += len(self._context_ids)

        if self.history is not None:
            node = self.history.commit_turn()
            self._step_snapshots = [node]

        return self._last_logits.copy()

    def step(self, token_id: int) -> np.ndarray:
        logits = self.store.step(self.session_id, token_id)
        self._last_logits = np.asarray(logits, dtype=np.float64)[0]
        self._gen_ids.append(token_id)
        self.n_forward_tokens += 1
        self.n_forward_tokens_nocache += 1

        if self.history is not None:
            node = self.history.commit_turn()
            self._step_snapshots.append(node)

        return self._last_logits.copy()

    def rollback(self, n_tokens: int) -> None:
        if n_tokens <= 0:
            return
        keep = len(self._gen_ids) - n_tokens
        if keep < 0:
            raise ValueError(
                f"cannot roll back {n_tokens} tokens; only {len(self._gen_ids)} generated since reset()"
            )

        self.n_forward_tokens_nocache += len(self._context_ids) + keep

        use_tree = (
            self.history is not None
            and self._rollback_strategy != "reprefill"
            and keep < len(self._step_snapshots)
            and self._step_snapshots[keep] in self.history.tree
        )

        if use_tree:
            target_node = self._step_snapshots[keep]
            self.history.rewind_to(target_node)
            self._gen_ids = self._gen_ids[:keep]
            self._step_snapshots = self._step_snapshots[: keep + 1]
            self.n_snapshot_rollbacks += 1
        else:
            kept_gen = self._gen_ids[:keep]
            if self.session_id in self.store:
                self.store.remove(self.session_id)
            self.store.create(self.session_id)
            all_ids = self._context_ids + kept_gen
            logits = self.store.prefill(self.session_id, all_ids)
            self._last_logits = np.asarray(logits, dtype=np.float64)[0]
            self._gen_ids = kept_gen
            self.n_reprefill_rollbacks += 1
            self.n_reprefill_tokens += len(all_ids)
            if self.use_rewind_tree:
                self.history = SessionHistory(self.store, self.session_id, max_depth=self.max_depth)
                node = self.history.commit_turn()
                self._step_snapshots = [node]

    def checkpoint(self) -> object:
        state = self.store.get_state(self.session_id)
        return {
            "state": state,
            "context_ids": list(self._context_ids),
            "gen_ids": list(self._gen_ids),
            "last_logits": None if self._last_logits is None else self._last_logits.copy(),
        }

    def restore(self, handle: object) -> np.ndarray:
        if not isinstance(handle, dict) or "state" not in handle:
            raise ValueError("invalid checkpoint handle")
        self.store.set_state(self.session_id, handle["state"])
        self._context_ids = list(handle["context_ids"])
        self._gen_ids = list(handle["gen_ids"])
        self._last_logits = None if handle["last_logits"] is None else handle["last_logits"].copy()
        self.n_snapshot_rollbacks += 1
        return self._last_logits

    def snapshot_bytes(self) -> int:
        return self.store.model.state_size() if hasattr(self.store.model, "state_size") else 0
