"""Packing-aware document-boundary parity (#68) on the CUDA/torch backend (#111).

Mirror of tests/test_doc_boundary_parity.py: a packed multi-document forward (with
seg_ids) must equal each document's standalone forward, proving SSM/attention state
doesn't bleed across chunk-aligned boundaries. Runs on torch-CPU — no GPU needed — so the
CUDA seg_ids path is verified on the Mac before it ships to a CUDA host.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from hypothesis import given, settings, strategies as st

from src.model.blocks import MambaConfig, load_config
from src.model.cuda_backend import CUDAMambaModel
from src.conformance.doc_boundary_parity import check_doc_boundary_parity


_PBT_MODELS: dict[str, CUDAMambaModel] = {}


def _get_pbt_model(recurrent_mixer: str) -> CUDAMambaModel:
    if recurrent_mixer not in _PBT_MODELS:
        torch.manual_seed(42)
        cfg = MambaConfig(
            d_model=16,
            n_layers=2,
            d_state=8,
            head_dim=8,
            vocab_size=32,
            seq_len=64,
            chunk_size=4,
            attn_layers=[1],
            n_attn_heads=2,
            recurrent_mixer=recurrent_mixer,
            gdn_head_dim=8,
            gdn_n_heads=2,
            use_engram=True,
            engram_layers=[0],
            engram_orders=[2, 3],
            engram_n_heads=2,
            engram_head_dim=4,
            engram_table_size=101,
            engram_conv_width=2,
        )
        _PBT_MODELS[recurrent_mixer] = CUDAMambaModel(cfg)
    return _PBT_MODELS[recurrent_mixer]


def _torch_np(a):
    return a.detach().cpu().numpy()


def _docs(cfg, lengths, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, cfg.vocab_size, size=n).tolist() for n in lengths]


def test_doc_boundary_parity_toy():
    cfg = load_config("config/toy.yaml")
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    Q = cfg.chunk_size or 64
    # exact chunk multiples, several chunks, and a short doc that needs padding
    docs = _docs(cfg, [Q, 2 * Q, 5])
    res = check_doc_boundary_parity(model, docs, Q, to_numpy=_torch_np)
    assert res["ok"] and res["max_abs_diff"] < 1e-3


def test_doc_boundary_parity_hybrid():
    cfg = load_config("config/toy-hybrid.yaml")
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    Q = cfg.chunk_size or 64
    docs = _docs(cfg, [Q, 7, Q + 3], seed=1)        # mixes attention + Mamba layers
    res = check_doc_boundary_parity(model, docs, Q, to_numpy=_torch_np)
    assert res["ok"] and res["max_abs_diff"] < 1e-3


def test_grad_checkpoint_path_supports_seg_ids():
    # poc uses grad_checkpoint=True; make sure seg_ids threads through the checkpointed
    # layer wrappers (grad is enabled here, so _layer_forward takes the _checkpoint path).
    cfg = load_config("config/toy.yaml")
    cfg.grad_checkpoint = True
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    Q = cfg.chunk_size or 64
    res = check_doc_boundary_parity(model, _docs(cfg, [Q, Q]), Q, to_numpy=_torch_np)
    assert res["ok"]


@pytest.mark.parametrize("recurrent_mixer", ["mamba2", "gdn2"])
@settings(max_examples=25, deadline=None)
@given(
    doc_lengths=st.lists(st.integers(min_value=1, max_value=11), min_size=2, max_size=5),
    chunk_align=st.booleans(),
    pad_last=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_unaligned_seg_ids_and_tail_length_pbt(
    recurrent_mixer: str, doc_lengths: list[int], chunk_align: bool, pad_last: bool, seed: int
):
    model = _get_pbt_model(recurrent_mixer)
    Q = model.config.chunk_size or 4
    docs = _docs(model.config, doc_lengths, seed=seed)
    res = check_doc_boundary_parity(
        model, docs, Q, to_numpy=_torch_np, pad_last=pad_last, chunk_align=chunk_align
    )
    assert res["ok"], (
        f"CUDA {recurrent_mixer} doc boundary leak (lengths={doc_lengths}, "
        f"chunk_align={chunk_align}, pad_last={pad_last}): {res}"
    )
