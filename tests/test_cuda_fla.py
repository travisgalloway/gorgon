"""Hermetic CPU + CUDA-gated conformance tests for FLA Triton kernels (#531).

Covers:
  * Lazy runtime probing (no eager `fla` import on `cuda_backend` import),
    `fla_status()`, `fast_path_status()` 2-tuple compatibility, and
    `GORGON_DISABLE_FLA=1` kill-switch.
  * `_seg_ids_to_cu_seqlens` across single-batch, multi-batch (`B > 1`),
    chunk-aligned, arbitrary mid-chunk, single-token, and empty inputs.
  * Hermetic fake-FLA GDN-2 dispatch (`chunk_gated_delta_rule` +
    `fused_recurrent_gated_delta_rule`) verifying `forward == step`,
    `prefill == decode`, varlen `cu_seqlens` `doc_boundary` isolation,
    `reset_mask`, Option C RoPE + trapezoidal factoring, CPU guard, and
    `b < 1e-2` exact pure-PyTorch fallback in fp32 (`rtol=1e-4, atol=1e-5`).
  * Optional FLA Mamba-2 dispatch ahead of `mamba-ssm` -> pure-PyTorch fallback.
  * CUDA + real-FLA acceptance tests (auto-skipped on non-CUDA / non-FLA hosts).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

torch = pytest.importorskip("torch")

from src.conformance.doc_boundary_parity import check_doc_boundary_parity
from src.conformance.forward_step_parity import check_forward_step_parity
from src.conformance.prefill_decode_parity import check_prefill_decode_parity
from src.model import cuda_backend
from src.model.blocks import MambaConfig
from src.model.cuda_backend import (
    CUDAMambaModel,
    GDN2Block,
    SelectiveSSM,
    _seg_ids_to_cu_seqlens,
    fast_path_status,
    fla_status,
)


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def _make_gdn2_cfg(
    *,
    d_model: int = 32,
    n_layers: int = 2,
    gdn_n_heads: int = 4,
    gdn_head_dim: int = 8,
    gdn_use_rope_phase: bool = True,
    gdn_use_trapezoidal: bool = True,
    gdn_conv_width: int = 4,
    chunk_size: int = 8,
    vocab_size: int = 64,
) -> MambaConfig:
    cfg = MambaConfig(
        d_model=d_model,
        n_layers=n_layers,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=8,
        vocab_size=vocab_size,
        seq_len=64,
        precision="fp32",
        chunk_size=chunk_size,
        recurrent_mixer="gdn2",
        gdn_n_heads=gdn_n_heads,
        gdn_head_dim=gdn_head_dim,
        gdn_use_rope_phase=gdn_use_rope_phase,
        gdn_use_trapezoidal=gdn_use_trapezoidal,
        gdn_conv_width=gdn_conv_width,
    )
    cfg.validate()
    return cfg


def _make_mamba2_cfg(*, chunk_size: int = 8) -> MambaConfig:
    cfg = MambaConfig(
        d_model=32,
        n_layers=2,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=8,
        vocab_size=64,
        seq_len=64,
        precision="fp32",
        chunk_size=chunk_size,
        recurrent_mixer="mamba2",
    )
    cfg.validate()
    return cfg


# --------------------------------------------------------------------------- #
# Fake-FLA reference kernels (exact FLA contracts on CPU for hermetic tests)
# --------------------------------------------------------------------------- #
def _make_fake_fla_gdn_kernels():
    """Return (chunk_fn, recurrent_fn, log_dict) implementing FLA's exact math on CPU."""
    log: dict[str, Any] = {
        "chunk_calls": 0,
        "recurrent_calls": 0,
        "last_cu_seqlens": None,
        "last_chunk_kwargs": None,
        "last_recurrent_kwargs": None,
    }

    def fake_chunk_gated_delta_rule(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        cu_seqlens: torch.Tensor | None = None,
        head_first: bool = False,
    ):
        assert not head_first, "Gorgon passes head_first=False"
        log["chunk_calls"] += 1
        log["last_cu_seqlens"] = cu_seqlens.clone() if cu_seqlens is not None else None
        log["last_chunk_kwargs"] = {
            "scale": scale,
            "output_final_state": output_final_state,
            "has_cu_seqlens": cu_seqlens is not None,
        }
        sc = 1.0 if scale is None else float(scale)
        B, L, H, D = q.shape
        y = torch.zeros_like(v, dtype=torch.float32)

        if cu_seqlens is not None:
            assert B == 1, f"varlen expects B=1, got B={B}"
            final_state = None
            for s_idx in range(len(cu_seqlens) - 1):
                start = int(cu_seqlens[s_idx].item())
                end = int(cu_seqlens[s_idx + 1].item())
                S = torch.zeros((1, H, D, D), dtype=torch.float32, device=q.device)
                for t in range(start, end):
                    alpha_t = torch.exp(g[:, t])                          # (1, H)
                    beta_t = beta[:, t]                                   # (1, H)
                    q_t = q[:, t].to(torch.float32)
                    k_t = k[:, t].to(torch.float32)
                    v_t = v[:, t].to(torch.float32)
                    S_hat = alpha_t[..., None, None] * S
                    Sk = torch.sum(S_hat * k_t[..., :, None], dim=-2)
                    u = beta_t[..., None] * (v_t - Sk)
                    S = S_hat + k_t[..., :, None] * u[..., None, :]
                    y[:, t] = sc * torch.sum(S * q_t[..., :, None], dim=-2)
            return y, final_state

        S = (
            initial_state.to(torch.float32).clone()
            if initial_state is not None
            else torch.zeros((B, H, D, D), dtype=torch.float32, device=q.device)
        )
        for t in range(L):
            alpha_t = torch.exp(g[:, t])                                  # (B, H)
            beta_t = beta[:, t]                                           # (B, H)
            q_t = q[:, t].to(torch.float32)
            k_t = k[:, t].to(torch.float32)
            v_t = v[:, t].to(torch.float32)
            S_hat = alpha_t[..., None, None] * S
            Sk = torch.sum(S_hat * k_t[..., :, None], dim=-2)
            u = beta_t[..., None] * (v_t - Sk)
            S = S_hat + k_t[..., :, None] * u[..., None, :]
            y[:, t] = sc * torch.sum(S * q_t[..., :, None], dim=-2)
        return y, (S if output_final_state else None)

    def fake_fused_recurrent_gated_delta_rule(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        head_first: bool = False,
    ):
        assert not head_first, "Gorgon passes head_first=False"
        log["recurrent_calls"] += 1
        log["last_recurrent_kwargs"] = {
            "scale": scale,
            "output_final_state": output_final_state,
            "has_initial_state": initial_state is not None,
            "initial_state": initial_state.clone() if initial_state is not None else None,
        }
        sc = 1.0 if scale is None else float(scale)
        B, L, H, D = q.shape
        S = (
            initial_state.to(torch.float32).clone()
            if initial_state is not None
            else torch.zeros((B, H, D, D), dtype=torch.float32, device=q.device)
        )
        y = torch.zeros_like(v, dtype=torch.float32)
        for t in range(L):
            alpha_t = torch.exp(g[:, t])
            beta_t = beta[:, t]
            q_t = q[:, t].to(torch.float32)
            k_t = k[:, t].to(torch.float32)
            v_t = v[:, t].to(torch.float32)
            S_hat = alpha_t[..., None, None] * S
            Sk = torch.sum(S_hat * k_t[..., :, None], dim=-2)
            u = beta_t[..., None] * (v_t - Sk)
            S = S_hat + k_t[..., :, None] * u[..., None, :]
            y[:, t] = sc * torch.sum(S * q_t[..., :, None], dim=-2)
        return y, (S if output_final_state else None)

    return fake_chunk_gated_delta_rule, fake_fused_recurrent_gated_delta_rule, log


def _make_fake_fla_mamba2_kernel():
    """Return (mamba2_fn, log_dict) implementing exact scalar-A SSD recurrence with cu_seqlens."""
    log: dict[str, Any] = {"calls": 0, "last_cu_seqlens": None}

    def fake_fla_mamba2(
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B_mat: torch.Tensor,
        C_mat: torch.Tensor,
        chunk_size: int,
        *,
        D: torch.Tensor | None = None,
        dt_softplus: bool = False,
        cu_seqlens: torch.Tensor | None = None,
        return_final_states: bool = False,
    ):
        assert not dt_softplus
        log["calls"] += 1
        log["last_cu_seqlens"] = cu_seqlens.clone() if cu_seqlens is not None else None
        B_, L, H, P = x.shape
        N = B_mat.shape[-1]
        y = torch.zeros((B_, L, H, P), dtype=torch.float32, device=x.device)

        if cu_seqlens is not None:
            assert B_ == 1
            for s_idx in range(len(cu_seqlens) - 1):
                start = int(cu_seqlens[s_idx].item())
                end = int(cu_seqlens[s_idx + 1].item())
                h = torch.zeros((1, H, P, N), dtype=torch.float32, device=x.device)
                for t in range(start, end):
                    dA = torch.exp(dt[:, t] * A)                          # (1, H)
                    dBx = (dt[:, t][..., None] * x[:, t])[..., None] * B_mat[:, t, 0][:, None, None, :]
                    h = dA[:, :, None, None] * h + dBx
                    y[:, t] = torch.sum(h * C_mat[:, t, 0][:, None, None, :], dim=-1)
            if D is not None:
                y = y + x * D[None, None, :, None]
            return y

        h = torch.zeros((B_, H, P, N), dtype=torch.float32, device=x.device)
        for t in range(L):
            dA = torch.exp(dt[:, t] * A)
            dBx = (dt[:, t][..., None] * x[:, t])[..., None] * B_mat[:, t, 0][:, None, None, :]
            h = dA[:, :, None, None] * h + dBx
            y[:, t] = torch.sum(h * C_mat[:, t, 0][:, None, None, :], dim=-1)
        if D is not None:
            y = y + x * D[None, None, :, None]
        if return_final_states:
            return y, h
        return y

    return fake_fla_mamba2, log


# --------------------------------------------------------------------------- #
# 1. Lazy probing, status reporting & GORGON_DISABLE_FLA=1 kill-switch
# --------------------------------------------------------------------------- #
def test_probe_is_lazy_on_cuda_backend_import():
    """Importing `src.model.cuda_backend` must NOT eagerly import `fla` or `triton`."""
    code = (
        "import sys\n"
        "from src.model import cuda_backend\n"
        "assert 'fla' not in sys.modules, 'fla was eagerly imported'\n"
        "assert 'triton' not in sys.modules, 'triton was eagerly imported'\n"
        "assert cuda_backend._FLA_CHUNK_GDN_FN is None\n"
        "assert cuda_backend._FLA_RECURRENT_GDN_FN is None\n"
        "assert cuda_backend._FLA_MAMBA2_SCAN_FN is None\n"
    )
    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run([sys.executable, "-c", code], cwd=repo_root, capture_output=True, text=True)
    assert res.returncode == 0, f"lazy probe check failed:\n{res.stderr}"


def test_probe_is_resilient_to_broken_fla_package():
    """Broken `fla` package raising RuntimeError must not break import or `fla_status()`."""
    code = (
        "import sys\n"
        "fla_attempts = []\n"
        "class BrokenFlaFinder:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        root = fullname.split('.')[0]\n"
        "        if root == 'fla':\n"
        "            fla_attempts.append(fullname)\n"
        "            raise RuntimeError(f'broken {fullname} runtime')\n"
        "        if root == 'triton':\n"
        "            raise ImportError('no triton')\n"
        "        return None\n"
        "sys.meta_path.insert(0, BrokenFlaFinder())\n"
        "from src.model import cuda_backend\n"
        "assert fla_attempts == [], f'eager fla import attempted: {fla_attempts}'\n"
        "assert 'fla' not in sys.modules and 'triton' not in sys.modules\n"
        "st = cuda_backend.fla_status()\n"
        "assert st == {'disabled': False, 'chunk_gdn': False, 'recurrent_gdn': False, 'mamba2_scan': False}\n"
        "assert len(fla_attempts) >= 1, 'fla_status() should have lazily probed fla'\n"
    )
    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run([sys.executable, "-c", code], cwd=repo_root, capture_output=True, text=True)
    assert res.returncode == 0, f"broken fla resilience check failed:\n{res.stderr}"


def test_fast_path_status_preserves_two_tuple_and_fla_status_shape():
    """`fast_path_status()` keeps its 2-tuple contract; `fla_status()` reports per-kernel bools."""
    fp = fast_path_status()
    assert isinstance(fp, tuple) and len(fp) == 2
    assert all(isinstance(v, bool) for v in fp)

    st = fla_status()
    assert set(st.keys()) == {"disabled", "chunk_gdn", "recurrent_gdn", "mamba2_scan"}
    assert all(isinstance(v, bool) for v in st.values())


def test_disable_fla_env_kill_switch(monkeypatch):
    """`GORGON_DISABLE_FLA=1` overrides available probes and disables all FLA kernels."""
    fake_chunk, fake_rec, _ = _make_fake_fla_gdn_kernels()
    fake_m2, _ = _make_fake_fla_mamba2_kernel()
    monkeypatch.setattr(cuda_backend, "_FLA_CHUNK_GDN_FN", fake_chunk)
    monkeypatch.setattr(cuda_backend, "_FLA_RECURRENT_GDN_FN", fake_rec)
    monkeypatch.setattr(cuda_backend, "_FLA_MAMBA2_SCAN_FN", fake_m2)

    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)
    st_on = fla_status()
    assert st_on == {
        "disabled": False,
        "chunk_gdn": True,
        "recurrent_gdn": True,
        "mamba2_scan": True,
    }

    monkeypatch.setenv("GORGON_DISABLE_FLA", "1")
    st_off = fla_status()
    assert st_off == {
        "disabled": True,
        "chunk_gdn": False,
        "recurrent_gdn": False,
        "mamba2_scan": False,
    }
    assert cuda_backend._fla_chunk_gdn() is None
    assert cuda_backend._fla_recurrent_gdn() is None
    assert cuda_backend._fla_mamba2_scan() is None


@pytest.mark.parametrize(
    "raw_val,expected_disabled",
    [
        ("0", False),
        ("", False),
        ("false", False),
        ("False", False),
        ("no", False),
        ("1", True),
        ("true", True),
        ("True", True),
        ("TRUE", True),
        ("yes", True),
        ("YES", True),
        (" 1 ", True),
    ],
)
def test_disable_fla_env_parsing_variants(monkeypatch, raw_val, expected_disabled):
    """`GORGON_DISABLE_FLA` accepts standard truthy values and ignores falsy/empty strings."""
    fake_chunk, fake_rec, _ = _make_fake_fla_gdn_kernels()
    monkeypatch.setattr(cuda_backend, "_FLA_CHUNK_GDN_FN", fake_chunk)
    monkeypatch.setattr(cuda_backend, "_FLA_RECURRENT_GDN_FN", fake_rec)
    monkeypatch.setattr(cuda_backend, "_FLA_MAMBA2_SCAN_FN", False)
    monkeypatch.setenv("GORGON_DISABLE_FLA", raw_val)

    st = fla_status()
    assert st["disabled"] is expected_disabled
    assert st["chunk_gdn"] is (not expected_disabled)
    assert st["recurrent_gdn"] is (not expected_disabled)


def test_report_fla_status_once_cuda_logging(monkeypatch, capsys):
    """`_report_fla_status_once` logs once per mixer on CUDA and warns when GDN-2 lacks FLA."""
    import warnings

    fake_dev = torch.device("cuda", 0)
    monkeypatch.setattr(cuda_backend, "_FLA_STATUS_REPORTED", set())
    monkeypatch.setattr(cuda_backend, "_FLA_CHUNK_GDN_FN", False)
    monkeypatch.setattr(cuda_backend, "_FLA_RECURRENT_GDN_FN", False)
    monkeypatch.setattr(cuda_backend, "_FLA_MAMBA2_SCAN_FN", False)
    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)

    with pytest.warns(RuntimeWarning, match="WITHOUT FLA Triton kernels"):
        cuda_backend._report_fla_status_once(fake_dev, "gdn2")
    # Second call for same mixer is a no-op (already reported).
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        cuda_backend._report_fla_status_once(fake_dev, "gdn2")
    assert len(rec) == 0

    # Disabled message (keyed on "disabled", reported once across mixers).
    monkeypatch.setattr(cuda_backend, "_FLA_STATUS_REPORTED", set())
    monkeypatch.setenv("GORGON_DISABLE_FLA", "1")
    cuda_backend._report_fla_status_once(fake_dev, "mamba2")
    assert "DISABLED via GORGON_DISABLE_FLA=1" in capsys.readouterr().out
    cuda_backend._report_fla_status_once(fake_dev, "gdn2")
    assert capsys.readouterr().out == ""


def test_report_fla_status_once_mamba2_then_gdn2_still_warns(monkeypatch):
    """Building a `mamba2` CUDA model first must not suppress the `gdn2` missing-FLA warning."""
    import warnings

    fake_dev = torch.device("cuda", 0)
    monkeypatch.setattr(cuda_backend, "_FLA_STATUS_REPORTED", set())
    monkeypatch.setattr(cuda_backend, "_FLA_CHUNK_GDN_FN", False)
    monkeypatch.setattr(cuda_backend, "_FLA_RECURRENT_GDN_FN", False)
    monkeypatch.setattr(cuda_backend, "_FLA_MAMBA2_SCAN_FN", False)
    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)

    with warnings.catch_warnings(record=True) as rec_m2:
        warnings.simplefilter("always")
        cuda_backend._report_fla_status_once(fake_dev, "mamba2")
    assert len(rec_m2) == 0

    with pytest.warns(RuntimeWarning, match="WITHOUT FLA Triton kernels"):
        cuda_backend._report_fla_status_once(fake_dev, "gdn2")

    # Subsequent gdn2 call does not duplicate the warning.
    with warnings.catch_warnings(record=True) as rec_gdn2_again:
        warnings.simplefilter("always")
        cuda_backend._report_fla_status_once(fake_dev, "gdn2")
    assert len(rec_gdn2_again) == 0


# --------------------------------------------------------------------------- #
# 2. _seg_ids_to_cu_seqlens unit tests
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "seg_rows,expected",
    [
        # Single-batch single-doc
        ([[0, 0, 0, 0, 0, 0, 0, 0]], [0, 8]),
        # Single-batch chunk-aligned (Q=4)
        ([[0, 0, 0, 0, 1, 1, 1, 1]], [0, 4, 8]),
        # Single-batch arbitrary mid-chunk boundaries
        ([[0, 0, 0, 1, 1, 2, 2, 2, 2, 2, 2]], [0, 3, 5, 11]),
        # Multi-batch where row 1 starts with the SAME doc id as row 0's end
        ([[0, 0, 1, 1, 1, 1], [1, 1, 2, 2, 2, 2]], [0, 2, 6, 8, 12]),
        # All single-token segments
        ([[0, 1, 2, 3]], [0, 1, 2, 3, 4]),
        # Multi-batch L=1
        ([[0], [0]], [0, 1, 2]),
        # Repeated doc id after a different doc id within one row
        ([[0, 1, 0]], [0, 1, 2, 3]),
    ],
)
def test_seg_ids_to_cu_seqlens_patterns(seg_rows, expected):
    seg = torch.tensor(seg_rows, dtype=torch.int32)
    cu = _seg_ids_to_cu_seqlens(seg)
    assert cu.dtype == torch.long
    assert cu.device == seg.device
    assert cu.tolist() == expected
    assert cu[0].item() == 0
    assert cu[-1].item() == seg.numel()
    assert bool((cu[1:] > cu[:-1]).all().item())


def test_seg_ids_to_cu_seqlens_edge_cases():
    assert _seg_ids_to_cu_seqlens(torch.empty((0, 4), dtype=torch.int32)).tolist() == [0]
    assert _seg_ids_to_cu_seqlens(torch.empty((2, 0), dtype=torch.int32)).tolist() == [0]
    assert _seg_ids_to_cu_seqlens(torch.empty((0, 0), dtype=torch.int32)).tolist() == [0]
    # Non-contiguous transposed view works identically.
    seg_t = torch.tensor([[0, 1], [0, 1], [2, 1]], dtype=torch.int32).t()
    assert not seg_t.is_contiguous()
    assert _seg_ids_to_cu_seqlens(seg_t).tolist() == [0, 2, 3, 6]
    with pytest.raises(ValueError, match="2D"):
        _seg_ids_to_cu_seqlens(torch.zeros((4,), dtype=torch.int32))


@settings(max_examples=100, deadline=None)
@given(
    B=st.integers(min_value=0, max_value=5),
    L=st.integers(min_value=0, max_value=24),
    data=st.data(),
)
def test_seg_ids_to_cu_seqlens_property_fuzz(B, L, data):
    """Property check over arbitrary (B, L) seg_ids including negative, repeated & non-monotonic IDs."""
    if B == 0 or L == 0:
        seg = torch.empty((B, L), dtype=torch.int64)
        cu = _seg_ids_to_cu_seqlens(seg)
        assert cu.dtype == torch.long
        assert cu.tolist() == [0]
        return

    rows = [
        data.draw(st.lists(st.integers(min_value=-3, max_value=5), min_size=L, max_size=L))
        for _ in range(B)
    ]
    seg = torch.tensor(rows, dtype=torch.int64)
    cu = _seg_ids_to_cu_seqlens(seg)

    assert cu.dtype == torch.long
    assert cu.device == seg.device
    assert cu[0].item() == 0
    assert cu[-1].item() == B * L
    assert bool((cu[1:] > cu[:-1]).all().item()), f"not strictly monotonic: {cu.tolist()}"

    # Independent oracle: exact set of segment starts is {b*L} union {b*L+t : seg[b,t] != seg[b,t-1]}.
    expected_starts = []
    for b in range(B):
        expected_starts.append(b * L)
        for t in range(1, L):
            if rows[b][t] != rows[b][t - 1]:
                expected_starts.append(b * L + t)
    expected_starts.append(B * L)
    assert cu.tolist() == expected_starts


# --------------------------------------------------------------------------- #
# 3. Hermetic fake-FLA GDN-2 dispatch, varlen isolation & fallback tests
# --------------------------------------------------------------------------- #
def test_gdn2_cpu_tensor_never_dispatches_to_fla(monkeypatch):
    """Without CUDA tensors, FLA probes must not be invoked even if populated."""
    fake_chunk, fake_rec, log = _make_fake_fla_gdn_kernels()
    monkeypatch.setattr(cuda_backend, "_FLA_CHUNK_GDN_FN", fake_chunk)
    monkeypatch.setattr(cuda_backend, "_FLA_RECURRENT_GDN_FN", fake_rec)
    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)

    torch.manual_seed(0)
    cfg = _make_gdn2_cfg()
    model = CUDAMambaModel(cfg)
    tokens = np.random.default_rng(0).integers(0, cfg.vocab_size, size=(2, 12), dtype=np.int32)
    with torch.no_grad():
        model.forward(tokens)
        st = model.init_state(2)
        model.step(tokens[:, 0], st)
    assert log["chunk_calls"] == 0
    assert log["recurrent_calls"] == 0


@pytest.mark.parametrize("use_rope", [True, False])
@pytest.mark.parametrize("use_trap", [True, False])
def test_gdn2_fake_fla_matches_pure_pytorch_forward_step_prefill(monkeypatch, use_rope, use_trap):
    """Fake-FLA chunkwise & recurrent GDN-2 match pure PyTorch across Option C toggles."""
    torch.manual_seed(42)
    cfg = _make_gdn2_cfg(
        n_layers=2,
        gdn_use_rope_phase=use_rope,
        gdn_use_trapezoidal=use_trap,
        chunk_size=8,
    )
    model = CUDAMambaModel(cfg)
    model.eval()
    tokens = np.random.default_rng(123).integers(0, cfg.vocab_size, size=(2, 19), dtype=np.int32)

    # Pure-PyTorch reference.
    monkeypatch.setenv("GORGON_DISABLE_FLA", "1")
    with torch.no_grad():
        ref_logits = _np(model.forward(tokens))

    # Enable fake-FLA on CPU via `_is_cuda_tensor` hook.
    fake_chunk, fake_rec, log = _make_fake_fla_gdn_kernels()
    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)
    monkeypatch.setattr(cuda_backend, "_FLA_CHUNK_GDN_FN", fake_chunk)
    monkeypatch.setattr(cuda_backend, "_FLA_RECURRENT_GDN_FN", fake_rec)
    monkeypatch.setattr(cuda_backend, "_is_cuda_tensor", lambda _t: True)

    with torch.no_grad():
        fla_logits = _np(model.forward(tokens))
        assert log["chunk_calls"] == cfg.n_layers
        np.testing.assert_allclose(fla_logits, ref_logits, rtol=1e-4, atol=1e-5)

        fs_res = check_forward_step_parity(model, tokens, to_numpy=_np, rtol=1e-4, atol=1e-5)
        assert fs_res["ok"], f"forward==step failed under FLA: {fs_res}"
        assert log["recurrent_calls"] > 0

        pd_res = check_prefill_decode_parity(model, tokens, to_numpy=_np, n_decode=4)
        assert pd_res["ok"], f"prefill==decode failed under FLA: {pd_res}"


@pytest.mark.parametrize("doc_lens", [[8, 8], [3, 5, 4, 7]])
def test_gdn2_fake_fla_cu_seqlens_doc_boundary_isolation(monkeypatch, doc_lens):
    """Varlen `cu_seqlens` path isolates packed chunk-aligned & mid-chunk docs in fp32."""
    torch.manual_seed(11)
    cfg = _make_gdn2_cfg(n_layers=2, chunk_size=8, gdn_use_rope_phase=True, gdn_use_trapezoidal=True)
    model = CUDAMambaModel(cfg)
    model.eval()
    rng = np.random.default_rng(77)
    docs = [rng.integers(0, cfg.vocab_size, size=(dl,), dtype=np.int32).tolist() for dl in doc_lens]

    fake_chunk, fake_rec, log = _make_fake_fla_gdn_kernels()
    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)
    monkeypatch.setattr(cuda_backend, "_FLA_CHUNK_GDN_FN", fake_chunk)
    monkeypatch.setattr(cuda_backend, "_FLA_RECURRENT_GDN_FN", fake_rec)
    monkeypatch.setattr(cuda_backend, "_is_cuda_tensor", lambda _t: True)

    with torch.no_grad():
        res = check_doc_boundary_parity(model, docs, cfg.chunk_size, to_numpy=_np, chunk_align=False)
        assert res["ok"], f"varlen FLA doc_boundary failed for {doc_lens}: {res}"

        # Multi-batch mid-chunk seg_ids comparison against pure PyTorch.
        L = sum(doc_lens)
        tokens_2b = rng.integers(0, cfg.vocab_size, size=(2, L), dtype=np.int32)
        seg_row0 = np.concatenate([np.full(dl, i, dtype=np.int32) for i, dl in enumerate(doc_lens)])
        seg_row1 = np.concatenate([np.full(dl, i + 1, dtype=np.int32) for i, dl in enumerate(reversed(doc_lens))])
        seg_2b = np.stack([seg_row0, seg_row1], axis=0)

        log["chunk_calls"] = 0
        fla_out = _np(model.forward(tokens_2b, seg_ids=seg_2b))
        assert log["chunk_calls"] == cfg.n_layers
        expected_cu = _seg_ids_to_cu_seqlens(torch.as_tensor(seg_2b))
        assert torch.equal(log["last_cu_seqlens"], expected_cu)

        monkeypatch.setenv("GORGON_DISABLE_FLA", "1")
        ref_out = _np(model.forward(tokens_2b, seg_ids=seg_2b))
        np.testing.assert_allclose(fla_out, ref_out, rtol=1e-4, atol=1e-5)


def test_gdn2_fake_fla_step_reset_mask(monkeypatch):
    """`step(..., reset_mask=...)` with FLA recurrent decode zeros state identically to reference."""
    torch.manual_seed(19)
    cfg = _make_gdn2_cfg(n_layers=2, chunk_size=8, gdn_use_rope_phase=True, gdn_use_trapezoidal=True)
    model = CUDAMambaModel(cfg)
    model.eval()
    rng = np.random.default_rng(55)
    prefix = rng.integers(0, cfg.vocab_size, size=(2, 6), dtype=np.int32)
    suffix = rng.integers(0, cfg.vocab_size, size=(2, 5), dtype=np.int32)

    fake_chunk, fake_rec, log = _make_fake_fla_gdn_kernels()
    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)
    monkeypatch.setattr(cuda_backend, "_FLA_CHUNK_GDN_FN", fake_chunk)
    monkeypatch.setattr(cuda_backend, "_FLA_RECURRENT_GDN_FN", fake_rec)
    monkeypatch.setattr(cuda_backend, "_is_cuda_tensor", lambda _t: True)

    with torch.no_grad():
        st_live = model.init_state(2)
        for t in range(prefix.shape[1]):
            _, st_live = model.step(prefix[:, t], st_live)
        st_snap = model.clone_state(st_live)
        st_fresh = model.init_state(1)
        st_cont = model.clone_state(st_snap)

        for t in range(suffix.shape[1]):
            rm = np.array([True, False]) if t == 0 else None
            logits_live, st_live = model.step(suffix[:, t], st_live, reset_mask=rm)
            logits_fresh, st_fresh = model.step(suffix[:1, t], st_fresh)
            logits_cont, st_cont = model.step(suffix[:, t], st_cont)

            np.testing.assert_allclose(_np(logits_live)[0], _np(logits_fresh)[0], rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(_np(logits_live)[1], _np(logits_cont)[1], rtol=1e-4, atol=1e-5)
    assert log["recurrent_calls"] > 0


def test_gdn2_fake_fla_step_reset_mask_passes_zeroed_initial_state_only_for_reset_rows(monkeypatch):
    """Mixed `reset_mask=[True, False]` passes zeroed `initial_state[0]` and intact non-zero `initial_state[1]`."""
    torch.manual_seed(29)
    cfg = _make_gdn2_cfg(n_layers=1, chunk_size=8, gdn_use_rope_phase=True, gdn_use_trapezoidal=True)
    block = GDN2Block(cfg)
    block.eval()

    fake_chunk, fake_rec, log = _make_fake_fla_gdn_kernels()
    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)
    monkeypatch.setattr(cuda_backend, "_FLA_CHUNK_GDN_FN", fake_chunk)
    monkeypatch.setattr(cuda_backend, "_FLA_RECURRENT_GDN_FN", fake_rec)
    monkeypatch.setattr(cuda_backend, "_is_cuda_tensor", lambda _t: True)

    B = 2
    prior_S = torch.randn(B, cfg.gdn_n_heads_resolved, cfg.gdn_head_dim, cfg.gdn_head_dim)
    # Ensure both batch rows are strictly non-zero prior to reset.
    prior_S = prior_S + torch.sign(prior_S).clamp(min=0.0) * 0.5 + 0.25
    state = (
        torch.randn(B, cfg.gdn_conv_width - 1, 3 * cfg.gdn_d_inner),
        prior_S.clone(),
        torch.randn(B, cfg.gdn_n_heads_resolved, cfg.gdn_head_dim),
        torch.tensor([5, 5], dtype=torch.int32),
    )
    x = torch.randn(B, cfg.d_model)

    with torch.no_grad():
        block.step(x, state, reset_mask=np.array([True, False]))

    assert log["recurrent_calls"] == 1
    passed_S = log["last_recurrent_kwargs"]["initial_state"]
    assert passed_S is not None
    assert torch.equal(passed_S[0], torch.zeros_like(passed_S[0])), "reset row 0 must receive zeroed initial_state"
    assert torch.equal(passed_S[1], prior_S[1]), "active row 1 must preserve exact non-zero initial_state"
    assert passed_S[1].abs().max().item() > 0.0


def test_gdn2_small_erase_gate_triggers_exact_fallback(monkeypatch):
    """When any erase gate `b < 1e-2`, GDN-2 bypasses FLA and runs exact pure PyTorch."""
    torch.manual_seed(3)
    cfg = _make_gdn2_cfg(n_layers=1, chunk_size=8)
    block = GDN2Block(cfg)
    with torch.no_grad():
        # Force b = 2 * sigmoid(x) << 1e-2.
        block.b_proj.weight.zero_()
        block.b_proj.bias.fill_(-12.0)

    fake_chunk, fake_rec, log = _make_fake_fla_gdn_kernels()
    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)
    monkeypatch.setattr(cuda_backend, "_FLA_CHUNK_GDN_FN", fake_chunk)
    monkeypatch.setattr(cuda_backend, "_FLA_RECURRENT_GDN_FN", fake_rec)
    monkeypatch.setattr(cuda_backend, "_is_cuda_tensor", lambda _t: True)

    x = torch.randn(2, 10, cfg.d_model)
    with torch.no_grad():
        y_seq = block.forward(x)
        state = (
            torch.zeros(2, cfg.gdn_conv_width - 1, 3 * cfg.gdn_d_inner),
            torch.zeros(2, cfg.gdn_n_heads_resolved, cfg.gdn_head_dim, cfg.gdn_head_dim),
            torch.zeros(2, cfg.gdn_n_heads_resolved, cfg.gdn_head_dim),
            torch.zeros(2, dtype=torch.int32),
        )
        y_step, _ = block.step(x[:, 0], state)

    assert log["chunk_calls"] == 0, "small b < 1e-2 must bypass FLA chunk scan"
    assert log["recurrent_calls"] == 0, "small b < 1e-2 must bypass FLA recurrent step"
    assert torch.isfinite(y_seq).all()
    assert torch.isfinite(y_step).all()


@pytest.mark.parametrize("tiny_b", [1e-4, 0.0])
def test_gdn2_single_element_small_erase_gate_triggers_exact_fallback(monkeypatch, tiny_b):
    """A single head/position with `b < 1e-2` (or exact 0.0) triggers pure-PyTorch fallback with zero NaN/Inf."""
    torch.manual_seed(31)
    cfg = _make_gdn2_cfg(n_layers=1, chunk_size=8, gdn_use_rope_phase=True, gdn_use_trapezoidal=True)
    block = GDN2Block(cfg)
    block.eval()

    fake_chunk, fake_rec, log = _make_fake_fla_gdn_kernels()
    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)
    monkeypatch.setattr(cuda_backend, "_FLA_CHUNK_GDN_FN", fake_chunk)
    monkeypatch.setattr(cuda_backend, "_FLA_RECURRENT_GDN_FN", fake_rec)
    monkeypatch.setattr(cuda_backend, "_is_cuda_tensor", lambda _t: True)

    B, L, H, D = 2, 10, cfg.gdn_n_heads_resolved, cfg.gdn_head_dim
    q = torch.randn(B, L, H, D)
    k = torch.randn(B, L, H, D)
    v_bar = torch.randn(B, L, H, D)
    alpha = torch.full((B, L, H), 0.9)
    # Decoupled w != b; all entries >= 0.5 EXCEPT one surgical head/position.
    b = torch.full((B, L, H), 0.6)
    b[0, 5, 2] = tiny_b
    w = torch.full((B, L, H), 1.3)

    with torch.no_grad():
        y_fla_fallback, S_fla_fallback = block._chunkwise_scan(q, k, v_bar, alpha, b, w, return_state=True)
        monkeypatch.setenv("GORGON_DISABLE_FLA", "1")
        y_ref, S_ref = block._chunkwise_scan(q, k, v_bar, alpha, b, w, return_state=True)

    assert log["chunk_calls"] == 0, "single tiny b entry must bypass FLA chunk scan"
    assert torch.isfinite(y_fla_fallback).all() and torch.isfinite(S_fla_fallback).all()
    np.testing.assert_allclose(_np(y_fla_fallback), _np(y_ref), rtol=0, atol=0)
    np.testing.assert_allclose(_np(S_fla_fallback), _np(S_ref), rtol=0, atol=0)

    # Same surgical single-head tiny b in GDN2Block.step via b_proj bias on one head only.
    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)
    with torch.no_grad():
        block.b_proj.weight.zero_()
        block.b_proj.bias.fill_(0.0)       # b = 2 * sigmoid(0) = 1.0 on all heads
        block.b_proj.bias[2] = -12.0       # b << 1e-2 on head 2 ONLY
        x = torch.randn(B, cfg.d_model)
        state = (
            torch.zeros(B, cfg.gdn_conv_width - 1, 3 * cfg.gdn_d_inner),
            torch.randn(B, H, D, D) * 0.1,
            torch.randn(B, H, D) * 0.1,
            torch.tensor([3, 4], dtype=torch.int32),
        )
        y_step, st_step = block.step(x, state)
        monkeypatch.setenv("GORGON_DISABLE_FLA", "1")
        y_step_ref, st_step_ref = block.step(x, state)

    assert log["recurrent_calls"] == 0, "single tiny b head must bypass FLA recurrent step"
    assert torch.isfinite(y_step).all() and torch.isfinite(st_step[1]).all()
    np.testing.assert_allclose(_np(y_step), _np(y_step_ref), rtol=0, atol=0)
    np.testing.assert_allclose(_np(st_step[1]), _np(st_step_ref[1]), rtol=0, atol=0)


def test_gdn2_varlen_falls_back_when_fla_signature_lacks_cu_seqlens(monkeypatch):
    """Older FLA builds without `cu_seqlens` fall back cleanly to pure PyTorch on `seg_ids`."""
    calls = {"n": 0}

    def legacy_fla_chunk(q, k, v, g, beta, scale=1.0, output_final_state=False, head_first=False):
        calls["n"] += 1
        raise AssertionError("legacy FLA without cu_seqlens should not be called with seg_ids")

    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)
    monkeypatch.setattr(cuda_backend, "_FLA_CHUNK_GDN_FN", legacy_fla_chunk)
    monkeypatch.setattr(cuda_backend, "_is_cuda_tensor", lambda _t: True)

    torch.manual_seed(5)
    cfg = _make_gdn2_cfg(n_layers=1, chunk_size=8)
    model = CUDAMambaModel(cfg)
    tokens = np.random.default_rng(5).integers(0, cfg.vocab_size, size=(1, 12), dtype=np.int32)
    seg = np.array([[0] * 5 + [1] * 7], dtype=np.int32)
    with torch.no_grad():
        out = _np(model.forward(tokens, seg_ids=seg))
    assert calls["n"] == 0
    assert np.isfinite(out).all()


# --------------------------------------------------------------------------- #
# 4. Optional FLA Mamba-2 dispatch & fallback chain preservation
# --------------------------------------------------------------------------- #
def test_mamba2_fla_dispatch_and_fallback_chain(monkeypatch):
    """`SelectiveSSM.parallel` prefers FLA Mamba-2 -> `mamba-ssm` -> pure PyTorch with fp32 parity."""
    torch.manual_seed(17)
    cfg = _make_mamba2_cfg(chunk_size=8)
    ssm = SelectiveSSM(cfg)
    x = torch.randn(2, 19, cfg.d_inner) * 0.1
    seg = torch.tensor([[0] * 7 + [1] * 12, [0] * 10 + [1] * 9], dtype=torch.int32)

    # Pure-PyTorch reference.
    monkeypatch.setenv("GORGON_DISABLE_FLA", "1")
    monkeypatch.setattr(cuda_backend, "_FUSED_SCAN_FN", False)
    with torch.no_grad():
        ref_y = _np(ssm.parallel(x))
        ref_y_state, ref_state = ssm.parallel(x, return_state=True)
        ref_y_seg = _np(ssm.parallel(x, seg_ids=seg))

    # 1) FLA Mamba-2 active ahead of mamba-ssm.
    fake_m2, m2_log = _make_fake_fla_mamba2_kernel()
    fake_mssm_impl, _ = _make_fake_fla_mamba2_kernel()
    mssm_calls = {"n": 0}

    def fake_mssm(X, dt, A, Bm, Cm, Q, D=None, seq_idx=None, dt_softplus=False, return_final_states=False):
        mssm_calls["n"] += 1
        return fake_mssm_impl(X, dt, A, Bm, Cm, Q, D=D, dt_softplus=dt_softplus, return_final_states=return_final_states)

    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)
    monkeypatch.setattr(cuda_backend, "_FLA_MAMBA2_SCAN_FN", fake_m2)
    monkeypatch.setattr(cuda_backend, "_FUSED_SCAN_FN", fake_mssm)
    monkeypatch.setattr(cuda_backend, "_is_cuda_tensor", lambda _t: True)

    with torch.no_grad():
        fla_y = _np(ssm.parallel(x))
        fla_y_state, fla_state = ssm.parallel(x, return_state=True)
        fla_y_seg = _np(ssm.parallel(x, seg_ids=seg))

    assert m2_log["calls"] == 3
    assert mssm_calls["n"] == 0, "FLA Mamba-2 should take precedence over mamba-ssm"
    assert torch.equal(m2_log["last_cu_seqlens"], _seg_ids_to_cu_seqlens(seg))
    np.testing.assert_allclose(fla_y, ref_y, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(_np(fla_y_state), _np(ref_y_state), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(_np(fla_state), _np(ref_state), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(fla_y_seg, ref_y_seg, rtol=1e-4, atol=1e-5)

    # 2) GORGON_DISABLE_FLA=1 falls back to mamba-ssm.
    monkeypatch.setenv("GORGON_DISABLE_FLA", "1")
    with torch.no_grad():
        mssm_y = _np(ssm.parallel(x))
    assert m2_log["calls"] == 3
    assert mssm_calls["n"] == 1
    np.testing.assert_allclose(mssm_y, ref_y, rtol=1e-4, atol=1e-5)

    # 3) Neither FLA nor mamba-ssm available falls back to pure PyTorch.
    monkeypatch.setattr(cuda_backend, "_FUSED_SCAN_FN", False)
    with torch.no_grad():
        pt_y = _np(ssm.parallel(x))
    np.testing.assert_allclose(pt_y, ref_y, rtol=0, atol=0)


def test_mamba2_fla_seg_ids_signature_variants(monkeypatch):
    """`SelectiveSSM.parallel` with `seg_ids` handles `cu_seqlens`, `seq_idx`-only, and neither cleanly."""
    torch.manual_seed(23)
    cfg = _make_mamba2_cfg(chunk_size=8)
    ssm = SelectiveSSM(cfg)
    x = torch.randn(2, 16, cfg.d_inner) * 0.1
    # Chunk-aligned packed documents across 2 batch rows (matching SelectiveSSM pure-PyTorch contract).
    seg = torch.tensor([[0] * 8 + [1] * 8, [1] * 8 + [2] * 8], dtype=torch.int32)

    # Pure-PyTorch reference.
    monkeypatch.setenv("GORGON_DISABLE_FLA", "1")
    monkeypatch.setattr(cuda_backend, "_FUSED_SCAN_FN", False)
    with torch.no_grad():
        ref_y = _np(ssm.parallel(x, seg_ids=seg))

    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)
    monkeypatch.setattr(cuda_backend, "_is_cuda_tensor", lambda _t: True)

    # Variant A: FLA Mamba-2 accepts `cu_seqlens`.
    fake_cu, log_cu = _make_fake_fla_mamba2_kernel()
    monkeypatch.setattr(cuda_backend, "_FLA_MAMBA2_SCAN_FN", fake_cu)
    with torch.no_grad():
        y_cu = _np(ssm.parallel(x, seg_ids=seg))
    assert log_cu["calls"] == 1
    assert torch.equal(log_cu["last_cu_seqlens"], _seg_ids_to_cu_seqlens(seg))
    np.testing.assert_allclose(y_cu, ref_y, rtol=1e-4, atol=1e-5)

    # Variant B: FLA Mamba-2 accepts `seq_idx` ONLY (no `cu_seqlens`).
    seq_idx_log: dict[str, Any] = {"calls": 0, "last_seq_idx": None}

    def fake_seq_idx_only(X, dt, A, Bm, Cm, Q, *, D=None, dt_softplus=False, seq_idx=None):
        seq_idx_log["calls"] += 1
        seq_idx_log["last_seq_idx"] = seq_idx.clone() if seq_idx is not None else None
        assert seq_idx is not None and seq_idx.shape == X.shape[:2] and seq_idx.dtype == torch.int32
        B_, L, H, P = X.shape
        N = Bm.shape[-1]
        y = torch.zeros((B_, L, H, P), dtype=torch.float32, device=X.device)
        for b in range(B_):
            h = torch.zeros((H, P, N), dtype=torch.float32, device=X.device)
            for t in range(L):
                if t > 0 and seq_idx[b, t].item() != seq_idx[b, t - 1].item():
                    h.zero_()
                dA = torch.exp(dt[b, t] * A)
                dBx = (dt[b, t][..., None] * X[b, t])[..., None] * Bm[b, t, 0][None, None, :]
                h = dA[:, None, None] * h + dBx
                y[b, t] = torch.sum(h * Cm[b, t, 0][None, None, :], dim=-1)
        if D is not None:
            y = y + X * D[None, None, :, None]
        return y

    monkeypatch.setattr(cuda_backend, "_FLA_MAMBA2_SCAN_FN", fake_seq_idx_only)
    with torch.no_grad():
        y_seq_idx = _np(ssm.parallel(x, seg_ids=seg))
    assert seq_idx_log["calls"] == 1
    assert torch.equal(seq_idx_log["last_seq_idx"], seg.to(torch.int32))
    np.testing.assert_allclose(y_seq_idx, ref_y, rtol=1e-4, atol=1e-5)

    # Variant C: FLA Mamba-2 accepts NEITHER `cu_seqlens` NOR `seq_idx` -> must fall back cleanly.
    neither_calls = {"n": 0}

    def fake_neither(X, dt, A, Bm, Cm, Q, *, D=None, dt_softplus=False):
        neither_calls["n"] += 1
        raise AssertionError("FLA Mamba-2 without cu_seqlens/seq_idx must not be called with seg_ids")

    monkeypatch.setattr(cuda_backend, "_FLA_MAMBA2_SCAN_FN", fake_neither)
    with torch.no_grad():
        y_neither = _np(ssm.parallel(x, seg_ids=seg))
    assert neither_calls["n"] == 0
    np.testing.assert_allclose(y_neither, ref_y, rtol=0, atol=0)


@pytest.mark.parametrize(
    "bad_fn",
    [
        # Fewer than 6 positional arguments.
        lambda x, dt, A, B: (_ for _ in ()).throw(AssertionError("should not be called")),
        # Keyword-only chunk_size (only 5 positional args accepted).
        lambda x, dt, A, B, C, *, chunk_size=64: (_ for _ in ()).throw(AssertionError("should not be called")),
        # Extra required 7th positional argument.
        lambda x, dt, A, B, C, chunk_size, required_extra: (_ for _ in ()).throw(AssertionError("should not be called")),
    ],
    ids=["too_few_positional", "kwonly_chunk_size", "extra_required_arg"],
)
def test_mamba2_fla_incompatible_signature_rejected_and_falls_back(monkeypatch, bad_fn):
    """Speculative FLA Mamba-2 callables with incompatible signatures are rejected and fall back cleanly."""
    import importlib
    import types

    torch.manual_seed(37)
    cfg = _make_mamba2_cfg(chunk_size=8)
    ssm = SelectiveSSM(cfg)
    x = torch.randn(2, 16, cfg.d_inner) * 0.1

    # Pure-PyTorch reference.
    monkeypatch.setenv("GORGON_DISABLE_FLA", "1")
    monkeypatch.setattr(cuda_backend, "_FUSED_SCAN_FN", False)
    with torch.no_grad():
        ref_y = _np(ssm.parallel(x))

    # Inject fake `fla.ops.mamba2` exposing only the incompatible callable.
    fake_mod = types.ModuleType("fla.ops.mamba2")
    fake_mod.chunk_mamba2 = bad_fn
    real_import = importlib.import_module

    def fake_import(name, package=None):
        if name == "fla.ops.mamba2":
            return fake_mod
        if name == "fla.ops.ssd":
            raise ImportError("no fla.ops.ssd")
        return real_import(name, package=package)

    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)
    monkeypatch.setattr(cuda_backend, "_FLA_MAMBA2_SCAN_FN", None)
    monkeypatch.setattr(importlib, "import_module", fake_import)
    monkeypatch.setattr(cuda_backend, "_is_cuda_tensor", lambda _t: True)

    assert cuda_backend._fla_mamba2_scan() is None
    with torch.no_grad():
        fallback_y = _np(ssm.parallel(x))
    np.testing.assert_allclose(fallback_y, ref_y, rtol=0, atol=0)

    # If the first candidate is incompatible but a later candidate is compatible, probe selects it.
    fake_good, good_log = _make_fake_fla_mamba2_kernel()
    fake_mod.mamba_chunk_scan_combined = fake_good
    monkeypatch.setattr(cuda_backend, "_FLA_MAMBA2_SCAN_FN", None)
    assert cuda_backend._fla_mamba2_scan() is fake_good
    with torch.no_grad():
        good_y = _np(ssm.parallel(x))
    assert good_log["calls"] == 1
    np.testing.assert_allclose(good_y, ref_y, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- #
# 5. CUDA + real-FLA acceptance tests (auto-skipped on CPU / non-FLA hosts)
# --------------------------------------------------------------------------- #
def _require_cuda_fla():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    st = fla_status()
    if st["disabled"] or not (st["chunk_gdn"] and st["recurrent_gdn"]):
        pytest.skip("flash-linear-attention (cuda-fla) kernels not available")


def test_cuda_real_fla_gdn2_conformance(monkeypatch):
    """Real CUDA FLA `chunk_gated_delta_rule` + `fused_recurrent_gated_delta_rule` parity."""
    _require_cuda_fla()
    torch.manual_seed(42)
    cfg = _make_gdn2_cfg(n_layers=2, chunk_size=8, gdn_use_rope_phase=True, gdn_use_trapezoidal=True)
    model = CUDAMambaModel(cfg, device="cuda")
    model.eval()
    rng = np.random.default_rng(42)
    tokens = rng.integers(0, cfg.vocab_size, size=(2, 19), dtype=np.int32)
    docs = [rng.integers(0, cfg.vocab_size, size=(dl,), dtype=np.int32).tolist() for dl in (5, 7, 6)]

    monkeypatch.delenv("GORGON_DISABLE_FLA", raising=False)
    with torch.no_grad():
        fla_logits = _np(model.forward(tokens))
        assert check_forward_step_parity(model, tokens, to_numpy=_np, rtol=1e-4, atol=1e-5)["ok"]
        assert check_prefill_decode_parity(model, tokens, to_numpy=_np, n_decode=4)["ok"]
        assert check_doc_boundary_parity(model, docs, cfg.chunk_size, to_numpy=_np, chunk_align=False)["ok"]

        monkeypatch.setenv("GORGON_DISABLE_FLA", "1")
        ref_logits = _np(model.forward(tokens))
    np.testing.assert_allclose(fla_logits, ref_logits, rtol=1e-4, atol=1e-5)
