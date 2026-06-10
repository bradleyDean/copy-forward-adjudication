"""Tests for ``reamp.metrics`` — Phase 0a metric math and aggregation.

All tests operate on hand-crafted ``LayerActivations`` tensors (no real
model, no forward pass). This keeps the suite CPU-only, <1s, and
independent of Qwen3 / TransformerLens runtime behavior — the tests
check *only* that our math is right, leaving the "do TLens hook
semantics agree with our equations?" question to the pre-flight
residual-decomposition check in ``reamp.hooks`` (validated inside the
experiment notebook per Step 6).
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from reamp.hooks import LayerActivations
from reamp.metrics import (
    METRIC_NAMES,
    PerPromptMetrics,
    aggregate,
    compute_layer_metrics,
)


# ---------------------------------------------------------------------------
# Helpers: hand-crafted LayerActivations with a single token position
# ---------------------------------------------------------------------------


def _mk_layer_act(
    h: list[float],
    a: list[float],
    m: list[float],
) -> LayerActivations:
    """Build a single-position LayerActivations with shape ``(1, d_model)`` tensors.

    ``h_hat = h + a`` and ``h_post = h + a + m`` are materialized to
    match the invariants the real pipeline provides. All tensors are
    float32 on CPU.
    """
    ht = torch.tensor([h], dtype=torch.float32)
    at = torch.tensor([a], dtype=torch.float32)
    mt = torch.tensor([m], dtype=torch.float32)
    return LayerActivations(
        h=ht,
        a=at,
        h_hat=ht + at,
        m=mt,
        h_post=ht + at + mt,
    )


# ---------------------------------------------------------------------------
# Per-layer metrics: exact values on hand-crafted orthogonal vectors
# ---------------------------------------------------------------------------


def test_metric_names_are_stable_and_six():
    assert METRIC_NAMES == ("SCR", "MCR", "ACR", "SRC", "MRC", "ARC")
    assert len(set(METRIC_NAMES)) == 6


def test_metric_values_on_orthogonal_construction():
    # h = e0, a = 2*e1, m = 3*e2 (all mutually orthogonal).
    act = _mk_layer_act(h=[1, 0, 0, 0], a=[0, 2, 0, 0], m=[0, 0, 3, 0])
    out = compute_layer_metrics(act, target_pos=0)

    # Norms: |h|=1, |a|=2, |m|=3, |h_hat|=sqrt(5), |a+m|=sqrt(13)
    assert out["SCR"].item() == pytest.approx(math.sqrt(13), rel=1e-6)
    assert out["MCR"].item() == pytest.approx(3 / math.sqrt(5), rel=1e-6)
    assert out["ACR"].item() == pytest.approx(2.0, rel=1e-6)

    # Cosines: all three directions orthogonal to their references -> 0.
    assert out["SRC"].item() == pytest.approx(0.0, abs=1e-6)
    assert out["MRC"].item() == pytest.approx(0.0, abs=1e-6)
    assert out["ARC"].item() == pytest.approx(0.0, abs=1e-6)


def test_arc_parallel_is_one():
    # a parallel to h -> cos(a, h) = 1.
    act = _mk_layer_act(h=[1, 0], a=[3, 0], m=[0, 1])
    out = compute_layer_metrics(act, target_pos=0)
    assert out["ARC"].item() == pytest.approx(1.0, abs=1e-6)


def test_arc_antiparallel_is_minus_one():
    act = _mk_layer_act(h=[1, 0], a=[-5, 0], m=[0, 1])
    out = compute_layer_metrics(act, target_pos=0)
    assert out["ARC"].item() == pytest.approx(-1.0, abs=1e-6)


def test_arc_forty_five_degrees():
    # a at 45 degrees from h -> cos = 1/sqrt(2).
    act = _mk_layer_act(h=[1, 0], a=[1, 1], m=[0, 0])
    out = compute_layer_metrics(act, target_pos=0)
    assert out["ARC"].item() == pytest.approx(1 / math.sqrt(2), abs=1e-6)


def test_mrc_matches_manual_cosine():
    # m relative to h_hat = h + a.
    h = [1.0, 2.0, 0.0]
    a = [0.0, 1.0, 0.0]   # h_hat = [1, 3, 0]
    m = [2.0, 1.0, 0.0]
    act = _mk_layer_act(h=h, a=a, m=m)
    out = compute_layer_metrics(act, target_pos=0)

    mt = torch.tensor(m)
    h_hat_t = torch.tensor([h[0] + a[0], h[1] + a[1], h[2] + a[2]])
    expected = F.cosine_similarity(mt, h_hat_t, dim=-1)
    assert out["MRC"].item() == pytest.approx(expected.item(), rel=1e-6)


def test_src_matches_manual_cosine():
    # (a + m) relative to h.
    h = [1.0, 0.0, 1.0]
    a = [0.0, 1.0, 0.0]
    m = [1.0, 1.0, 0.0]
    act = _mk_layer_act(h=h, a=a, m=m)
    out = compute_layer_metrics(act, target_pos=0)

    amt = torch.tensor([a[i] + m[i] for i in range(3)])
    ht = torch.tensor(h)
    expected = F.cosine_similarity(amt, ht, dim=-1)
    assert out["SRC"].item() == pytest.approx(expected.item(), rel=1e-6)


def test_scr_matches_manual_ratio():
    # |a + m| / |h| with chosen magnitudes.
    h = [3.0, 0.0, 0.0]    # |h| = 3
    a = [0.0, 4.0, 0.0]
    m = [0.0, 0.0, 3.0]    # |a + m| = sqrt(16 + 9) = 5
    act = _mk_layer_act(h=h, a=a, m=m)
    out = compute_layer_metrics(act, target_pos=0)
    assert out["SCR"].item() == pytest.approx(5.0 / 3.0, rel=1e-6)


def test_mcr_matches_manual_ratio():
    # |m| / |h_hat| with chosen magnitudes.
    h = [1.0, 0.0]
    a = [2.0, 0.0]   # h_hat = [3, 0], |h_hat| = 3
    m = [0.0, 6.0]   # |m| = 6
    act = _mk_layer_act(h=h, a=a, m=m)
    out = compute_layer_metrics(act, target_pos=0)
    assert out["MCR"].item() == pytest.approx(2.0, rel=1e-6)


# ---------------------------------------------------------------------------
# Robustness: zero vectors must not produce NaN / Inf
# ---------------------------------------------------------------------------


def test_zero_norm_does_not_produce_nan():
    # All zero -> clamp(min=eps) prevents division by zero; cosine uses its
    # own internal eps. Metrics should be finite (even if not meaningful).
    act = _mk_layer_act(h=[0, 0, 0, 0], a=[0, 0, 0, 0], m=[0, 0, 0, 0])
    out = compute_layer_metrics(act, target_pos=0)
    for name, v in out.items():
        assert torch.isfinite(v), f"{name} produced non-finite value on zero input: {v}"


def test_zero_h_but_nonzero_sublayers_does_not_produce_nan():
    act = _mk_layer_act(h=[0, 0, 0], a=[1, 0, 0], m=[0, 1, 0])
    out = compute_layer_metrics(act, target_pos=0)
    for name, v in out.items():
        assert torch.isfinite(v), f"{name} produced non-finite value: {v}"


# ---------------------------------------------------------------------------
# Device / dtype contract on compute_layer_metrics
# ---------------------------------------------------------------------------


def test_compute_layer_metrics_returns_scalars():
    act = _mk_layer_act(h=[1, 0], a=[0, 1], m=[0, 0])
    out = compute_layer_metrics(act, target_pos=0)
    for v in out.values():
        assert v.ndim == 0, "each metric should be a 0-d tensor (scalar)"


def test_compute_layer_metrics_respects_target_pos():
    # Build a 2-position activation; pos 0 vs pos 1 give different values.
    h = torch.tensor([[1.0, 0.0], [2.0, 0.0]])
    a = torch.tensor([[0.0, 1.0], [0.0, 4.0]])
    m = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    act = LayerActivations(h=h, a=a, h_hat=h + a, m=m, h_post=h + a + m)

    at0 = compute_layer_metrics(act, target_pos=0)
    at1 = compute_layer_metrics(act, target_pos=1)
    assert at0["ACR"].item() == pytest.approx(1.0, abs=1e-6)
    assert at1["ACR"].item() == pytest.approx(2.0, abs=1e-6)


# ---------------------------------------------------------------------------
# aggregate(): mean / std agree with torch.stack().mean()/.std()
# ---------------------------------------------------------------------------


def _mk_per_prompt(prompt: str, values_per_metric: dict[str, list[float]]) -> PerPromptMetrics:
    values = {
        name: torch.tensor(values_per_metric[name], dtype=torch.float32)
        for name in METRIC_NAMES
    }
    return PerPromptMetrics(prompt=prompt, target_pos=0, values=values)


def test_aggregate_matches_torch_mean_and_std():
    n_layers = 4
    prompts = []
    for i, seed in enumerate([0, 1, 2, 3, 4]):
        g = torch.Generator().manual_seed(seed)
        values = {name: torch.randn(n_layers, generator=g).tolist() for name in METRIC_NAMES}
        prompts.append(_mk_per_prompt(f"p{i}", values))

    agg = aggregate(prompts)

    for name in METRIC_NAMES:
        stacked = torch.stack([p.values[name] for p in prompts])
        assert torch.allclose(agg.mean[name], stacked.mean(dim=0), atol=1e-6)
        assert torch.allclose(agg.std[name], stacked.std(dim=0), atol=1e-6)
        assert agg.mean[name].shape == (n_layers,)
        assert agg.std[name].shape == (n_layers,)


def test_aggregate_preserves_per_prompt_order():
    prompts = [
        _mk_per_prompt("a", {name: [0.0] for name in METRIC_NAMES}),
        _mk_per_prompt("b", {name: [1.0] for name in METRIC_NAMES}),
        _mk_per_prompt("c", {name: [2.0] for name in METRIC_NAMES}),
    ]
    agg = aggregate(prompts)
    assert [p.prompt for p in agg.per_prompt] == ["a", "b", "c"]


def test_aggregate_rejects_empty_list():
    with pytest.raises(AssertionError):
        aggregate([])


def test_aggregate_single_prompt_mean_equals_values_and_std_is_nan():
    # Unbiased std with N=1 is undefined -> NaN by PyTorch's default.
    prompts = [_mk_per_prompt("only", {name: [1.0, 2.0, 3.0] for name in METRIC_NAMES})]
    agg = aggregate(prompts)
    for name in METRIC_NAMES:
        assert torch.allclose(agg.mean[name], torch.tensor([1.0, 2.0, 3.0]))
        assert torch.isnan(agg.std[name]).all()
