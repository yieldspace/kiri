"""Unit and integration tests for `kiri.loop_fold` and `Recipe.fold_loops`."""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import kiri
from kiri.loop_fold import (
    QuantizedLowRankLinear,
    SharedLoopBlock,
    SharedLoopSubBlock,
    _linear_weight_cosine,
    align_attention_weights,
    align_block_gauge,
    align_gated_mlp_weights,
    allocate_hybrid_loop_rates,
    block_mode_bytes,
    block_physical_bytes,
    collect_block_output_fisher,
    detect_isomorphic_blocks,
    fold_blocks_hybrid,
    quantize_blocks_hybrid_asymmetric,
)


# ---------------------------------------------------------------------------
# Synthetic Transformer Building Blocks for Deterministic Tests
# ---------------------------------------------------------------------------


class _TinyGeGLU(nn.Module):
    def __init__(self, d_model: int = 64, d_ff: int = 128) -> None:
        super().__init__()
        self.w_act = nn.Linear(d_model, d_ff, bias=False)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.Wo = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.Wo(F.gelu(self.w_act(x)) * self.w_gate(x))


class _TinySwiGLU(nn.Module):
    def __init__(self, d_model: int = 64, d_ff: int = 128) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyPlainFFN(nn.Module):
    def __init__(self, d_model: int = 64, d_ff: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=True)
        self.fc2 = nn.Linear(d_ff, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _TinyFusedAttn(nn.Module):
    def __init__(self, d_model: int = 64, num_heads: int = 4, is_global: bool = False) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.is_global = is_global
        self.Wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q, k, v = self.Wqkv(x).chunk(3, dim=-1)
        q = q.reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.Wo(y.transpose(1, 2).reshape(b, s, d))


class _TinySeparateAttn(nn.Module):
    def __init__(self, d_model: int = 64, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q = self.q_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.o_proj(y.transpose(1, 2).reshape(b, s, d))


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int = 64, d_ff: int = 128, num_heads: int = 4, is_global: bool = False) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(d_model, bias=False)
        self.attn = _TinyFusedAttn(d_model, num_heads=num_heads, is_global=is_global)
        self.mlp_norm = nn.LayerNorm(d_model, bias=False)
        self.mlp = _TinyGeGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.mlp(self.mlp_norm(x))
        return x


class _TinyPeriodicTransformer(nn.Module):
    """Mimics ModernBERT's period-3 `[global, local, local]` stack with identical `.mlp` across all layers."""

    def __init__(self, n_layers: int = 9, d_model: int = 64, d_ff: int = 128, num_heads: int = 4, n_classes: int = 4) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_TinyBlock(d_model, d_ff, num_heads=num_heads, is_global=(i % 3 == 0)) for i in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model, bias=False)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return self.head(self.norm(h).mean(dim=1))


# ---------------------------------------------------------------------------
# 1. Automatic Isomorphic Detection
# ---------------------------------------------------------------------------


def test_detect_isomorphic_blocks_periodic_and_subblocks() -> None:
    torch.manual_seed(0)
    model = _TinyPeriodicTransformer(n_layers=9)
    reports, pairs = detect_isomorphic_blocks(model)

    rep = next(r for r in reports if r.container == "layers")
    # Consecutive period-1 local pairs: [1..2], [4..5], [7..8]
    assert [(s, e) for s, e, _ in rep.consecutive_runs] == [(1, 2), (4, 5), (7, 8)]
    # Period-3 macro-loop across all 9 layers
    assert any(m["period"] == 3 and m["repeats"] == 3 for m in rep.periodic_motifs)
    # `.mlp` sub-block is isomorphic across ALL 9 layers [0..8]
    assert "mlp" in rep.subblock_runs
    assert [(s, e) for s, e, _ in rep.subblock_runs["mlp"]] == [(0, 8)]
    # Pair list has the 3 full-block local consecutive pairs
    assert [(p.base_idx, p.target_idx) for p in pairs] == [(1, 2), (4, 5), (7, 8)]


# ---------------------------------------------------------------------------
# 2. Exact Lossless Gauge Alignment (MLP + Attention + Full Block)
# ---------------------------------------------------------------------------


def test_align_geglu_exact_lossless_and_recovers_permutation() -> None:
    torch.manual_seed(1)
    base = _TinyGeGLU(64, 128).eval()
    # Create an exact gauge-scrambled twin: random permutation + random signed continuous scale
    tgt = copy.deepcopy(base).eval()
    perm = torch.randperm(128)
    signs = torch.where(torch.rand(128) > 0.5, 1.0, -1.0)
    scales = torch.empty(128).uniform_(0.5, 2.0) * signs
    with torch.no_grad():
        tgt.w_act.weight.copy_(base.w_act.weight[perm])
        tgt.w_gate.weight.copy_(base.w_gate.weight[perm] * scales[:, None])
        tgt.Wo.weight.copy_(base.Wo.weight[:, perm] / scales[None, :])

    x = torch.randn(3, 8, 64)
    y_ref = tgt(x)
    assert _linear_weight_cosine(base, tgt) < 0.25

    aligned, ok = align_gated_mlp_weights(base, tgt)
    assert ok
    y_al = aligned(x)
    assert (y_al - y_ref).abs().max().item() < 1e-4
    assert _linear_weight_cosine(base, aligned) > 0.999


def test_align_swiglu_and_plain_ffn_lossless() -> None:
    torch.manual_seed(2)
    # SwiGLU
    base_s = _TinySwiGLU(64, 128).eval()
    tgt_s = copy.deepcopy(base_s).eval()
    perm = torch.randperm(128)
    scales = torch.where(torch.rand(128) > 0.5, 1.0, -1.0) * torch.empty(128).uniform_(0.6, 1.8)
    with torch.no_grad():
        tgt_s.gate_proj.weight.copy_(base_s.gate_proj.weight[perm])
        tgt_s.up_proj.weight.copy_(base_s.up_proj.weight[perm] * scales[:, None])
        tgt_s.down_proj.weight.copy_(base_s.down_proj.weight[:, perm] / scales[None, :])
    x = torch.randn(2, 6, 64)
    al_s, ok_s = align_gated_mlp_weights(base_s, tgt_s)
    assert ok_s
    assert (al_s(x) - tgt_s(x)).abs().max().item() < 1e-4
    assert _linear_weight_cosine(base_s, al_s) > 0.999

    # Plain FFN with bias
    base_p = _TinyPlainFFN(64, 128).eval()
    tgt_p = copy.deepcopy(base_p).eval()
    with torch.no_grad():
        tgt_p.fc1.weight.copy_(base_p.fc1.weight[perm])
        tgt_p.fc1.bias.copy_(base_p.fc1.bias[perm])
        tgt_p.fc2.weight.copy_(base_p.fc2.weight[:, perm])
    al_p, ok_p = align_gated_mlp_weights(base_p, tgt_p)
    assert ok_p
    assert (al_p(x) - tgt_p(x)).abs().max().item() < 1e-5
    assert _linear_weight_cosine(base_p, al_p) > 0.999


def test_align_attention_fused_and_separate_procrustes_lossless() -> None:
    torch.manual_seed(3)
    x = torch.randn(2, 8, 64)

    # Fused QKV with random head perm + random per-head orthogonal V/Wo rotation
    base_f = _TinyFusedAttn(64, num_heads=4).eval()
    tgt_f = copy.deepcopy(base_f).eval()
    h_perm = torch.tensor([2, 0, 3, 1])
    with torch.no_grad():
        w = base_f.Wqkv.weight.reshape(3, 4, 16, 64)[:, h_perm].clone()
        wo = base_f.Wo.weight.reshape(64, 4, 16)[:, h_perm].clone()
        for h in range(4):
            q_orth, _ = torch.linalg.qr(torch.randn(16, 16))
            w[2, h] = q_orth @ w[2, h]
            wo[:, h, :] = wo[:, h, :] @ q_orth.T
        tgt_f.Wqkv.weight.copy_(w.reshape(192, 64))
        tgt_f.Wo.weight.copy_(wo.reshape(64, 64))

    y_ref = tgt_f(x)
    assert (y_ref - base_f(x)).abs().max().item() < 1e-5
    al_f, ok_f = align_attention_weights(base_f, tgt_f)
    assert ok_f
    assert (al_f(x) - y_ref).abs().max().item() < 1e-5
    assert _linear_weight_cosine(base_f, al_f) > 0.999

    # Separate Q/K/V/O attention
    base_s = _TinySeparateAttn(64, num_heads=4).eval()
    tgt_s = copy.deepcopy(base_s).eval()
    with torch.no_grad():
        vq = base_s.q_proj.weight.reshape(4, 16, 64)[h_perm].clone()
        vk = base_s.k_proj.weight.reshape(4, 16, 64)[h_perm].clone()
        vv = base_s.v_proj.weight.reshape(4, 16, 64)[h_perm].clone()
        vo = base_s.o_proj.weight.reshape(64, 4, 16)[:, h_perm].clone()
        for h in range(4):
            q_orth, _ = torch.linalg.qr(torch.randn(16, 16))
            vv[h] = q_orth @ vv[h]
            vo[:, h, :] = vo[:, h, :] @ q_orth.T
        tgt_s.q_proj.weight.copy_(vq.reshape(64, 64))
        tgt_s.k_proj.weight.copy_(vk.reshape(64, 64))
        tgt_s.v_proj.weight.copy_(vv.reshape(64, 64))
        tgt_s.o_proj.weight.copy_(vo.reshape(64, 64))

    y_ref_s = tgt_s(x)
    al_s, ok_s = align_attention_weights(base_s, tgt_s)
    assert ok_s
    assert (al_s(x) - y_ref_s).abs().max().item() < 1e-5
    assert _linear_weight_cosine(base_s, al_s) > 0.999


def test_align_block_gauge_full_block() -> None:
    torch.manual_seed(4)
    b0 = _TinyBlock(64, 128, num_heads=4).eval()
    b1 = copy.deepcopy(b0).eval()
    perm = torch.randperm(128)
    with torch.no_grad():
        b1.mlp.w_act.weight.copy_(b0.mlp.w_act.weight[perm])
        b1.mlp.w_gate.weight.copy_(-b0.mlp.w_gate.weight[perm])
        b1.mlp.Wo.weight.copy_(-b0.mlp.Wo.weight[:, perm])
    x = torch.randn(2, 6, 64)
    al, info = align_block_gauge(b0, b1)
    assert (al(x) - b1(x)).abs().max().item() < 1e-5
    assert info["w_cos_after"] > 0.999
    assert info["w_cos_after"] > info["w_cos_before"]


# ---------------------------------------------------------------------------
# 3. SharedLoopBlock, SharedLoopSubBlock, QuantizedLowRankLinear & Polish
# ---------------------------------------------------------------------------


def test_shared_modules_no_double_counting_and_polish_compatible() -> None:
    torch.manual_seed(5)
    model = _TinyPeriodicTransformer(n_layers=3, d_model=64, d_ff=128, num_heads=4).eval()
    base_layer = model.layers[1]
    orig_bytes = block_physical_bytes(model.layers[2])

    # Replace layer 2 with SharedLoopBlock anchored on layer 1
    model.layers[2] = SharedLoopBlock(base_layer, model.layers[2], beta_attn=1.0, beta_mlp=1.0)
    assert block_physical_bytes(model.layers[2]) < orig_bytes * 0.02
    assert len(list(model.layers[2].parameters())) == 4  # 2 norm weights + 2 scalar gates (NO base params!)

    # Replace layer 0.mlp with SharedLoopSubBlock anchored on layer 1.mlp
    model.layers[0].mlp = SharedLoopSubBlock(model.layers[1].mlp, beta=0.9)
    assert model.layers[0].mlp.physical_bytes() == 2
    assert len(list(model.layers[0].mlp.parameters())) == 1  # only beta

    # Test QuantizedLowRankLinear forward == dequantize_weight & frozen codes under polish_model
    u_c = torch.randint(-50, 50, (64, 8), dtype=torch.int8)
    u_s = torch.full((64,), 0.01)
    v_c = torch.randint(-50, 50, (8, 64), dtype=torch.int8)
    v_s = torch.full((8,), 0.01)
    lrq = QuantizedLowRankLinear(u_c, u_s, v_c, v_s, base=base_layer.attn.Wo, alpha=torch.ones(64))
    x = torch.randn(2, 5, 64)
    y_fwd = lrq(x)
    y_deq = F.linear(x, lrq.dequantize_weight())
    assert (y_fwd - y_deq).abs().max().item() < 1e-5
    # Base weights are NOT registered in lrq.parameters()
    assert sum(p.numel() for p in lrq.parameters()) == 64 + 8 + 64

    model.layers[0].attn.Wo = lrq
    u_snap = lrq.u_codes.clone()
    v_snap = lrq.v_codes.clone()

    target_y = torch.randn(2, 4)
    inp = torch.randn(2, 6, 64)
    kiri.polish_model(
        model,
        step_loss_fn=lambda _: F.mse_loss(model(inp), target_y),
        val_loss_fn=lambda: float(F.mse_loss(model(inp), target_y).item()),
        steps=4,
        lr=1e-2,
        grad_accum=1,
        eval_every=2,
        tag="test_loop_polish",
    )
    # Discrete INT8 codes stayed 100% frozen
    assert torch.equal(lrq.u_codes, u_snap)
    assert torch.equal(lrq.v_codes, v_snap)


# ---------------------------------------------------------------------------
# 4. Fisher Collection, Hybrid RD Allocation & Asymmetric OBQ (Full + Sub-Block)
# ---------------------------------------------------------------------------


def test_fisher_and_hybrid_rd_allocation_with_subblock_loops() -> None:
    torch.manual_seed(6)
    model = _TinyPeriodicTransformer(n_layers=6, d_model=64, d_ff=128, num_heads=4).eval()
    xs = [torch.randn(2, 8, 64) for _ in range(3)]

    fisher = collect_block_output_fisher(
        model,
        "layers",
        lambda m: (m(x) for x in xs),
        block_indices=[1, 2, 3, 4, 5],
        mode="kl_gn",
        num_probes=2,
    )
    assert set(fisher.keys()) == {1, 2, 3, 4, 5}
    for i in range(1, 6):
        assert len(fisher[i]) == len(xs)
        assert all(torch.isfinite(f).all() and (f >= 0).all() for f in fisher[i])

    # Allocate with sub-block (.mlp) loops unlocked + full_rank_only=True at 1.05 bpw
    report = allocate_hybrid_loop_rates(
        model,
        "layers",
        lambda m: [m(x) for x in xs],
        budget_bpw=1.05,
        block_indices=[1, 2, 3, 4, 5],
        fisher_fn=lambda m: (m(x) for x in xs),
        fisher_mode="kl_gn",
        fisher_probes=2,
        full_rank_only=True,
        allow_subblock_loops=True,
        group_size=32,
        trellis_tile_n=64,
    )
    assert report.total_bytes <= report.budget_bytes
    assert report.loop_anchors == {2: 1, 5: 4}
    # Layer 4 (first local after global 3) gets `.mlp` sub-block anchor on layer 3
    assert 4 in report.subblock_anchors and report.subblock_anchors[4] == ("mlp", 3)
    assert all(not m.startswith("pure_lrq") for m in report.mode_by_layer.values())


def test_quantize_blocks_hybrid_asymmetric_all_modes_and_recipe_fold_loops() -> None:
    torch.manual_seed(7)
    model = _TinyPeriodicTransformer(n_layers=9, d_model=64, d_ff=128, num_heads=4).eval()
    xs = [torch.randn(2, 8, 64) for _ in range(3)]

    # Explicitly exercise EVERY supported mode across the 9 layers in one lockstep asymmetric pass:
    # 0: keep (boundary)
    # 1: trellis_1.5bit (base for 2)
    # 2: loop_1bit_cr (<- 1)
    # 3: trellis_1bit (base for 4.mlp)
    # 4: sub_loop_exact (4.mlp <- 3.mlp, 4.attn -> trellis_1bit)
    # 5: loop_exact (<- 4, transparently composes with 4.mlp SharedLoopSubBlock!)
    # 6: pure_lrq_r16 (base for 7.mlp)
    # 7: sub_loop_lrq_r16 (7.mlp <- 6.mlp, 7.attn -> trellis_1bit)
    # 8: loop_lrq_r16 (<- 7)
    mode_map = {
        0: "keep",
        1: "trellis_1.5bit",
        2: "loop_1bit_cr",
        3: "trellis_1bit",
        4: "sub_loop_exact",
        5: "loop_exact",
        6: "pure_lrq_r16",
        7: "sub_loop_lrq_r16",
        8: "loop_lrq_r16",
    }
    loop_anchors = {2: 1, 5: 4, 8: 7}
    sub_anchors = {4: ("mlp", 3), 7: ("mlp", 6)}

    m_exec = copy.deepcopy(model).eval()
    counts = quantize_blocks_hybrid_asymmetric(
        m_exec,
        "layers",
        lambda m: [m(x) for x in xs],
        mode_map,
        loop_anchors,
        subblock_anchors=sub_anchors,
        group_size=32,
        trellis_tile_n=64,
        scale_refit_sweeps=1,
    )
    assert counts["sub_loop_exact"] == 1
    assert counts["loop_exact"] == 1
    assert counts["loop_1bit_cr"] == 1
    assert counts["sub_loop_lrq_r16"] == 1
    assert counts["loop_lrq_r16"] == 1
    assert isinstance(m_exec.layers[4].mlp, SharedLoopSubBlock)
    assert isinstance(m_exec.layers[5], SharedLoopBlock)
    assert isinstance(m_exec.layers[7].mlp.Wo, QuantizedLowRankLinear)
    assert m_exec.layers[7].mlp.Wo.base is not None
    assert isinstance(m_exec.layers[8].mlp.Wo, QuantizedLowRankLinear)
    assert m_exec.layers[8].mlp.Wo.base is not None

    # Forward pass must be finite & physically much smaller than FP32 teacher
    with torch.no_grad():
        for x in xs:
            y = m_exec(x)
            assert torch.isfinite(y).all()
    assert kiri.physical_size_breakdown(m_exec)["total_mb"] < kiri.physical_size_breakdown(model)["total_mb"]

    # Also test fluent `kiri.Recipe.fold_loops(...)` end-to-end
    m_rec = copy.deepcopy(model).eval()
    recipe = kiri.Recipe(m_rec, name="tiny-loop").fold_loops(
        "layers",
        calibrate=lambda m: [m(x) for x in xs],
        budget_bpw=1.10,
        block_indices=[1, 2, 3, 4, 5, 6, 7, 8],
        fisher_fn=lambda m: (m(x) for x in xs),
        fisher_probes=2,
        full_rank_only=True,
        allow_subblock_loops=True,
        group_size=32,
        trellis_tile_n=64,
        scale_refit_sweeps=1,
    )
    summary = recipe.summary()
    assert summary["history"][-1]["step"] == "fold_loops"
    assert summary["history"][-1]["avg_bpw"] <= 1.25
    with torch.no_grad():
        assert torch.isfinite(m_rec(xs[0])).all()


def test_cpp23_native_delegation_and_graph_loop_fold_pass() -> None:
    """Verify C++23 engine owns Hungarian, gated-MLP alignment, RD solve, and graph-loop-fold."""
    from kiri.optimizer.native_engine import (
        KiriOptimizer,
        align_gated_mlp_native,
        find_native_optimizer_lib,
        hungarian_max_assign_native,
    )

    if find_native_optimizer_lib() is None:
        return

    import numpy as np

    # 1. Exact C++23 Hungarian assignment on non-greedy matrix
    score = np.array([[10.0, 9.0], [9.0, 1.0]], dtype=np.float64)
    perm = hungarian_max_assign_native(score)
    assert perm is not None and list(perm) == [1, 0]

    # 2. Exact C++23 gated MLP gauge alignment
    rng = np.random.default_rng(7)
    d_ff, d_model = 16, 8
    wa_b = rng.standard_normal((d_ff, d_model)).astype(np.float32)
    wg_b = rng.standard_normal((d_ff, d_model)).astype(np.float32)
    wo_b = rng.standard_normal((d_model, d_ff)).astype(np.float32)
    p = rng.permutation(d_ff)
    signs = rng.choice([-1.0, 1.0], size=d_ff).astype(np.float32)
    scales = rng.uniform(0.4, 2.5, size=d_ff).astype(np.float32) * signs
    wa_t = np.empty_like(wa_b)
    wg_t = np.empty_like(wg_b)
    wo_t = np.empty_like(wo_b)
    wa_t[p] = wa_b
    wg_t[p] = wg_b * scales[:, None]
    wo_t[:, p] = wo_b / scales[None, :]
    res = align_gated_mlp_native(wa_b, wg_b, wo_b, wa_t, wg_t, wo_t)
    assert res is not None
    perm_out, _, _, cos_b, cos_a = res
    assert cos_a > 0.9999 and cos_a > cos_b
    assert list(perm_out) == list(p)

    # 3. Offline `graph-loop-fold` pass registered in C++23 unified optimizer
    with KiriOptimizer() as opt:
        names = [entry["name"] for entry in opt.list_passes()]
        assert "graph-loop-fold" in names


def test_k_layer_cluster_anchors_and_joint_centroid_optimality() -> None:
    """Verify K-layer clustering (`max_cluster_size=3,4`) and closed-form Joint-Centroid OBQ."""
    from kiri.loop_fold import compute_joint_centroid_target

    torch.manual_seed(42)
    # 1. Closed-form mathematical optimality of compute_joint_centroid_target
    n_out, d_in = 32, 24
    x0 = torch.randn(48, d_in, dtype=torch.float64)
    x1 = torch.randn(48, d_in, dtype=torch.float64)
    x2 = torch.randn(48, d_in, dtype=torch.float64)
    g0 = (x0.T @ x0) / 48.0
    g1 = (x1.T @ x1) / 48.0
    g2 = (x2.T @ x2) / 48.0

    w_base = torch.randn(n_out, d_in, dtype=torch.float64) * 0.3
    w_f1 = w_base + torch.randn(n_out, d_in, dtype=torch.float64) * 0.15
    w_f2 = w_base + torch.randn(n_out, d_in, dtype=torch.float64) * 0.15

    # Empty followers => exact identity
    w_id, g_id, _ = compute_joint_centroid_target(w_base, g0, [], damp_rel=0.01)
    assert torch.allclose(w_id, w_base, atol=1e-12)
    assert torch.allclose(g_id, g0, atol=1e-12)

    # With 2 followers, cluster distortion at W_centroid must strictly beat W_base
    w_c, g_j, L_j = compute_joint_centroid_target(
        w_base, g0, [(w_f1, g1, 1.0), (w_f2, g2, 1.0)], damp_rel=0.01
    )
    assert L_j.shape == (d_in, d_in) and torch.isfinite(L_j).all()

    def _cluster_loss(w: torch.Tensor) -> float:
        e0 = ((w - w_base) @ x0.T).square().sum().item()
        e1 = ((w - w_f1) @ x1.T).square().sum().item()
        e2 = ((w - w_f2) @ x2.T).square().sum().item()
        return e0 + e1 + e2

    loss_base = _cluster_loss(w_base)
    loss_centroid = _cluster_loss(w_c)
    assert loss_centroid < loss_base * 0.75, f"Expected Joint-Centroid to beat base: {loss_centroid} vs {loss_base}"

    # 2. End-to-end K=3 cluster folding on an all-identical 6-layer Transformer stack
    class _HomogeneousStack(nn.Module):
        def __init__(self, n_layers: int = 6, d_model: int = 64, d_ff: int = 128) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_TinyBlock(d_model, d_ff, num_heads=4, is_global=False) for _ in range(n_layers)])
            self.norm = nn.LayerNorm(d_model, bias=False)
            self.head = nn.Linear(d_model, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for blk in self.layers:
                h = blk(h)
            return self.head(self.norm(h).mean(dim=1))

    torch.manual_seed(123)
    ref_m = _HomogeneousStack(n_layers=6).eval()
    # Make each 3-layer cluster closely correlated with tiny perturbations
    with torch.no_grad():
        for b in (0, 3):
            for off in (1, 2):
                for (n_src, p_src), (_, p_dst) in zip(
                    ref_m.layers[b].named_parameters(), ref_m.layers[b + off].named_parameters()
                ):
                    p_dst.copy_(p_src + torch.randn_like(p_src) * 0.03)

    xs = [torch.randn(2, 8, 64) for _ in range(4)]
    with torch.no_grad():
        y_ref = torch.cat([ref_m(x) for x in xs], dim=0)

    # Fold with max_cluster_size=3 into sub-1-bit budget (~0.75 bpw) with vs without joint_centroid
    m_jc = copy.deepcopy(ref_m).eval()
    rep_jc = fold_blocks_hybrid(
        m_jc,
        "layers",
        lambda m: [m(x) for x in xs],
        mode_by_layer={
            0: "trellis_2bit",
            1: "loop_exact",
            2: "loop_exact",
            3: "trellis_2bit",
            4: "loop_exact",
            5: "loop_exact",
        },
        max_cluster_size=3,
        joint_centroid=True,
        group_size=32,
        trellis_tile_n=64,
        scale_refit_sweeps=1,
    )
    # Cluster anchors: 1->0, 2->0, 4->3, 5->3 (2 bases serving 4 followers, zero chains!)
    assert rep_jc.loop_anchors == {1: 0, 2: 0, 4: 3, 5: 3}
    assert rep_jc.joint_centroid_bases == [0, 3]
    # Physical average bpw must break well below 1.0 bpw (2/6 layers at 2bit + norms/scales on d=64 => ~0.91 bpw)
    assert rep_jc.avg_bpw < 0.95

    m_no_jc = copy.deepcopy(ref_m).eval()
    fold_blocks_hybrid(
        m_no_jc,
        "layers",
        lambda m: [m(x) for x in xs],
        mode_by_layer={
            0: "trellis_2bit",
            1: "loop_exact",
            2: "loop_exact",
            3: "trellis_2bit",
            4: "loop_exact",
            5: "loop_exact",
        },
        max_cluster_size=3,
        joint_centroid=False,
        group_size=32,
        trellis_tile_n=64,
        scale_refit_sweeps=1,
    )
    with torch.no_grad():
        err_jc = (torch.cat([m_jc(x) for x in xs], dim=0) - y_ref).square().mean().item()
        err_no_jc = (torch.cat([m_no_jc(x) for x in xs], dim=0) - y_ref).square().mean().item()
    assert math.isfinite(err_jc) and err_jc < err_no_jc, (
        f"Expected Joint-Centroid K=3 OBQ to improve output MSE: {err_jc:.6f} vs {err_no_jc:.6f}"
    )


def test_gqa_attention_gauge_alignment_with_qknorm_and_vbias() -> None:
    """Verify exact lossless GQA gauge alignment (KV-group perm + intra-group Q perm + V/Wo Procrustes)."""

    class _TinyGQAAttn(nn.Module):
        def __init__(self, d_model: int = 64, num_heads: int = 8, num_kv_heads: int = 2) -> None:
            super().__init__()
            self.num_heads = num_heads
            self.num_key_value_heads = num_kv_heads
            self.head_dim = d_model // num_heads
            kv_dim = num_kv_heads * self.head_dim
            self.q_proj = nn.Linear(d_model, d_model, bias=True)
            self.k_proj = nn.Linear(d_model, kv_dim, bias=True)
            self.v_proj = nn.Linear(d_model, kv_dim, bias=True)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.q_norm = nn.RMSNorm(self.head_dim)
            self.k_norm = nn.RMSNorm(self.head_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            nq, nkv, dh = self.num_heads, self.num_key_value_heads, self.head_dim
            g = nq // nkv
            q = self.q_norm(self.q_proj(x).reshape(b, s, nq, dh)).transpose(1, 2)
            k = self.k_norm(self.k_proj(x).reshape(b, s, nkv, dh)).transpose(1, 2)
            v = self.v_proj(x).reshape(b, s, nkv, dh).transpose(1, 2)
            k_rep = k.repeat_interleave(g, dim=1)
            v_rep = v.repeat_interleave(g, dim=1)
            y = F.scaled_dot_product_attention(q, k_rep, v_rep)
            return self.o_proj(y.transpose(1, 2).reshape(b, s, d))

    torch.manual_seed(77)
    base = _TinyGQAAttn(64, num_heads=8, num_kv_heads=2).eval()
    tgt = copy.deepcopy(base).eval()

    # Scramble tgt with exact GQA gauge: swap KV groups [1, 0], permute Q heads inside each group,
    # and apply random orthogonal rotations R_g in O(8) to (V_g, b_{V,g}, {Wo_{g,m}})
    kv_perm = torch.tensor([1, 0])
    inner_perms = [torch.tensor([2, 0, 3, 1]), torch.tensor([3, 1, 0, 2])]
    q_perm = torch.cat([kv_perm[g] * 4 + inner_perms[g] for g in range(2)])
    R_list = [torch.linalg.qr(torch.randn(8, 8))[0] for _ in range(2)]

    with torch.no_grad():
        nq, nkv, dh = 8, 2, 8
        tgt.q_proj.weight.copy_(base.q_proj.weight.reshape(nq, dh, -1)[q_perm].reshape(nq * dh, -1))
        tgt.q_proj.bias.copy_(base.q_proj.bias.reshape(nq, dh)[q_perm].reshape(nq * dh))
        tgt.k_proj.weight.copy_(base.k_proj.weight.reshape(nkv, dh, -1)[kv_perm].reshape(nkv * dh, -1))
        tgt.k_proj.bias.copy_(base.k_proj.bias.reshape(nkv, dh)[kv_perm].reshape(nkv * dh))

        v_w = base.v_proj.weight.reshape(nkv, dh, -1)[kv_perm].clone()
        v_b = base.v_proj.bias.reshape(nkv, dh)[kv_perm].clone()
        o_w = base.o_proj.weight.reshape(-1, nq, dh)[:, q_perm, :].clone()
        for g in range(nkv):
            R = R_list[g]
            v_w[g] = R @ v_w[g]
            v_b[g] = R @ v_b[g]
            for m in range(4):
                o_w[:, g * 4 + m, :] = o_w[:, g * 4 + m, :] @ R.T
        tgt.v_proj.weight.copy_(v_w.reshape(nkv * dh, -1))
        tgt.v_proj.bias.copy_(v_b.reshape(nkv * dh))
        tgt.o_proj.weight.copy_(o_w.reshape(-1, nq * dh))

    x = torch.randn(2, 6, 64)
    y_ref = tgt(x)
    cos_before = _linear_weight_cosine(base, tgt)
    assert cos_before < 0.35

    aligned, ok = align_attention_weights(base, tgt)
    assert ok
    y_al = aligned(x)
    assert (y_al - y_ref).abs().max().item() < 1e-4
    assert _linear_weight_cosine(base, aligned) > 0.999


def test_vector_beta_and_loop_folded_polish() -> None:
    """Verify per-channel vector beta beats scalar beta and polish_model trains loop adapters + LRQ STE."""
    torch.manual_seed(2027)
    d = 64

    class _FourLayerStack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_TinyBlock(d, 128, num_heads=4, is_global=False) for _ in range(4)])
            self.norm = nn.LayerNorm(d, bias=False)
            self.head = nn.Linear(d, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for blk in self.layers:
                h = blk(h)
            return self.head(self.norm(h).mean(dim=1))

    teacher = _FourLayerStack().eval()
    # Make layer 1 a strongly channel-rescaled (with mixed magnitudes) twin of layer 0
    ch_scale = torch.linspace(0.2, 2.0, d)
    ch_scale[::2] *= -0.5
    with torch.no_grad():
        for (n_s, p_s), (_, p_d) in zip(teacher.layers[0].named_parameters(), teacher.layers[1].named_parameters()):
            p_d.copy_(p_s)
        teacher.layers[1].attn.Wo.weight.mul_(ch_scale[:, None])
        teacher.layers[1].mlp.Wo.weight.mul_(ch_scale[:, None])
        for (n_s, p_s), (_, p_d) in zip(teacher.layers[2].named_parameters(), teacher.layers[3].named_parameters()):
            p_d.copy_(p_s + torch.randn_like(p_s) * 0.08)

    xs = [torch.randn(3, 6, d) for _ in range(4)]
    with torch.no_grad():
        y_teacher = [teacher(x) for x in xs]

    modes = {0: "trellis_1.5bit", 1: "loop_exact", 2: "trellis_1.5bit", 3: "loop_lrq_r16"}

    m_vec = copy.deepcopy(teacher).eval()
    rep_vec = fold_blocks_hybrid(
        m_vec, "layers", lambda m: [m(x) for x in xs],
        mode_by_layer=modes, vector_beta=True, joint_centroid=False,
        group_size=32, trellis_tile_n=64, scale_refit_sweeps=1,
    )
    m_sca = copy.deepcopy(teacher).eval()
    fold_blocks_hybrid(
        m_sca, "layers", lambda m: [m(x) for x in xs],
        mode_by_layer=modes, vector_beta=False, joint_centroid=False,
        group_size=32, trellis_tile_n=64, scale_refit_sweeps=1,
    )
    assert isinstance(m_vec.layers[1], SharedLoopBlock)
    assert m_vec.layers[1].beta_attn.shape == (d,)
    assert block_physical_bytes(m_vec.layers[1]) == block_mode_bytes(teacher.layers[1], "loop_exact", vector_beta=True)

    with torch.no_grad():
        mse_vec = sum((m_vec(x) - yt).square().mean().item() for x, yt in zip(xs, y_teacher)) / len(xs)
        mse_sca = sum((m_sca(x) - yt).square().mean().item() for x, yt in zip(xs, y_teacher)) / len(xs)
    assert mse_vec < mse_sca, f"Expected vector_beta MSE ({mse_vec:.6f}) < scalar ({mse_sca:.6f})"

    # Now run canonical `kiri.polish_model(..., lrq_learn_weights=True)` across Trellis scales + vector beta + QuantizedLowRankLinear STE!
    bytes_before_polish = sum(block_physical_bytes(m_vec.layers[i]) for i in range(4))

    def _step_loss(step: int) -> torch.Tensor:
        idx = step % len(xs)
        return F.mse_loss(m_vec(xs[idx]), y_teacher[idx])

    def _val_loss() -> float:
        return sum(float(F.mse_loss(m_vec(x), yt).item()) for x, yt in zip(xs, y_teacher)) / len(xs)

    v_init, v_best = kiri.polish_model(
        m_vec, _step_loss, _val_loss,
        steps=24, lr=2e-3, scale_lr_mult=2.0, grad_accum=1, eval_every=8,
        lrq_learn_weights=True, tag="loop_polish",
    )
    assert v_best < v_init * 0.85, f"Expected polish_model to significantly reduce loop error: {v_init:.6f} -> {v_best:.6f}"
    # Verify all QuantizedLowRankLinear modules exited QAT-STE cleanly with zero extra physical bytes
    for mod in m_vec.modules():
        if isinstance(mod, QuantizedLowRankLinear):
            assert not mod._polish_active and mod._qat_u is None and mod._qat_v is None
    assert sum(block_physical_bytes(m_vec.layers[i]) for i in range(4)) == bytes_before_polish
    assert rep_vec.avg_bpw > 0.0


def test_non_adjacent_similarity_anchors_periodic_global_layers() -> None:
    """Verify `allow_non_adjacent=True` matches global-to-global layers in `[global, local, local] x 3`."""
    from kiri.loop_fold import select_similarity_anchors

    torch.manual_seed(99)
    model = _TinyPeriodicTransformer(n_layers=9, d_model=64, d_ff=128, num_heads=4).eval()
    # Make global layers 0, 3, 6 gauge-equivalent twins so non-adjacent similarity clearly picks 3->0, 6->0
    with torch.no_grad():
        for dst_i in (3, 6):
            for (_, ps), (_, pd) in zip(model.layers[0].named_parameters(), model.layers[dst_i].named_parameters()):
                pd.copy_(ps + torch.randn_like(ps) * 0.01)

    reports, _ = detect_isomorphic_blocks(model)
    anchors = select_similarity_anchors(
        model.layers, reports, "layers", set(range(1, 9)),
        max_cluster_size=3, max_distance=6, align_gauge=True,
    )
    # Global layers 3 and 6 both fold onto global base 0 (distance 3 and 6)!
    assert anchors.get(3) == 0
    assert anchors.get(6) == 0
    # Strict non-chaining: no base is also a follower
    assert not (set(anchors.keys()) & set(anchors.values()))

    xs = [torch.randn(2, 6, 64) for _ in range(3)]
    rep = fold_blocks_hybrid(
        model,
        "layers",
        lambda m: [m(x) for x in xs],
        budget_bpw=0.95,
        block_indices=list(range(1, 9)),
        max_cluster_size=3,
        allow_non_adjacent=True,
        max_anchor_distance=6,
        vector_beta=True,
        joint_centroid=True,
        group_size=32,
        trellis_tile_n=64,
        scale_refit_sweeps=1,
    )
    assert rep.loop_anchors.get(3) == 0 and rep.loop_anchors.get(6) == 0
    assert rep.avg_bpw <= 1.05
    with torch.no_grad():
        assert torch.isfinite(model(xs[0])).all()


def test_int4_lrq_and_diagonal_ia3_adapter() -> None:
    """Verify INT4 nibble-packed LRQ (`loop_lrq4_r*`) and double-sided IA3 diagonal adapter (`loop_ia3`)."""
    from kiri.loop_fold import (
        DiagonalAdaptedLoopLinear,
        _fit_diagonal_adapter,
        _fit_lrq_multi_ranks,
        _linear_lrq_bytes,
    )

    torch.manual_seed(303)
    in_f, out_f = 45, 32  # intentionally odd in_features to test INT4 nibble padding!
    base_lin = nn.Linear(in_f, out_f, bias=True).eval()
    x = torch.randn(4, 10, in_f)
    g = (x.reshape(-1, in_f).T @ x.reshape(-1, in_f)) / 40.0 + 1e-2 * torch.eye(in_f)

    # 1. Construct a target with both input-channel and output-channel diagonal rescaling + low-rank delta
    s_in_true = torch.linspace(0.4, 1.8, in_f)
    s_out_true = torch.linspace(-1.5, 1.5, out_f)
    w_diag_tgt = base_lin.weight.detach() * s_out_true[:, None] * s_in_true[None, :]
    b_tgt = torch.randn(out_f)

    ia3 = _fit_diagonal_adapter(w_diag_tgt, base_lin, base_lin.weight.detach(), g, bias=b_tgt)
    assert isinstance(ia3, DiagonalAdaptedLoopLinear)
    with torch.no_grad():
        y_fwd = ia3(x)
        y_deq = F.linear(x, ia3.dequantize_weight(), ia3.bias)
        y_true = F.linear(x, w_diag_tgt, b_tgt)
    assert (y_fwd - y_deq).abs().max().item() < 1e-5, "DiagonalAdaptedLoopLinear forward must match dequantize_weight even with base.bias"
    err_ia3 = (y_fwd - y_true).square().mean().item()
    # Compare against row-only alpha (s_in = 1)
    y_row_only = F.linear(x, base_lin.weight.detach() * s_out_true[:, None], b_tgt)
    err_row_only = (y_row_only - y_true).square().mean().item()
    assert err_ia3 < err_row_only * 0.1, f"Expected IA3 diagonal adapter ({err_ia3:.6f}) << row-only ({err_row_only:.6f})"

    # 2. QuantizedLowRankLinear INT4 vs INT8 on odd rank + odd in_features + base with bias
    u_true = torch.randn(out_f, 7) * 0.2
    v_true = torch.randn(7, in_f) * 0.2
    w_lrq_tgt = base_lin.weight.detach() * 0.8 + u_true @ v_true
    mods = _fit_lrq_multi_ranks(
        w_lrq_tgt, [7, 16], g, bits_list=(4, 8), base_mod=base_lin, base_weight=base_lin.weight.detach(), bias=b_tgt
    )
    m4 = mods[(16, 4)]
    m8 = mods[(16, 8)]
    assert m4.bits == 4 and m8.bits == 8
    assert m4.u_codes.dtype == torch.uint8 and m4.v_codes.dtype == torch.uint8
    assert m4.physical_bytes() == _linear_lrq_bytes(out_f, in_f, 16, has_base=True, has_bias=True, bits=4)
    assert m4.physical_bytes() < m8.physical_bytes() * 0.65  # ~50% smaller code payload
    with torch.no_grad():
        for m_cand in (mods[(7, 4)], m4, m8):
            yf = m_cand(x)
            yd = F.linear(x, m_cand.dequantize_weight(), m_cand.bias)
            assert (yf - yd).abs().max().item() < 1e-4

    # 3. INT4 QAT-STE polish via polish_model must reduce loss and repack cleanly with 0 extra bytes
    y_target = F.linear(x, w_lrq_tgt, b_tgt)
    bytes_before = m4.physical_bytes()
    v0, v1 = kiri.polish_model(
        m4,
        lambda _s: F.mse_loss(m4(x), y_target),
        lambda: float(F.mse_loss(m4(x), y_target).item()),
        steps=16, lr=5e-3, lrq_lr_mult=0.5, grad_accum=1, eval_every=4,
        lrq_learn_weights=True, tag="int4_lrq_test",
    )
    assert v1 < v0 and not m4._polish_active and m4._qat_u is None
    assert m4.physical_bytes() == bytes_before


def test_multi_base_linear_combination_and_data_driven_align() -> None:
    """Verify 2-Anchor Multi-Base beats single-base with 0 extra base bytes, and Hessian-weighted align is lossless."""
    from kiri.loop_fold import _fit_lrq_multi_ranks

    torch.manual_seed(404)
    d_in, d_out = 64, 64
    b0 = nn.Linear(d_in, d_out, bias=False).eval()
    b1 = nn.Linear(d_in, d_out, bias=False).eval()
    # Target is an exact linear combination of two earlier bases (0.65 * b0 + 0.35 * b1) + tiny noise
    w_tgt = 0.65 * b0.weight.detach() + 0.35 * b1.weight.detach() + torch.randn(d_out, d_in) * 0.01
    x = torch.randn(4, 16, d_in)
    g = (x.reshape(-1, d_in).T @ x.reshape(-1, d_in)) / 64.0 + 1e-2 * torch.eye(d_in)
    y_tgt = F.linear(x, w_tgt)

    m_single = _fit_lrq_multi_ranks(
        w_tgt, [8], g, bits_list=(4,), base_mod=b0, base_weight=b0.weight.detach()
    )[8]
    m_multi = _fit_lrq_multi_ranks(
        w_tgt, [8], g, bits_list=(4,),
        base_mod=b0, base_weight=b0.weight.detach(),
        extra_base_mods=[b1], extra_base_weights=[b1.weight.detach()],
    )[8]
    assert len(m_multi.extra_bases) == 1 and m_multi.extra_alphas is not None
    with torch.no_grad():
        err_single = F.mse_loss(m_single(x), y_tgt).item()
        err_multi = F.mse_loss(m_multi(x), y_tgt).item()
        assert (m_multi(x) - F.linear(x, m_multi.dequantize_weight())).abs().max().item() < 1e-4
    assert err_multi < err_single * 0.15, f"Expected 2-anchor multi-base ({err_multi:.6f}) << single ({err_single:.6f})"

    # Hessian-weighted gated MLP alignment must remain 100% lossless!
    base_mlp = _TinyGeGLU(32, 64).eval()
    tgt_mlp = copy.deepcopy(base_mlp).eval()
    perm = torch.randperm(64)
    scales = torch.rand(64) * 1.5 + 0.3
    with torch.no_grad():
        tgt_mlp.w_act.weight.copy_(base_mlp.w_act.weight[perm])
        tgt_mlp.w_gate.weight.copy_(base_mlp.w_gate.weight[perm] * scales[:, None])
        tgt_mlp.Wo.weight.copy_(base_mlp.Wo.weight[:, perm] / scales[None, :])
    x_aniso = torch.randn(8, 16, 32)
    x_aniso[..., :4] *= 20.0  # strong anisotropic input subspace
    g_aniso = (x_aniso.reshape(-1, 32).T @ x_aniso.reshape(-1, 32)) / 128.0 + 1e-3 * torch.eye(32)
    cos_b = _linear_weight_cosine(base_mlp, tgt_mlp)
    al_mlp, ok = align_gated_mlp_weights(base_mlp, tgt_mlp, gram_in=g_aniso)
    assert ok
    cos_a = _linear_weight_cosine(base_mlp, al_mlp)
    with torch.no_grad():
        diff = (al_mlp(x_aniso) - tgt_mlp(x_aniso)).abs().max().item()
    assert diff < 1e-4, f"Data-driven gated MLP alignment must be lossless, got max diff {diff}"
    assert cos_a > 0.999 and cos_a > cos_b


def test_loop_fold_end_to_end_and_composite_hidden_mse_polish() -> None:
    """End-to-end loop folding (`loop_ia3`, `loop_lrq4_r16`, `multi_base`, `quantized_base_rd`, composite hidden-MSE Polish)."""
    from kiri.loop_fold import DiagonalAdaptedLoopLinear

    torch.manual_seed(505)
    model = _TinyPeriodicTransformer(n_layers=9, d_model=64, d_ff=128, num_heads=4).eval()
    xs = [torch.randn(2, 6, 64) for _ in range(4)]

    # Explicit mixed loop-folding modes covering IA3, INT4 LRQ, multi-base, sub-loop IA3, sub-loop INT4 LRQ
    mode_map = {
        0: "keep",
        1: "trellis_1.5bit",
        2: "loop_ia3",
        3: "trellis_1bit",
        4: "sub_loop_ia3",
        5: "loop_lrq4_r16",
        6: "trellis_1bit",
        7: "sub_loop_lrq4_r16",
        8: "loop_lrq4_r16",
    }
    loop_anchors = {2: 1, 5: 4, 8: 7}
    sub_anchors = {4: ("mlp", 3), 7: ("mlp", 6)}
    sec_anchors = {5: 1, 8: 4}

    teacher = copy.deepcopy(model).eval()
    rep = fold_blocks_hybrid(
        model,
        "layers",
        lambda m: [m(x) for x in xs],
        mode_by_layer=mode_map,
        loop_anchors=loop_anchors,
        subblock_anchors=sub_anchors,
        secondary_anchors=sec_anchors,
        multi_base=True,
        data_driven_align=True,
        quantized_base_rd=True,
        group_size=32,
        trellis_tile_n=64,
        scale_refit_sweeps=1,
    )
    assert isinstance(model.layers[2].mlp.Wo, DiagonalAdaptedLoopLinear)
    assert isinstance(model.layers[4].mlp.Wo, DiagonalAdaptedLoopLinear)
    assert isinstance(model.layers[5].mlp.Wo, QuantizedLowRankLinear) and model.layers[5].mlp.Wo.bits == 4
    assert len(model.layers[5].mlp.Wo.extra_bases) == 1
    assert isinstance(model.layers[7].mlp.Wo, QuantizedLowRankLinear) and model.layers[7].mlp.Wo.bits == 4
    assert rep.avg_bpw > 0.0

    # Composite Hidden-MSE + Logit-KL Polish via `capture_block_hiddens` & `composite_kd_loss`
    teacher_taps = []
    with torch.no_grad():
        for x in xs:
            t_out, t_h = kiri.capture_block_hiddens(teacher, "layers", lambda m, _x=x: m(_x), num_taps=4, detach_cpu=True)
            teacher_taps.append((t_out.detach().cpu(), t_h))

    def _comp_loss(idx: int) -> torch.Tensor:
        x = xs[idx % len(xs)]
        t_lg, t_h = teacher_taps[idx % len(xs)]
        s_lg, s_h = kiri.capture_block_hiddens(model, "layers", lambda m: m(x), num_taps=4, detach_cpu=False)
        return kiri.composite_kd_loss(s_lg, t_lg.to(s_lg.device), s_h, t_h, hidden_weight=0.5)

    v0, v1 = kiri.polish_model(
        model,
        lambda s: _comp_loss(s),
        lambda: sum(float(_comp_loss(i).item()) for i in range(len(xs))) / len(xs),
        steps=16, lr=2e-3, lrq_lr_mult=0.25, grad_accum=1, eval_every=8,
        lrq_learn_weights=True, tag="loop_fold_comp_polish",
    )
    assert math.isfinite(v0) and math.isfinite(v1) and v1 < v0
    with torch.no_grad():
        for x in xs:
            assert torch.isfinite(model(x)).all()


def test_loop_fold_graph_ir_export_and_runtime_parity(tmp_path) -> None:
    """Verify first-class Graph IR export + `kiri_runtime.Session` parity + zero base-weight duplication."""
    import json

    from safetensors import safe_open

    torch.manual_seed(606)
    model = _TinyPeriodicTransformer(n_layers=9, d_model=64, d_ff=128, num_heads=4).eval()
    xs = [torch.randn(1, 6, 64) for _ in range(3)]

    mode_map = {
        0: "keep",
        1: "trellis_1.5bit",
        2: "loop_exact",
        3: "trellis_1bit",
        4: "sub_loop_exact",
        5: "loop_ia3",
        6: "trellis_1bit",
        7: "sub_loop_lrq4_r16",
        8: "loop_lrq_r16",
    }
    loop_anchors = {2: 1, 5: 4, 8: 7}
    sub_anchors = {4: ("mlp", 3), 7: ("mlp", 6)}
    sec_anchors = {5: 1, 8: 4}

    fold_blocks_hybrid(
        model,
        "layers",
        lambda m: [m(x) for x in xs],
        mode_by_layer=mode_map,
        loop_anchors=loop_anchors,
        subblock_anchors=sub_anchors,
        secondary_anchors=sec_anchors,
        multi_base=True,
        data_driven_align=True,
        quantized_base_rd=True,
        vector_beta=True,
        group_size=32,
        trellis_tile_n=64,
        scale_refit_sweeps=1,
    )

    out_dir = tmp_path / "loop_bundle"
    x_ex = torch.randn(1, 6, 64)
    report = kiri.Recipe(model, name="loop-export-test").export(
        out_dir,
        functions=[
            kiri.GraphFn(
                name="main",
                module=model,
                inputs={"x": x_ex},
                outputs=["logits"],
                dynamic={"x": {1: "T"}},
                max_dims={"T": 16},
            )
        ],
        verify=True,
        runtime_device="cpu",
    )

    ver = report["verify"]["main"]
    assert ver["finite"], f"Non-finite Graph IR output: {ver}"
    assert ver["max_abs_err"] < 5e-3, f"Graph IR parity drift too large: {ver}"
    assert ver["rel_l2"] < 5e-3, f"Graph IR rel_l2 too large: {ver}"

    # Verify zero base weight duplication in model.safetensors: every trellis_linear op on follower
    # layers must reference the exact same deduplicated codes_packed key as its base layer!
    graph_doc = json.loads((out_dir / "kiri_graph.json").read_text(encoding="utf-8"))
    ops = graph_doc["functions"]["main"]["ops"]
    trellis_ops = [op for op in ops if op["op"] == "trellis_linear"]
    w4_ops = [op for op in ops if op["op"] == "w4_linear"]
    w8_ops = [op for op in ops if op["op"] == "w8_linear"]
    assert len(w4_ops) >= 2, "Expected packed INT4 w4_linear ops for sub_loop_lrq4_r16"
    assert len(w8_ops) >= 2, "Expected INT8 w8_linear ops for loop_lrq_r16"
    code_keys = [op["weights"].get("codes") or op["weights"]["codes_packed"] for op in trellis_ops]
    assert len(set(code_keys)) < len(code_keys), (
        f"Expected shared base trellis codes_packed keys to be deduplicated across loop followers, "
        f"got {len(set(code_keys))} unique out of {len(code_keys)} ops"
    )

    # Dynamic sequence length runtime parity check (T=10 != trace T=6)
    kr = kiri.kit.import_kiri_runtime()
    x_dyn = torch.randn(1, 10, 64)
    with torch.no_grad():
        y_ref_dyn = model(x_dyn).numpy()
    with kr.Session.load(out_dir, device="cpu") as sess:
        y_rt_dyn = sess.run({"x": x_dyn.numpy()})["logits"]
    max_diff_dyn = float(abs(y_rt_dyn - y_ref_dyn).max())
    assert max_diff_dyn < 5e-3, f"Dynamic T=10 runtime parity failed: max_abs_diff={max_diff_dyn}"

    # Verify safetensors stores each shared trellis codes_packed tensor once
    with safe_open(str(out_dir / "model.safetensors"), framework="pt") as sf:
        st_keys = set(sf.keys())
    for k in set(code_keys):
        assert k in st_keys
