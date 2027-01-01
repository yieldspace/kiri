"""Unit tests for sensitivity-driven mixed-rate allocation (`kiri.rate_alloc`)."""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import kiri
from kiri.kit import ZipfMixedEmbedding, quantize_model
from kiri.rate_alloc import (
    allocate_trellis_rates,
    collect_output_fisher,
    linear_mode_bytes,
)
from kiri.trellis_vq import TrellisVQLinear


def _module_buffer_and_bias_bytes(mod: nn.Module) -> int:
    total = 0
    for t in list(mod.parameters(recurse=False)) + list(mod.buffers(recurse=False)):
        total += int(t.numel()) * int(t.element_size())
    return total


class _ToyBlock(nn.Module):
    def __init__(self, d: int = 128, mlp_d: int = 256) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=True)
        self.norm2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, mlp_d, bias=True)
        self.fc2 = nn.Linear(mlp_d, d, bias=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = self.q(h), self.k(h), self.v(h)
        attn = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(q.shape[-1]))
        if mask is not None:
            attn = attn + mask
        ctx = torch.matmul(torch.softmax(attn, dim=-1), v)
        x = x + self.out(ctx)
        h2 = self.norm2(x)
        return x + self.fc2(F.gelu(self.fc1(h2)))


class _ToyTransformer(nn.Module):
    def __init__(self, vocab: int = 256, d: int = 128, n_layers: int = 3) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_ToyBlock(d, d * 2) for _ in range(n_layers)])
        self.head = nn.Linear(d, 8, bias=True)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.emb(ids)
        for layer in self.layers:
            h = layer(h, mask=mask)
        return self.head(h.mean(dim=1))


class _HeterogeneousResNet(nn.Module):
    """6-layer residual MLP where 2 branches have 10x larger contribution to logits."""

    def __init__(self, d: int = 128, n_classes: int = 8) -> None:
        super().__init__()
        self.gains = [10.0, 0.25, 0.25, 10.0, 0.25, 0.25]
        self.blocks = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in self.gains])
        self.head = nn.Linear(d, n_classes, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for g, blk in zip(self.gains, self.blocks):
            h = h + g * F.gelu(blk(x))
        return self.head(h)


def test_collect_output_fisher_matches_finite_diff_kl() -> None:
    torch.manual_seed(0)
    model = _HeterogeneousResNet(d=64, n_classes=6).eval()
    # Mark one parameter requires_grad=False to verify exact restoration
    model.head.bias.requires_grad_(False)
    orig_req = {n: p.requires_grad for n, p in model.named_parameters()}

    xs = [torch.randn(8, 64) for _ in range(4)]
    grams = kiri.collect_grams(model, lambda m: [m(x) for x in xs])
    fisher = collect_output_fisher(
        model,
        lambda m: (m(x) for x in xs),
        mode="kl_gn",
        num_probes=32,
        seed=0,
    )

    # Verify parameter state & grads completely untouched
    for n, p in model.named_parameters():
        assert p.requires_grad == orig_req[n]
        assert p.grad is None

    with torch.no_grad():
        ref_probs = [torch.softmax(model(x), dim=-1).clamp_min(1e-8) for x in xs]

    pred_kls = {}
    actual_kls = {}
    eps = 0.02
    for idx in range(len(model.blocks)):
        name = f"blocks.{idx}"
        w_orig = model.blocks[idx].weight.detach().clone()
        dw = torch.randn_like(w_orig) * eps
        g_mat = grams[name].double()
        s_vec = fisher[name].double()
        row_e = ((dw.double() @ g_mat) * dw.double()).sum(dim=1)
        pred_kl = 0.5 * float((s_vec * row_e).sum().item())

        with torch.no_grad():
            model.blocks[idx].weight.copy_(w_orig + dw)
            kl_sum = 0.0
            for x, rp in zip(xs, ref_probs):
                lp = F.log_softmax(model(x), dim=-1)
                kl_sum += float(F.kl_div(lp, rp, reduction="batchmean").item())
            model.blocks[idx].weight.copy_(w_orig)
        actual_kl = kl_sum / len(xs)
        pred_kls[name] = pred_kl
        actual_kls[name] = actual_kl

    # High-gain layers (0, 3) must dominate both predicted and actual KL
    for hi in ("blocks.0", "blocks.3"):
        for lo in ("blocks.1", "blocks.2", "blocks.4", "blocks.5"):
            assert pred_kls[hi] > pred_kls[lo] * 20.0
            assert actual_kls[hi] > actual_kls[lo] * 20.0
        ratio = pred_kls[hi] / max(actual_kls[hi], 1e-12)
        assert 0.35 < ratio < 2.5, f"{hi}: pred={pred_kls[hi]:.5f} actual={actual_kls[hi]:.5f}"


def test_allocate_trellis_rates_exact_byte_budget_and_physical_parity() -> None:
    torch.manual_seed(1)
    model = _ToyTransformer(vocab=256, d=128, n_layers=3).eval()
    calib = [(torch.randint(0, 256, (2, 12)), torch.zeros(2, 12, 12)) for _ in range(3)]
    grams = kiri.collect_grams(model, lambda m: [m(i, mask=msk) for i, msk in calib])
    fisher = collect_output_fisher(
        model,
        lambda m: (m(i, mask=msk) for i, msk in calib),
        mode="kl_gn",
        num_probes=4,
        seed=0,
    )

    fixed = {"emb": "keep", "head": "keep"}
    report = allocate_trellis_rates(
        model,
        budget_like_mode="1.5bit",
        candidates=("1bit", "1.5bit", "2bit", "2.5bit"),
        grams=grams,
        output_fisher=fisher,
        fixed_rules=fixed,
        group_size=64,
        fwht_block_size=128,
        scale_quant="uint8_row",
        trellis_L=12,
        trellis_codebook="ih4",
        trellis_tile_n=256,
    )

    assert report.feasible is True
    assert report.total_bytes <= report.budget_bytes
    assert "emb" not in report.rules
    assert "head" not in report.rules
    assert len(report.rules) == 3 * 6

    m_q = copy.deepcopy(model)
    quantize_model(
        m_q,
        default="keep",
        rules={**fixed, **report.rules},
        grams=grams,
        group_size=64,
        fwht_block_size=128,
        scale_quant="uint8_row",
        trellis_L=12,
        trellis_codebook="ih4",
        trellis_tile_n=256,
    )

    actual_bytes = 0
    for path in report.rules:
        parts = path.split(".")
        mod = m_q
        for pt in parts:
            mod = getattr(mod, pt)
        assert isinstance(mod, TrellisVQLinear)
        b_mod = mod.physical_bytes()
        assert b_mod == report.bytes_by_layer[path], f"Byte mismatch at {path}: {b_mod} != {report.bytes_by_layer[path]}"
        actual_bytes += b_mod

    assert actual_bytes == report.total_bytes

    # Also verify exact byte parity for 4bit, 8bit, e8-1.5bit
    for mode in ("4bit", "8bit", "e8-1.5bit"):
        lin = nn.Linear(128, 96, bias=True)
        mm = nn.Sequential(lin)
        quantize_model(mm, default=mode, group_size=64, fwht_block_size=128, scale_quant="uint8_row")
        pred_b = linear_mode_bytes(96, 128, mode, has_bias=True, group_size=64, fwht_block_size=128, scale_quant="uint8_row")
        got_b = _module_buffer_and_bias_bytes(mm[0])
        assert pred_b == got_b, f"Mode {mode} byte mismatch: pred={pred_b} got={got_b}"


def test_mixed_rate_prioritizes_sensitive_layers_and_beats_uniform_iso_bytes() -> None:
    torch.manual_seed(7)
    model = _HeterogeneousResNet(d=128, n_classes=8).eval()
    calib_x = [torch.randn(8, 128) for _ in range(6)]
    eval_x = [torch.randn(16, 128) for _ in range(6)]

    grams = kiri.collect_grams(model, lambda m: [m(x) for x in calib_x])
    fisher = collect_output_fisher(
        model,
        lambda m: (m(x) for x in calib_x),
        mode="kl_gn",
        num_probes=8,
        seed=0,
    )

    fixed = {"head": "keep"}
    report = allocate_trellis_rates(
        model,
        budget_like_mode="1.5bit",
        candidates=("1bit", "1.5bit", "2bit", "2.5bit"),
        grams=grams,
        output_fisher=fisher,
        fixed_rules=fixed,
        group_size=64,
        fwht_block_size=128,
    )

    rank = {"1bit": 0, "1.5bit": 1, "2bit": 2, "2.5bit": 3}
    hi_rates = [rank[report.rules["blocks.0"]], rank[report.rules["blocks.3"]]]
    lo_rates = [rank[report.rules[f"blocks.{i}"]] for i in (1, 2, 4, 5)]
    assert min(hi_rates) > max(lo_rates), f"Expected high-sensitivity layers > low: {report.rules}"
    assert report.total_bytes <= report.budget_bytes
    assert report.predicted_distortion_ratio is not None and report.predicted_distortion_ratio < 0.7

    m_uni = copy.deepcopy(model)
    quantize_model(
        m_uni, default="1.5bit", rules=fixed, grams=grams, group_size=64, fwht_block_size=128
    )
    m_mix = copy.deepcopy(model)
    quantize_model(
        m_mix, default="keep", rules={**fixed, **report.rules}, grams=grams, group_size=64, fwht_block_size=128
    )

    uni_bytes = sum(m_uni.blocks[i].physical_bytes() for i in range(6))
    mix_bytes = sum(m_mix.blocks[i].physical_bytes() for i in range(6))
    assert mix_bytes <= uni_bytes

    def _mean_kl(cand: nn.Module) -> float:
        tot = 0.0
        with torch.no_grad():
            for x in eval_x:
                rp = torch.softmax(model(x), dim=-1).clamp_min(1e-8)
                lp = F.log_softmax(cand(x), dim=-1)
                tot += float(F.kl_div(lp, rp, reduction="batchmean").item())
        return tot / len(eval_x)

    kl_uni = _mean_kl(m_uni)
    kl_mix = _mean_kl(m_mix)
    assert kl_mix < kl_uni, f"Expected mixed-rate KL ({kl_mix:.5f}) < uniform KL ({kl_uni:.5f})"


def test_empirical_distortion_mode() -> None:
    torch.manual_seed(3)
    model = _HeterogeneousResNet(d=128, n_classes=4).eval()
    xs = [torch.randn(6, 128) for _ in range(3)]
    grams = kiri.collect_grams(model, lambda m: [m(x) for x in xs])
    fisher = collect_output_fisher(model, lambda m: (m(x) for x in xs), mode="kl_gn", num_probes=4, seed=1)

    report = allocate_trellis_rates(
        model,
        budget_like_mode="1.5bit",
        candidates=("1bit", "1.5bit", "2bit"),
        grams=grams,
        output_fisher=fisher,
        fixed_rules={"head": "keep"},
        distortion_mode="empirical",
        group_size=64,
        fwht_block_size=128,
    )
    assert report.feasible is True
    assert report.total_bytes <= report.budget_bytes
    assert report.uniform_baseline_distortion is not None
    assert report.predicted_total_distortion <= report.uniform_baseline_distortion * (1.0 + 1e-9)


def test_recipe_quantize_mixed_rate_with_asymmetric_blocks_and_zipf() -> None:
    torch.manual_seed(5)
    model = _ToyTransformer(vocab=256, d=128, n_layers=3).eval()
    calib = [(torch.randint(0, 256, (2, 12)), torch.zeros(2, 12, 12)) for _ in range(4)]

    recipe = kiri.Recipe(model, name="toy-mixed").quantize(
        default="1.5bit",
        rules={"emb": "zipf_4_1", "head": "keep"},
        calibrate=lambda m: [m(i, mask=msk) for i, msk in calib],
        fisher_fn=lambda m: (m(i, mask=msk) for i, msk in calib),
        budget_like_mode="1.5bit",
        rate_candidates=("1bit", "1.5bit", "2bit", "2.5bit"),
        asymmetric_blocks="layers",
        zipf_hot_k=64,
        group_size=64,
        fwht_block_size=128,
    )

    assert isinstance(model.emb, ZipfMixedEmbedding)
    assert isinstance(model.head, nn.Linear)
    modes = set()
    for blk in model.layers:
        for mod in blk.modules():
            if isinstance(mod, TrellisVQLinear):
                modes.add(mod.spec.mode)
    assert len(modes) >= 2, f"Expected mixed trellis modes, got {modes}"
    assert "allocation" in recipe.history[-1]
    alloc_meta = recipe.history[-1]["allocation"]
    assert alloc_meta["total_bytes"] <= alloc_meta["budget_bytes"]

    with torch.no_grad():
        out = model(calib[0][0], mask=calib[0][1])
    assert torch.isfinite(out).all()


def test_explicit_e8_and_rejected_legacy_aliases() -> None:
    from kiri.kit import SeedVQEmbedding
    from kiri.seed_vq import SeedVQLinear

    torch.manual_seed(9)
    base_lin = nn.Linear(128, 64, bias=True).eval()

    m_t = nn.Sequential(copy.deepcopy(base_lin))
    quantize_model(m_t, default="1.5bit", group_size=64, fwht_block_size=128)
    assert isinstance(m_t[0], TrellisVQLinear)
    assert m_t[0].spec.mode == "1.5bit"
    assert m_t[0].spec.k_bits == 3

    m_e8 = nn.Sequential(copy.deepcopy(base_lin))
    quantize_model(m_e8, default="e8-1.5bit", group_size=64, fwht_block_size=128)
    assert isinstance(m_e8[0], SeedVQLinear)
    assert m_e8[0].spec.mode == "e8_1p5"
    assert linear_mode_bytes(64, 128, "e8-1.5bit", has_bias=True, group_size=64, fwht_block_size=128) == (
        sum(int(t.numel()) * int(t.element_size()) for t in list(m_e8[0].parameters(recurse=False)) + list(m_e8[0].buffers(recurse=False)))
    )

    for bad in ("trellis_1p5", "trellis-1.5bit", "t1.5bit", "e8_1p5"):
        with pytest.raises((ValueError, KeyError)):
            quantize_model(nn.Sequential(copy.deepcopy(base_lin)), default=bad, group_size=64, fwht_block_size=128)
        with pytest.raises(ValueError):
            linear_mode_bytes(64, 128, bad, has_bias=True, group_size=64, fwht_block_size=128)

    # Embeddings with "1.5bit" remain backed by SeedVQEmbedding
    emb_m = nn.Sequential(nn.Embedding(64, 128))
    quantize_model(emb_m, default="1.5bit", group_size=64, fwht_block_size=128)
    assert isinstance(emb_m[0], SeedVQEmbedding)
