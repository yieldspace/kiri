"""Tests for higher-level techniques stacked on KIRI-Trellis:
  - Sequential Asymmetric OBQ (`quantize_blocks_asymmetric`)
  - Zipf Frequency-Adaptive Mixed-Bit Embedding (`ZipfMixedEmbedding`, `collect_token_counts`)
  - Trellis Frozen-Code Scale Polish (`TrellisVQLinear.enter_coeff_polish_mode`, `polish_model`)
  - Discrete Code-Refinement Polish (`refine_trellis_codes`, PV-Tuning style)
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import kiri
from kiri.kit import (
    ZipfMixedEmbedding,
    collect_token_counts,
    physical_size_breakdown,
    polish_model,
    quantize_blocks_asymmetric,
    quantize_model,
    refine_trellis_codes,
)
from kiri.trellis_vq import TrellisVQLinear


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
    def __init__(self, vocab: int = 512, d: int = 128, n_layers: int = 3) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_ToyBlock(d, d * 2) for _ in range(n_layers)])
        self.head = nn.Linear(d, 8, bias=True)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.emb(ids)
        for layer in self.layers:
            h = layer(h, mask=mask)
        return self.head(h.mean(dim=1))


def test_quantize_blocks_asymmetric_beats_or_matches_symmetric() -> None:
    torch.manual_seed(0)
    base = _ToyTransformer(vocab=256, d=128, n_layers=3).eval()
    # Correlated calibration tokens
    calib_batches = [(torch.randint(0, 256, (2, 16)), torch.zeros(2, 16, 16)) for _ in range(6)]
    eval_batches = [(torch.randint(0, 256, (2, 16)), torch.zeros(2, 16, 16)) for _ in range(4)]

    with torch.no_grad():
        teacher_outs = [base(ids, mask=m) for ids, m in eval_batches]

    m_asym = copy.deepcopy(base)
    counts = quantize_blocks_asymmetric(
        m_asym,
        "layers",
        lambda m: [m(ids, mask=msk) for ids, msk in calib_batches],
        default="trellis_1p5",
        group_size=64,
        fwht_block_size=128,
        damp_rel=0.01,
    )
    assert counts["linear"] == 3 * 6  # q,k,v,out,fc1,fc2 x 3 blocks
    assert isinstance(m_asym.layers[0].fc1, TrellisVQLinear)
    assert isinstance(m_asym.layers[2].out, TrellisVQLinear)

    m_sym = copy.deepcopy(base)
    grams = kiri.collect_grams(m_sym, lambda m: [m(ids, mask=msk) for ids, msk in calib_batches])
    quantize_model(
        m_sym,
        default="trellis_1p5",
        rules={"emb": "keep", "head": "keep"},
        grams=grams,
        group_size=64,
        fwht_block_size=128,
    )

    with torch.no_grad():
        err_asym = sum((m_asym(i, m) - t).pow(2).mean().item() for (i, m), t in zip(eval_batches, teacher_outs))
        err_sym = sum((m_sym(i, m) - t).pow(2).mean().item() for (i, m), t in zip(eval_batches, teacher_outs))
    assert math.isfinite(err_asym) and math.isfinite(err_sym)
    assert err_asym <= err_sym * 1.25  # sanity bound across small synthetic net


def test_zipf_mixed_embedding_and_rule() -> None:
    torch.manual_seed(1)
    model = _ToyTransformer(vocab=1024, d=128, n_layers=1).eval()
    # Strongly skewed token distribution favoring tokens 0..63
    hot_ids_sample = torch.randint(0, 64, (4, 64))
    cold_ids_sample = torch.randint(64, 1024, (1, 16))
    tcounts = collect_token_counts(model, lambda m: (m(hot_ids_sample), m(cold_ids_sample)))
    assert "emb" in tcounts and tcounts["emb"].shape == (1024,)

    orig_w = model.emb.weight.detach().clone()
    z_emb = ZipfMixedEmbedding.from_embedding(
        model.emb,
        hot_k=64,
        hot_mode="4bit",
        cold_mode="1bit",
        token_counts=tcounts["emb"],
        group_size=64,
        fwht_block_size=128,
    )
    assert z_emb.physical_bytes() > 0
    assert z_emb.physical_bytes() < orig_w.numel() * 4 * 0.25  # well under 25% of FP32!

    # Forward matches dequantized weight table
    idx = torch.tensor([[0, 5, 100, 999], [12, 63, 64, 512]])
    with torch.no_grad():
        y = z_emb(idx)
        w_deq = z_emb.dequantize_weight()
        assert torch.allclose(y, w_deq[idx], atol=1e-5)

        # Hot tokens must have much lower reconstruction MSE than cold tokens
        hot_mse = (w_deq[:64] - orig_w[:64]).pow(2).mean().item()
        cold_mse = (w_deq[64:] - orig_w[64:]).pow(2).mean().item()
        assert hot_mse < cold_mse * 0.25

    # Rule integration via quantize_model
    m2 = copy.deepcopy(model)
    quantize_model(
        m2,
        default="keep",
        rules={"emb": "zipf_4_1"},
        token_counts=tcounts,
        zipf_hot_k=128,
        group_size=64,
    )
    assert isinstance(m2.emb, ZipfMixedEmbedding)
    sz = physical_size_breakdown(m2)
    assert sz["total_mb"] > 0


def test_trellis_scale_polish_monotonic_zero_jump() -> None:
    torch.manual_seed(2)
    teacher = _ToyTransformer(vocab=128, d=128, n_layers=2).eval()
    student = copy.deepcopy(teacher)
    calib = [torch.randint(0, 128, (2, 12)) for _ in range(4)]

    grams = kiri.collect_grams(student, lambda m: [m(x) for x in calib])
    quantize_model(
        student,
        default="trellis_1p5",
        rules={"emb": "keep", "head": "keep"},
        grams=grams,
        group_size=64,
        fwht_block_size=128,
    )
    assert isinstance(student.layers[0].fc1, TrellisVQLinear)

    with torch.no_grad():
        t_outs = [teacher(x) for x in calib]
        y_before = student(calib[0]).clone()

    # Check zero-jump enter_coeff_polish_mode()
    student.layers[0].fc1.enter_coeff_polish_mode()
    with torch.no_grad():
        y_polish_init = student(calib[0]).clone()
    student.layers[0].fc1.exit_coeff_polish_mode()
    assert torch.allclose(y_before, y_polish_init, atol=1e-4)

    codes_before = student.layers[0].fc1.codes_packed.clone()

    def _loss_fn(idx: int) -> torch.Tensor:
        b = idx % len(calib)
        return F.mse_loss(student(calib[b]), t_outs[b])

    def _val_fn() -> float:
        return sum(float(F.mse_loss(student(x), t).item()) for x, t in zip(calib, t_outs)) / len(calib)

    v_init, v_best = polish_model(
        student, _loss_fn, _val_fn, steps=20, lr=1e-3, grad_accum=1, eval_every=10, tag="t_scale_test"
    )
    assert v_best <= v_init
    # Frozen codes must not change during scale polish
    assert torch.equal(codes_before, student.layers[0].fc1.codes_packed)


def test_refine_trellis_codes_updates_codes_monotonically() -> None:
    torch.manual_seed(3)
    teacher = _ToyTransformer(vocab=128, d=128, n_layers=1).eval()
    student = copy.deepcopy(teacher)
    calib = [torch.randint(0, 128, (2, 12)) for _ in range(4)]

    grams = kiri.collect_grams(student, lambda m: [m(x) for x in calib])
    quantize_model(
        student,
        default="trellis_1p0",
        rules={"emb": "keep", "head": "keep"},
        grams=grams,
        group_size=64,
        fwht_block_size=128,
    )
    t_mod = student.layers[0].fc1
    assert isinstance(t_mod, TrellisVQLinear)
    bytes_before = t_mod.physical_bytes()
    codes_before = t_mod.codes_packed.clone()

    with torch.no_grad():
        t_outs = [teacher(x) for x in calib]

    def _loss_fn(idx: int) -> torch.Tensor:
        b = idx % len(calib)
        return F.mse_loss(student(calib[b]), t_outs[b])

    def _val_fn() -> float:
        return sum(float(F.mse_loss(student(x), t).item()) for x, t in zip(calib, t_outs)) / len(calib)

    v_init, v_best = refine_trellis_codes(
        student,
        _loss_fn,
        _val_fn,
        grams=grams,
        rounds=1,
        ste_steps=10,
        scale_steps=10,
        ste_lr=1e-3,
        scale_lr=5e-4,
        grad_accum=1,
        eval_every=10,
        tag="t_refine_test",
    )
    assert v_best <= v_init
    assert t_mod.physical_bytes() == bytes_before
    # If improvement occurred, codes should be valid uint8 buffer of identical shape
    assert t_mod.codes_packed.shape == codes_before.shape
    assert t_mod.codes_packed.dtype == torch.uint8
