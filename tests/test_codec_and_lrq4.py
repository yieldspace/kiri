"""Tests for variable-rank INT4 LRQ (`kiri/lrq.py`)."""

from __future__ import annotations

import torch
import torch.nn as nn

from kiri.kit import polish_model
from kiri.lrq import LRQConv1d, LRQLinear, fit_lrq_conv1d, fit_lrq_linear
from kiri.seed_vq import SeedVQSpec, quantize_linear_seed_vq
from kiri.solvers import _safe_cholesky


def test_variable_rank_int4_lrq_and_polish():
    torch.manual_seed(11)
    n_out, n_in = 64, 64
    x = torch.randn(256, n_in)
    g = (x.T @ x).double() / x.shape[0]
    g = 0.5 * (g + g.T) + 1e-3 * torch.eye(n_in, dtype=torch.float64)
    L = _safe_cholesky(g)

    # Strong low-rank component so LRQ strictly improves over plain e8_2p0
    u_true = torch.randn(n_out, 8)
    v_true = torch.randn(8, n_in)
    lin = nn.Linear(n_in, n_out, bias=True)
    with torch.no_grad():
        lin.weight.copy_(u_true @ v_true * 0.25 + torch.randn(n_out, n_in) * 0.02)

    spec_e8 = SeedVQSpec(
        mode="e8_2p0", block_dim=8, bits_per_block=16, group_size=64,
        use_fwht=True, fwht_block_size=64, scale_quant="uint8_row",
    )
    plain = quantize_linear_seed_vq(lin, spec_e8, gram=g)
    e_plain = float(((plain(x) - lin(x)) ** 2).mean().item())

    lrq4, _, _ = fit_lrq_linear(
        lin.weight.detach(), g, L, None, spec_e8, rank=8,
        lrq_bits=4, n_alt_iters=2, bias=lin.bias.detach(), group_size=64,
    )
    lrq8, _, _ = fit_lrq_linear(
        lin.weight.detach(), g, L, None, spec_e8, rank=8,
        lrq_bits=8, n_alt_iters=2, bias=lin.bias.detach(), group_size=64,
    )
    assert isinstance(lrq4, LRQLinear) and isinstance(lrq8, LRQLinear)
    e_lrq4 = float(((lrq4(x) - lin(x)) ** 2).mean().item())
    assert e_lrq4 < e_plain
    lrq4_extra = lrq4.physical_bytes() - plain.physical_bytes()
    lrq8_extra = lrq8.physical_bytes() - plain.physical_bytes()
    assert lrq4_extra < lrq8_extra * 0.75

    # Conv1d INT4 LRQ
    conv = nn.Conv1d(n_in, n_out, kernel_size=1, bias=False)
    with torch.no_grad():
        conv.weight.copy_(lin.weight.unsqueeze(-1))
    clmq, _, _ = fit_lrq_conv1d(
        conv.weight.detach(), g, L, None, spec_e8, rank=8,
        in_channels=n_in, out_channels=n_out, lrq_bits=4, n_alt_iters=1, group_size=64,
    )
    assert isinstance(clmq, LRQConv1d)

    # Polish compatibility with frozen base E8 & trainable INT4 LRQ via unified `polish_model`
    teacher = nn.Sequential(lin).eval()
    student = nn.Sequential(lrq4).eval()
    batches = [x[:32], x[32:64]]
    val_x = x[64:96]
    with torch.no_grad():
        val_ref = teacher(val_x)
        t_outs = [teacher(b) for b in batches]
    val_init, best_val = polish_model(
        student,
        step_loss_fn=lambda i: torch.nn.functional.mse_loss(student(batches[i % len(batches)]), t_outs[i % len(batches)]),
        val_loss_fn=lambda: float(torch.nn.functional.mse_loss(student(val_x), val_ref).item()),
        steps=4,
        lr=1e-3,
        grad_accum=1,
        eval_every=2,
        tag="lrq4_test",
    )
    assert best_val <= val_init + 1e-6
