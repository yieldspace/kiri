"""Tests for KIRI v5.1 lossless entropy codec (`kiri/codec.py`) & variable-rank INT4 LRQ."""

from __future__ import annotations

import lzma
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from kiri.checkpoint import inspect_checkpoint, load_carved, save_carved
from kiri.codec import (
    byte_shuffle_decode,
    byte_shuffle_encode,
    e8_shell_rank_decode,
    e8_shell_rank_encode,
    int4_nibble_decode,
    int4_nibble_encode,
    int8_zigzag_decode,
    int8_zigzag_encode,
    load_compressed_state_dict,
    save_compressed_state_dict,
)
from kiri.runtime import BlockContract, ResidualBypassBlock
from kiri.lrq import LRQConv1d, LRQLinear, fit_lrq_conv1d, fit_lrq_linear
from kiri.polish import polish_carved_model
from kiri.quant import QuantSpec, QuantizedEmbedding, QuantizedLinear, quantize_groupwise_rtn
from kiri.seed_vq import (
    SEED_VQ_PRESETS,
    SeedVQConv1d,
    SeedVQLinear,
    SeedVQSpec,
    _E8_MODE_TO_K,
    encode_seed_vq_block_obq,
    pack_block_codes,
    quantize_linear_seed_vq,
)
from kiri.sites import NeuronSite, SubspaceSite
from kiri.solvers import _safe_cholesky


@pytest.mark.parametrize("mode", ["e8_1p5", "e8_2p0", "e8_2p5", "e8_3p0"])
@pytest.mark.parametrize("n_blocks", [8, 9])  # includes odd n_blocks (trailing padding bits!)
def test_e8_shell_rank_bijection_exact(mode: str, n_blocks: int):
    torch.manual_seed(42)
    k = _E8_MODE_TO_K[mode]
    bpb = 4 * k
    max_code = (1 << bpb) - 1
    codes = torch.randint(0, max_code + 1, (16, n_blocks), dtype=torch.int64)
    # Force origin code 0 and boundary code max_code
    codes[0, 0] = 0
    codes[-1, -1] = max_code
    packed = pack_block_codes(codes, bpb)

    payload, meta = e8_shell_rank_encode(packed, k=k, n_blocks=n_blocks)
    restored = e8_shell_rank_decode(payload, tuple(packed.shape), meta)
    assert torch.equal(packed, restored)


def test_e8_shell_rank_beats_raw_and_naive_lzma():
    torch.manual_seed(123)
    w = torch.randn(128, 256, dtype=torch.float32) * 0.05
    spec = SeedVQSpec(
        mode="e8_2p0", block_dim=8, bits_per_block=16, group_size=128,
        use_fwht=True, fwht_block_size=128, scale_quant="uint8_row",
    )
    g = torch.eye(256, dtype=torch.float64)
    L = torch.eye(256, dtype=torch.float64)
    res = encode_seed_vq_block_obq(w, spec, L_gram=L, gram_raw=g)
    raw_bytes = res.codes.numpy().tobytes()
    naive_lzma = lzma.compress(raw_bytes, format=lzma.FORMAT_XZ, preset=6)

    pre, meta = e8_shell_rank_encode(res.codes, k=4, n_blocks=32)
    shell_lzma = lzma.compress(pre, format=lzma.FORMAT_XZ, preset=6)
    rec = e8_shell_rank_decode(pre, tuple(res.codes.shape), meta)

    assert torch.equal(rec, res.codes)
    assert len(shell_lzma) < len(raw_bytes)
    assert len(shell_lzma) < len(naive_lzma), (
        f"Expected shell-rank+lzma ({len(shell_lzma)}) < naive lzma ({len(naive_lzma)})"
    )


def test_transforms_exact_and_no_bloat_guard(tmp_path: Path):
    torch.manual_seed(7)
    # int4_nibble
    p4 = torch.randint(0, 256, (32, 64), dtype=torch.uint8)
    assert torch.equal(p4, int4_nibble_decode(int4_nibble_encode(p4), tuple(p4.shape)))

    # int8_zigzag
    p8 = torch.randint(-128, 128, (32, 64), dtype=torch.int8)
    assert torch.equal(p8, int8_zigzag_decode(int8_zigzag_encode(p8), tuple(p8.shape)))

    # byte_shuffle across fp16, bf16, fp32
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        t = torch.randn(17, 23, dtype=dt)
        enc, it_sz = byte_shuffle_encode(t)
        dec = byte_shuffle_decode(enc, dt, tuple(t.shape), it_sz)
        assert torch.equal(t.view(torch.uint8), dec.view(torch.uint8))

    # 0-D scalar int64 (e.g. BatchNorm1d.num_batches_tracked)
    s0 = torch.tensor(42, dtype=torch.int64)
    arch0 = tmp_path / "scalar0.kiri.bin"
    save_compressed_state_dict({"n": s0}, arch0, codec="lzma", preset=6)
    loaded0 = load_compressed_state_dict(arch0)
    assert loaded0["n"].shape == () and loaded0["n"].dtype == torch.int64 and int(loaded0["n"].item()) == 42

    # No-bloat guard on incompressible random bytes
    rand_u8 = torch.randint(0, 256, (1024,), dtype=torch.uint8)
    arch = tmp_path / "rand.kiri.bin"
    stats = save_compressed_state_dict({"r": rand_u8}, arch, codec="lzma", preset=6)
    assert stats["compressed_bytes"] <= stats["raw_bytes"]
    assert stats["by_transform"].get("raw", {}).get("count", 0) == 1
    loaded = load_compressed_state_dict(arch)
    assert torch.equal(loaded["r"], rand_u8)


class _MixedCodecModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(64, 32)
        self.layers = nn.ModuleList([
            nn.Linear(32, 32),
            nn.Linear(32, 32),
            nn.Linear(32, 32),
        ])
        self.conv = nn.Conv1d(32, 32, kernel_size=1)
        self.q4 = nn.Linear(32, 32)
        self.q8 = nn.Linear(32, 32)
        self.lrq_lin = nn.Linear(32, 32)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx).float()
        for blk in self.layers:
            x = blk(x).float()
        x = self.conv(x.transpose(1, 2)).transpose(1, 2).float()
        x = self.q4(x).float() + self.q8(x).float() + self.lrq_lin(x).float()
        return x


@pytest.mark.parametrize("codec", ["lzma", "zlib"])
def test_checkpoint_compressed_roundtrip_bit_exact(tmp_path: Path, codec: str):
    torch.manual_seed(99)
    m = _MixedCodecModel().eval()
    m.emb = QuantizedEmbedding.from_embedding(m.emb)
    spec_e8 = SeedVQSpec(
        mode="e8_2p0", block_dim=8, bits_per_block=16, group_size=32,
        use_fwht=True, fwht_block_size=32, scale_quant="uint8_row",
    )
    g32 = torch.eye(32, dtype=torch.float64)
    l32 = torch.eye(32, dtype=torch.float64)
    m.layers[0] = quantize_linear_seed_vq(m.layers[0], spec_e8, gram=g32)
    m.layers[1] = ResidualBypassBlock(mode="identity", dim=32, contract=BlockContract())
    # Compact layers [0, 2] to test compacted_module_lists + compressed archive together!
    m.layers = nn.ModuleList([m.layers[0], m.layers[2]])
    m._kiri_compacted_lists = {"layers": {"orig_len": 3, "kept_indices": [0, 2]}}
    conv_res = encode_seed_vq_block_obq(m.conv.weight.detach().squeeze(-1), spec_e8, L_gram=l32, gram_raw=g32)
    m.conv = SeedVQConv1d.from_encode_result(
        conv_res, 32, 32, spec_e8, kernel_size=1,
        stride=1, padding=0, dilation=1, groups=1, bias=m.conv.bias.detach(),
    )

    spec_q4 = QuantSpec(bits=4, group_size=32, symmetric=True)
    spec_q8 = QuantSpec(bits=8, group_size=32, symmetric=True)
    q4_res = quantize_groupwise_rtn(m.q4.weight.detach(), spec_q4)
    m.q4 = QuantizedLinear.from_obq_result(q4_res, spec_q4, bias=m.q4.bias.detach())
    q8_res = quantize_groupwise_rtn(m.q8.weight.detach(), spec_q8)
    m.q8 = QuantizedLinear.from_obq_result(q8_res, spec_q8, bias=m.q8.bias.detach())

    lrq_m, _, _ = fit_lrq_linear(
        m.lrq_lin.weight.detach(), g32, l32, None, spec_e8, rank=8,
        lrq_bits=4, n_alt_iters=1, bias=m.lrq_lin.bias.detach(), group_size=32,
    )
    m.lrq_lin = lrq_m

    idx = torch.randint(0, 64, (2, 6))
    with torch.no_grad():
        y_ref = m(idx)

    raw_dir = tmp_path / "raw"
    comp_dir = tmp_path / f"comp_{codec}"
    save_carved(m, raw_dir, compress="none")
    save_carved(m, comp_dir, compress=codec, compress_preset=6)

    info = inspect_checkpoint(comp_dir)
    assert info["compressed_archive"] == "model.kiri.bin"
    # Tiny 32x32 toy model has fixed JSON header overhead, so check payload ratio < 1.0
    import json
    struct_j = json.loads((comp_dir / "kiri_structure.json").read_text(encoding="utf-8"))
    assert struct_j["compression_stats"]["payload_ratio"] < 1.0

    loaded, _ = load_carved(comp_dir, model_fn=_MixedCodecModel)
    loaded.eval()
    assert len(loaded.layers) == 2
    assert isinstance(loaded.lrq_lin, LRQLinear)
    assert isinstance(loaded.conv, SeedVQConv1d)
    assert isinstance(loaded.emb, QuantizedEmbedding)
    with torch.no_grad():
        y_got = loaded(idx)
    assert torch.equal(y_ref, y_got)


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

    # Polish compatibility with frozen base W4/W8 & trainable INT4 LRQ
    teacher = nn.Sequential(lin).eval()
    student = nn.Sequential(lrq4).eval()
    batches = [x[:32], x[32:64]]
    info = polish_carved_model(
        student, teacher, batches, lambda m, b: m(b),
        val_batches=[x[64:96]],
        kl_weight=0.0, hidden_weight=1.0,
        hidden_taps_fn=lambda m, b: ([m(b)], None),
        max_steps=4, lr=1e-3, qat_ste=True, qat_learn_weights=False, lrq_learn_weights=True,
        eval_every=2, patience_evals=3,
    )
    assert "step0_val_loss" in info
