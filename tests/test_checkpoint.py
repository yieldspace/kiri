"""Tests for standalone zero-teacher checkpoints (kiri/checkpoint.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from kiri.checkpoint import (
    _ARCH_BACKENDS,
    _BUFFER_REBUILD_RULES,
    _apply_rebuild_rules,
    _build_meta_skeleton,
    _cast_float_non_scale,
    _detect_arch_backend,
    _guard_mps_float64,
    inspect_checkpoint,
    load_carved,
    register_arch_backend,
    register_buffer_rebuild_rule,
    save_carved,
)
from kiri.sites import (
    CompactEmbedding,
    CompactLMHead,
    FactorizedConv1d,
    FactorizedLinear,
)

try:
    from kiri.sites import ConstantBranchModule, DeadBranchStub, FactorizedConv2d
except ImportError:
    ConstantBranchModule = None
    DeadBranchStub = None
    FactorizedConv2d = None


class ToyCarvedNet(nn.Module):
    def __init__(self, vocab_size: int = 64, d_model: int = 32) -> None:
        super().__init__()
        self.num_heads = 4
        self.embed = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, d_model, bias=True)
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=1, bias=True)
        self.conv2d = nn.Conv2d(4, 4, kernel_size=1, bias=True)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Tied weight with embed
        self.lm_head.weight = self.embed.weight
        self.register_buffer("small_np", torch.linspace(-1.0, 1.0, d_model), persistent=False)
        if ConstantBranchModule is not None:
            self.cond_branch = nn.Linear(4, d_model)
        if DeadBranchStub is not None:
            self.dead_branch = nn.Linear(4, 4)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(ids)
        h = self.proj(h) + self.small_np
        h = self.conv1d(h.transpose(1, 2)).transpose(1, 2)
        if ConstantBranchModule is not None and isinstance(self.cond_branch, ConstantBranchModule):
            h = h + self.cond_branch(ids)
        return self.lm_head(h)


def _make_carved_toy(seed: int = 42) -> ToyCarvedNet:
    torch.manual_seed(seed)
    m = ToyCarvedNet(vocab_size=64, d_model=32)
    m.num_heads = 2
    m._kiri_meta = {"carved_heads": [0, 2], "note": "test"}

    # Replace proj with FactorizedLinear
    wa = torch.randn(10, 32) * 0.1
    wb = torch.randn(32, 10) * 0.1
    m.proj = FactorizedLinear(wa, wb, bias=torch.randn(32) * 0.01)

    # Replace conv1d with FactorizedConv1d
    m.conv1d = FactorizedConv1d(
        torch.randn(8, 32) * 0.1,
        torch.randn(32, 8) * 0.1,
        bias=torch.randn(32) * 0.01,
    )

    if FactorizedConv2d is not None:
        m.conv2d = FactorizedConv2d(
            torch.randn(2, 4) * 0.1,
            torch.randn(4, 2) * 0.1,
            bias=torch.randn(4) * 0.01,
        )

    # Replace embed + lm_head with tied CompactEmbedding + CompactLMHead
    kept = torch.tensor([0, 1, 2, 5, 7, 11, 13, 17, 19, 23], dtype=torch.long)
    orig_w = m.embed.weight.detach().clone()
    c_emb = CompactEmbedding(orig_w, kept_ids=kept, orig_vocab_size=64, padding_idx=0)
    c_head = CompactLMHead(orig_w, kept_ids=kept, orig_vocab_size=64, expand_output=True, shared_embedding=c_emb)
    m.embed = c_emb
    m.lm_head = c_head

    if ConstantBranchModule is not None:
        m.cond_branch = ConstantBranchModule(torch.randn(1, 1, 32) * 0.05, batch_dim=0)
    if DeadBranchStub is not None:
        m.dead_branch = DeadBranchStub("dead_aux")
    return m.eval()


def test_checkpoint_roundtrip_exact_logits_and_metadata(tmp_path: Path):
    model = _make_carved_toy()
    ids = torch.tensor([[0, 5, 7, 13, 23]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = model(ids)

    ckpt_dir = tmp_path / "toy_ckpt"
    save_carved(
        model,
        ckpt_dir,
        cartridge={"name": "toy_cart", "base_model": "toy"},
        factory_kwargs={"vocab_size": 64, "d_model": 32},
        max_shard_size_bytes=2048,  # force sharding!
    )

    info = inspect_checkpoint(ckpt_dir)
    assert info["format_version"] == "4.0"
    assert info["has_cartridge"] is True
    assert info["num_modules"] >= 4
    assert info["num_non_persistent_buffers"] >= 1
    assert len(info["shards"]) >= 2

    loaded, cart = load_carved(ckpt_dir, device="cpu", model_fn=lambda: ToyCarvedNet(64, 32))
    assert cart == {"name": "toy_cart", "base_model": "toy"}
    loaded.eval()

    # Check zero meta tensors
    for _, p in loaded.named_parameters():
        assert p.device.type != "meta"
    for _, b in loaded.named_buffers():
        assert b.device.type != "meta"

    # Check tied weights share data_ptr()
    assert loaded.lm_head.shared_embedding is loaded.embed
    assert loaded.lm_head.weight.data_ptr() == loaded.embed.weight.data_ptr()

    # Check attr_patches and non-persistent buffer
    assert loaded.num_heads == 2
    assert loaded._kiri_meta == {"carved_heads": [0, 2], "note": "test"}
    assert torch.allclose(loaded.small_np, model.small_np)

    # Check exact forward parity
    with torch.no_grad():
        out_logits = loaded(ids)
    assert torch.allclose(ref_logits, out_logits, atol=1e-5, rtol=1e-5)


def test_checkpoint_quantized_odd_width_roundtrip(tmp_path: Path):
    quant_mod = pytest.importorskip("kiri.quant")
    QuantSpec = quant_mod.QuantSpec
    quantize_linear_module = quant_mod.quantize_linear_module

    class QNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin8 = nn.Linear(37, 19, bias=True)
            self.lin4 = nn.Linear(33, 17, bias=False)
            self.lin16 = nn.Linear(15, 11, bias=True)
            self.fact = FactorizedLinear(torch.randn(9, 35) * 0.1, torch.randn(21, 9) * 0.1, bias=None)

        def forward(self, x8: torch.Tensor, x4: torch.Tensor, x16: torch.Tensor, xf: torch.Tensor):
            return self.lin8(x8), self.lin4(x4), self.lin16(x16), self.fact(xf)

    torch.manual_seed(0)
    m = QNet()
    m.lin8 = quantize_linear_module(m.lin8, QuantSpec(bits=8, group_size=16, symmetric=True))
    m.lin4 = quantize_linear_module(m.lin4, QuantSpec(bits=4, group_size=16, symmetric=False))
    m.lin16 = quantize_linear_module(m.lin16, QuantSpec(bits=16))
    m.fact.proj_a = quantize_linear_module(m.fact.proj_a, QuantSpec(bits=4, group_size=16, symmetric=True))
    m.eval()

    x8 = torch.randn(2, 37)
    x4 = torch.randn(2, 33)
    x16 = torch.randn(2, 15)
    xf = torch.randn(2, 35)
    with torch.no_grad():
        ref8, ref4, ref16, reff = m(x8, x4, x16, xf)

    ckpt_dir = tmp_path / "q_ckpt"
    save_carved(m, ckpt_dir)
    loaded, _ = load_carved(ckpt_dir, device="cpu", model_fn=QNet)
    loaded.eval()

    # Exact packed bit match
    assert torch.equal(loaded.lin8.qweight, m.lin8.qweight)
    assert torch.equal(loaded.lin8.scales, m.lin8.scales)
    assert torch.equal(loaded.lin4.qweight_packed, m.lin4.qweight_packed)
    assert torch.equal(loaded.lin4.scales, m.lin4.scales)
    assert torch.equal(loaded.lin4.zeros, m.lin4.zeros)
    assert torch.equal(loaded.lin16.weight_fp16, m.lin16.weight_fp16)
    assert torch.equal(loaded.fact.proj_a.qweight_packed, m.fact.proj_a.qweight_packed)

    with torch.no_grad():
        o8, o4, o16, of = loaded(x8, x4, x16, xf)
    assert torch.allclose(ref8, o8, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ref4, o4, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ref16, o16, atol=1e-5, rtol=1e-5)
    assert torch.allclose(reff, of, atol=1e-5, rtol=1e-5)


def test_dtype_cast_preserves_scales_and_mps_guard():
    class QuantizedLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("scales", torch.ones(4, 1, dtype=torch.float16))
            self.register_buffer("weight_fp16", torch.ones(4, 4, dtype=torch.float16))
            self.register_buffer("qweight", torch.zeros(4, 4, dtype=torch.int8))
            self.bias = nn.Parameter(torch.zeros(4, dtype=torch.float64))

    class RegularWithScalesName(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 4, dtype=torch.float64))
            # K-8: non-quantized module attribute named `scales` MUST be cast!
            self.scales = nn.Parameter(torch.ones(4, dtype=torch.float64))
            self.register_buffer("coeffs", torch.ones(4, dtype=torch.float64))
            self.q = QuantizedLinear()

    m = RegularWithScalesName()
    _cast_float_non_scale(m, torch.float32)
    assert m.w.dtype == torch.float32
    assert m.scales.dtype == torch.float32
    assert m.coeffs.dtype == torch.float32
    assert m.q.bias.dtype == torch.float32
    assert m.q.scales.dtype == torch.float16
    assert m.q.weight_fp16.dtype == torch.float16
    assert m.q.qweight.dtype == torch.int8

    m2 = RegularWithScalesName()
    _guard_mps_float64(m2)
    assert m2.w.dtype == torch.float32
    assert m2.scales.dtype == torch.float32
    assert m2.coeffs.dtype == torch.float32
    assert m2.q.bias.dtype == torch.float32
    assert m2.q.scales.dtype == torch.float16
    assert m2.q.qweight.dtype == torch.int8


def test_dtype_cast_and_mps_guard_preserve_tied_weights():
    # Audit 7.2: casting or MPS FP64 guarding must NOT break weight tying
    class TiedLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(20, 16, dtype=torch.float64)
            self.lm_head = nn.Linear(16, 20, bias=False, dtype=torch.float64)
            self.lm_head.weight = self.embed.weight

    m = TiedLM()
    assert m.embed.weight is m.lm_head.weight
    _cast_float_non_scale(m, torch.float16)
    assert m.embed.weight is m.lm_head.weight
    assert m.embed.weight.data_ptr() == m.lm_head.weight.data_ptr()
    assert m.embed.weight.dtype == torch.float16
    assert m.lm_head.weight.dtype == torch.float16

    m2 = TiedLM()
    _guard_mps_float64(m2)
    assert m2.embed.weight is m2.lm_head.weight
    assert m2.embed.weight.dtype == torch.float32
    assert m2.lm_head.weight.dtype == torch.float32


def test_checkpoint_transposed_view_not_falsely_tied(tmp_path: Path):
    # Audit K-1: B = A.T shares storage ptr, shape, dtype with A, but differs in stride!
    pytest.importorskip("safetensors")

    class TransposedPair(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            a = torch.tensor([[1.0, 2.0], [5.0, 6.0]])
            self.a = nn.Parameter(a)
            self.b = nn.Parameter(a.T)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.a + x @ self.b

    m = TransposedPair().eval()
    ckpt_dir = tmp_path / "tp_ckpt"
    save_carved(m, ckpt_dir)
    info = inspect_checkpoint(ckpt_dir)
    assert info["num_tied_weights"] == 0

    loaded, _ = load_carved(ckpt_dir, device="cpu", model_fn=TransposedPair)
    assert torch.equal(loaded.a, m.a)
    assert torch.equal(loaded.b, m.b)
    assert not torch.equal(loaded.a, loaded.b)


def test_checkpoint_resave_sharded_to_single_cleans_stale_shards(tmp_path: Path):
    # Audit K-5: re-saving single-file into a previously sharded dir must remove stale index & shards
    pytest.importorskip("safetensors")

    class SmallNet(nn.Module):
        def __init__(self, scale: float = 1.0) -> None:
            super().__init__()
            self.l1 = nn.Linear(32, 32)
            self.l2 = nn.Linear(32, 32)
            with torch.no_grad():
                self.l1.weight.fill_(scale)
                self.l2.weight.fill_(scale)

    ckpt_dir = tmp_path / "resave_ckpt"
    m1 = SmallNet(1.0)
    save_carved(m1, ckpt_dir, max_shard_size_bytes=2048)
    assert (ckpt_dir / "model.safetensors.index.json").exists()
    assert len(list(ckpt_dir.glob("model-*.safetensors"))) >= 2

    m2 = SmallNet(3.0)
    save_carved(m2, ckpt_dir, max_shard_size_bytes=None)
    assert not (ckpt_dir / "model.safetensors.index.json").exists()
    assert list(ckpt_dir.glob("model-*.safetensors")) == []
    assert (ckpt_dir / "model.safetensors").exists()

    loaded, _ = load_carved(ckpt_dir, device="cpu", model_fn=SmallNet)
    assert torch.allclose(loaded.l1.weight, torch.full_like(loaded.l1.weight, 3.0))


def test_checkpoint_tied_weights_load_with_dtype(tmp_path: Path):
    # Audit 7.2: end-to-end load_carved(..., dtype=torch.float16) preserves tied weights
    pytest.importorskip("safetensors")

    class TiedToy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(20, 16)
            self.lm_head = nn.Linear(16, 20, bias=False)
            self.lm_head.weight = self.embed.weight

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.embed(ids))

    m = TiedToy().eval()
    ckpt_dir = tmp_path / "tied_ckpt"
    save_carved(m, ckpt_dir)
    loaded, _ = load_carved(ckpt_dir, device="cpu", dtype=torch.float16, model_fn=TiedToy)
    assert loaded.embed.weight is loaded.lm_head.weight
    assert loaded.embed.weight.data_ptr() == loaded.lm_head.weight.data_ptr()
    assert loaded.embed.weight.dtype == torch.float16
    assert loaded.lm_head.weight.dtype == torch.float16
    out = loaded(torch.tensor([[1, 2, 3]], dtype=torch.long))
    assert out.dtype == torch.float16


def test_custom_arch_backend_and_rebuild_rule_registry(tmp_path: Path):
    class _ToyPosCache(nn.Module):
        def __init__(self, width: int = 8) -> None:
            super().__init__()
            self.width = width
            self.register_buffer("ramp", self._build_ramp(width), persistent=False)

        @staticmethod
        def _build_ramp(width: int) -> torch.Tensor:
            return torch.arange(width, dtype=torch.float32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.ramp

    class _ToyRegistryNet(nn.Module):
        def __init__(self, width: int = 8) -> None:
            super().__init__()
            self.width = width
            self.proj = nn.Linear(width, width)
            self.pos = _ToyPosCache(width)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.pos(self.proj(x))

    backend_name = "_test_toy_backend"
    rule_name = "_test_toy.ramp"
    saved_backends = dict(_ARCH_BACKENDS)
    saved_rules = dict(_BUFFER_REBUILD_RULES)

    try:
        # Built-in haas backend & rel_pos_pe rebuild rule are registered at module init
        assert "haas" in _ARCH_BACKENDS
        assert "haas.rel_pos_pe" in _BUFFER_REBUILD_RULES

        register_arch_backend(
            backend_name,
            detector=lambda m: isinstance(m, _ToyRegistryNet),
            factory=lambda kwargs: _ToyRegistryNet(**kwargs),
        )
        register_buffer_rebuild_rule(
            rule_name,
            detector=lambda path, mod, buf_name, buf: (
                {"rule": rule_name, "path": path, "width": int(mod.width)}
                if isinstance(mod, _ToyPosCache) and buf_name == "ramp"
                else None
            ),
            rebuilder=lambda mod, rule: mod.register_buffer(
                "ramp", mod._build_ramp(int(rule["width"])), persistent=False
            ),
        )

        # Verify detection and meta-skeleton factory dispatch even without safetensors
        model = _ToyRegistryNet(width=6).eval()
        assert _detect_arch_backend(model, "auto") == backend_name
        skeleton = _build_meta_skeleton(
            tmp_path,
            {"arch_backend": backend_name, "factory_kwargs": {"width": 6}},
            model_fn=None,
        )
        assert isinstance(skeleton, _ToyRegistryNet)
        assert skeleton.width == 6
        assert skeleton.proj.weight.is_meta

        # Verify rebuild rule re-creates missing/stale non-persistent buffer
        skeleton.pos.register_buffer("ramp", torch.zeros(1), persistent=False)
        _apply_rebuild_rules(skeleton, [{"rule": rule_name, "path": "pos", "width": 6}])
        assert torch.equal(skeleton.pos.ramp, torch.arange(6, dtype=torch.float32))

        # Full save/load round-trip when safetensors is available
        pytest.importorskip("safetensors")
        ckpt_dir = tmp_path / "toy_reg_ckpt"
        save_carved(model, ckpt_dir, factory_kwargs={"width": 6})
        info = inspect_checkpoint(ckpt_dir)
        assert info["arch_backend"] == backend_name
        assert info["num_rebuild_rules"] == 1
        assert info["num_non_persistent_buffers"] == 0

        loaded, _ = load_carved(ckpt_dir, device="cpu")
        assert isinstance(loaded, _ToyRegistryNet)
        x = torch.randn(2, 6)
        with torch.no_grad():
            assert torch.allclose(model(x), loaded(x), atol=1e-5, rtol=1e-5)
    finally:
        _ARCH_BACKENDS.clear()
        _ARCH_BACKENDS.update(saved_backends)
        _BUFFER_REBUILD_RULES.clear()
        _BUFFER_REBUILD_RULES.update(saved_rules)
