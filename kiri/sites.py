"""Typed Circuit Site Abstraction for universal Zero-SGD carving.

Every sliceable or factorizable component in any neural network maps onto
one of 5 unified site types:
  - NeuronSite:   y = W2 @ phi(W1 @ x)  or gated  y = W2 @ (phi(Wg @ x) * (Wu @ x))
  - SubspaceSite: y = W @ x + b  (Linear / pointwise Conv1d / Conv2d)
  - HeadSite:     Multi-head attention (MHA / GQA / Cross-Attn / KDA linear attn)
  - VocabSite:    Embedding + output LM head / classifier (tied or untied)
  - BranchSite:   Optional conditioning sub-network (FiLM speaker enc, mode tags)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from kiri_runtime.layers.structural import (
    CompactEmbedding,
    CompactLMHead,
    ConstantBranchModule,
    DeadBranchStub,
    FactorizedConv1d,
    FactorizedConv2d,
    FactorizedLinear,
    VocabRemapWrapper,
    get_module_by_path,
    get_parent_and_attr,
    set_module_by_path,
)


@dataclass
class CircuitSite:
    """Base typed circuit site descriptor."""

    name: str
    stage: int = 0
    kind: str = "generic"
    group: str = "default"
    min_keep_ratio: float = 0.05
    carvable: bool = True
    metadata: dict = field(default_factory=dict)

    def original_params(self) -> int:
        raise NotImplementedError


def _conv_kernel_elems(mod: Optional[nn.Module]) -> int:
    if mod is None or not hasattr(mod, "kernel_size"):
        return 1
    ks = mod.kernel_size
    if isinstance(ks, (tuple, list)):
        out = 1
        for d in ks:
            out *= int(d)
        return out
    return int(ks)


@dataclass
class DiagonalOpSpec:
    """Coupled diagonal/channel-wise op sitting inside a NeuronSite's internal equivalence class."""

    path: str
    kind: str  # "dwconv1d" | "dwconv2d" | "bn" | "in" | "gn_diag" | "prelu" | "channel_param" | "other"
    module: Optional[nn.Module] = None
    param_name: Optional[str] = None

    def params_for_k(self, k: int) -> int:
        if self.kind in ("dwconv1d", "dwconv2d"):
            ke = _conv_kernel_elems(self.module)
            p = k * ke
            if self.module is not None and getattr(self.module, "bias", None) is not None:
                p += k
            return p
        if self.kind in ("bn", "in", "gn_diag"):
            if self.module is not None and getattr(self.module, "affine", False):
                return 2 * k
            return 0
        if self.kind == "prelu":
            if self.module is not None and hasattr(self.module, "weight") and int(self.module.weight.numel()) > 1:
                return k
            return 0
        if self.kind == "channel_param":
            return k
        return 0


@dataclass
class NeuronSite(CircuitSite):
    """Axis-aligned nonlinear two-layer block (MLP / SwiGLU / GLU / Macaron-FFN / ConvNeXt).

    Supports:
      - standard:    down(act(up(x)))
      - gated:       down(act(gate(x)) * up(x))
      - fused_gate:  down(glu/chunk2(up(x))) where up outputs 2*num_units
      - conv1d/2d:   down_conv(act(... coupled diagonal ops ... (up_conv(x))))
    """

    kind: str = "neuron"
    up_module: nn.Module = None  # type: ignore[assignment]
    down_module: nn.Module = None  # type: ignore[assignment]
    gate_module: Optional[nn.Module] = None
    up_path: str = ""
    down_path: str = ""
    gate_path: Optional[str] = None
    is_conv1d: bool = False
    is_conv2d: bool = False
    output_scale: float = 1.0  # e.g. 0.5 for Macaron-FFN!
    min_units: int = 8
    fused_gate_mode: Optional[str] = None
    coupled_ops: List[DiagonalOpSpec] = field(default_factory=list)
    residual_scale_param_path: Optional[str] = None
    can_use_block_residual: bool = True

    @property
    def down_kernel_elems(self) -> int:
        if not self.is_conv1d and not self.is_conv2d:
            return 1
        return _conv_kernel_elems(self.down_module)

    @property
    def num_units(self) -> int:
        if self.is_conv1d or self.is_conv2d:
            return int(self.down_module.in_channels)
        return int(self.down_module.in_features)

    @property
    def in_dim(self) -> int:
        if self.is_conv1d or self.is_conv2d:
            return int(self.up_module.in_channels)
        return int(self.up_module.in_features)

    @property
    def out_dim(self) -> int:
        if self.is_conv1d or self.is_conv2d:
            return int(self.down_module.out_channels)
        return int(self.down_module.out_features)

    def params_for_k(self, k: int) -> int:
        """Total parameter count (including biases, fused-gate 2*k, Conv kernels, coupled ops)."""
        up_ke = _conv_kernel_elems(self.up_module) if (self.is_conv1d or self.is_conv2d) else 1
        dn_ke = self.down_kernel_elems
        if self.fused_gate_mode is not None:
            w_up = 2 * k * self.in_dim * up_ke
            b_up = (2 * k) if self.up_module.bias is not None else 0
            if self.gate_module is not None:
                gate_ke = _conv_kernel_elems(self.gate_module) if (self.is_conv1d or self.is_conv2d) else 1
                w_up += k * self.in_dim * gate_ke
                if self.gate_module.bias is not None:
                    b_up += k
        else:
            n_up = 2 if self.gate_module is not None else 1
            w_up = n_up * k * self.in_dim * up_ke
            b_up = 0
            if self.up_module.bias is not None:
                b_up += k
            if self.gate_module is not None and self.gate_module.bias is not None:
                b_up += k
        w_down = self.out_dim * k * dn_ke
        b_down = self.out_dim if self.down_module.bias is not None else 0
        coupled_p = sum(op.params_for_k(k) for op in self.coupled_ops)
        return w_up + b_up + w_down + b_down + coupled_p

    def original_params(self) -> int:
        return self.params_for_k(self.num_units)

    def down_weight_2d(self) -> torch.Tensor:
        """Return down projection weight as (out_dim, num_units * down_kernel_elems) tensor."""
        w = self.down_module.weight
        if self.is_conv1d:
            return w.squeeze(-1) if self.down_kernel_elems == 1 else w.reshape(w.shape[0], -1)
        if self.is_conv2d:
            return w.flatten(2).squeeze(-1) if self.down_kernel_elems == 1 else w.reshape(w.shape[0], -1)
        return w


@dataclass
class SubspaceSite(CircuitSite):
    """Linear or 1x1 Conv1d/Conv2d projection carved via DW-C-SVD low-rank factorization."""

    kind: str = "subspace"
    module: nn.Module = None  # type: ignore[assignment]
    path: str = ""
    is_conv1d: bool = False
    is_conv2d: bool = False
    min_rank: int = 8
    hw_efficiency: float = 0.75  # Require r*(in+out) <= 0.75*in*out for real TensorCore speedup!

    @property
    def in_dim(self) -> int:
        return int(self.module.in_channels if (self.is_conv1d or self.is_conv2d) else self.module.in_features)

    @property
    def out_dim(self) -> int:
        return int(self.module.out_channels if (self.is_conv1d or self.is_conv2d) else self.module.out_features)

    @property
    def max_rank(self) -> int:
        return min(self.in_dim, self.out_dim)

    @property
    def break_even_rank(self) -> int:
        """Maximum rank r where r*(in+out) <= hw_efficiency * in*out (true speedup + compression)."""
        return max(1, int(self.hw_efficiency * self.in_dim * self.out_dim) // (self.in_dim + self.out_dim))

    def params_for_rank(self, r: int) -> int:
        bias_p = self.out_dim if self.module.bias is not None else 0
        if r >= self.break_even_rank + 1:
            return self.in_dim * self.out_dim + bias_p
        return r * (self.in_dim + self.out_dim) + bias_p

    def original_params(self) -> int:
        bias_p = self.out_dim if self.module.bias is not None else 0
        return self.in_dim * self.out_dim + bias_p

    def weight_2d(self) -> torch.Tensor:
        w = self.module.weight
        if self.is_conv1d:
            return w.squeeze(-1)
        if self.is_conv2d:
            return w.flatten(2).squeeze(-1)
        return w


@dataclass
class HeadSite(CircuitSite):
    """Multi-head attention module supporting whole-head removal + W_O refit."""

    kind: str = "head"
    q_module: Optional[nn.Linear] = None
    k_module: Optional[nn.Linear] = None
    v_module: Optional[nn.Linear] = None
    o_module: nn.Linear = None  # type: ignore[assignment]
    q_path: Optional[str] = None
    k_path: Optional[str] = None
    v_path: Optional[str] = None
    o_path: str = ""
    num_heads: int = 1
    num_kv_heads: int = 1
    head_dim: int = 1
    min_heads: int = 1
    set_num_heads_fn: Optional[Callable[[int, int], None]] = None

    def params_for_heads(self, k_heads: int, kept_head_indices: Optional[Sequence[int]] = None) -> int:
        ratio = max(1, self.num_heads // max(1, self.num_kv_heads))
        if kept_head_indices is not None and ratio > 1:
            k_kv = len({int(h) // ratio for h in kept_head_indices})
        elif kept_head_indices is not None:
            k_kv = len(set(int(h) for h in kept_head_indices))
        else:
            # Conservative upper bound: distinct KV groups touched can reach min(num_kv_heads, k_heads)
            k_kv = min(self.num_kv_heads, max(1, k_heads)) if ratio > 1 else max(1, k_heads)
        p = 0
        if self.q_module is not None:
            p += k_heads * self.head_dim * self.q_module.in_features
            if self.q_module.bias is not None:
                p += k_heads * self.head_dim
        if self.k_module is not None:
            p += k_kv * self.head_dim * self.k_module.in_features
            if self.k_module.bias is not None:
                p += k_kv * self.head_dim
        if self.v_module is not None:
            p += k_kv * self.head_dim * self.v_module.in_features
            if self.v_module.bias is not None:
                p += k_kv * self.head_dim
        p += self.o_module.out_features * k_heads * self.head_dim
        if self.o_module.bias is not None:
            p += self.o_module.out_features
        return p

    def original_params(self) -> int:
        return self.params_for_heads(self.num_heads)


@dataclass
class VocabSite(CircuitSite):
    """Embedding + optional LM head compaction with exact ID remapping."""

    kind: str = "vocab"
    embed_module: Optional[nn.Embedding] = None
    lm_head_module: Optional[nn.Linear] = None
    embed_path: Optional[str] = None
    lm_head_path: Optional[str] = None
    tied: bool = False
    mandatory_ids: List[int] = field(default_factory=list)
    expand_output: bool = False
    extra_embed_paths: List[str] = field(default_factory=list)
    extra_lm_head_paths: List[str] = field(default_factory=list)

    @property
    def orig_vocab_size(self) -> int:
        if self.embed_module is not None:
            return int(self.embed_module.num_embeddings)
        assert self.lm_head_module is not None
        return int(self.lm_head_module.out_features)

    @property
    def hidden_dim(self) -> int:
        if self.embed_module is not None:
            return int(self.embed_module.embedding_dim)
        assert self.lm_head_module is not None
        return int(self.lm_head_module.in_features)

    def params_for_vocab(self, v: int) -> int:
        p = 0
        if self.embed_module is not None:
            p += v * self.hidden_dim
        if self.lm_head_module is not None and not self.tied:
            p += v * self.hidden_dim
            if self.lm_head_module.bias is not None:
                p += v
        return p

    def original_params(self) -> int:
        return self.params_for_vocab(self.orig_vocab_size)


@dataclass
class BranchSite(CircuitSite):
    """Optional conditioning sub-network that can be constant-folded & deleted."""

    kind: str = "branch"
    module_paths: List[str] = field(default_factory=list)
    param_count: int = 0
    fold_fn: Optional[Callable[[nn.Module], None]] = None

    def original_params(self) -> int:
        return self.param_count


def count_parameters(model: nn.Module) -> int:
    """Count exact unique tensor elements stored in model parameters."""
    seen = set()
    total = 0
    for p in model.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            total += int(p.numel())
    return total


def physical_size_bytes(model: nn.Module) -> int:
    """Count exact bytes occupied by unique model parameters and buffers."""
    seen = set()
    total = 0
    for p in model.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            total += int(p.numel()) * p.element_size()
    for b in model.buffers():
        if b.data_ptr() not in seen:
            seen.add(b.data_ptr())
            total += int(b.numel()) * b.element_size()
    return total
