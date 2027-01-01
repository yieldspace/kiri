"""Self-Describing Standalone Checkpoints for KIRI v4.0.

Saves and loads physically carved & quantized models with ZERO teacher model
requirement using ``kiri_structure.json`` (v4.0) + ``safetensors`` (optional
sharding), ``torch.device("meta")`` skeleton construction, top-down structural
materialization, tied-weight deduplication, small non-persistent buffers, and
rebuild rules.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import math
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from kiri.sites import (
    CompactEmbedding,
    CompactLMHead,
    FactorizedConv1d,
    FactorizedLinear,
    VocabRemapWrapper,
    get_module_by_path,
    set_module_by_path,
)

# Optional Track B / Track A classes imported lazily / safely
try:
    from kiri.sites import FactorizedConv2d  # type: ignore[attr-defined]
except ImportError:
    FactorizedConv2d = None  # type: ignore[assignment]

try:
    from kiri.sites import ConstantBranchModule  # type: ignore[attr-defined]
except ImportError:
    ConstantBranchModule = None  # type: ignore[assignment]

try:
    from kiri.sites import DeadBranchStub  # type: ignore[attr-defined]
except ImportError:
    DeadBranchStub = None  # type: ignore[assignment]


from kiri_runtime.io.checkpoint import (
    DEFAULT_SAFETENSORS_FILENAME,
    FORMAT_VERSION,
    FORMAT_VERSION_V41,
    INDEX_FILENAME,
    NP_PREFIX,
    STRUCTURE_FILENAME,
    _ARCH_BACKENDS,
    _BUFFER_REBUILD_RULES,
    _SIDECAR_HOOKS,
    _ArchDetector,
    _ArchFactory,
    _RebuildDetector,
    _RebuildFn,
    _apply_compacted_module_lists,
    _apply_rebuild_rules,
    _assert_no_meta_tensors,
    _build_meta_skeleton,
    _cast_float_non_scale,
    _get_tensor_by_state_key,
    _guard_mps_float64,
    _load_safetensors_all,
    _resolve_callable,
    _set_tensor_by_state_key,
    inspect,
    inspect_checkpoint,
    load,
    load_carved,
    load_with_meta,
    register_arch_backend,
    register_archive_loader,
    register_buffer_rebuild_rule,
    register_sidecar_hook,
)

MAX_NP_BUFFER_BYTES = 2 * 1024 * 1024  # 2 MB

_SCALE_TENSOR_SUFFIXES = (
    ".scales",
    ".scale_row",
    ".coeffs",
    ".zeros",
    ".scale",
    ".zero_point",
    ".zp",
)
_SCALE_TENSOR_NAMES = {"scales", "scale_row", "coeffs", "zeros", "scale", "zero_point", "zp"}

_KNOWN_PATCH_ATTRS = (
    "_kiri_meta",
    "num_heads",
    "num_kv_heads",
    "head_dim",
    "n_heads",
    "n_kv_heads",
    "h",
    "d_k",
    "embed_dim",
    "d_model",
    "hidden_size",
    "key_dim",
    "value_dim",
    "all_head_size",
    "num_key_value_heads",
    "num_key_value_groups",
    "num_attention_heads",
    "focus_branch_folded",
    "focus_branch_param_count",
)

def _is_haas_model(model: nn.Module) -> bool:
    return model.__class__.__name__ == "HaasJaModel"


def _build_haas_model(factory_kwargs: Dict[str, Any]) -> nn.Module:
    try:
        from kiri_recipes.haas import HaasJaModel
    except ImportError as exc:
        raise ImportError(
            "HaasJaModel lives in `kiri-recipes` (`kiri_recipes.haas`, not bundled inside `kiri`). "
            "Install `kiri-recipes` or pass `model_fn=lambda: HaasJaModel(...)` to `kiri.runtime.load(...)`."
        ) from exc
    return HaasJaModel(**factory_kwargs)


def _detect_haas_rel_pos_pe(
    path: str,
    mod: nn.Module,
    buf_name: str,
    buf: torch.Tensor,
) -> Optional[Dict[str, Any]]:
    if (
        buf_name == "pe"
        and hasattr(mod, "_build_pe")
        and hasattr(mod, "max_len")
        and hasattr(mod, "d_model")
    ):
        return {
            "rule": "haas.rel_pos_pe",
            "path": path,
            "max_len": int(mod.max_len),
            "d_model": int(mod.d_model),
        }
    return None


def _rebuild_haas_rel_pos_pe(mod: nn.Module, rule: Dict[str, Any]) -> None:
    max_len = int(rule["max_len"])
    d_model = int(rule["d_model"])
    mod.max_len = max_len
    mod.d_model = d_model
    pe = mod._build_pe(max_len, d_model)
    mod.register_buffer("pe", pe, persistent=False)


def _save_haas_sidecar(model: nn.Module, out: Path, ctx: Dict[str, Any]) -> None:
    tok_bytes: Optional[bytes] = None
    if hasattr(model, "get_tokenizer_bytes"):
        tok_bytes = model.get_tokenizer_bytes()
    if tok_bytes is None:
        explicit_tok = ctx.get("tokenizer")
        if explicit_tok is not None and hasattr(explicit_tok, "serialized_model_proto"):
            proto = explicit_tok.serialized_model_proto()
            if proto:
                tok_bytes = bytes(proto)

    has_tokenizer = False
    if tok_bytes:
        (out / "tokenizer.model").write_bytes(bytes(tok_bytes))
        has_tokenizer = True

    pre = getattr(model, "preprocessor", None)
    pre_meta = None
    if pre is not None:
        pre_meta = {
            "n_fft": int(getattr(pre, "n_fft", 512)),
            "win_length": int(getattr(pre, "win_length", 400)),
            "hop_length": int(getattr(pre, "hop_length", 160)),
            "n_mels": int(getattr(pre, "n_mels", 128)),
            "preemph": float(getattr(pre, "preemph", 0.97)),
        }

    vocab_size = int(getattr(model, "vocab_size", 3072))
    meta = {
        "vocab_size": vocab_size,
        "blank_id": int(getattr(model, "blank_id", vocab_size)),
        "durations": [int(d) for d in getattr(model, "durations", list(range(5)))],
        "max_symbols": int(getattr(model, "max_symbols", 10)),
        "focus_branch_folded": bool(getattr(model, "focus_branch_folded", False)),
        "preprocessor": pre_meta,
        "has_tokenizer": has_tokenizer,
    }
    (out / "haas_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _load_haas_sidecar(model: nn.Module, ckpt: Path, ctx: Dict[str, Any]) -> None:
    meta_path = ckpt / "haas_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for attr in ("vocab_size", "blank_id", "max_symbols", "focus_branch_folded"):
            if attr in meta:
                setattr(model, attr, meta[attr])
        if "durations" in meta:
            model.durations = list(meta["durations"])
        pre_meta = meta.get("preprocessor")
        pre = getattr(model, "preprocessor", None)
        if pre is not None and isinstance(pre_meta, dict):
            for attr in ("n_fft", "win_length", "hop_length", "n_mels", "preemph"):
                if attr in pre_meta:
                    setattr(pre, attr, pre_meta[attr])

    tok_path = ckpt / "tokenizer.model"
    if tok_path.exists():
        try:
            tok_bytes = tok_path.read_bytes()
            if hasattr(model, "set_tokenizer_bytes"):
                model.set_tokenizer_bytes(tok_bytes)
        except Exception as exc:
            warnings.warn(
                f"Failed to restore Haas tokenizer from {tok_path}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )


register_arch_backend("haas", _is_haas_model, _build_haas_model)
register_buffer_rebuild_rule(
    "haas.rel_pos_pe",
    _detect_haas_rel_pos_pe,
    _rebuild_haas_rel_pos_pe,
)
register_sidecar_hook("haas", _save_haas_sidecar, _load_haas_sidecar)

def _load_kiri_compressed_archive(arch_path: Path) -> Dict[str, torch.Tensor]:
    from kiri.codec import load_compressed_state_dict

    return load_compressed_state_dict(arch_path)


register_archive_loader(_load_kiri_compressed_archive)


def _opt_import(module_name: str, *attr_names: str) -> Tuple[Any, ...]:
    """Lazily import optional attributes from a module, returning Nones on failure."""
    try:
        mod = __import__(module_name, fromlist=list(attr_names))
    except Exception:
        return tuple(None for _ in attr_names)
    return tuple(getattr(mod, name, None) for name in attr_names)


def _is_cls(mod: nn.Module, cls: Any, *fallback_names: str) -> bool:
    if cls is not None and isinstance(mod, cls):
        return True
    return mod.__class__.__name__ in fallback_names


def _import_seed_vq_classes():
    return _opt_import(
        "kiri.seed_vq",
        "SeedVQSpec",
        "SeedVQLinear",
        "SeedVQConv1d",
        "set_vq_runtime_mode",
        "materialize_vq_caches",
    )


_SEED_VQ_SPEC_FIELDS = (
    "mode",
    "block_dim",
    "bits_per_block",
    "group_size",
    "scale_bits",
    "scale_quant",
    "use_fwht",
    "fwht_block_size",
    "fwht_seed",
    "layer_salt",
    "refine_240",
    "act_order",
    "prng_id",
)


def _extract_seed_vq_spec_dict(mod: nn.Module) -> Dict[str, Any]:
    spec = getattr(mod, "spec", None)
    if spec is not None:
        if dataclasses.is_dataclass(spec) and not isinstance(spec, type):
            raw = dataclasses.asdict(spec)
            return {k: _to_json_safe(v) for k, v in raw.items() if _is_json_safe_exact(_to_json_safe(v))}
        out: Dict[str, Any] = {}
        for field_name in _SEED_VQ_SPEC_FIELDS:
            if hasattr(spec, field_name):
                val = _to_json_safe(getattr(spec, field_name))
                if val is not None or field_name in {"fwht_seed", "layer_salt"}:
                    out[field_name] = val
        return out
    return {}


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert Python / PyTorch scalar metadata into JSON-safe values."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, torch.Tensor) and obj.numel() == 1:
        return obj.item()
    return None


def _is_json_safe_exact(obj: Any) -> bool:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return True
    if isinstance(obj, (list, tuple)):
        return all(_is_json_safe_exact(v) for v in obj)
    if isinstance(obj, dict):
        return all(isinstance(k, str) and _is_json_safe_exact(v) for k, v in obj.items())
    return False


def _extract_quant_spec_dict(mod: nn.Module) -> Dict[str, Any]:
    spec = getattr(mod, "spec", None) or getattr(mod, "quant_config", None) or getattr(mod, "config", None)
    if spec is not None and hasattr(spec, "bits"):
        return {
            "bits": int(getattr(spec, "bits")),
            "group_size": int(getattr(spec, "group_size", 128)),
            "symmetric": bool(getattr(spec, "symmetric", True)),
            "scale_bits": int(getattr(spec, "scale_bits", 16)),
            "zp_bits": int(getattr(spec, "zp_bits", 16)),
            "mse_scale_search": bool(getattr(spec, "mse_scale_search", True)),
            "use_fwht": bool(getattr(spec, "use_fwht", False)),
            "fwht_block_size": int(getattr(spec, "fwht_block_size", 128)),
            "fwht_seed": int(getattr(spec, "fwht_seed", 0)),
        }
    return {
        "bits": int(getattr(mod, "bits", 8)),
        "group_size": int(getattr(mod, "group_size", 128)),
        "symmetric": bool(getattr(mod, "symmetric", True)),
        "scale_bits": int(getattr(mod, "scale_bits", 16)),
        "zp_bits": int(getattr(mod, "zp_bits", 16)),
        "mse_scale_search": True,
        "use_fwht": bool(getattr(mod, "use_fwht", False)),
        "fwht_block_size": int(getattr(mod, "fwht_block_size", 128)),
        "fwht_seed": int(getattr(mod, "fwht_seed", 0)),
    }


def _tuple_or_int(val: Any) -> Any:
    if isinstance(val, tuple):
        return [int(x) for x in val]
    if isinstance(val, list):
        return [int(x) for x in val]
    if isinstance(val, str):
        return val
    return int(val)


def _describe_module(
    path: str,
    mod: nn.Module,
    mod_to_path: Dict[int, str],
    q_lin_cls,
    q_c1d_cls,
    seed_lin_cls=None,
    seed_c1d_cls=None,
    lrq_lin_cls=None,
    lrq_c1d_cls=None,
    q_emb_cls=None,
    bypass_cls=None,
    subblock_bypass_cls=None,
) -> Optional[Dict[str, Any]]:
    """Return a JSON descriptor for any structural / standard / quantized / seed-vq / lrq / bypass leaf module."""
    if _is_cls(mod, subblock_bypass_cls, "SubBlockBypass"):
        cv_p = mod._parameters.get("const_vec") if hasattr(mod, "_parameters") else getattr(mod, "const_vec", None)
        dt_str = str(cv_p.dtype).replace("torch.", "") if isinstance(cv_p, torch.Tensor) else "float32"
        return {
            "type": "SubBlockBypass",
            "mode": str(getattr(mod, "mode", "zero")),
            "dim": int(getattr(mod, "dim", 0)),
            "kind": str(getattr(mod, "kind", "generic")),
            "channel_axis": int(getattr(mod, "channel_axis", -1)),
            "return_is_tuple": bool(getattr(mod, "return_is_tuple", False)),
            "tuple_len": int(getattr(mod, "tuple_len", 1)),
            "primary_out_idx": int(getattr(mod, "primary_out_idx", 0)),
            "aux_out_kinds": [str(x) for x in getattr(mod, "aux_out_kinds", ())],
            "dtype": dt_str,
        }

    cls_name = mod.__class__.__name__
    if cls_name == "AffineBypassFFN":
        return {
            "type": "AffineBypassFFN",
            "in_features": int(mod.in_features),
            "out_features": int(mod.out_features),
            "rank": int(mod.rank),
            "has_bias": getattr(mod.bypass_b, "bias", None) is not None,
            "bypass_scale": float(getattr(mod, "bypass_scale", 1.0)),
            "has_inner_ffn": mod.inner_ffn is not None,
            "has_pre_norm": mod.pre_norm is not None,
            "pre_norm_attr": getattr(mod, "_kiri_pre_norm_attr", None),
        }

    if cls_name == "SharedBasisLinear":
        b_shape = [int(s) for s in mod.basis_table.basis.shape]
        b_dt = str(mod.basis_table.basis.dtype).removeprefix("torch.")
        return {
            "type": "SharedBasisLinear",
            "in_features": int(mod.in_features),
            "out_features": int(mod.out_features),
            "rank": int(mod.rank),
            "mode": str(mod.mode),
            "basis_id": str(mod.basis_id),
            "basis_shape": b_shape,
            "basis_dtype": b_dt,
            "has_bias": mod.bias is not None,
        }

    if cls_name == "LICMCachedLinear":
        return {
            "type": "LICMCachedLinear",
            "in_features": int(mod.in_features),
            "out_features": int(mod.out_features),
            "table_mode": str(getattr(mod, "table_mode", "identity")),
            "max_cache_len": int(getattr(mod, "max_cache_len", 0)),
            "source_pe_path": getattr(mod, "_kiri_source_pe_path", None),
        }

    if _is_cls(mod, bypass_cls, "ResidualBypassBlock"):
        c_obj = getattr(mod, "contract", None)
        c_dict = c_obj.to_dict() if (c_obj is not None and hasattr(c_obj, "to_dict")) else {}
        scale_p = mod._parameters.get("scale") if hasattr(mod, "_parameters") else getattr(mod, "scale", None)
        dt_str = str(scale_p.dtype).replace("torch.", "") if isinstance(scale_p, torch.Tensor) else "float32"
        ch_ax = int(getattr(mod, "channel_axis", -1))
        exp_ax = bool(getattr(mod, "_explicit_channel_axis", ch_ax >= 0))
        return {
            "type": "ResidualBypassBlock",
            "mode": str(getattr(mod, "mode", "identity")),
            "dim": int(getattr(mod, "dim", 0)),
            "rank": int(getattr(mod, "rank", 0)),
            "dtype": dt_str,
            "channel_axis": ch_ax,
            "explicit_channel_axis": exp_ax,
            "contract": c_dict,
        }

    if _is_cls(mod, lrq_lin_cls, "LRQLinear"):
        return {
            "type": "LRQLinear",
            "in_features": int(getattr(mod, "in_features")),
            "out_features": int(getattr(mod, "out_features")),
            "rank": int(getattr(mod, "rank")),
            "lrq_bits": int(getattr(mod, "lrq_bits", 8)),
        }

    if _is_cls(mod, lrq_c1d_cls, "LRQConv1d"):
        return {
            "type": "LRQConv1d",
            "in_channels": int(getattr(mod, "in_channels")),
            "out_channels": int(getattr(mod, "out_channels")),
            "rank": int(getattr(mod, "rank")),
            "lrq_bits": int(getattr(mod, "lrq_bits", 8)),
            "stride": _tuple_or_int(getattr(mod, "stride", 1)),
            "padding": _tuple_or_int(getattr(mod, "padding", 0)),
            "dilation": _tuple_or_int(getattr(mod, "dilation", 1)),
        }

    if _is_cls(mod, q_emb_cls, "QuantizedEmbedding"):
        pad_idx = getattr(mod, "padding_idx", None)
        desc: Dict[str, Any] = {
            "type": "QuantizedEmbedding",
            "num_embeddings": int(getattr(mod, "num_embeddings")),
            "embedding_dim": int(getattr(mod, "embedding_dim")),
            "padding_idx": int(pad_idx) if pad_idx is not None else None,
            "bits": int(getattr(mod, "bits", 8)),
            "group_size": getattr(mod, "group_size", None),
        }
        out_dt = getattr(mod, "output_dtype", None)
        if isinstance(out_dt, torch.dtype):
            desc["output_dtype"] = str(out_dt).removeprefix("torch.")
        return desc

    if _is_cls(mod, seed_lin_cls, "SeedVQLinear", "E8VQLinear"):
        bias_buf = mod._parameters.get("bias") if hasattr(mod, "_parameters") else None
        if bias_buf is None:
            bias_buf = getattr(mod, "bias", None)
        return {
            "type": "SeedVQLinear",
            "in_features": int(getattr(mod, "in_features")),
            "out_features": int(getattr(mod, "out_features")),
            "has_bias": bias_buf is not None,
            "spec": _extract_seed_vq_spec_dict(mod),
        }

    if _is_cls(mod, seed_c1d_cls, "SeedVQConv1d"):
        bias_buf = mod._parameters.get("bias") if hasattr(mod, "_parameters") else None
        if bias_buf is None:
            bias_buf = getattr(mod, "bias", None)
        return {
            "type": "SeedVQConv1d",
            "in_channels": int(getattr(mod, "in_channels")),
            "out_channels": int(getattr(mod, "out_channels")),
            "kernel_size": _tuple_or_int(getattr(mod, "kernel_size", 1)),
            "stride": _tuple_or_int(getattr(mod, "stride", 1)),
            "padding": _tuple_or_int(getattr(mod, "padding", 0)),
            "dilation": _tuple_or_int(getattr(mod, "dilation", 1)),
            "groups": int(getattr(mod, "groups", 1)),
            "has_bias": bias_buf is not None,
            "spec": _extract_seed_vq_spec_dict(mod),
        }

    if _is_cls(mod, q_lin_cls, "QuantizedLinear"):
        bias_buf = mod._parameters.get("bias") if hasattr(mod, "_parameters") else None
        if bias_buf is None:
            bias_buf = getattr(mod, "bias", None)
        return {
            "type": "QuantizedLinear",
            "in_features": int(getattr(mod, "in_features")),
            "out_features": int(getattr(mod, "out_features")),
            "has_bias": bias_buf is not None,
            "spec": _extract_quant_spec_dict(mod),
        }

    if _is_cls(mod, q_c1d_cls, "QuantizedConv1d"):
        bias_buf = mod._parameters.get("bias") if hasattr(mod, "_parameters") else None
        if bias_buf is None:
            bias_buf = getattr(mod, "bias", None)
        return {
            "type": "QuantizedConv1d",
            "in_channels": int(getattr(mod, "in_channels")),
            "out_channels": int(getattr(mod, "out_channels")),
            "kernel_size": _tuple_or_int(getattr(mod, "kernel_size", 1)),
            "stride": _tuple_or_int(getattr(mod, "stride", 1)),
            "padding": _tuple_or_int(getattr(mod, "padding", 0)),
            "dilation": _tuple_or_int(getattr(mod, "dilation", 1)),
            "groups": int(getattr(mod, "groups", 1)),
            "has_bias": bias_buf is not None,
            "spec": _extract_quant_spec_dict(mod),
        }

    if isinstance(mod, FactorizedLinear):
        return {
            "type": "FactorizedLinear",
            "in_features": int(mod.in_features),
            "rank": int(mod.rank),
            "out_features": int(mod.out_features),
            "has_bias": mod.proj_b.bias is not None,
        }

    if isinstance(mod, FactorizedConv1d):
        return {
            "type": "FactorizedConv1d",
            "in_channels": int(mod.in_channels),
            "rank": int(mod.rank),
            "out_channels": int(mod.out_channels),
            "has_bias": mod.conv_b.bias is not None,
            "stride": _tuple_or_int(mod.stride),
            "padding": _tuple_or_int(mod.padding),
            "dilation": _tuple_or_int(mod.dilation),
        }

    if FactorizedConv2d is not None and isinstance(mod, FactorizedConv2d):
        return {
            "type": "FactorizedConv2d",
            "in_channels": int(mod.in_channels),
            "rank": int(mod.rank),
            "out_channels": int(mod.out_channels),
            "has_bias": mod.conv_b.bias is not None,
            "stride": _tuple_or_int(mod.stride),
            "padding": _tuple_or_int(mod.padding),
            "dilation": _tuple_or_int(mod.dilation),
        }

    if isinstance(mod, CompactEmbedding):
        return {
            "type": "CompactEmbedding",
            "orig_vocab_size": int(mod.remap.orig_vocab_size),
            "new_vocab_size": int(mod.remap.new_vocab_size),
            "embedding_dim": int(mod.embedding.embedding_dim),
            "padding_idx": int(mod.embedding.padding_idx) if mod.embedding.padding_idx is not None else None,
            "unk_new_id": int(mod.unk_new_id),
        }

    if isinstance(mod, CompactLMHead):
        shared_path = None
        if mod.shared_embedding is not None:
            shared_path = mod_to_path.get(id(mod.shared_embedding))
        in_features = (
            int(mod.shared_embedding.embedding.embedding_dim)
            if mod.shared_embedding is not None
            else int(mod.proj.in_features)
        )
        has_bias = (
            (mod.bias_param is not None)
            if mod.shared_embedding is not None
            else (mod.proj.bias is not None)
        )
        return {
            "type": "CompactLMHead",
            "orig_vocab_size": int(mod.remap.orig_vocab_size),
            "new_vocab_size": int(mod.remap.new_vocab_size),
            "in_features": in_features,
            "has_bias": has_bias,
            "expand_output": bool(mod.expand_output),
            "shared_embedding_path": shared_path,
        }

    if ConstantBranchModule is not None and isinstance(mod, ConstantBranchModule):
        cv = mod.const_value
        return {
            "type": "ConstantBranchModule",
            "shape": [int(s) for s in cv.shape],
            "dtype": str(cv.dtype).removeprefix("torch."),
            "batch_dim": int(mod.batch_dim) if mod.batch_dim is not None else None,
        }

    if DeadBranchStub is not None and isinstance(mod, DeadBranchStub):
        return {
            "type": "DeadBranchStub",
            "branch_name": str(getattr(mod, "branch_name", "")),
        }

    if type(mod) is nn.Linear:
        return {
            "type": "Linear",
            "in_features": int(mod.in_features),
            "out_features": int(mod.out_features),
            "has_bias": mod.bias is not None,
        }

    if type(mod) is nn.Conv1d:
        return {
            "type": "Conv1d",
            "in_channels": int(mod.in_channels),
            "out_channels": int(mod.out_channels),
            "kernel_size": _tuple_or_int(mod.kernel_size),
            "stride": _tuple_or_int(mod.stride),
            "padding": _tuple_or_int(mod.padding),
            "dilation": _tuple_or_int(mod.dilation),
            "groups": int(mod.groups),
            "padding_mode": str(getattr(mod, "padding_mode", "zeros")),
            "has_bias": mod.bias is not None,
        }

    if isinstance(mod, nn.Conv2d):
        return {
            "type": "Conv2d",
            "in_channels": int(mod.in_channels),
            "out_channels": int(mod.out_channels),
            "kernel_size": _tuple_or_int(mod.kernel_size),
            "stride": _tuple_or_int(mod.stride),
            "padding": _tuple_or_int(mod.padding),
            "dilation": _tuple_or_int(mod.dilation),
            "groups": int(mod.groups),
            "padding_mode": str(getattr(mod, "padding_mode", "zeros")),
            "has_bias": mod.bias is not None,
        }

    if type(mod) is nn.Embedding:
        return {
            "type": "Embedding",
            "num_embeddings": int(mod.num_embeddings),
            "embedding_dim": int(mod.embedding_dim),
            "padding_idx": int(mod.padding_idx) if mod.padding_idx is not None else None,
        }

    if type(mod) is nn.Identity:
        return {"type": "Identity"}

    return None


def _is_inside_opaque_container(path: str, desc_types: Dict[str, str]) -> bool:
    """Skip internal sub-layers of CompactEmbedding/CompactLMHead (built by parent).

    We DO allow descending into FactorizedLinear/Conv1d/Conv2d so that nested
    QuantizedLinear / QuantizedConv1d children are recorded and materialized.
    """
    parts = path.split(".")
    for i in range(1, len(parts)):
        parent_path = ".".join(parts[:i])
        p_type = desc_types.get(parent_path)
        if p_type in {"CompactEmbedding", "CompactLMHead", "ResidualBypassBlock", "SubBlockBypass"}:
            return True
    return False


def _detect_arch_backend(model: nn.Module, arch_backend: str) -> str:
    if arch_backend != "auto":
        return arch_backend
    for name, (detector, _factory) in _ARCH_BACKENDS.items():
        if detector(model):
            return name
    if hasattr(model, "config") and (
        hasattr(model.config, "save_pretrained") or hasattr(model.config, "to_json_file")
    ):
        return "hf"
    return "custom"


def _save_safetensors_sharded(
    tensors: Dict[str, torch.Tensor],
    out_dir: Path,
    max_shard_size_bytes: Optional[int],
) -> List[str]:
    from safetensors.torch import save_file

    # K-5: Clean up stale shard index, old shards, and single-file weights before saving
    for stale in (out_dir / INDEX_FILENAME, out_dir / DEFAULT_SAFETENSORS_FILENAME):
        if stale.exists():
            stale.unlink()
    for old_shard in out_dir.glob("model-*.safetensors"):
        old_shard.unlink()

    if not max_shard_size_bytes or max_shard_size_bytes <= 0:
        save_file(tensors, str(out_dir / DEFAULT_SAFETENSORS_FILENAME))
        return [DEFAULT_SAFETENSORS_FILENAME]

    shards: List[Dict[str, torch.Tensor]] = []
    cur: Dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0
    for k, t in tensors.items():
        nb = int(t.numel()) * int(t.element_size())
        total_bytes += nb
        if cur and (cur_bytes + nb > max_shard_size_bytes):
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = t
        cur_bytes += nb
    if cur:
        shards.append(cur)

    if len(shards) <= 1:
        save_file(tensors, str(out_dir / DEFAULT_SAFETENSORS_FILENAME))
        return [DEFAULT_SAFETENSORS_FILENAME]

    n = len(shards)
    shard_names: List[str] = []
    weight_map: Dict[str, str] = {}
    for idx, sh in enumerate(shards, start=1):
        fname = f"model-{idx:05d}-of-{n:05d}.safetensors"
        save_file(sh, str(out_dir / fname))
        shard_names.append(fname)
        for k in sh:
            weight_map[k] = fname

    index_payload = {
        "metadata": {"total_size": int(total_bytes)},
        "weight_map": weight_map,
    }
    (out_dir / INDEX_FILENAME).write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    return shard_names


def save_carved(
    model: nn.Module,
    out_dir: str | Path,
    *,
    cartridge: Optional[Any] = None,
    atlas: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    arch_backend: str = "auto",
    factory_path: Optional[str] = None,
    factory_kwargs: Optional[Dict[str, Any]] = None,
    max_shard_size_bytes: Optional[int] = None,
    compress: str = "none",
    compress_preset: int = 6,
) -> Path:
    """Save a carved/quantized PyTorch model atomically as a self-describing standalone checkpoint."""
    import os
    import shutil
    import tempfile

    comp_mode = str(compress or "none").strip().lower()
    if comp_mode != "none":
        from kiri.codec import _validate_codec
        comp_mode = _validate_codec(comp_mode)

    out = Path(out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)

    q_lin_cls, q_c1d_cls, q_emb_cls = _opt_import("kiri.quant", "QuantizedLinear", "QuantizedConv1d", "QuantizedEmbedding")
    lrq_lin_cls, lrq_c1d_cls = _opt_import("kiri.lrq", "LRQLinear", "LRQConv1d")
    bypass_cls, subblock_bypass_cls = _opt_import("kiri_runtime", "ResidualBypassBlock", "SubBlockBypass")
    seed_lin_cls, seed_c1d_cls = _opt_import("kiri.seed_vq", "SeedVQLinear", "SeedVQConv1d")
    resolved_backend = _detect_arch_backend(model, arch_backend)

    # Map module id -> path (for shared_embedding linkage)
    mod_to_path: Dict[int, str] = {}
    for name, mod in model.named_modules():
        if name:
            mod_to_path[id(mod)] = name

    # 1. Structural descriptors (top-down)
    raw_modules: Dict[str, Dict[str, Any]] = {}
    desc_types: Dict[str, str] = {}
    attr_patches: Dict[str, Dict[str, Any]] = {}
    rebuild_rules: List[Dict[str, Any]] = []
    rebuild_np_keys: set[str] = set()

    for name, mod in model.named_modules():
        # Detect rebuild rules for non-persistent buffers via registry
        np_set = getattr(mod, "_non_persistent_buffers_set", set())
        if np_set and _BUFFER_REBUILD_RULES:
            for buf_name in sorted(np_set):
                if buf_name.startswith("_cache") or buf_name in {"_mat_weight", "_vq_cache"}:
                    continue
                buf = mod._buffers.get(buf_name)
                if buf is None or buf.is_meta:
                    continue
                for rule_name, (detector, _rebuilder) in _BUFFER_REBUILD_RULES.items():
                    rule_meta = detector(name, mod, buf_name, buf)
                    if rule_meta is not None:
                        entry = dict(rule_meta)
                        entry.setdefault("rule", rule_name)
                        entry.setdefault("path", name)
                        rebuild_rules.append(entry)
                        np_key = f"{name}.{buf_name}" if name else buf_name
                        rebuild_np_keys.add(np_key)
                        break

        # Record attribute patches (head dims, _kiri_meta, focus_branch_folded, etc.)
        patches: Dict[str, Any] = {}
        for attr in _KNOWN_PATCH_ATTRS:
            if attr in mod.__dict__:
                val = mod.__dict__[attr]
                if attr == "_kiri_meta":
                    patches[attr] = _to_json_safe(val)
                elif _is_json_safe_exact(val):
                    patches[attr] = val
        if patches:
            attr_patches[name] = patches

        if not name:
            continue

        if _is_inside_opaque_container(name, desc_types):
            continue

        desc = _describe_module(
            name,
            mod,
            mod_to_path,
            q_lin_cls,
            q_c1d_cls,
            seed_lin_cls=seed_lin_cls,
            seed_c1d_cls=seed_c1d_cls,
            lrq_lin_cls=lrq_lin_cls,
            lrq_c1d_cls=lrq_c1d_cls,
            q_emb_cls=q_emb_cls,
            bypass_cls=bypass_cls,
            subblock_bypass_cls=subblock_bypass_cls,
        )
        if desc is not None:
            raw_modules[name] = desc
            desc_types[name] = desc["type"]

    # Order modules cleanly: depth ascending (parent before child), CompactEmbedding before CompactLMHead
    ordered_items = sorted(
        raw_modules.items(),
        key=lambda kv: (
            0 if kv[1]["type"] == "CompactEmbedding" else (1 if kv[1]["type"] != "CompactLMHead" else 2),
            kv[0].count("."),
            kv[0],
        ),
    )
    modules_dict = {k: v for k, v in ordered_items}

    # 2. Collect state dict with exact view deduplication (K-1: storage+offset+shape+stride+dtype)
    sd = model.state_dict()
    tensors_to_save: Dict[str, torch.Tensor] = {}
    tied_weights: Dict[str, str] = {}
    seen_ptrs: Dict[Tuple[str, int, int, Tuple[int, ...], Tuple[int, ...], str], str] = {}

    for key, tensor in sd.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        if tensor.is_meta:
            raise RuntimeError(f"Cannot save model containing meta tensor: {key}")
        if tensor.numel() > 0:
            storage = tensor.untyped_storage()
            sig = (
                str(tensor.device),
                int(storage.data_ptr()),
                int(tensor.storage_offset()),
                tuple(int(s) for s in tensor.shape),
                tuple(int(s) for s in tensor.stride()),
                str(tensor.dtype),
            )
            if sig in seen_ptrs:
                tied_weights[key] = seen_ptrs[sig]
                continue
            seen_ptrs[sig] = key
        tensors_to_save[key] = tensor.detach().cpu().contiguous()

    # 3. Collect small non-persistent buffers (<= 2 MB) under __kiri_np__.*
    np_buffers: List[str] = []
    for mod_name, mod in model.named_modules():
        np_set = getattr(mod, "_non_persistent_buffers_set", set())
        if not np_set:
            continue
        for buf_name in sorted(np_set):
            if buf_name.startswith("_cache") or buf_name in {"_mat_weight", "_vq_cache"}:
                continue
            full_name = f"{mod_name}.{buf_name}" if mod_name else buf_name
            if full_name in rebuild_np_keys:
                continue
            buf = mod._buffers.get(buf_name)
            if buf is None or buf.is_meta:
                continue
            nbytes = int(buf.numel()) * int(buf.element_size())
            if nbytes <= MAX_NP_BUFFER_BYTES:
                save_key = f"{NP_PREFIX}{full_name}"
                tensors_to_save[save_key] = buf.detach().cpu().contiguous()
                np_buffers.append(full_name)

    # 4. Stage ALL artifacts into a sibling temp directory; never touch `out` on failure!
    stage_dir = Path(tempfile.mkdtemp(prefix=f".kiri_stage_{out.name}_", dir=str(out.parent)))
    try:
        compressed_archive: Optional[str] = None
        compression_stats: Optional[Dict[str, Any]] = None
        if comp_mode != "none":
            from kiri.codec import DEFAULT_ARCHIVE_FILENAME, save_compressed_state_dict

            archive_path = stage_dir / DEFAULT_ARCHIVE_FILENAME
            compression_stats = save_compressed_state_dict(
                tensors_to_save,
                archive_path,
                module_descriptors=modules_dict,
                codec=comp_mode,
                preset=int(compress_preset),
            )
            compressed_archive = DEFAULT_ARCHIVE_FILENAME
            shards: List[str] = []
        else:
            shards = _save_safetensors_sharded(tensors_to_save, stage_dir, max_shard_size_bytes)

        # 5. Sidecar artifacts
        has_config = False
        if hasattr(model, "config") and model.config is not None:
            cfg = model.config
            if hasattr(cfg, "to_json_file"):
                cfg.to_json_file(str(stage_dir / "config.json"))
                has_config = True
            elif hasattr(cfg, "save_pretrained"):
                cfg.save_pretrained(str(stage_dir))
                has_config = True
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None and hasattr(gen_cfg, "to_json_file"):
            gen_cfg.to_json_file(str(stage_dir / "generation_config.json"))

        has_cartridge = False
        if cartridge is not None:
            if hasattr(cartridge, "save"):
                cartridge.save(stage_dir / "cartridge.json")
            else:
                (stage_dir / "cartridge.json").write_text(
                    json.dumps(cartridge, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            has_cartridge = True

        has_atlas = False
        if atlas is not None:
            if hasattr(atlas, "save_json"):
                atlas.save_json(stage_dir / "atlas.json")
            if hasattr(atlas, "save_html"):
                atlas.save_html(stage_dir / "atlas.html")
            has_atlas = True

        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(stage_dir))

        # 6. Write kiri_structure.json
        if resolved_backend == "haas" and factory_kwargs is None and hasattr(model, "architecture_kwargs"):
            factory_kwargs = model.architecture_kwargs()

        has_seed_vq = any(d.get("type") in {"SeedVQLinear", "SeedVQConv1d"} for d in modules_dict.values())
        structure = {
            "format_version": FORMAT_VERSION_V41 if has_seed_vq else FORMAT_VERSION,
            "arch_backend": resolved_backend,
            "model_class": f"{model.__class__.__module__}.{model.__class__.__qualname__}",
            "factory_path": factory_path,
            "factory_kwargs": _to_json_safe(factory_kwargs) if factory_kwargs is not None else None,
            "shards": shards,
            "compressed_archive": compressed_archive,
            "compression_stats": _to_json_safe(compression_stats) if compression_stats is not None else None,
            "modules": modules_dict,
            "attr_patches": attr_patches,
            "tied_weights": tied_weights,
            "non_persistent_buffers": np_buffers,
            "rebuild_rules": rebuild_rules,
            "compacted_module_lists": _to_json_safe(getattr(model, "_kiri_compacted_lists", None)),
            "has_config": has_config,
            "has_cartridge": has_cartridge,
            "has_atlas": has_atlas,
        }
        (stage_dir / STRUCTURE_FILENAME).write_text(
            json.dumps(structure, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # 7. Backend sidecar save hook (e.g. Haas meta + tokenizer.model)
        sidecar_entry = _SIDECAR_HOOKS.get(resolved_backend)
        if sidecar_entry is not None:
            sidecar_save_fn, _sidecar_load_fn = sidecar_entry
            sidecar_save_fn(model, stage_dir, {"tokenizer": tokenizer, "structure": structure})

        # Commit staged artifacts atomically into `out`, then prune stale files
        out.mkdir(parents=True, exist_ok=True)
        staged_names = {p.name for p in stage_dir.iterdir()}
        for src in stage_dir.iterdir():
            dst = out / src.name
            if src.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.move(str(src), str(dst))
            else:
                os.replace(str(src), str(dst))

        stale_candidates = [
            out / INDEX_FILENAME,
            out / DEFAULT_SAFETENSORS_FILENAME,
            out / "model.kiri.bin",
            out / "cartridge.json",
            out / "atlas.json",
            out / "atlas.html",
            *list(out.glob("model-*-of-*.safetensors")),
        ]
        for stale in stale_candidates:
            if stale.name not in staged_names and stale.exists():
                stale.unlink()
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    return out


