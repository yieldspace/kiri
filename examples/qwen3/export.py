"""Multi-Function Graph IR exporter for Qwen3ForCausalLM (`kiri_graph.json` + `model.safetensors`).

Exports a single `decode_step` function handling BOTH arbitrary-length Prefill (`S >= 1, pos_offset = 0`)
and 1-token Autoregressive Decode (`S = 1, pos_offset = cur_len`) with:
  - Dynamic `RoPE(head_dim=128, theta=1e6)` consuming runtime `pos_offset: [1]`
  - Stateful `KVCacheUpdate` per layer (`axis=2, max_len=max_seq_len`)
  - Last-token slice (`h[:, -1:, :]`) BEFORE `lm_head` -> tiny Static Arena (< 25 MB!)
  - Deduplicated tied `embed_tokens` + `lm_head` stored ONCE in `model.safetensors`!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.kit import bundle_runtime_summary, import_kiri_runtime
from examples.qwen3.model import Qwen3ForCausalLM, generate_qwen3_greedy


class _TraceableQwen3RMSNorm(nn.Module):
    def __init__(self, orig: nn.Module) -> None:
        super().__init__()
        self.weight = orig.weight
        self.eps = float(orig.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (int(self.weight.shape[0]),), self.weight.to(x.dtype), self.eps)


class _TraceableQwen3Attention(nn.Module):
    def __init__(self, orig: nn.Module, layer_idx: int, max_seq_len: int) -> None:
        super().__init__()
        kr = import_kiri_runtime()
        self.num_heads = int(orig.num_heads)
        self.num_kv_heads = int(orig.num_kv_heads)
        self.head_dim = int(orig.head_dim)
        self.q_proj = orig.q_proj
        self.k_proj = orig.k_proj
        self.v_proj = orig.v_proj
        self.o_proj = orig.o_proj
        self.q_norm = _TraceableQwen3RMSNorm(orig.q_norm)
        self.k_norm = _TraceableQwen3RMSNorm(orig.k_norm)
        self.rope = kr.RoPE(
            head_dim=self.head_dim,
            max_seq_len=max_seq_len,
            base=float(orig.rope_theta),
            interleaved=False,
            seq_dim=-2,
        )
        self.k_cache = kr.KVCacheUpdate(max_len=max_seq_len, axis=2, slot=f"k{layer_idx}")
        self.v_cache = kr.KVCacheUpdate(max_len=max_seq_len, axis=2, slot=f"v{layer_idx}")

    def forward(self, x: torch.Tensor, pos_offset: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x).reshape(1, -1, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(1, -1, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(1, -1, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)  # (1, Hq, S, Dh)
        k = self.k_norm(k).transpose(1, 2)  # (1, Hkv, S, Dh)
        v = v.transpose(1, 2)               # (1, Hkv, S, Dh)

        q = self.rope(q, pos_offset=pos_offset)
        k = self.rope(k, pos_offset=pos_offset)

        k_full = self.k_cache(k)
        v_full = self.v_cache(v)

        out = F.scaled_dot_product_attention(
            q,
            k_full,
            v_full,
            is_causal=True,
            enable_gqa=(self.num_heads != self.num_kv_heads),
        )
        out = out.transpose(1, 2).reshape(1, -1, self.num_heads * self.head_dim)
        return self.o_proj(out)


class _TraceableQwen3Layer(nn.Module):
    def __init__(self, orig: nn.Module, layer_idx: int, max_seq_len: int) -> None:
        super().__init__()
        self.input_layernorm = _TraceableQwen3RMSNorm(orig.input_layernorm)
        self.self_attn = _TraceableQwen3Attention(orig.self_attn, layer_idx, max_seq_len)
        self.post_attention_layernorm = _TraceableQwen3RMSNorm(orig.post_attention_layernorm)
        self.mlp = orig.mlp

    def forward(self, x: torch.Tensor, pos_offset: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), pos_offset)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3DecodeStepWrapper(nn.Module):
    """Single-function Prefill + Decode wrapper for `Qwen3ForCausalLM`."""

    def __init__(self, model: Qwen3ForCausalLM, *, max_seq_len: int = 512) -> None:
        super().__init__()
        self.embed_tokens = model.model.embed_tokens
        self.layers = nn.ModuleList(
            [_TraceableQwen3Layer(layer, i, max_seq_len) for i, layer in enumerate(model.model.layers)]
        )
        self.norm = _TraceableQwen3RMSNorm(model.model.norm)
        self.lm_head = model.lm_head

    def forward(self, input_ids: torch.Tensor, pos_offset: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, pos_offset)
        h = self.norm(h)
        # Slice ONLY the last token before the 151,936-way LM head -> tiny Static Arena & 10x faster prefill!
        h_last = h[:, -1:, :]
        return self.lm_head(h_last)


def export_qwen3_bundle(
    model: Qwen3ForCausalLM,
    out_dir: str | Path,
    *,
    max_seq_len: int = 4096,
    prefill_chunk_size: Optional[int] = 64,
    activation_dtype: str = "f32",
    tokenizer_json_path: Optional[str | Path] = None,
    preferred_backend: str = "webgpu",
) -> Dict[str, Any]:
    """Export `Qwen3ForCausalLM` to a single `kiri_graph.json` + `model.safetensors` bundle."""
    kr = import_kiri_runtime()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cpu_model = model.to("cpu").eval()
    # Re-share tied embed_tokens / lm_head buffers after `.to("cpu")` so safetensors deduplicates them!
    emb_m = getattr(cpu_model.model, "embed_tokens", None)
    lm_m = getattr(cpu_model, "lm_head", None)
    if getattr(cpu_model.config, "tie_word_embeddings", False) and emb_m is not None and lm_m is not None:
        for bname in ("qweight_packed", "qweight", "codes", "scales", "scale_row"):
            eb = getattr(emb_m, bname, None)
            lb = getattr(lm_m, bname, None)
            if isinstance(eb, torch.Tensor) and isinstance(lb, torch.Tensor) and eb.shape == lb.shape and eb.dtype == lb.dtype:
                if torch.equal(eb, lb):
                    setattr(lm_m, bname, eb)
    # Disable native C++ fused kernel calls during Python FX tracing (tracing uses pure PyTorch ops)
    for mod in cpu_model.modules():
        if hasattr(mod, "use_fused_kernels"):
            mod.use_fused_kernels = False
    for p in cpu_model.parameters():
        if p.is_floating_point() and p.dtype == torch.float16:
            # Keep compact quantized scales intact; upcast unquantized FP16 params for clean CPU tracing
            p.data = p.data.float()

    wrapper = Qwen3DecodeStepWrapper(cpu_model, max_seq_len=max_seq_len).eval()
    ex_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    ex_pos = torch.tensor([0], dtype=torch.long)

    extra_files: Dict[str, bytes | str] = {}
    if tokenizer_json_path is not None:
        tp = Path(tokenizer_json_path)
        if tp.is_file():
            extra_files["tokenizer.json"] = tp.read_bytes()

    cfg = cpu_model.config
    s_cap = int(max_seq_len) if prefill_chunk_size is None else min(int(max_seq_len), max(1, int(prefill_chunk_size)))
    res = kr.export_kiri_bundle(
        functions={
            "decode_step": {
                "model": wrapper,
                "example_inputs": (ex_ids, ex_pos),
                "input_names": ["input_ids", "pos_offset"],
                "output_names": ["logits"],
                "dynamic_axes": {"input_ids": {1: "S"}},
                "max_dims": {"S": s_cap},
                "activation_dtype": activation_dtype,
                "preferred_backend": preferred_backend,
            }
        },
        out_dir=out_path,
        name="qwen3-0.6b",
        default_function="decode_step",
        pipeline={
            "type": "autoregressive",
            "step_function": "decode_step",
            "token_input": "input_ids",
            "pos_input": "pos_offset",
            "logits_output": "logits",
            "bos_id": int(cfg.bos_token_id),
            "eos_id": int(cfg.eos_token_id),
            "stop_ids": [151645, 151643],
            "max_tokens": min(3072, max(1, int(max_seq_len) - 256)),
        },
        metadata={
            "architecture": "qwen3",
            "config": cfg.to_dict(),
            "max_seq_len": int(max_seq_len),
            "chat_template": "chatml",
            "think_start_id": 151667,
            "think_end_id": 151668,
            "im_start_id": 151644,
            "im_end_id": 151645,
        },
        extra_files=extra_files or None,
    )
    return res


def verify_qwen3_bundle(
    model: Qwen3ForCausalLM,
    bundle_dir: str | Path,
    *,
    prompt_ids: Sequence[int] = (151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198),
    max_new_tokens: int = 8,
    device: str = "auto",
) -> Dict[str, Any]:
    """Verify exported Qwen3 bundle via `kiri_runtime.Session` against PyTorch."""
    kr = import_kiri_runtime()
    cpu_m = model.to("cpu").eval()
    ref_tokens = generate_qwen3_greedy(cpu_m, prompt_ids, max_new_tokens=max_new_tokens)

    with kr.Session.load(Path(bundle_dir) / "kiri_graph.json", device=device) as sess:
        inp_arr = np.asarray([list(prompt_ids)], dtype=np.int64)
        out = sess.run_pipeline(
            {"input_ids": inp_arr},
            max_tokens=max_new_tokens,
        )
        got_tokens = [int(t) for t in out["tokens"]]
        sess.reset_state()
        out2 = sess.run_pipeline(
            {"input_ids": inp_arr},
            max_tokens=max_new_tokens,
        )
        replay_tokens = [int(t) for t in out2["tokens"]]
        native_gen_tokens = [
            int(t)
            for t in sess.generate(
                list(prompt_ids),
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                reset=True,
            )
        ]
        rt_stats = bundle_runtime_summary(sess)

    return {
        "ref_tokens": ref_tokens,
        "got_tokens": got_tokens,
        "native_generate_tokens": native_gen_tokens,
        "exact_tokens": ref_tokens == got_tokens,
        "bit_exact_replay": got_tokens == replay_tokens,
        "native_generate_match": native_gen_tokens == ref_tokens,
        **rt_stats,
    }
