"""Pure-PyTorch Qwen3ForCausalLM loader & KIRI site adapter (zero `transformers` dependency).

Supports Qwen/Qwen3-0.6B (28 layers, d=1024, ff=3072, GQA 16Q/8KV, head_dim=128,
QK-RMSNorm, RoPE theta=1e6, SwiGLU, tied 151,936 vocab) directly from `config.json`
and `model.safetensors`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from kiri.sites import CircuitSite, NeuronSite, SubspaceSite


@dataclass
class Qwen3Config:
    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 40960
    tie_word_embeddings: bool = True
    eos_token_id: int = 151645
    bos_token_id: int = 151643

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Qwen3Config":
        eos = d.get("eos_token_id", 151645)
        if isinstance(eos, list):
            eos = int(eos[0])
        return cls(
            vocab_size=int(d.get("vocab_size", 151936)),
            hidden_size=int(d.get("hidden_size", 1024)),
            intermediate_size=int(d.get("intermediate_size", 3072)),
            num_hidden_layers=int(d.get("num_hidden_layers", 28)),
            num_attention_heads=int(d.get("num_attention_heads", 16)),
            num_key_value_heads=int(d.get("num_key_value_heads", 8)),
            head_dim=int(d.get("head_dim", 128)),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-6)),
            rope_theta=float(d.get("rope_theta", 1000000.0)),
            max_position_embeddings=int(d.get("max_position_embeddings", 40960)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", True)),
            eos_token_id=int(eos),
            bos_token_id=int(d.get("bos_token_id", 151643)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_type": "qwen3",
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "max_position_embeddings": self.max_position_embeddings,
            "tie_word_embeddings": self.tie_word_embeddings,
            "eos_token_id": self.eos_token_id,
            "bos_token_id": self.bos_token_id,
        }


class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(x.dtype) * self.weight.to(x.dtype)


def _apply_rope_half(x: torch.Tensor, pos_offset: int, theta: float) -> torch.Tensor:
    """Apply NeoX half-split RoPE to `(B, H, T, D)`."""
    _, _, t, d = x.shape
    half = d // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * (2.0 / d)))
    pos = torch.arange(pos_offset, pos_offset + t, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, half)
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    y = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return y.to(x.dtype)


class Qwen3Attention(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.rope_theta = cfg.rope_theta
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = Qwen3RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        *,
        pos_offset: int = 0,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(b, t, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(b, t, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)  # (B, Hq, T, Dh)
        k = self.k_norm(k).transpose(1, 2)  # (B, Hkv, T, Dh)
        v = v.transpose(1, 2)

        q = _apply_rope_half(q, pos_offset=pos_offset, theta=self.rope_theta)
        k = _apply_rope_half(k, pos_offset=pos_offset, theta=self.rope_theta)

        if kv_cache is not None:
            k_full = torch.cat([kv_cache[0], k], dim=2)
            v_full = torch.cat([kv_cache[1], v], dim=2)
        else:
            k_full, v_full = k, v

        if self.num_heads != self.num_kv_heads:
            rep = self.num_heads // self.num_kv_heads
            k_att = k_full.repeat_interleave(rep, dim=1)
            v_att = v_full.repeat_interleave(rep, dim=1)
        else:
            k_att, v_att = k_full, v_full

        is_causal = (t > 1 and kv_cache is None)
        if t > 1 and kv_cache is not None:
            t_kv = k_full.shape[2]
            qi = torch.arange(t, device=x.device)[:, None]
            ki = torch.arange(t_kv, device=x.device)[None, :]
            mask = torch.where(ki + t <= qi + t_kv, 0.0, float("-inf")).to(dtype=q.dtype)
            out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=is_causal)

        out = out.transpose(1, 2).contiguous().view(b, t, self.num_heads * self.head_dim)
        return self.o_proj(out), (k_full, v_full)


class Qwen3MLP(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.input_layernorm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = Qwen3Attention(cfg)
        self.post_attention_layernorm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = Qwen3MLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        *,
        pos_offset: int = 0,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_kv = self.self_attn(self.input_layernorm(x), pos_offset=pos_offset, kv_cache=kv_cache)
        x = x + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, new_kv


class Qwen3Model(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        pos_offset: int = 0,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        h = self.embed_tokens(input_ids)
        # Cast embedding output to match layer norm / projection dtype
        w_dt = self.norm.weight.dtype
        if h.dtype != w_dt:
            h = h.to(w_dt)
        new_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for i, layer in enumerate(self.layers):
            kv_i = past_key_values[i] if past_key_values is not None else None
            h, nkv = layer(h, pos_offset=pos_offset, kv_cache=kv_i)
            new_kvs.append(nkv)
        return self.norm(h), new_kvs


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, cfg: Optional[Qwen3Config] = None) -> None:
        super().__init__()
        self.config = cfg if cfg is not None else Qwen3Config()
        self.model = Qwen3Model(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        pos_offset: int = 0,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_kv: bool = False,
        last_only: bool = False,
    ) -> Any:
        h, new_kvs = self.model(input_ids, pos_offset=pos_offset, past_key_values=past_key_values)
        if last_only:
            h = h[:, -1:, :]
        logits = self.lm_head(h)
        if return_kv:
            return logits, new_kvs
        return logits


def load_qwen3(
    model_dir: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float16,
) -> Qwen3ForCausalLM:
    """Load Qwen3ForCausalLM directly from `config.json` + single or sharded `.safetensors` (no transformers needed)."""
    p = Path(model_dir)
    cfg = Qwen3Config.from_dict(json.loads((p / "config.json").read_text(encoding="utf-8")))
    model = Qwen3ForCausalLM(cfg)
    single_st = p / "model.safetensors"
    if single_st.is_file():
        sd = load_file(str(single_st), device="cpu")
    else:
        shards = sorted(p.glob("model-*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No model.safetensors or model-*.safetensors found in {p}")
        sd = {}
        for sh in shards:
            sd.update(load_file(str(sh), device="cpu"))
    if cfg.tie_word_embeddings and "lm_head.weight" not in sd and "model.embed_tokens.weight" in sd:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Qwen3 load mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}")
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    return model.to(device=device, dtype=dtype).eval()


def extract_qwen3_sites(
    model: Qwen3ForCausalLM,
    *,
    min_neuron_ratio: float = 0.25,
    min_subspace_ratio: float = 1.0,
) -> List[CircuitSite]:
    """Extract ordered typed CircuitSites (28x SwiGLU NeuronSite + 112x Attn SubspaceSite)."""
    sites: List[CircuitSite] = []
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(attn, pname, None)
            if isinstance(mod, nn.Linear):
                sites.append(
                    SubspaceSite(
                        name=f"layer.{i}.attn.{pname}",
                        stage=i,
                        group="self_attn",
                        module=mod,
                        path=f"model.layers.{i}.self_attn.{pname}",
                        min_keep_ratio=min_subspace_ratio,
                    )
                )
        mlp = layer.mlp
        if hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj") and hasattr(mlp, "gate_proj"):
            sites.append(
                NeuronSite(
                    name=f"layer.{i}.mlp",
                    stage=i,
                    group="mlp",
                    up_module=mlp.up_proj,
                    down_module=mlp.down_proj,
                    gate_module=mlp.gate_proj,
                    up_path=f"model.layers.{i}.mlp.up_proj",
                    down_path=f"model.layers.{i}.mlp.down_proj",
                    gate_path=f"model.layers.{i}.mlp.gate_proj",
                    min_keep_ratio=min_neuron_ratio,
                )
            )
    return sites


@torch.no_grad()
def quantize_qwen3_tied_head(
    model: Qwen3ForCausalLM,
    *,
    bits: int = 4,
    mode: Optional[str] = None,
    group_size: int = 128,
    fwht_block_size: int = 128,
    scale_quant: str = "uint8_row",
) -> Dict[str, Any]:
    """Quantize tied `model.embed_tokens` + `lm_head` to a single shared quantized tensor (stored ONCE!).

    Supports integer `bits in (4, 8)` (`mode="4bit"` / `"8bit"`) as well as E8 lattice modes
    (`mode="1.5bit"` / `"2bit"` / `"2.5bit"` / `"3bit"` / `"e8-1.5bit"` / `"e8-2bit"` / `"e8-2.5bit"`).
    """
    from kiri.quant import QuantSpec, QuantizedEmbedding, QuantizedLinear, pack_int4, quantize_groupwise_rtn

    emb = model.model.embed_tokens
    if not isinstance(emb, nn.Embedding):
        return {"skipped": True}

    eff_mode = (mode or f"{bits}bit").strip().lower()
    if eff_mode in ("4bit", "8bit"):
        bits = 4 if eff_mode == "4bit" else 8
        w = emb.weight.detach()
        dev = w.device
        v_sz, d_model = int(w.shape[0]), int(w.shape[1])

        spec = QuantSpec(bits=bits, group_size=group_size, symmetric=True, scale_bits=16, mse_scale_search=True)
        chunk = 16384
        q_parts: List[torch.Tensor] = []
        s_parts: List[torch.Tensor] = []
        for r0 in range(0, v_sz, chunk):
            r1 = min(v_sz, r0 + chunk)
            res = quantize_groupwise_rtn(w[r0:r1].float(), spec)
            if bits == 4:
                q_parts.append(pack_int4(res.q_int, symmetric=True))
            else:
                q_parts.append(res.q_int.to(torch.int8))
            s_parts.append(res.scales.to(torch.float16))

        q_full = torch.cat(q_parts, dim=0).to(dev).contiguous()
        s_full = torch.cat(s_parts, dim=0).to(dev).contiguous()

        if bits == 4:
            q_lm = QuantizedLinear(d_model, v_sz, spec, qweight_packed=q_full, scales=s_full, bias=None)
            q_emb = QuantizedEmbedding(
                v_sz, d_model, qweight_packed=q_full, scales=s_full, bits=4, group_size=group_size
            )
        else:
            q_lm = QuantizedLinear(d_model, v_sz, spec, q_int=q_full, scales=s_full, bias=None)
            q_emb = QuantizedEmbedding(
                v_sz, d_model, qweight=q_full, scales=s_full, bits=8, group_size=group_size
            )
        assert q_lm.qweight_packed.data_ptr() == q_emb.qweight_packed.data_ptr() if bits == 4 else (
            q_lm.qweight.data_ptr() == q_emb.qweight.data_ptr()
        ), "Tied head weights must share the exact same underlying storage!"
        assert q_lm.scales.data_ptr() == q_emb.scales.data_ptr(), "Tied head scales must share storage!"

        model.model.embed_tokens = q_emb
        model.lm_head = q_lm
        shared_bytes = int(q_full.numel() * q_full.element_size() + s_full.numel() * s_full.element_size())
        return {"mode": eff_mode, "bits": bits, "group_size": group_size, "shared_mb": round(shared_bytes / 1e6, 2)}

    # E8 lattice tied embedding + lm_head (shares codes/scales/scale_row with zero duplication!)
    e8_bpb = {
        "1bit": 8, "e8-1bit": 8,
        "1.5bit": 12, "e8-1.5bit": 12,
        "2bit": 16, "e8-2bit": 16,
        "2.5bit": 20, "e8-2.5bit": 20,
        "3bit": 24, "e8-3bit": 24,
    }
    if eff_mode not in e8_bpb:
        raise ValueError(f"Unsupported tied head mode: {eff_mode!r}")

    from kiri.kit import SeedVQEmbedding
    from kiri.seed_vq import SeedVQLinear, SeedVQSpec

    w = emb.weight.detach()
    dev = w.device
    v_sz, d_model = int(w.shape[0]), int(w.shape[1])
    eff_fwht = int(fwht_block_size)
    while eff_fwht >= 8 and (d_model % eff_fwht != 0):
        eff_fwht //= 2
    if d_model % eff_fwht != 0:
        eff_fwht = 0
    spec = SeedVQSpec(
        bits_per_block=e8_bpb[eff_mode],
        group_size=group_size,
        use_fwht=(eff_fwht >= 8),
        fwht_block_size=eff_fwht,
        scale_quant=scale_quant,
    )
    q_emb = SeedVQEmbedding.from_embedding(emb, spec, chunk_rows=16384, device=dev)
    q_lm = SeedVQLinear(
        in_features=d_model,
        out_features=v_sz,
        spec=spec,
        codes=q_emb.codes,
        scales=q_emb.scales,
        scale_row=q_emb.scale_row,
        bias=None,
    )
    assert q_lm.codes.data_ptr() == q_emb.codes.data_ptr(), "Tied E8 head codes must share storage!"
    assert q_lm.scales.data_ptr() == q_emb.scales.data_ptr(), "Tied E8 head scales must share storage!"
    model.model.embed_tokens = q_emb
    model.lm_head = q_lm
    shared_bytes = int(
        q_emb.codes.numel() * q_emb.codes.element_size()
        + q_emb.scales.numel() * q_emb.scales.element_size()
        + (q_emb.scale_row.numel() * q_emb.scale_row.element_size() if q_emb.scale_row is not None else 0)
    )
    return {"mode": eff_mode, "group_size": group_size, "shared_mb": round(shared_bytes / 1e6, 2)}


@torch.no_grad()
def generate_qwen3_greedy(
    model: Qwen3ForCausalLM,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 64,
    stop_ids: Sequence[int] = (151645, 151643),
) -> List[int]:
    """Run KV-cached greedy generation with `Qwen3ForCausalLM`."""
    dev = next(model.parameters()).device
    ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=dev)
    logits, kvs = model(ids, pos_offset=0, past_key_values=None, return_kv=True, last_only=True)
    next_tok = int(logits[0, -1].argmax().item())
    out: List[int] = [next_tok]
    pos = len(prompt_ids)
    stops = set(int(x) for x in stop_ids)
    for _ in range(max_new_tokens - 1):
        if next_tok in stops:
            break
        inp = torch.tensor([[next_tok]], dtype=torch.long, device=dev)
        logits, kvs = model(inp, pos_offset=pos, past_key_values=kvs, return_kv=True, last_only=True)
        next_tok = int(logits[0, -1].argmax().item())
        out.append(next_tok)
        pos += 1
    return out
