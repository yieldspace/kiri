"""Graph IR v2 exporter & verifier for `convaiinnovations/laya-typed-decisions`.

Exports two functions into a single `kiri_graph.json` + `model.safetensors` bundle:
  - `decide`: `(input_ids, full_bias, slide_bias, qtype, marker_idx) -> (option_logits, pooled_cls)`
    with dynamic axes `S` (sequence length, max 1024) and `M` (number of option markers, max 32).
  - `act_score`: `(act_input: [1, 1028]) -> (act_logits: [1, 2])`
    mapping `[pooled_cls, top1, top1-top2, norm_entropy, k/255]` to act/escalate logits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.kit import bundle_runtime_summary, import_kiri_runtime, prepare_for_export
from examples.laya.model import (
    QTYPES,
    LayaDecisionModel,
    LayaTokenizer,
    build_laya_attn_biases,
    build_laya_sequence,
    calibrated_probs,
    compute_act_features,
)


class _TraceableModernBertLayer(nn.Module):
    def __init__(self, orig: nn.Module, max_seq_len: int) -> None:
        super().__init__()
        kr = import_kiri_runtime()
        self.attn_norm = orig.attn_norm
        self.Wqkv = orig.attn.Wqkv
        self.Wo = orig.attn.Wo
        self.num_heads = int(orig.attn.num_heads)
        self.head_dim = int(orig.attn.head_dim)
        self.is_global = bool(orig.attn.is_global)
        self.rope = kr.RoPE(
            head_dim=self.head_dim,
            max_seq_len=max_seq_len,
            base=float(orig.attn.rope.theta),
            interleaved=False,
            seq_dim=-2,
        )
        self.mlp_norm = orig.mlp_norm
        self.w_act = orig.mlp.w_act
        self.w_gate = orig.mlp.w_gate
        self.mlp_wo = orig.mlp.Wo

    def forward(self, x: torch.Tensor, full_bias: torch.Tensor, slide_bias: torch.Tensor) -> torch.Tensor:
        h = self.attn_norm(x)
        qkv = self.Wqkv(h).reshape(1, -1, 3, self.num_heads * self.head_dim)
        q = self.rope(qkv[:, :, 0:1, :].reshape(1, -1, self.num_heads, self.head_dim).transpose(1, 2))
        k = self.rope(qkv[:, :, 1:2, :].reshape(1, -1, self.num_heads, self.head_dim).transpose(1, 2))
        v = qkv[:, :, 2:3, :].reshape(1, -1, self.num_heads, self.head_dim).transpose(1, 2)
        bias = full_bias if self.is_global else slide_bias
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        y = y.transpose(1, 2).reshape(1, -1, self.num_heads * self.head_dim)
        x = x + self.Wo(y)
        mh = self.mlp_norm(x)
        x = x + self.mlp_wo(F.gelu(self.w_act(mh)) * self.w_gate(mh))
        return x


class _TraceableLayaHeadLayer(nn.Module):
    def __init__(self, orig: nn.Module) -> None:
        super().__init__()
        self.norm1 = orig.norm1
        self.in_proj = orig.in_proj
        self.out_proj = orig.out_proj
        self.norm2 = orig.norm2
        self.linear1 = orig.linear1
        self.linear2 = orig.linear2
        self.num_heads = int(orig.num_heads)
        self.head_dim = int(orig.head_dim)

    def forward(self, x: torch.Tensor, full_bias: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        qkv = self.in_proj(h).reshape(1, -1, 3, self.num_heads * self.head_dim)
        q = qkv[:, :, 0:1, :].reshape(1, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = qkv[:, :, 1:2, :].reshape(1, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = qkv[:, :, 2:3, :].reshape(1, -1, self.num_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=full_bias)
        y = y.transpose(1, 2).reshape(1, -1, self.num_heads * self.head_dim)
        x = x + self.out_proj(y)
        x = x + self.linear2(F.relu(self.linear1(self.norm2(x))))
        return x


class _TraceableLayaDecideWrapper(nn.Module):
    """Single-forward Graph IR wrapper for Laya encoder + decision head + marker gather + scorer."""

    def __init__(self, model: LayaDecisionModel, *, max_seq_len: int) -> None:
        super().__init__()
        bb = model.encoder
        self.tok_embeddings = bb.tok_embeddings
        self.emb_norm = bb.emb_norm
        self.layers = nn.ModuleList([_TraceableModernBertLayer(l, max_seq_len) for l in bb.layers])
        self.final_norm = bb.final_norm
        self.type_emb = model.type_emb
        self.head = nn.ModuleList([_TraceableLayaHeadLayer(hl) for hl in model.head])
        self.scorer = model.scorer

    def forward(
        self,
        input_ids: torch.Tensor,
        full_bias: torch.Tensor,
        slide_bias: torch.Tensor,
        qtype: torch.Tensor,
        marker_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.emb_norm(self.tok_embeddings(input_ids))
        for layer in self.layers:
            h = layer(h, full_bias, slide_bias)
        h = self.final_norm(h)
        t_emb = self.type_emb(qtype).reshape(1, 1, -1)
        h = h + t_emb
        for hlayer in self.head:
            h = hlayer(h, full_bias)
        m = torch.gather(h, 1, marker_idx)
        option_logits = self.scorer(m).squeeze(-1)
        pooled_cls = h[:, 0:1, :].reshape(1, -1)
        return option_logits, pooled_cls


class _TraceableLayaActWrapper(nn.Module):
    """Graph IR wrapper for Laya `act_head`."""

    def __init__(self, model: LayaDecisionModel) -> None:
        super().__init__()
        self.act_head = model.act_head

    def forward(self, act_input: torch.Tensor) -> torch.Tensor:
        return self.act_head(act_input)


def _load_extra_files(model_dir: Optional[Union[str, Path]]) -> Dict[str, bytes]:
    extra: Dict[str, bytes] = {}
    if model_dir is None:
        return extra
    p = Path(model_dir).expanduser()
    tok_json = p / "tokenizer" / "tokenizer.json"
    if not tok_json.is_file():
        tok_json = p / "tokenizer.json"
    if tok_json.is_file():
        extra["tokenizer.json"] = tok_json.read_bytes()
    cfg_json = p / "rl_agent_config.json"
    if cfg_json.is_file():
        extra["rl_agent_config.json"] = cfg_json.read_bytes()
    return extra


def export_laya_bundle(
    model: LayaDecisionModel,
    out_dir: Union[str, Path],
    *,
    max_seq_len: int = 1024,
    max_markers: int = 32,
    activation_dtype: str = "f32",
    model_dir: Optional[Union[str, Path]] = None,
    tokenizer: Optional[LayaTokenizer] = None,
    preferred_backend: str = "cpu",
) -> Dict[str, Any]:
    """Export `LayaDecisionModel` to a v2 `kiri_graph.json` + `model.safetensors` bundle."""
    kr = import_kiri_runtime()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cpu_model = prepare_for_export(model, use_fused_kernels=False)
    d = int(cpu_model.hidden_size)
    max_s = int(max_seq_len)
    max_m = int(max_markers)

    decide_w = _TraceableLayaDecideWrapper(cpu_model, max_seq_len=max_s).eval()
    act_w = _TraceableLayaActWrapper(cpu_model).eval()

    # Non-colliding dummy dimensions: S=23, M=5 (distinct from 1, 3, 16, 64, 1024)
    trace_s = 23
    trace_m = 5
    ex_ids = torch.full((1, trace_s), 10, dtype=torch.long)
    ex_full, ex_slide = build_laya_attn_biases(trace_s, local_window=cpu_model.local_attention, valid_len=trace_s)
    ex_qtype = torch.tensor([0], dtype=torch.long)
    ex_marker_pos = torch.tensor([[2, 6, 10, 14, 18]], dtype=torch.long)
    ex_marker_idx = ex_marker_pos[:, :, None].expand(1, trace_m, d).contiguous()
    ex_act_in = torch.zeros((1, d + 4), dtype=torch.float32)

    special_ids: Dict[str, int] = {
        "cls_token_id": int(cpu_model.encoder_config.get("cls_token_id", 50281)),
        "sep_token_id": int(cpu_model.encoder_config.get("sep_token_id", 50282)),
        "pad_token_id": int(cpu_model.encoder_config.get("pad_token_id", 50283)),
        "mask_token_id": 50284,
    }
    if tokenizer is not None:
        special_ids = {
            "cls_token_id": int(tokenizer.cls_token_id),
            "sep_token_id": int(tokenizer.sep_token_id),
            "pad_token_id": int(tokenizer.pad_token_id),
            "mask_token_id": int(tokenizer.mask_token_id),
        }

    metadata: Dict[str, Any] = {
        "architecture": "laya-typed-decisions",
        "hidden_size": d,
        "local_attention": int(cpu_model.local_attention),
        "max_seq_len": max_s,
        "max_markers": max_m,
        "head_max_len": int(cpu_model.head_max_len),
        "qtypes": dict(QTYPES),
        "temperature": [float(x) for x in cpu_model.temperature.detach().cpu().tolist()],
        "temperature_by_options": dict(cpu_model.temperature_by_options),
        "special_token_ids": special_ids,
    }

    extra_files = _load_extra_files(model_dir)

    res = kr.export_kiri_bundle(
        functions={
            "decide": {
                "model": decide_w,
                "example_inputs": (ex_ids, ex_full, ex_slide, ex_qtype, ex_marker_idx),
                "input_names": ["input_ids", "full_bias", "slide_bias", "qtype", "marker_idx"],
                "output_names": ["option_logits", "pooled_cls"],
                "dynamic_axes": {
                    "input_ids": {1: "S"},
                    "full_bias": {2: "S", 3: "S"},
                    "slide_bias": {2: "S", 3: "S"},
                    "marker_idx": {1: "M"},
                },
                "max_dims": {"S": max_s, "M": max_m},
                "activation_dtype": activation_dtype,
                "preferred_backend": preferred_backend,
            },
            "act_score": {
                "model": act_w,
                "example_inputs": (ex_act_in,),
                "input_names": ["act_input"],
                "output_names": ["act_logits"],
                "activation_dtype": activation_dtype,
                "preferred_backend": preferred_backend,
            },
        },
        out_dir=out_path,
        name="laya-typed-decisions",
        default_function="decide",
        metadata=metadata,
        extra_files=extra_files or None,
    )
    return res


def _arr_metrics(ref: np.ndarray, got: np.ndarray) -> Dict[str, Any]:
    ref_f = np.asarray(ref, dtype=np.float32)
    got_f = np.asarray(got, dtype=np.float32)
    finite = bool(np.isfinite(got_f).all())
    diff = np.abs(ref_f - got_f)
    denom = float(np.linalg.norm(ref_f))
    rel_l2 = float(np.linalg.norm(ref_f - got_f)) / max(denom, 1e-8)
    max_abs = float(diff.max()) if diff.size else 0.0
    return {"finite": finite, "rel_l2": rel_l2, "max_abs_err": max_abs}


@torch.no_grad()
def verify_laya_bundle(
    model: LayaDecisionModel,
    bundle_dir: Union[str, Path],
    *,
    tokenizer: Optional[LayaTokenizer] = None,
    device: str = "auto",
    cases: Optional[Sequence[Tuple[str, Any, Mapping[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Verify exported Laya v2 bundle (`decide` + `act_score`) against PyTorch."""
    kr = import_kiri_runtime()
    cpu_m = model.to("cpu").eval()
    d = int(cpu_m.hidden_size)

    if cases is None:
        cases = [
            (
                "cs_choice",
                {"ticket": "I was charged twice for invoice #4821. Please refund the duplicate charge."},
                {
                    "t": "choice",
                    "ins": "Route this support ticket to the right team.",
                    "crit": {
                        "billing": "Charges, refunds, invoices",
                        "technical": "Bugs, outages, API issues",
                        "sales": "Upgrades, pricing inquiries",
                    },
                },
            ),
            (
                "sec_noul",
                {"log": "Failed SSH login attempts from 203.0.113.42 for user root: 147 attempts in 30s."},
                {"t": "noul", "ins": "Is this evidence of a brute-force attack?"},
            ),
        ]

    if tokenizer is None:
        bundle_p = Path(bundle_dir)
        tok_path = bundle_p / "tokenizer.json"
        if tok_path.is_file():
            tokenizer = LayaTokenizer(tok_path)

    case_reports = []
    all_finite = True
    max_logit_err = 0.0
    max_act_err = 0.0

    with kr.BundleSession.load(Path(bundle_dir) / "kiri_graph.json", device=device) as sess:
        for name, state, q in cases:
            if tokenizer is not None:
                ids, markers = build_laya_sequence(
                    tokenizer, state, q, max_len=cpu_m.max_len, head_max_len=cpu_m.head_max_len
                )
            else:
                ids = [50281, 10, 20, 50282, 50284, 30, 50284, 40, 50284, 50, 50282, 60, 70, 50282]
                markers = [4, 6, 8]
            qt = QTYPES[str(q["t"])]
            s = len(ids)
            m = len(markers)
            fb, sb = build_laya_attn_biases(s, local_window=cpu_m.local_attention, valid_len=s)
            inp_ids = torch.tensor([ids], dtype=torch.long)
            qt_t = torch.tensor([qt], dtype=torch.long)
            m_pos = torch.tensor([markers], dtype=torch.long)
            m_mask = torch.ones((1, m), dtype=torch.bool)
            m_idx = m_pos[:, :, None].expand(1, m, d).contiguous()

            ref_logits, ref_cls = cpu_m.forward_decide(inp_ids, fb, sb, qt_t, m_idx)
            ref_feats = compute_act_features(ref_logits.detach(), m_mask)
            ref_act_in = torch.cat([ref_cls.float(), ref_feats], dim=-1)
            ref_act = cpu_m.forward_act(ref_act_in)

            got_decide = sess.call(
                "decide",
                {
                    "input_ids": inp_ids.numpy(),
                    "full_bias": fb.numpy(),
                    "slide_bias": sb.numpy(),
                    "qtype": qt_t.numpy(),
                    "marker_idx": m_idx.numpy(),
                },
            )
            got_logits = np.asarray(got_decide["option_logits"], dtype=np.float32)
            got_cls = np.asarray(got_decide["pooled_cls"], dtype=np.float32)

            got_act_out = sess.call(
                "act_score",
                {"act_input": ref_act_in.numpy().astype(np.float32)},
            )
            got_act = np.asarray(got_act_out["act_logits"], dtype=np.float32)

            m_logits = _arr_metrics(ref_logits.numpy(), got_logits)
            m_cls = _arr_metrics(ref_cls.numpy(), got_cls)
            m_act = _arr_metrics(ref_act.numpy(), got_act)

            ref_p = calibrated_probs(ref_logits[0], qt, m, cpu_m.temperature_by_options, cpu_m.temperature).numpy()
            got_p = calibrated_probs(
                torch.from_numpy(got_logits[0]), qt, m, cpu_m.temperature_by_options, cpu_m.temperature
            ).numpy()
            prob_max_err = float(np.abs(ref_p - got_p).max())

            all_finite = all_finite and m_logits["finite"] and m_cls["finite"] and m_act["finite"]
            max_logit_err = max(max_logit_err, m_logits["max_abs_err"])
            max_act_err = max(max_act_err, m_act["max_abs_err"])
            case_reports.append(
                {
                    "case": name,
                    "seq_len": s,
                    "num_markers": m,
                    "option_logits": m_logits,
                    "pooled_cls": m_cls,
                    "act_logits": m_act,
                    "prob_max_err": prob_max_err,
                    "pred_match": int(ref_p.argmax()) == int(got_p.argmax()),
                }
            )
        rt_stats = bundle_runtime_summary(sess)

    return {
        "finite": all_finite,
        "all_pred_match": all(r["pred_match"] for r in case_reports),
        "max_logit_err": max_logit_err,
        "max_act_err": max_act_err,
        "cases": case_reports,
        "runtime": rt_stats,
    }
