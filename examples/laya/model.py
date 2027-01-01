"""Pure-PyTorch Laya Typed-Decisions (`convaiinnovations/laya-typed-decisions`) model & tokenizer.

Zero `transformers` dependency: reuses `ModernBertEncoder` from `examples/laya/modernbert.py`
and implements the 2-layer Pre-LN Transformer decision head (ReLU FFN), option-marker scorer
(GELU MLP), act/escalate head (GELU MLP), temperature calibration, and prompt builder matching
`NandhaKishorM/laya`'s `DecisionModel` mathematically.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from examples.laya.modernbert import ModernBertEncoder

QTYPES: Dict[str, int] = {"choice": 0, "score": 1, "noul": 2}
QTYPE_NAMES: Dict[int, str] = {v: k for k, v in QTYPES.items()}
_DEFAULT_NOUL_LABELS: Dict[str, str] = {"false": "false", "true": "true"}


def serialize_state(state: Union[str, dict, list]) -> str:
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False)


def render_criterion(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "), default=str)


def _resolve_noul_labels(labels: Optional[Mapping[str, str]] = None) -> Tuple[str, str]:
    if labels is None:
        labels = _DEFAULT_NOUL_LABELS
    if not isinstance(labels, Mapping) or set(labels.keys()) != {"false", "true"}:
        raise ValueError("noul labels must be a mapping with keys {'false', 'true'}")
    return str(labels["false"]), str(labels["true"])


def render_options(q: Mapping[str, Any]) -> List[str]:
    """Render option texts in label-index order. Noul semantic order is always [false, true]."""
    t = str(q["t"])
    crit = q.get("crit")
    if t != "noul" and "labels" in q:
        raise ValueError("labels is only supported for noul questions")
    if t == "choice":
        assert isinstance(crit, Mapping)
        return [
            str(k) if v is None or v == "" else f"{k}: {render_criterion(v)}"
            for k, v in crit.items()
        ]
    if t == "score":
        assert isinstance(crit, Sequence) and not isinstance(crit, (str, bytes))
        return [f"level {i}: {render_criterion(c)}" for i, c in enumerate(crit)]
    crit_map = crit if isinstance(crit, Mapping) else {}
    false_label, true_label = _resolve_noul_labels(q.get("labels"))
    false_crit = crit_map.get("false")
    true_crit = crit_map.get("true")
    return [
        false_label
        + ": "
        + (render_criterion(false_crit) if false_crit not in (None, "") else "no, the statement does not hold"),
        true_label
        + ": "
        + (render_criterion(true_crit) if true_crit not in (None, "") else "yes, the statement holds"),
    ]


class LayaTokenizer:
    """Thin zero-`transformers` wrapper around `tokenizers.Tokenizer`."""

    def __init__(self, tokenizer_json_path: Union[str, Path], tokenizer_config_path: Optional[Union[str, Path]] = None) -> None:
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(tokenizer_json_path))
        # Ensure truncation/padding are disabled by default for exact token assembly
        self.tok.no_truncation()
        self.tok.no_padding()

        cfg: Dict[str, Any] = {}
        if tokenizer_config_path is not None and Path(tokenizer_config_path).is_file():
            cfg = json.loads(Path(tokenizer_config_path).read_text(encoding="utf-8"))

        def _tok_str(key: str, default: str) -> str:
            v = cfg.get(key, default)
            if isinstance(v, Mapping):
                v = v.get("content", default)
            return str(v)

        self.cls_token = _tok_str("cls_token", "[CLS]")
        self.sep_token = _tok_str("sep_token", "[SEP]")
        self.pad_token = _tok_str("pad_token", "[PAD]")
        self.mask_token = _tok_str("mask_token", "[MASK]")

        def _require_id(tok_str: str) -> int:
            tid = self.tok.token_to_id(tok_str)
            if tid is None:
                raise ValueError(f"Special token {tok_str!r} not found in tokenizer vocabulary")
            return int(tid)

        self.cls_token_id = _require_id(self.cls_token)
        self.sep_token_id = _require_id(self.sep_token)
        self.pad_token_id = _require_id(self.pad_token)
        self.mask_token_id = _require_id(self.mask_token)

    def encode_ids(self, text: str, max_length: Optional[int] = None) -> List[int]:
        ids = list(self.tok.encode(text, add_special_tokens=False).ids)
        if max_length is not None:
            ids = ids[: int(max_length)]
        return ids

    @classmethod
    def from_model_dir(cls, model_dir: Union[str, Path]) -> "LayaTokenizer":
        p = Path(model_dir)
        tok_dir = p / "tokenizer" if (p / "tokenizer" / "tokenizer.json").is_file() else p
        tok_json = tok_dir / "tokenizer.json"
        tok_cfg = tok_dir / "tokenizer_config.json"
        return cls(tok_json, tok_cfg if tok_cfg.is_file() else None)


def build_laya_sequence(
    tok: LayaTokenizer,
    state: Union[str, dict, list],
    q: Mapping[str, Any],
    *,
    max_len: int = 1024,
    head_max_len: int = 256,
    option_order: Optional[Sequence[int]] = None,
    truncate_left: bool = False,
) -> Tuple[List[int], List[int]]:
    """Build `[CLS] <type> question: <ins> [SEP] [MASK] opt0 [MASK] opt1 ... [SEP] <state> [SEP]`.

    Matches `laya/common.py:build_sequence` + `build_head` exactly.
    Returns `(input_ids, marker_positions)`.
    """
    mask_tok = tok.mask_token
    opts = render_options(q)
    order = list(option_order) if option_order is not None else list(range(len(opts)))
    ins = str(q["ins"]).replace(mask_tok, " ")
    head_ids = tok.encode_ids(f"{q['t']} question: {ins}")

    opt_ids: List[List[int]] = []
    for i in order:
        opt_tokens = tok.encode_ids(" " + opts[i].replace(mask_tok, " "), max_length=48)
        opt_ids.append([tok.mask_token_id] + opt_tokens)

    opt_budget = head_max_len - sum(len(o) for o in opt_ids)
    if opt_budget < 16:
        per = max(4, (head_max_len - 16) // max(1, len(opt_ids)))
        opt_ids = [o[:per] for o in opt_ids]
        opt_budget = head_max_len - sum(len(o) for o in opt_ids)

    head_ids = head_ids[: max(8, opt_budget)]
    ids = [tok.cls_token_id] + head_ids + [tok.sep_token_id]
    markers: List[int] = []
    for o in opt_ids:
        markers.append(len(ids))
        ids.extend(o)
    ids.append(tok.sep_token_id)

    room = max(0, max_len - len(ids) - 1)
    state_ids = tok.encode_ids(serialize_state(state).replace(mask_tok, " "))
    st = state_ids[max(0, len(state_ids) - room) :] if truncate_left else state_ids[:room]
    ids = ids + st + [tok.sep_token_id]
    ids = ids[:max_len]
    markers = [m for m in markers if m < max_len]
    return ids, markers


def build_laya_attn_biases(
    seq_len: int,
    *,
    local_window: int = 128,
    valid_len: Optional[int] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build additive `(1, 1, S, S)` attention biases (`0.0` attend, `-1e9` masked)."""
    s = int(seq_len)
    half_w = int(local_window) // 2
    idx = torch.arange(s, device=device)

    if valid_len is None or int(valid_len) >= s:
        full_ok = torch.ones((s, s), dtype=torch.bool, device=device)
    else:
        valid_k = idx < int(valid_len)
        full_ok = valid_k[None, :].expand(s, s).clone()
        row_empty = ~full_ok.any(dim=-1, keepdim=True)
        if row_empty.any():
            full_ok = full_ok.masked_fill(row_empty, True)

    if s <= half_w + 1:
        slide_ok = full_ok
    else:
        win = (idx[:, None] - idx[None, :]).abs() <= half_w
        slide_ok = win & full_ok
        row_empty = ~slide_ok.any(dim=-1, keepdim=True)
        if row_empty.any():
            slide_ok = slide_ok.masked_fill(row_empty, True)

    neg = torch.tensor(-1e9, dtype=dtype, device=device)
    zero = torch.tensor(0.0, dtype=dtype, device=device)
    full_bias = torch.where(full_ok, zero, neg)[None, None, :, :]
    slide_bias = torch.where(slide_ok, zero, neg)[None, None, :, :]
    return full_bias, slide_bias


def temp_bucket(qtype: int, num_options: int) -> str:
    qt = int(qtype)
    k = int(num_options)
    if qt == QTYPES["noul"]:
        return "noul:2"
    if qt == QTYPES["score"]:
        return "score:3-5"
    if k <= 2:
        return "choice:2"
    if k <= 5:
        return "choice:3-5"
    if k <= 10:
        return "choice:6-10"
    return "choice:11+"


def resolve_temperature(
    qtype: int,
    num_options: int,
    temperature_by_options: Optional[Mapping[str, float]] = None,
    temperature: Optional[torch.Tensor] = None,
) -> float:
    bucket = temp_bucket(qtype, num_options)
    if temperature_by_options and bucket in temperature_by_options:
        t = float(temperature_by_options[bucket])
    elif temperature is not None:
        t = float(temperature[int(qtype)].item())
    else:
        t = 1.0
    return max(1e-3, t)


def calibrated_probs(
    logits: torch.Tensor,
    qtype: int,
    num_options: int,
    temperature_by_options: Optional[Mapping[str, float]] = None,
    temperature: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    t = resolve_temperature(qtype, num_options, temperature_by_options, temperature)
    return torch.softmax(logits.float() / t, dim=-1)


def compute_act_features(logits: torch.Tensor, marker_mask: torch.Tensor) -> torch.Tensor:
    """Compute the 4 confidence features consumed by `act_head` (`[B, 4]`)."""
    masked_logits = logits.float().masked_fill(~marker_mask, -1e4)
    p = torch.softmax(masked_logits, dim=-1)
    k = marker_mask.sum(dim=-1).clamp(min=2).float()
    ent = -(p * torch.log(p.clamp_min(1e-9))).sum(dim=-1) / torch.log(k)
    if p.size(-1) >= 2:
        top2 = p.topk(2, dim=-1).values
    else:
        top1 = p.topk(1, dim=-1).values
        top2 = torch.cat([top1, torch.zeros_like(top1)], dim=-1)
    return torch.stack([top2[:, 0], top2[:, 0] - top2[:, 1], ent, k / 255.0], dim=-1)


class LayaHeadLayer(nn.Module):
    """Explicit Pre-LN TransformerEncoderLayer (ReLU FFN) matching `nn.TransformerEncoderLayer`.

    Uses plain `nn.Linear` + `nn.LayerNorm` + `F.scaled_dot_product_attention` so KIRI
    quantization and Graph IR v2 tracing work natively without `nn.MultiheadAttention`.
    """

    def __init__(self, hidden_size: int = 1024, num_heads: int = 16, ffn_dim: int = 4096, norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.norm1 = nn.LayerNorm(self.hidden_size, eps=norm_eps, bias=True)
        self.in_proj = nn.Linear(self.hidden_size, 3 * self.hidden_size, bias=True)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.norm2 = nn.LayerNorm(self.hidden_size, eps=norm_eps, bias=True)
        self.linear1 = nn.Linear(self.hidden_size, ffn_dim, bias=True)
        self.linear2 = nn.Linear(ffn_dim, self.hidden_size, bias=True)

    def forward(self, x: torch.Tensor, attn_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        qkv = self.in_proj(h).reshape(b, s, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        y = y.transpose(1, 2).reshape(b, s, d)
        x = x + self.out_proj(y)
        x = x + self.linear2(F.relu(self.linear1(self.norm2(x))))
        return x


class LayaDecisionModel(nn.Module):
    """Pure-PyTorch `convaiinnovations/laya-typed-decisions` model."""

    def __init__(
        self,
        encoder_config: Dict[str, Any],
        agent_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.encoder_config = dict(encoder_config)
        self.agent_config = dict(agent_config or {})
        self.encoder = ModernBertEncoder(self.encoder_config)
        d = int(encoder_config["hidden_size"])
        head_layers = int(self.agent_config.get("head_layers", 2))
        n_act = len(self.agent_config.get("act_costs", {"escalate": 0.5})) + 1
        nhead = max(1, d // 64)
        self.hidden_size = d
        self.local_attention = int(encoder_config.get("local_attention", 128))
        self.max_len = int(self.agent_config.get("max_len", 1024))
        self.head_max_len = int(self.agent_config.get("head_max_len", 256))

        self.head = nn.ModuleList(
            [LayaHeadLayer(hidden_size=d, num_heads=nhead, ffn_dim=4 * d, norm_eps=1e-5) for _ in range(head_layers)]
        )
        self.type_emb = nn.Embedding(3, d)
        self.scorer = nn.Sequential(
            nn.LayerNorm(d, eps=1e-5, bias=True),
            nn.Linear(d, d, bias=True),
            nn.GELU(),
            nn.Linear(d, 1, bias=True),
        )
        self.act_head = nn.Sequential(
            nn.Linear(d + 4, 256, bias=True),
            nn.GELU(),
            nn.Linear(256, n_act, bias=True),
        )
        self.register_buffer("temperature", torch.ones(3, dtype=torch.float32))
        self.temperature_by_options: Dict[str, float] = {
            str(k): float(v)
            for k, v in (self.agent_config.get("temperature_by_options") or {}).items()
        }

    def encode_and_head(
        self,
        input_ids: torch.Tensor,
        full_bias: Optional[torch.Tensor],
        slide_bias: Optional[torch.Tensor],
        qtype: torch.Tensor,
    ) -> torch.Tensor:
        """Run ModernBERT encoder + type embedding + 2-layer Pre-LN decision head."""
        h = self.encoder.emb_norm(self.encoder.tok_embeddings(input_ids))
        for layer in self.encoder.layers:
            # Match ModernBertEncoder layer math cleanly using additive attention biases
            mask = full_bias if layer.attn.is_global else slide_bias
            h = layer(h, full_attn_mask=mask, sliding_attn_mask=mask)
        h = self.encoder.final_norm(h)
        h = h + self.type_emb(qtype)[:, None, :].to(dtype=h.dtype)
        for hlayer in self.head:
            h = hlayer(h, attn_bias=full_bias)
        return h

    def forward_decide(
        self,
        input_ids: torch.Tensor,
        full_bias: Optional[torch.Tensor],
        slide_bias: Optional[torch.Tensor],
        qtype: torch.Tensor,
        marker_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run full encoder + head + marker gather + scorer. Returns `(option_logits, pooled_cls)`."""
        h = self.encode_and_head(input_ids, full_bias, slide_bias, qtype)
        m = torch.gather(h, 1, marker_idx)
        option_logits = self.scorer(m).squeeze(-1).float()
        pooled_cls = h[:, 0, :].float()
        return option_logits, pooled_cls

    def forward_act(self, act_input: torch.Tensor) -> torch.Tensor:
        w_dt = self.act_head[0].weight.dtype if hasattr(self.act_head[0], "weight") else torch.float32
        return self.act_head(act_input.to(dtype=w_dt)).float()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        marker_pos: torch.Tensor,
        marker_mask: torch.Tensor,
        qtype: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Match `NandhaKishorM/laya`'s `DecisionModel.forward` interface."""
        b, s = input_ids.shape
        device = input_ids.device
        dt = self.encoder.emb_norm.weight.dtype if hasattr(self.encoder.emb_norm, "weight") else torch.float32
        mask_bool = attention_mask.to(dtype=torch.bool)
        if b == 1 and bool(mask_bool.all().item()):
            full_bias, slide_bias = build_laya_attn_biases(
                s, local_window=self.local_attention, valid_len=s, device=device, dtype=dt
            )
        else:
            idx = torch.arange(s, device=device)
            half_w = self.local_attention // 2
            full_ok = mask_bool[:, None, None, :].expand(b, 1, s, s).clone()
            row_empty = ~full_ok.any(dim=-1, keepdim=True)
            if row_empty.any():
                full_ok = full_ok.masked_fill(row_empty, True)
            if s <= half_w + 1:
                slide_ok = full_ok
            else:
                win = (idx[:, None] - idx[None, :]).abs() <= half_w
                slide_ok = win[None, None, :, :] & full_ok
                row_empty = ~slide_ok.any(dim=-1, keepdim=True)
                if row_empty.any():
                    slide_ok = slide_ok.masked_fill(row_empty, True)
            neg = torch.tensor(-1e9, dtype=dt, device=device)
            zero = torch.tensor(0.0, dtype=dt, device=device)
            full_bias = torch.where(full_ok, zero, neg)
            slide_bias = torch.where(slide_ok, zero, neg)

        marker_idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, self.hidden_size)
        raw_logits, pooled_cls = self.forward_decide(input_ids, full_bias, slide_bias, qtype, marker_idx)
        logits = raw_logits.masked_fill(~marker_mask.to(dtype=torch.bool), -1e4)
        feats = compute_act_features(logits.detach(), marker_mask.to(dtype=torch.bool))
        act_input = torch.cat([pooled_cls, feats], dim=-1)
        act_logits = self.forward_act(act_input)
        return logits, act_logits

    def load_from_state(self, state: Mapping[str, torch.Tensor], *, dtype: torch.dtype = torch.float32) -> None:
        """Load weights from `convaiinnovations/laya-typed-decisions/model.safetensors`."""
        used: set[str] = set()

        def _take(key: str) -> torch.Tensor:
            if key not in state:
                raise KeyError(f"Missing tensor in Laya checkpoint: {key!r}")
            used.add(key)
            return state[key]

        # 1. Encoder (ModernBERT-large)
        self.encoder.tok_embeddings.weight.data.copy_(_take("encoder.embeddings.tok_embeddings.weight").to(dtype))
        self.encoder.emb_norm.weight.data.copy_(_take("encoder.embeddings.norm.weight").to(dtype))
        self.encoder.final_norm.weight.data.copy_(_take("encoder.final_norm.weight").to(dtype))
        for i, layer in enumerate(self.encoder.layers):
            lp = f"encoder.layers.{i}."
            if i > 0:
                layer.attn_norm.weight.data.copy_(_take(f"{lp}attn_norm.weight").to(dtype))
            layer.attn.Wqkv.weight.data.copy_(_take(f"{lp}attn.Wqkv.weight").to(dtype))
            layer.attn.Wo.weight.data.copy_(_take(f"{lp}attn.Wo.weight").to(dtype))
            layer.mlp_norm.weight.data.copy_(_take(f"{lp}mlp_norm.weight").to(dtype))
            wi = _take(f"{lp}mlp.Wi.weight").to(dtype)
            w_act, w_gate = wi.chunk(2, dim=0)
            layer.mlp.w_act.weight.data.copy_(w_act)
            layer.mlp.w_gate.weight.data.copy_(w_gate)
            layer.mlp.Wo.weight.data.copy_(_take(f"{lp}mlp.Wo.weight").to(dtype))

        # 2. Decision Head (2-layer Pre-LN TransformerEncoderLayer with ReLU)
        for i, hlayer in enumerate(self.head):
            hp = f"head.layers.{i}."
            hlayer.norm1.weight.data.copy_(_take(f"{hp}norm1.weight").to(dtype))
            hlayer.norm1.bias.data.copy_(_take(f"{hp}norm1.bias").to(dtype))
            hlayer.in_proj.weight.data.copy_(_take(f"{hp}self_attn.in_proj_weight").to(dtype))
            hlayer.in_proj.bias.data.copy_(_take(f"{hp}self_attn.in_proj_bias").to(dtype))
            hlayer.out_proj.weight.data.copy_(_take(f"{hp}self_attn.out_proj.weight").to(dtype))
            hlayer.out_proj.bias.data.copy_(_take(f"{hp}self_attn.out_proj.bias").to(dtype))
            hlayer.norm2.weight.data.copy_(_take(f"{hp}norm2.weight").to(dtype))
            hlayer.norm2.bias.data.copy_(_take(f"{hp}norm2.bias").to(dtype))
            hlayer.linear1.weight.data.copy_(_take(f"{hp}linear1.weight").to(dtype))
            hlayer.linear1.bias.data.copy_(_take(f"{hp}linear1.bias").to(dtype))
            hlayer.linear2.weight.data.copy_(_take(f"{hp}linear2.weight").to(dtype))
            hlayer.linear2.bias.data.copy_(_take(f"{hp}linear2.bias").to(dtype))

        # 3. Type embedding, Scorer, Act Head, Temperature
        self.type_emb.weight.data.copy_(_take("type_emb.weight").to(dtype))

        self.scorer[0].weight.data.copy_(_take("scorer.0.weight").to(dtype))
        self.scorer[0].bias.data.copy_(_take("scorer.0.bias").to(dtype))
        self.scorer[1].weight.data.copy_(_take("scorer.1.weight").to(dtype))
        self.scorer[1].bias.data.copy_(_take("scorer.1.bias").to(dtype))
        self.scorer[3].weight.data.copy_(_take("scorer.3.weight").to(dtype))
        self.scorer[3].bias.data.copy_(_take("scorer.3.bias").to(dtype))

        self.act_head[0].weight.data.copy_(_take("act_head.0.weight").to(dtype))
        self.act_head[0].bias.data.copy_(_take("act_head.0.bias").to(dtype))
        self.act_head[2].weight.data.copy_(_take("act_head.2.weight").to(dtype))
        self.act_head[2].bias.data.copy_(_take("act_head.2.bias").to(dtype))

        self.temperature.data.copy_(_take("temperature").to(torch.float32))

        unused = sorted(set(state.keys()) - used)
        if unused:
            raise ValueError(f"Unexpected unused tensors in Laya checkpoint: {unused}")

    @torch.no_grad()
    def predict(
        self,
        tok: LayaTokenizer,
        state: Union[str, dict, list],
        question: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Run a single typed decision query and return calibrated probabilities + act decision."""
        self.eval()
        dev = next(self.parameters()).device
        ids, markers = build_laya_sequence(
            tok,
            state,
            question,
            max_len=self.max_len,
            head_max_len=self.head_max_len,
        )
        qt = QTYPES[str(question["t"])]
        input_ids = torch.tensor([ids], dtype=torch.long, device=dev)
        attn_mask = torch.ones((1, len(ids)), dtype=torch.long, device=dev)
        marker_pos = torch.tensor([markers], dtype=torch.long, device=dev)
        marker_mask = torch.ones((1, len(markers)), dtype=torch.bool, device=dev)
        qtype_t = torch.tensor([qt], dtype=torch.long, device=dev)

        logits, act_logits = self.forward(input_ids, attn_mask, marker_pos, marker_mask, qtype_t)
        probs = calibrated_probs(logits[0], qt, len(markers), self.temperature_by_options, self.temperature)
        act_probs = torch.softmax(act_logits[0].float(), dim=-1)
        return {
            "logits": logits[0].cpu(),
            "probs": probs.cpu(),
            "act_logits": act_logits[0].cpu(),
            "act_probs": act_probs.cpu(),
            "pred_idx": int(probs.argmax().item()),
            "act_idx": int(act_probs.argmax().item()),
            "markers": markers,
            "input_ids": ids,
        }


def load_laya(
    model_dir: Union[str, Path],
    *,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
) -> LayaDecisionModel:
    """Load `convaiinnovations/laya-typed-decisions` from a local directory."""
    p = Path(model_dir).expanduser()
    enc_cfg = json.loads((p / "encoder" / "config.json").read_text(encoding="utf-8"))
    agent_cfg_path = p / "rl_agent_config.json"
    agent_cfg = json.loads(agent_cfg_path.read_text(encoding="utf-8")) if agent_cfg_path.is_file() else {}
    model = LayaDecisionModel(enc_cfg, agent_cfg)
    state = load_file(str(p / "model.safetensors"), device="cpu")
    model.load_from_state(state, dtype=dtype)
    return model.to(device=device, dtype=dtype).eval()
