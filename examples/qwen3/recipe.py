#!/usr/bin/env python3
"""Optimize Qwen/Qwen3-0.6B (596M params) using `kiri.Recipe` and `ModelAdapter`.

Run:
    kiri build qwen3 --ckpt models/Qwen3-0.6B -o outputs/qwen3_0.6b_bundle --profile hero --verify --bench
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import kiri
from kiri.kit import ModelAdapter, register_adapter
from examples.qwen3.model import (
    Qwen3ForCausalLM,
    load_qwen3,
    quantize_qwen3_tied_head,
)

MODEL_DIR = Path(os.environ.get("KIRI_QWEN3_DIR", str(_REPO / "models" / "Qwen3-0.6B")))

QWEN3_PROFILES: Dict[str, Dict[str, Any]] = {
    "hero": {
        "description": "Qwen3-0.6B balanced W4/2bit Col-Trellis with tied 4-bit embed/lm_head",
        "default": "4bit",
        "group_size": 128,
        "head_bits": 4,
    },
    "compact": {
        "description": "Qwen3-0.6B compact 1.5bit/2bit Col-Trellis + tied 4-bit embed/lm_head",
        "default": "2bit",
        "rules": {
            "model.layers.0.*": "4bit",
            "model.layers.1.*": "4bit",
            "model.layers.26.*": "4bit",
            "model.layers.27.*": "4bit",
        },
        "group_size": 64,
        "head_bits": 4,
    },
}

_CALIB_TEXTS: List[str] = [
    "The quick brown fox jumps over the lazy dog in a sunny afternoon meadow.",
    "def fibonacci(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "Quantum error correction encodes logical qubits into entangled physical states.",
    "日本の首都は東京であり、多くの文化施設や研究機関が集まっています。",
]


def _encode_calib(model_dir: Path, device: torch.device) -> List[torch.Tensor]:
    tok_path = model_dir / "tokenizer.json"
    if tok_path.is_file():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_path))
        return [torch.tensor([tok.encode(t).ids], dtype=torch.long, device=device) for t in _CALIB_TEXTS]
    return [torch.randint(1, 60, (1, 16), dtype=torch.long, device=device) for _ in range(4)]


@torch.no_grad()
def eval_qwen3(model: Qwen3ForCausalLM, batches: Sequence[torch.Tensor], device: torch.device) -> Dict[str, Any]:
    model.eval()
    nlls: List[float] = []
    for ids in batches:
        ids = ids.to(device)
        out = model(ids)
        logits = out[0] if isinstance(out, tuple) else out
        nll = float(F.cross_entropy(logits[0, :-1].float(), ids[0, 1:]).item())
        nlls.append(nll)
    mean_nll = sum(nlls) / max(1, len(nlls))
    return {"nll": round(mean_nll, 4), "ppl": round(float(torch.exp(torch.tensor(min(20.0, mean_nll))).item()), 3)}


@register_adapter
class Qwen3Recipe(ModelAdapter):
    name = "qwen3"
    description = "Qwen3ForCausalLM single-function prefill + KV-cache decode_step"
    default_function = "decode_step"
    default_ckpt = str(MODEL_DIR)
    profiles = QWEN3_PROFILES

    def load(self, ckpt: Any, **kwargs: Any) -> Qwen3ForCausalLM:
        return load_qwen3(Path(ckpt).expanduser(), device="cpu", dtype=torch.float32)

    def optimize(
        self,
        model: Qwen3ForCausalLM,
        *,
        profile: Optional[str] = None,
        polish: bool = False,
        device: str = "auto",
        **kwargs: Any,
    ) -> Qwen3ForCausalLM:
        prof = QWEN3_PROFILES.get(profile or "hero", QWEN3_PROFILES["hero"])
        dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
        model = model.to(dev).eval()
        batches = _encode_calib(MODEL_DIR, dev)
        rules = dict(prof.get("rules") or {})
        rules["model.embed_tokens"] = "keep"
        rules["lm_head"] = "keep"
        kiri.Recipe(model, name="qwen3").quantize(
            default=str(prof.get("default", "4bit")),
            rules=rules,
            group_size=int(prof.get("group_size", 128)),
            scale_quant="uint8_row",
            calibrate=lambda m: [m(b) for b in batches],
        )
        quantize_qwen3_tied_head(model, bits=int(prof.get("head_bits", 4)))
        _ = polish, kwargs
        return model.to("cpu").eval()

    def export(self, model: Qwen3ForCausalLM, out_dir: Any, *, activation_dtype: str = "f32", **kwargs: Any) -> Dict[str, Any]:
        from examples.qwen3.export import export_qwen3_bundle

        return export_qwen3_bundle(model, out_dir, activation_dtype=activation_dtype, **kwargs)

    def verify(self, model: Qwen3ForCausalLM, bundle_dir: Any, *, device: str = "auto", **kwargs: Any) -> Dict[str, Any]:
        from examples.qwen3.export import verify_qwen3_bundle

        return verify_qwen3_bundle(model, bundle_dir, device=device)

    def evaluate(self, model: Qwen3ForCausalLM, **kwargs: Any) -> Dict[str, Any]:
        dev = torch.device(kwargs.get("device", "cpu"))
        return eval_qwen3(model.to(dev), _encode_calib(MODEL_DIR, dev), dev)

    def bench_kwargs(self) -> Dict[str, Any]:
        return {"generate": 8, "prompt": "1,2,3,4"}


adapter = Qwen3Recipe()
