#!/usr/bin/env python3
"""1-bit Col-Trellis + Low-Rank Residual (LRQ) Benchmark on Laya 421M.

Compares on held-out `EVAL_CASES` (strictly `CALIB_CASES` for calibration/OBQ/LRQ):
  1. plain_1bit          : 1bit Col-Trellis + Asym OBQ (`intra_block=True`)
  2. 1bit_lrq16_w4       : 1bit Col-Trellis + rank=16 INT4 LRQ + Asym OBQ
  3. 1bit_lrq16_w8       : 1bit Col-Trellis + rank=16 INT8 LRQ + Asym OBQ
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from examples.laya.model import load_laya
from examples.laya.recipe import (
    CALIB_CASES,
    DEFAULT_MODEL_DIR,
    EVAL_CASES,
    capture_teacher_refs,
    encode_cases,
    evaluate_laya,
)
from kiri.kit import (
    collect_grams,
    collect_token_counts,
    quantize_blocks_asymmetric,
    quantize_model,
)


def _is_bulk_name(name: str) -> bool:
    if not name.startswith("encoder.layers."):
        return False
    parts = name.split(".")
    if len(parts) < 3:
        return False
    try:
        idx = int(parts[2])
    except ValueError:
        return False
    return 2 <= idx <= 25


def _model_bytes(model: nn.Module) -> Tuple[int, int, int]:
    seen = set()
    total = 0
    bulk = 0
    emb_b = 0
    for pname, t in list(model.named_parameters()) + list(model.named_buffers()):
        parts = pname.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        if parts[-1] in getattr(parent, "_non_persistent_buffers_set", set()):
            continue
        ptr = t.untyped_storage().data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        b = int(t.numel()) * int(t.element_size())
        total += b
        if _is_bulk_name(pname):
            bulk += b
        if pname.startswith("encoder.tok_embeddings"):
            emb_b += b
    return total, bulk, emb_b


def _move_enc(enc_list: List[Dict[str, Any]], dev: torch.device) -> List[Dict[str, Any]]:
    return [{k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in it.items()} for it in enc_list]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--enc-cache", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    dev = torch.device(
        "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    )
    print(f"=== Laya 421M 1bit + LRQ Benchmark (device={dev}) ===", flush=True)

    teacher = load_laya(args.model_dir, device=str(dev), dtype=torch.float32).eval()
    if args.enc_cache is not None and args.enc_cache.is_file():
        blob = torch.load(args.enc_cache, map_location="cpu", weights_only=False)
        calib_enc = _move_enc(blob["calib_enc"], dev)
        eval_enc = _move_enc(blob["eval_enc"], dev)
    else:
        from examples.laya.model import LayaTokenizer

        tok = LayaTokenizer.from_model_dir(args.model_dir)
        kw = dict(
            max_len=teacher.max_len,
            head_max_len=teacher.head_max_len,
            local_window=teacher.local_attention,
            hidden_size=teacher.hidden_size,
        )
        calib_enc = _move_enc(encode_cases(tok, CALIB_CASES, **kw), dev)
        eval_enc = _move_enc(encode_cases(tok, EVAL_CASES, **kw), dev)

    eval_refs = capture_teacher_refs(teacher, eval_enc, device=dev)

    def _calib_fn(m: nn.Module) -> None:
        m.eval()
        with torch.no_grad():
            for item in calib_enc:
                m.forward_decide(
                    item["input_ids"], item["full_bias"], item["slide_bias"],
                    item["qtype_t"], item["marker_idx"],
                )

    tok_counts = collect_token_counts(teacher, _calib_fn)
    base_rules = {
        "encoder.layers.0.*": "4bit",
        "encoder.layers.1.*": "4bit",
        "encoder.layers.26.*": "4bit",
        "encoder.layers.27.*": "4bit",
        "encoder.tok_embeddings": "zipf_4_1",
        "head.*": "4bit",
        "scorer.*": "fp16",
        "act_head.*": "fp16",
        "type_emb": "keep",
    }
    base_model = copy.deepcopy(teacher).eval().to("cpu")
    calib_cpu = _move_enc(calib_enc, torch.device("cpu"))
    grams_base = collect_grams(
        base_model,
        lambda mod: [
            mod.forward_decide(it["input_ids"], it["full_bias"], it["slide_bias"], it["qtype_t"], it["marker_idx"])
            for it in calib_cpu
        ],
    )
    quantize_model(
        base_model, default="keep", rules=base_rules, grams=grams_base,
        token_counts=tok_counts, zipf_hot_k=4096, group_size=64, fwht_block_size=128,
        scale_quant="uint8_row", min_in_features=16, device="cpu",
    )
    bulk_params = sum(m.weight.numel() for n, m in teacher.named_modules() if isinstance(m, nn.Linear) and _is_bulk_name(n))
    del teacher, grams_base, calib_cpu
    base_model.to(dev)
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    boundary_keep = {
        "encoder.layers.0.*": "keep",
        "encoder.layers.1.*": "keep",
        "encoder.layers.26.*": "keep",
        "encoder.layers.27.*": "keep",
    }
    results = []
    for label, rank, bits in [
        ("1bit_plain", 0, 8),
        ("1bit_lrq16_w4", 16, 4),
        ("1bit_lrq16_w8", 16, 8),
    ]:
        print(f"\n--- {label} ---", flush=True)
        t0 = time.perf_counter()
        m = copy.deepcopy(base_model).eval().to(dev)
        quantize_blocks_asymmetric(
            m, "encoder.layers", _calib_fn,
            default="1bit", rules=boundary_keep, damp_rel=0.01, intra_block=True,
            group_size=64, fwht_block_size=128, scale_quant="uint8_row",
            trellis_L=12, trellis_codebook="ih4", trellis_tile_n=256,
            lrq_rank=rank, lrq_bits=bits, device=dev,
        )
        m.to(dev)
        dt = time.perf_counter() - t0
        tot_b, bulk_b, emb_b = _model_bytes(m)
        ev = evaluate_laya(m, eval_enc, eval_refs, device=dev)
        row = {
            "config": label,
            "bulk_mb": round(bulk_b / 1e6, 2),
            "emb_mb": round(emb_b / 1e6, 2),
            "total_mb": round(tot_b / 1e6, 2),
            "bulk_bpw": round(8.0 * bulk_b / bulk_params, 3),
            "elapsed_s": round(dt, 1),
            **ev,
        }
        results.append(row)
        print(
            f"  [RESULT] {label:<18s} bulk={bulk_b/1e6:5.2f} MB ({row['bulk_bpw']:.3f} bpw) "
            f"total={tot_b/1e6:6.2f} MB agree={ev['agreement_pct']:6.2f}% ({ev['agreement_str']}) "
            f"KL={ev['mean_kl']:.5f} brier={ev['mean_brier_diff']:.5f} t={dt:.1f}s",
            flush=True,
        )
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"device": str(dev), "results": results}, indent=2), encoding="utf-8")
        print(f"\nSaved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
