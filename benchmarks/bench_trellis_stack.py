#!/usr/bin/env python3
"""Stacked Higher-Level Compression Benchmark on Laya 421M (`models/laya-typed-decisions`).

Compares (strictly no EVAL_CASES leakage — polish & refinement train/guard ONLY on CALIB_CASES):
  A: Col-Trellis 1.5bit + Asym OBQ (generic quantize_blocks_asymmetric) + Zipf Emb (4bit/1bit, hot_k=4096)
  B: A + Trellis Frozen-Code Scale Polish (KL distillation on CALIB_CASES)
  C: A + Discrete Code-Refinement Polish (PV-Tuning: STE -> Viterbi re-encode -> scale polish)
  D: Col-Trellis 1.0bit + Asym OBQ + Zipf Emb (4bit/1bit, hot_k=4096) + Discrete Code-Refinement Polish
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import kiri
from examples.laya.model import LayaDecisionModel, load_laya
from examples.laya.recipe import (
    CALIB_CASES,
    DEFAULT_MODEL_DIR,
    EVAL_CASES,
    capture_teacher_refs,
    encode_cases,
    evaluate_laya,
)
from kiri.kit import (
    ZipfMixedEmbedding,
    collect_token_counts,
    polish_model,
    quantize_blocks_asymmetric,
    quantize_model,
    refine_trellis_codes,
)
from kiri.trellis_vq import TrellisVQLinear

OUT_JSON = _REPO / "outputs" / "trellis_stack_bench.json"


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
    """Return (total_bytes, bulk_bytes_2_to_25, emb_bytes)."""
    seen = set()
    total = 0
    bulk = 0
    emb_b = 0
    for pname, t in list(model.named_parameters()) + list(model.named_buffers()):
        # Skip non-persistent buffers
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


def _make_kl_fns(
    student: LayaDecisionModel,
    calib_enc: List[Dict[str, Any]],
    calib_refs: List[Dict[str, Any]],
    dev: torch.device,
):
    n = len(calib_enc)

    def _kl_single(idx: int) -> torch.Tensor:
        item = calib_enc[idx]
        ref = calib_refs[idx]
        s_logits, s_act = student.forward_decide(
            item["input_ids"].to(dev),
            item["full_bias"].to(dev),
            item["slide_bias"].to(dev),
            item["qtype_t"].to(dev),
            item["marker_idx"].to(dev),
        )
        t_probs = ref["probs"].to(device=dev, dtype=torch.float32).clamp_min(1e-8)
        s_logp = F.log_softmax(s_logits.float(), dim=-1)
        kl = F.kl_div(s_logp, t_probs, reduction="batchmean")
        if "act_probs" in ref and ref["act_probs"] is not None:
            ta = ref["act_probs"].to(device=dev, dtype=torch.float32).clamp_min(1e-8)
            sa = F.log_softmax(s_act.float(), dim=-1)
            kl = kl + 0.25 * F.kl_div(sa, ta, reduction="batchmean")
        return kl

    def _step_loss(step_idx: int) -> torch.Tensor:
        return _kl_single(step_idx % n)

    def _val_loss() -> float:
        tot = 0.0
        for i in range(n):
            tot += float(_kl_single(i).item())
        return tot / n

    return _step_loss, _val_loss


def _move_enc_to_device(enc_list: List[Dict[str, Any]], dev: torch.device) -> List[Dict[str, Any]]:
    out = []
    for item in enc_list:
        d = {}
        for k, v in item.items():
            d[k] = v.to(dev) if isinstance(v, torch.Tensor) else v
        out.append(d)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--enc-cache", type=Path, default=None, help="Pre-tokenized (calib_enc, eval_enc) .pt file")
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    ap.add_argument("--save-enc-cache", type=Path, default=None, help="Save tokenized cases and exit")
    args = ap.parse_args()

    dev = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    print(f"=== Laya 421M Stacked Compression Benchmark (device={dev}, threads={torch.get_num_threads()}) ===", flush=True)

    teacher = load_laya(args.model_dir, device=str(dev), dtype=torch.float32).eval()
    if args.enc_cache is not None and args.enc_cache.is_file():
        blob = torch.load(args.enc_cache, map_location="cpu", weights_only=False)
        calib_enc = _move_enc_to_device(blob["calib_enc"], dev)
        eval_enc = _move_enc_to_device(blob["eval_enc"], dev)
    else:
        from examples.laya.model import LayaTokenizer

        tok = LayaTokenizer.from_model_dir(args.model_dir)
        kw = dict(
            max_len=teacher.max_len,
            head_max_len=teacher.head_max_len,
            local_window=teacher.local_attention,
            hidden_size=teacher.hidden_size,
        )
        calib_enc = encode_cases(tok, CALIB_CASES, **kw)
        eval_enc = encode_cases(tok, EVAL_CASES, **kw)
        if args.save_enc_cache is not None:
            args.save_enc_cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"calib_enc": _move_enc_to_device(calib_enc, torch.device("cpu")),
                        "eval_enc": _move_enc_to_device(eval_enc, torch.device("cpu"))}, args.save_enc_cache)
            print(f"Saved tokenized cache to {args.save_enc_cache}", flush=True)
            return
        calib_enc = _move_enc_to_device(calib_enc, dev)
        eval_enc = _move_enc_to_device(eval_enc, dev)

    calib_refs = capture_teacher_refs(teacher, calib_enc, device=dev)
    eval_refs = capture_teacher_refs(teacher, eval_enc, device=dev)

    def _calib_fn(m: nn.Module) -> None:
        m.eval()
        with torch.no_grad():
            for item in calib_enc:
                m.forward_decide(
                    item["input_ids"], item["full_bias"], item["slide_bias"],
                    item["qtype_t"], item["marker_idx"],
                )

    fp_tot, fp_bulk, fp_emb = _model_bytes(teacher)
    fp_ev = evaluate_laya(teacher, eval_enc, eval_refs, device=dev)
    print(f"FP32: total={fp_tot/1e6:.2f} MB  bulk={fp_bulk/1e6:.2f} MB  emb={fp_emb/1e6:.2f} MB  agree={fp_ev['agreement_pct']}%", flush=True)

    tok_counts = collect_token_counts(teacher, _calib_fn)
    print(f"Collected token counts for: {list(tok_counts.keys())} (unique tokens seen: {int((tok_counts['encoder.tok_embeddings'] > 0).sum().item())})", flush=True)

    def _build_base(emb_rule: str, hot_k: int) -> Tuple[LayaDecisionModel, int]:
        rules = {
            "encoder.layers.0.*": "4bit",
            "encoder.layers.1.*": "4bit",
            "encoder.layers.26.*": "4bit",
            "encoder.layers.27.*": "4bit",
            "encoder.tok_embeddings": emb_rule,
            "head.*": "4bit",
            "scorer.*": "fp16",
            "act_head.*": "fp16",
            "type_emb": "keep",
        }
        m = copy.deepcopy(teacher).eval().to("cpu")
        calib_cpu_tmp = _move_enc_to_device(calib_enc, torch.device("cpu"))
        def _calib_b_cpu(mod: nn.Module) -> None:
            mod.eval()
            with torch.no_grad():
                for item in calib_cpu_tmp:
                    mod.forward_decide(
                        item["input_ids"], item["full_bias"], item["slide_bias"],
                        item["qtype_t"], item["marker_idx"],
                    )
        grams_b = kiri.collect_grams(m, _calib_b_cpu)
        quantize_model(
            m,
            default="keep",
            rules=rules,
            grams=grams_b,
            token_counts=tok_counts,
            zipf_hot_k=hot_k,
            group_size=64,
            fwht_block_size=128,
            scale_quant="uint8_row",
            min_in_features=16,
            device="cpu",
        )
        m.to(dev)
        _, _, emb_b = _model_bytes(m)
        return m, emb_b

    bulk_rules = {
        "encoder.layers.0.*": "keep",
        "encoder.layers.1.*": "keep",
        "encoder.layers.26.*": "keep",
        "encoder.layers.27.*": "keep",
    }
    bulk_params = sum(
        m.weight.numel() for n, m in teacher.named_modules() if isinstance(m, nn.Linear) and _is_bulk_name(n)
    )
    results: List[Dict[str, Any]] = []

    def _record(label: str, model: LayaDecisionModel, elapsed_s: float, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        tot_b, bulk_b, emb_b = _model_bytes(model)
        ev = evaluate_laya(model, eval_enc, eval_refs, device=dev)
        row = {
            "config": label,
            "bulk_mb": round(bulk_b / 1e6, 2),
            "emb_mb": round(emb_b / 1e6, 2),
            "total_mb": round(tot_b / 1e6, 2),
            "bulk_bpw": round(8.0 * bulk_b / bulk_params, 3),
            "elapsed_s": round(elapsed_s, 1),
            **(extra or {}),
            **ev,
        }
        results.append(row)
        print(
            f"  [RESULT] {label:<30s}  bulk={bulk_b/1e6:5.2f} MB ({row['bulk_bpw']:.3f} bpw)  "
            f"emb={emb_b/1e6:5.2f} MB  total={tot_b/1e6:6.2f} MB  "
            f"agree={ev['agreement_pct']:6.2f}% ({ev['agreement_str']})  "
            f"KL={ev['mean_kl']:.5f}  brier={ev['mean_brier_diff']:.5f}  t={elapsed_s:.1f}s",
            flush=True,
        )
        return row

    # ---- Configs A1/B1/C1: Col-Trellis 1.5bit + Asym OBQ (intra_block=True) + Zipf 4/1.5 (hot_k=4096) ----
    t0 = time.perf_counter()
    base_4_15, emb_4_15_b = _build_base("zipf_4_1.5", 4096)
    print(f"\nBuilt base zipf_4_1.5 (hot_k=4096): emb={emb_4_15_b/1e6:.2f} MB ({time.perf_counter()-t0:.1f}s)", flush=True)

    print("\n--- A1: Col-Trellis 1.5bit + Asym OBQ (intra_block=True) + Zipf 4/1.5 ---", flush=True)
    t0 = time.perf_counter()
    m_1p5 = copy.deepcopy(base_4_15).eval().to(dev)
    quantize_blocks_asymmetric(
        m_1p5, "encoder.layers", _calib_fn,
        default="trellis_1p5", rules=bulk_rules, damp_rel=0.01, intra_block=True,
        group_size=64, fwht_block_size=128, scale_quant="uint8_row",
        trellis_L=12, trellis_codebook="ih4", trellis_tile_n=256, device=dev,
    )
    m_1p5.to(dev)
    _record("A1_t1p5_asym_intra_zipf4_1p5", m_1p5, time.perf_counter() - t0)

    print("\n--- B1: A1 + Gentle Frozen-Code Scale Polish ---", flush=True)
    t0 = time.perf_counter()
    m_1p5_pol = copy.deepcopy(m_1p5).eval().to(dev)
    sl_fn, vl_fn = _make_kl_fns(m_1p5_pol, calib_enc, calib_refs, dev)
    v_i, v_b = polish_model(
        m_1p5_pol, sl_fn, vl_fn,
        steps=30, lr=5e-5, scale_lr_mult=2.0, grad_accum=4, eval_every=10, tag="B1_gentle_scale",
    )
    _record("B1_t1p5_gentle_scalepol", m_1p5_pol, time.perf_counter() - t0, {"calib_kl_init": round(v_i, 5), "calib_kl_best": round(v_b, 5)})
    del m_1p5_pol

    print("\n--- C1: A1 + Gentle PV-Tuning (Discrete Code Refinement) ---", flush=True)
    t0 = time.perf_counter()
    m_1p5_ref = copy.deepcopy(m_1p5).eval().to(dev)
    grams_1p5 = kiri.collect_grams(m_1p5_ref, _calib_fn)
    sl_fn, vl_fn = _make_kl_fns(m_1p5_ref, calib_enc, calib_refs, dev)
    v_i, v_b = refine_trellis_codes(
        m_1p5_ref, sl_fn, vl_fn,
        grams=grams_1p5, rounds=2, ste_steps=12, scale_steps=20,
        ste_lr=3e-5, scale_lr=5e-5, grad_accum=4, eval_every=10, tag="C1_gentle_pv",
    )
    _record("C1_t1p5_gentle_pvrefine", m_1p5_ref, time.perf_counter() - t0, {"calib_kl_init": round(v_i, 5), "calib_kl_best": round(v_b, 5)})
    del m_1p5_ref, m_1p5, base_4_15, grams_1p5

    # ---- Configs D0/D1: Ultra-Small Col-Trellis 1.0bit + Asym OBQ (intra_block=True) + Zipf 4/1 (hot_k=4096) ----
    t0 = time.perf_counter()
    base_4_1, emb_4_1_b = _build_base("zipf_4_1", 4096)
    print(f"\nBuilt base zipf_4_1 (hot_k=4096): emb={emb_4_1_b/1e6:.2f} MB ({time.perf_counter()-t0:.1f}s)", flush=True)

    print("\n--- D0: Col-Trellis 1.0bit + Asym OBQ (intra_block=True) + Zipf 4/1 ---", flush=True)
    t0 = time.perf_counter()
    m_1p0 = copy.deepcopy(base_4_1).eval().to(dev)
    quantize_blocks_asymmetric(
        m_1p0, "encoder.layers", _calib_fn,
        default="trellis_1p0", rules=bulk_rules, damp_rel=0.01, intra_block=True,
        group_size=64, fwht_block_size=128, scale_quant="uint8_row",
        trellis_L=12, trellis_codebook="ih4", trellis_tile_n=256, device=dev,
    )
    m_1p0.to(dev)
    _record("D0_t1p0_asym_intra_zipf4_1", m_1p0, time.perf_counter() - t0)

    print("\n--- D1: D0 + Gentle PV-Tuning (Discrete Code Refinement) ---", flush=True)
    t0 = time.perf_counter()
    grams_1p0 = kiri.collect_grams(m_1p0, _calib_fn)
    sl_fn, vl_fn = _make_kl_fns(m_1p0, calib_enc, calib_refs, dev)
    v_i, v_b = refine_trellis_codes(
        m_1p0, sl_fn, vl_fn,
        grams=grams_1p0, rounds=2, ste_steps=12, scale_steps=20,
        ste_lr=3e-5, scale_lr=5e-5, grad_accum=4, eval_every=10, tag="D1_gentle_pv",
    )
    _record("D1_t1p0_gentle_pvrefine", m_1p0, time.perf_counter() - t0, {"calib_kl_init": round(v_i, 5), "calib_kl_best": round(v_b, 5)})

    payload = {
        "device": str(dev),
        "fp32_baseline": {
            "total_mb": round(fp_tot / 1e6, 2),
            "bulk_mb": round(fp_bulk / 1e6, 2),
            "emb_mb": round(fp_emb / 1e6, 2),
            **fp_ev,
        },
        "embedding_mb": {
            "fp32": round(fp_emb / 1e6, 2),
            "zipf_4_1p5_hot4096": round(emb_4_15_b / 1e6, 2),
            "zipf_4_1_hot4096": round(emb_4_1_b / 1e6, 2),
        },
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
