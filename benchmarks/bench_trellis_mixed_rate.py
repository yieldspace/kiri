#!/usr/bin/env python3
"""Iso-Byte Mixed-Rate Col-Trellis Benchmark on Laya 421M (`models/laya-typed-decisions`).

Strictly NO `EVAL_CASES` leakage: Grams, Gauss-Newton KL Fisher (`collect_output_fisher`),
rate allocation (`allocate_trellis_rates`), and `quantize_blocks_asymmetric` use ONLY
`CALIB_CASES`. Final metrics are reported strictly on unseen `EVAL_CASES`.

Configs compared on the 120 bulk linear layers (`encoder.layers.2..25`):
  1. U1p5_uniform         : Uniform `1.5bit` (Col-Trellis) + Asym OBQ (`intra_block=True`)
  2. M1p5_hessian_only    : Forward-only Hessian analytical mixed-rate (no Fisher)
  3. M1p5_fisher_trellis  : Gauss-Newton KL Fisher + Hessian mixed-rate (1.0/1.5/2.0/2.5)
  4. M1p5_fisher_plus4bit : Same + `4bit` candidate under exact same byte budget
  5. M1p4_fisher_compact  : Ultra-compact Fisher mixed-rate (`budget_bpw=1.45`)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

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
    collect_grams,
    collect_token_counts,
    quantize_blocks_asymmetric,
    quantize_model,
)
from kiri.rate_alloc import (
    TrellisAllocationReport,
    allocate_trellis_rates,
    collect_output_fisher,
    linear_mode_bytes,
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
    """Return (total_bytes, bulk_bytes_2_to_25, emb_bytes)."""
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


def _move_enc_to_device(enc_list: List[Dict[str, Any]], dev: torch.device) -> List[Dict[str, Any]]:
    out = []
    for item in enc_list:
        d = {}
        for k, v in item.items():
            d[k] = v.to(dev) if isinstance(v, torch.Tensor) else v
        out.append(d)
    return out


def _proj_type(path: str) -> str:
    # e.g. encoder.layers.5.attn.Wqkv -> attn.Wqkv
    parts = path.split(".")
    return ".".join(parts[3:]) if len(parts) > 3 else path


def _proj_bpw_breakdown(
    report: TrellisAllocationReport,
    model: nn.Module,
) -> Dict[str, float]:
    bytes_by_t: Dict[str, int] = defaultdict(int)
    params_by_t: Dict[str, int] = defaultdict(int)
    mod_map = dict(model.named_modules())
    for path, b in report.bytes_by_layer.items():
        pt = _proj_type(path)
        m = mod_map[path]
        bytes_by_t[pt] += int(b)
        params_by_t[pt] += int(m.in_features) * int(m.out_features)
    return {
        pt: round(8.0 * bytes_by_t[pt] / max(1, params_by_t[pt]), 3)
        for pt in sorted(bytes_by_t.keys())
    }


def _print_sensitivity_summary(
    name: str,
    report: TrellisAllocationReport,
    model: nn.Module,
) -> None:
    sens = report.sensitivity_by_layer
    vals = list(sens.values())
    s_min, s_max = min(vals), max(vals)
    ratio = s_max / max(s_min, 1e-30)
    by_t: Dict[str, List[float]] = defaultdict(list)
    for p, v in sens.items():
        by_t[_proj_type(p)].append(v)
    mean_by_t = {k: sum(vs) / len(vs) for k, vs in sorted(by_t.items())}
    g_mean = sum(vals) / len(vals)
    norm_by_t = {k: round(v / max(g_mean, 1e-30), 3) for k, v in mean_by_t.items()}
    top5 = sorted(sens.items(), key=lambda kv: kv[1], reverse=True)[:5]
    bot5 = sorted(sens.items(), key=lambda kv: kv[1])[:5]
    print(f"\n[{name}] Sensitivity spread: max/min = {ratio:.2f}x", flush=True)
    print(f"  Mean rel sensitivity by proj: {norm_by_t}", flush=True)
    print(f"  Top-5: {[(k, round(v / max(g_mean, 1e-30), 2)) for k, v in top5]}", flush=True)
    print(f"  Bot-5: {[(k, round(v / max(g_mean, 1e-30), 2)) for k, v in bot5]}", flush=True)
    print(f"  Rate hist: {report.rate_histogram}", flush=True)
    print(f"  Proj avg bpw: {_proj_bpw_breakdown(report, model)}", flush=True)
    print(
        f"  Budget: {report.total_bytes/1e6:.2f} / {report.budget_bytes/1e6:.2f} MB "
        f"(avg {report.avg_bpw:.3f} bpw, pred_dist_ratio={report.predicted_distortion_ratio})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--enc-cache", type=Path, default=None)
    ap.add_argument("--fisher-probes", type=int, default=4)
    ap.add_argument("--compact-bpw", type=float, default=1.45)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    dev = torch.device(
        "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    )
    print(
        f"=== Laya 421M Iso-Byte Mixed-Rate Col-Trellis Benchmark (device={dev}, probes={args.fisher_probes}) ===",
        flush=True,
    )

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
        calib_enc = _move_enc_to_device(encode_cases(tok, CALIB_CASES, **kw), dev)
        eval_enc = _move_enc_to_device(encode_cases(tok, EVAL_CASES, **kw), dev)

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

    def _fisher_gen(m: nn.Module):
        for item in calib_enc:
            logits, act_logits = m.forward_decide(
                item["input_ids"], item["full_bias"], item["slide_bias"],
                item["qtype_t"], item["marker_idx"],
            )
            yield ((logits, 1.0), (act_logits, 0.25))

    fp_tot, fp_bulk, fp_emb = _model_bytes(teacher)
    fp_ev = evaluate_laya(teacher, eval_enc, eval_refs, device=dev)
    print(
        f"FP32: total={fp_tot/1e6:.2f} MB  bulk={fp_bulk/1e6:.2f} MB  "
        f"emb={fp_emb/1e6:.2f} MB  agree={fp_ev['agreement_pct']}%",
        flush=True,
    )

    t0 = time.perf_counter()
    tok_counts = collect_token_counts(teacher, _calib_fn)
    print(f"Collected token counts in {time.perf_counter()-t0:.1f}s", flush=True)

    # Build base model with protected boundary layers + Zipf 4/1.5 embedding (on CPU to avoid CUDA FP16 OBQ overflow)
    t0 = time.perf_counter()
    base_rules = {
        "encoder.layers.0.*": "4bit",
        "encoder.layers.1.*": "4bit",
        "encoder.layers.26.*": "4bit",
        "encoder.layers.27.*": "4bit",
        "encoder.tok_embeddings": "zipf_4_1.5",
        "head.*": "4bit",
        "scorer.*": "fp16",
        "act_head.*": "fp16",
        "type_emb": "keep",
    }
    base_model = copy.deepcopy(teacher).eval().to("cpu")
    calib_cpu = _move_enc_to_device(calib_enc, torch.device("cpu"))

    def _calib_cpu_fn(mod: nn.Module) -> None:
        mod.eval()
        with torch.no_grad():
            for item in calib_cpu:
                mod.forward_decide(
                    item["input_ids"], item["full_bias"], item["slide_bias"],
                    item["qtype_t"], item["marker_idx"],
                )

    grams_base = collect_grams(base_model, _calib_cpu_fn)
    quantize_model(
        base_model,
        default="keep",
        rules=base_rules,
        grams=grams_base,
        token_counts=tok_counts,
        zipf_hot_k=4096,
        group_size=64,
        fwht_block_size=128,
        scale_quant="uint8_row",
        min_in_features=16,
        device="cpu",
    )
    del grams_base, calib_cpu
    base_model.to(dev)
    _, _, base_emb_b = _model_bytes(base_model)
    print(f"Built base zipf_4_1.5 (hot_k=4096): emb={base_emb_b/1e6:.2f} MB ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Identify exact 120 bulk linear layer paths in encoder.layers.2..25
    bulk_paths = [
        n for n, m in base_model.named_modules() if isinstance(m, nn.Linear) and _is_bulk_name(n)
    ]
    bulk_params = sum(
        m.weight.numel() for n, m in base_model.named_modules() if isinstance(m, nn.Linear) and _is_bulk_name(n)
    )
    print(f"Bulk linear layers: {len(bulk_paths)}, params={bulk_params:,}", flush=True)

    # Collect Grams & Gauss-Newton KL Fisher on CALIB_CASES ONLY
    t0 = time.perf_counter()
    grams_bulk = collect_grams(base_model, _calib_fn, target_paths=bulk_paths)
    t_grams = time.perf_counter() - t0
    print(f"Collected bulk Grams ({len(grams_bulk)} layers) in {t_grams:.1f}s", flush=True)

    t0 = time.perf_counter()
    fisher_bulk = collect_output_fisher(
        base_model,
        _fisher_gen,
        target_paths=bulk_paths,
        mode="kl_gn",
        num_probes=args.fisher_probes,
        seed=0,
    )
    t_fisher = time.perf_counter() - t0
    print(f"Collected bulk KL-GN Fisher ({len(fisher_bulk)} layers, {args.fisher_probes} probes) in {t_fisher:.1f}s", flush=True)

    # Free teacher from GPU/RAM now that refs are captured
    del teacher
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    boundary_keep_rules = {
        "encoder.layers.0.*": "keep",
        "encoder.layers.1.*": "keep",
        "encoder.layers.26.*": "keep",
        "encoder.layers.27.*": "keep",
    }

    alloc_kw = dict(
        target_paths=bulk_paths,
        grams=grams_bulk,
        distortion_mode="analytical",
        damp_rel=0.01,
        group_size=64,
        fwht_block_size=128,
        scale_quant="uint8_row",
        trellis_L=12,
        trellis_codebook="ih4",
        trellis_tile_n=256,
    )

    rep_hess = allocate_trellis_rates(
        base_model,
        budget_like_mode="1.5bit",
        candidates=("1bit", "1.5bit", "2bit", "2.5bit"),
        output_fisher=None,
        **alloc_kw,
    )
    _print_sensitivity_summary("M1p5_hessian_only", rep_hess, base_model)

    rep_fish_t = allocate_trellis_rates(
        base_model,
        budget_like_mode="1.5bit",
        candidates=("1bit", "1.5bit", "2bit", "2.5bit"),
        output_fisher=fisher_bulk,
        **alloc_kw,
    )
    _print_sensitivity_summary("M1p5_fisher_trellis", rep_fish_t, base_model)

    rep_fish_4 = allocate_trellis_rates(
        base_model,
        budget_like_mode="1.5bit",
        candidates=("1bit", "1.5bit", "2bit", "2.5bit", "4bit"),
        output_fisher=fisher_bulk,
        **alloc_kw,
    )
    _print_sensitivity_summary("M1p5_fisher_plus4bit", rep_fish_4, base_model)

    rep_compact = allocate_trellis_rates(
        base_model,
        budget_bpw=args.compact_bpw,
        candidates=("1bit", "1.5bit", "2bit", "2.5bit"),
        output_fisher=fisher_bulk,
        **alloc_kw,
    )
    _print_sensitivity_summary(f"M{args.compact_bpw:.2f}_fisher_compact", rep_compact, base_model)

    # Free grams/fisher dicts to save memory before block quantization loop
    del grams_bulk, fisher_bulk

    results: List[Dict[str, Any]] = []

    def _run_config(label: str, default_mode: str, report: Optional[TrellisAllocationReport]) -> None:
        print(f"\n--- {label} ---", flush=True)
        t_start = time.perf_counter()
        m = copy.deepcopy(base_model).eval().to(dev)
        rules = dict(boundary_keep_rules)
        if report is not None:
            rules.update(report.rules)

        # If CUDA and any bulk layer uses 4bit, catch rare FP16 overflow by retrying on CPU
        try:
            quantize_blocks_asymmetric(
                m,
                "encoder.layers",
                _calib_fn,
                default=default_mode,
                rules=rules,
                damp_rel=0.01,
                intra_block=True,
                group_size=64,
                fwht_block_size=128,
                scale_quant="uint8_row",
                trellis_L=12,
                trellis_codebook="ih4",
                trellis_tile_n=256,
                device=dev,
            )
        except FloatingPointError as exc:
            print(f"  [warn] CUDA FP16 scale overflow ({exc}); retrying {label} on CPU", flush=True)
            del m
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            m = copy.deepcopy(base_model).eval().to("cpu")
            c_cpu = _move_enc_to_device(calib_enc, torch.device("cpu"))
            quantize_blocks_asymmetric(
                m,
                "encoder.layers",
                lambda mod: [
                    mod.forward_decide(
                        it["input_ids"], it["full_bias"], it["slide_bias"],
                        it["qtype_t"], it["marker_idx"],
                    )
                    for it in c_cpu
                ],
                default=default_mode,
                rules=rules,
                damp_rel=0.01,
                intra_block=True,
                group_size=64,
                fwht_block_size=128,
                scale_quant="uint8_row",
                trellis_L=12,
                trellis_codebook="ih4",
                trellis_tile_n=256,
                device="cpu",
            )
            m.to(dev)

        elapsed = time.perf_counter() - t_start
        tot_b, bulk_b, emb_b = _model_bytes(m)
        ev = evaluate_laya(m, eval_enc, eval_refs, device=dev)
        row: Dict[str, Any] = {
            "config": label,
            "bulk_mb": round(bulk_b / 1e6, 2),
            "emb_mb": round(emb_b / 1e6, 2),
            "total_mb": round(tot_b / 1e6, 2),
            "bulk_bpw": round(8.0 * bulk_b / bulk_params, 3),
            "elapsed_s": round(elapsed, 1),
            **ev,
        }
        if report is not None:
            row["rate_histogram"] = report.rate_histogram
            row["proj_avg_bpw"] = _proj_bpw_breakdown(report, base_model)
            row["predicted_distortion_ratio"] = (
                round(report.predicted_distortion_ratio, 4)
                if report.predicted_distortion_ratio is not None
                else None
            )
            row["budget_bytes"] = report.budget_bytes
            row["allocated_bytes"] = report.total_bytes
        results.append(row)
        print(
            f"  [RESULT] {label:<24s}  bulk={bulk_b/1e6:5.2f} MB ({row['bulk_bpw']:.3f} bpw)  "
            f"total={tot_b/1e6:6.2f} MB  agree={ev['agreement_pct']:6.2f}% ({ev['agreement_str']})  "
            f"KL={ev['mean_kl']:.5f}  brier={ev['mean_brier_diff']:.5f}  t={elapsed:.1f}s",
            flush=True,
        )
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    _run_config("U1p5_uniform", "1.5bit", None)
    _run_config("M1p5_hessian_only", "1.5bit", rep_hess)
    _run_config("M1p5_fisher_trellis", "1.5bit", rep_fish_t)
    _run_config("M1p5_fisher_plus4bit", "1.5bit", rep_fish_4)
    _run_config(f"M{args.compact_bpw:.2f}_fisher_compact", "1.5bit", rep_compact)

    payload = {
        "device": str(dev),
        "fisher_probes": args.fisher_probes,
        "timing_s": {"grams": round(t_grams, 2), "fisher": round(t_fisher, 2)},
        "fp32_baseline": {
            "total_mb": round(fp_tot / 1e6, 2),
            "bulk_mb": round(fp_bulk / 1e6, 2),
            "emb_mb": round(fp_emb / 1e6, 2),
            **fp_ev,
        },
        "results": results,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
