#!/usr/bin/env python3
"""Official `kiri.loop_fold` GPU Benchmark on Laya 421M and Qwen3-0.6B (RTX 5090).

Tests the production `kiri.loop_fold` implementation (automatic full-block + `.mlp`
sub-block detection, data-free exact lossless gauge alignment, Hutchinson Gauss-Newton
block-output Fisher RD allocation, and lockstep sequential asymmetric OBQ).

Usage:
    python benchmarks/bench_loop_fold_gpu.py --model laya --device cuda --out outputs/laya_subblock_5090.json
    python benchmarks/bench_loop_fold_gpu.py --model qwen3 --device cuda --out outputs/qwen3_loop_5090.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import kiri
from kiri.allocator import QuantStructChoice, SiteOptionCurve, allocate_hardware_budget
from kiri.loop_fold import (
    LoopFoldReport,
    allocate_hybrid_loop_rates,
    block_mode_bytes,
    block_physical_bytes,
    detect_isomorphic_blocks,
    quantize_blocks_hybrid_asymmetric,
)


def _reallocate_from_report(
    base_rep: LoopFoldReport,
    blocks: nn.ModuleList,
    bpw: float,
    total_params: int,
    *,
    vector_beta: bool = True,
) -> Dict[int, str]:
    curves = []
    for i in base_rep.block_indices:
        sub_name = base_rep.subblock_anchors[i][0] if i in base_rep.subblock_anchors else None
        n_extra = 1 if i in base_rep.secondary_anchors else 0
        dists_i = base_rep.block_distortions[i]
        choices = []
        costs = []
        dists = []
        for m, d in dists_i.items():
            choices.append(QuantStructChoice(structure=0, mode_key=m))
            costs.append(
                float(
                    block_mode_bytes(
                        blocks[i], m, sub_name=sub_name, vector_beta=vector_beta, n_extra_bases=n_extra
                    )
                )
            )
            dists.append(float(d))
        curves.append(SiteOptionCurve(name=f"block.{i}", choices=choices, params=costs, distortions=dists, cost_unit="bytes"))
    budget_bytes = int(round(float(bpw) * total_params / 8.0))
    alloc = allocate_hardware_budget(curves, budget_cost=float(budget_bytes), cost_metric="bytes")
    return {int(site.split(".")[1]): str(choice.mode_key) for site, choice in alloc.choices.items()}


def _move_enc(enc_list: List[Dict[str, Any]], dev: torch.device) -> List[Dict[str, Any]]:
    return [{k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in it.items()} for it in enc_list]


def _run_laya(args: argparse.Namespace, dev: torch.device) -> Dict[str, Any]:
    from examples.laya.model import LayaTokenizer, calibrated_probs, load_laya
    from examples.laya.recipe import (
        CALIB_CASES,
        DEFAULT_MODEL_DIR,
        EVAL_CASES,
        VAL_CASES,
        capture_teacher_refs,
        encode_cases,
        evaluate_laya,
    )

    model_dir = args.model_dir or DEFAULT_MODEL_DIR
    budgets = [float(x) for x in args.budgets.split(",") if x.strip()]
    bulk_indices = list(range(2, 26))

    print(
        f"=== Laya 421M Official `kiri.loop_fold` Benchmark (device={dev}, subblock={args.allow_subblock}, "
        f"K={args.max_cluster_size}, non_adj={args.allow_non_adjacent}, multi_base={args.multi_base}, "
        f"dd_align={args.data_driven_align}, qbase_rd={args.quantized_base_rd}, jc={args.joint_centroid}, "
        f"vbeta={args.vector_beta}, polish={args.polish_steps}, h_w={args.polish_hidden_weight}) ===",
        flush=True,
    )
    teacher = load_laya(model_dir, device=str(dev), dtype=torch.float32).eval()
    tok = LayaTokenizer.from_model_dir(model_dir)
    kw = dict(
        max_len=teacher.max_len,
        head_max_len=teacher.head_max_len,
        local_window=teacher.local_attention,
        hidden_size=teacher.hidden_size,
    )
    calib_enc = _move_enc(encode_cases(tok, CALIB_CASES, **kw), dev)
    val_enc = _move_enc(encode_cases(tok, VAL_CASES, **kw), dev)
    rd_calib_enc = calib_enc[: args.rd_calib_limit]
    eval_enc = _move_enc(encode_cases(tok, EVAL_CASES, **kw), dev)
    eval_refs = capture_teacher_refs(teacher, eval_enc, device=dev)

    def _run_full_calib(mod: nn.Module) -> None:
        mod.eval()
        with torch.no_grad():
            for it in calib_enc:
                mod.forward_decide(it["input_ids"], it["full_bias"], it["slide_bias"], it["qtype_t"], it["marker_idx"])

    def _run_rd_calib(mod: nn.Module) -> None:
        mod.eval()
        with torch.no_grad():
            for it in rd_calib_enc:
                mod.forward_decide(it["input_ids"], it["full_bias"], it["slide_bias"], it["qtype_t"], it["marker_idx"])

    def _fisher_iter(mod: nn.Module):
        for it in rd_calib_enc:
            logits, _ = mod.forward_decide(
                it["input_ids"], it["full_bias"], it["slide_bias"], it["qtype_t"], it["marker_idx"]
            )
            yield logits

    # Prepare boundary-quantized base model on CPU float64 (matching bench_trellis_lrq.py) then move to GPU
    print("Preparing boundary-quantized base model (0,1,26,27 @ 4bit, emb @ zipf_4_1, head @ 4bit)...", flush=True)
    tok_counts = kiri.collect_token_counts(teacher, _run_full_calib)
    grams_base = {k: v.cpu() for k, v in kiri.collect_grams(teacher, _run_full_calib).items()}
    base_model = copy.deepcopy(teacher).eval().to("cpu")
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
    kiri.quantize_model(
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
    base_model.to(dev)
    bulk_params = sum(p.numel() for i in bulk_indices for p in teacher.encoder.layers[i].parameters())

    # 1. Baseline: uniform 1bit Col-Trellis asymmetric OBQ
    results: List[Dict[str, Any]] = []
    if not args.skip_baseline:
        print("\n--- uniform_1bit_asym ---", flush=True)
        t0 = time.perf_counter()
        m_u = copy.deepcopy(base_model).eval()
        quantize_blocks_hybrid_asymmetric(
            m_u, "encoder.layers", _run_full_calib,
            {i: "trellis_1bit" for i in bulk_indices}, {},
            teacher_blocks=teacher.encoder.layers,
            damp_rel=0.01, intra_block=True, scale_refit_sweeps=2,
        )
        dt = time.perf_counter() - t0
        bulk_b = sum(block_physical_bytes(m_u.encoder.layers[i]) for i in bulk_indices)
        bulk_bpw = 8.0 * bulk_b / bulk_params
        ev = evaluate_laya(m_u, eval_enc, eval_refs, device=dev)
        row = {"config": "uniform_1bit_asym", "bulk_mb": round(bulk_b / 1e6, 2), "bulk_bpw": round(bulk_bpw, 3), "elapsed_s": round(dt, 1), **ev}
        results.append(row)
        print(
            f"  [RESULT] uniform_1bit_asym    bulk={bulk_b/1e6:5.2f} MB ({bulk_bpw:.3f} bpw) | "
            f"agree={ev['agreement_pct']:6.2f}% ({ev['agreement_str']}) KL={ev['mean_kl']:.5f} "
            f"brier={ev['mean_brier_diff']:.5f} t={dt:.1f}s",
            flush=True,
        )
        del m_u
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Capture teacher logits + intermediate block hiddens on disjoint CALIB/VAL splits (NEVER touches EVAL_CASES)
    calib_teacher_taps: List[Tuple[torch.Tensor, List[torch.Tensor]]] = []
    val_teacher_taps: List[Tuple[torch.Tensor, List[torch.Tensor]]] = []
    if args.polish_steps > 0:
        with torch.no_grad():
            for it in calib_enc:
                out, h_list = kiri.capture_block_hiddens(
                    teacher,
                    "encoder.layers",
                    lambda m, _it=it: m.forward_decide(
                        _it["input_ids"], _it["full_bias"], _it["slide_bias"], _it["qtype_t"], _it["marker_idx"]
                    ),
                    num_taps=args.polish_taps,
                    detach_cpu=True,
                )
                calib_teacher_taps.append((out[0].detach().cpu(), h_list))
            for it in val_enc:
                out, h_list = kiri.capture_block_hiddens(
                    teacher,
                    "encoder.layers",
                    lambda m, _it=it: m.forward_decide(
                        _it["input_ids"], _it["full_bias"], _it["slide_bias"], _it["qtype_t"], _it["marker_idx"]
                    ),
                    num_taps=args.polish_taps,
                    detach_cpu=True,
                )
                val_teacher_taps.append((out[0].detach().cpu(), h_list))

    # 2. Compute RD curves ONCE via official `allocate_hybrid_loop_rates`, then re-solve for all budgets in <1ms
    base_rep = allocate_hybrid_loop_rates(
        teacher,
        "encoder.layers",
        _run_rd_calib,
        budget_bpw=budgets[0],
        block_indices=bulk_indices,
        fisher_fn=_fisher_iter,
        fisher_mode="kl_gn",
        fisher_probes=4,
        full_rank_only=args.full_rank_only,
        allow_subblock_loops=args.allow_subblock,
        max_cluster_size=args.max_cluster_size,
        allow_non_adjacent=args.allow_non_adjacent,
        max_anchor_distance=args.max_anchor_distance,
        multi_base=args.multi_base,
        data_driven_align=args.data_driven_align,
        quantized_base_rd=args.quantized_base_rd,
        vector_beta=args.vector_beta,
        align_gauge=True,
        damp_rel=0.01,
    )
    print(
        f"RD curves ready: loop_anchors={base_rep.loop_anchors}, "
        f"subblock_anchors={base_rep.subblock_anchors}, secondary_anchors={base_rep.secondary_anchors}",
        flush=True,
    )

    for bpw in budgets:
        cfg = f"loopfold_sub_{bpw:.2f}bpw" if args.allow_subblock else f"loopfold_full_{bpw:.2f}bpw"
        print(f"\n--- {cfg} ---", flush=True)
        t0 = time.perf_counter()
        mode_map = (
            base_rep.mode_by_layer
            if bpw == budgets[0]
            else _reallocate_from_report(
                base_rep, teacher.encoder.layers, bpw, bulk_params, vector_beta=args.vector_beta
            )
        )
        hist = dict(Counter(mode_map.values()))
        print(f"  Histogram       : {hist}", flush=True)
        print(f"  Full-loop picks : { {k: v for k, v in sorted(mode_map.items()) if v.startswith('loop_')} }", flush=True)
        print(f"  Sub-loop picks  : { {k: v for k, v in sorted(mode_map.items()) if v.startswith('sub_loop_')} }", flush=True)
        print(f"  High-bit picks  : { {k: v for k, v in sorted(mode_map.items()) if v in ('trellis_1.5bit', 'trellis_2bit', 'trellis_2.5bit')} }", flush=True)

        m_w = copy.deepcopy(base_model).eval()
        quantize_blocks_hybrid_asymmetric(
            m_w, "encoder.layers", _run_full_calib,
            mode_map, base_rep.loop_anchors,
            subblock_anchors=base_rep.subblock_anchors,
            secondary_anchors=base_rep.secondary_anchors,
            teacher_blocks=teacher.encoder.layers,
            align_gauge=True,
            data_driven_align=args.data_driven_align,
            vector_beta=args.vector_beta,
            joint_centroid=args.joint_centroid,
            fisher_weights=base_rep.fisher_block_weights or None,
            damp_rel=0.01, intra_block=True, scale_refit_sweeps=2,
        )
        dt = time.perf_counter() - t0
        bulk_b = sum(block_physical_bytes(m_w.encoder.layers[i]) for i in bulk_indices)
        bulk_bpw = 8.0 * bulk_b / bulk_params
        ev = evaluate_laya(m_w, eval_enc, eval_refs, device=dev)
        row = {
            "config": cfg,
            "bulk_mb": round(bulk_b / 1e6, 2),
            "bulk_bpw": round(bulk_bpw, 3),
            "elapsed_s": round(dt, 1),
            "mode_histogram": hist,
            "mode_by_layer": {str(k): v for k, v in sorted(mode_map.items())},
            **ev,
        }
        results.append(row)
        print(
            f"  [RESULT] {cfg:<20s} bulk={bulk_b/1e6:5.2f} MB ({bulk_bpw:.3f} bpw) | "
            f"agree={ev['agreement_pct']:6.2f}% ({ev['agreement_str']}) KL={ev['mean_kl']:.5f} "
            f"brier={ev['mean_brier_diff']:.5f} ms={ev['eval_ms_per_case']:.1f} t={dt:.1f}s",
            flush=True,
        )
        if args.polish_steps > 0 and len(calib_enc) >= 4:
            tp0 = time.perf_counter()

            def _comp_case(
                enc_list: Sequence[Dict[str, Any]],
                taps_list: Sequence[Tuple[torch.Tensor, List[torch.Tensor]]],
                ci: int,
                hw: float,
            ) -> torch.Tensor:
                it = enc_list[ci]
                t_lg, t_h = taps_list[ci]
                if hw > 0.0:
                    (s_lg, _), s_h = kiri.capture_block_hiddens(
                        m_w,
                        "encoder.layers",
                        lambda m, _it=it: m.forward_decide(
                            _it["input_ids"], _it["full_bias"], _it["slide_bias"], _it["qtype_t"], _it["marker_idx"]
                        ),
                        num_taps=args.polish_taps,
                        detach_cpu=False,
                    )
                    return kiri.composite_kd_loss(s_lg, t_lg.to(s_lg.device), s_h, t_h, hidden_weight=hw)
                s_lg, _ = m_w.forward_decide(
                    it["input_ids"], it["full_bias"], it["slide_bias"], it["qtype_t"], it["marker_idx"]
                )
                return kiri.composite_kd_loss(s_lg, t_lg.to(s_lg.device), hidden_weight=0.0)

            def _step_loss(step: int) -> torch.Tensor:
                return _comp_case(calib_enc, calib_teacher_taps, step % len(calib_enc), args.polish_hidden_weight)

            def _val_loss() -> float:
                # Strictly disjoint VAL_CASES for leak-free monotonic early stopping
                return sum(
                    float(_comp_case(val_enc, val_teacher_taps, ci, 0.0).item())
                    for ci in range(len(val_enc))
                ) / max(1, len(val_enc))

            kiri.polish_model(
                m_w, _step_loss, _val_loss,
                steps=args.polish_steps, lr=args.polish_lr, scale_lr_mult=2.5,
                lrq_lr_mult=args.polish_lrq_lr_mult,
                grad_accum=2, eval_every=max(10, args.polish_steps // 4),
                lrq_learn_weights=args.polish_lrq_weights, tag=f"{cfg}_pol",
            )
            dt_p = time.perf_counter() - tp0
            bulk_bp = sum(block_physical_bytes(m_w.encoder.layers[i]) for i in bulk_indices)
            ev_p = evaluate_laya(m_w, eval_enc, eval_refs, device=dev)
            row_p = {
                "config": f"{cfg}+polish",
                "bulk_mb": round(bulk_bp / 1e6, 2),
                "bulk_bpw": round(8.0 * bulk_bp / bulk_params, 3),
                "elapsed_s": round(dt + dt_p, 1),
                "polish_s": round(dt_p, 1),
                "mode_histogram": hist,
                **ev_p,
            }
            results.append(row_p)
            print(
                f"  [POLISH] {cfg+'+pol':<20s} bulk={bulk_bp/1e6:5.2f} MB ({8.0*bulk_bp/bulk_params:.3f} bpw) | "
                f"agree={ev_p['agreement_pct']:6.2f}% ({ev_p['agreement_str']}) KL={ev_p['mean_kl']:.5f} "
                f"brier={ev_p['mean_brier_diff']:.5f} (+{dt_p:.1f}s)",
                flush=True,
            )
        del m_w
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    print("\n" + "=" * 108)
    print(f"LAYA 421M OFFICIAL `kiri.loop_fold` SUMMARY (device={dev}, unseen EVAL=23)")
    print("=" * 108)
    for r in results:
        print(
            f"{r['config']:<22s} {r['bulk_mb']:>6.2f} MB ({r['bulk_bpw']:.3f} bpw) | "
            f"agree={r['agreement_pct']:6.2f}% ({r['agreement_str']:<5s}) "
            f"KL={r['mean_kl']:.5f} brier={r['mean_brier_diff']:.5f} ({r['elapsed_s']:.0f}s)"
        )
    return {"model": "laya-421m", "device": str(dev), "results": results}


_QWEN_CALIB_TEXTS = [
    "In computer science, dynamic programming solves complex problems by breaking them into overlapping subproblems and storing intermediate results.",
    "The Fourier transform decomposes a function of time into its constituent frequencies, enabling efficient signal processing and convolution.",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "日本語の自然言語処理では、形態素解析やサブワード分割によってテキストをトークン列に変換し、Transformerモデルで文脈表現を学習します。",
    "Distributed consensus algorithms such as Raft and Paxos guarantee linearizability across replicated state machines even under network partitions.",
    "Vector quantization compresses high-dimensional weight vectors by mapping blocks of parameters to the nearest lattice point in a structured codebook.",
    "SELECT department, COUNT(*) AS headcount, AVG(salary) FROM employees WHERE active = 1 GROUP BY department ORDER BY headcount DESC;",
    "量子力学における重ね合わせの原理は、線形演算子の固有状態の線形結合もまた有効な物理状態であることを示しています。",
]

_QWEN_VAL_TEXTS = [
    "Hash tables achieve average O(1) lookup time by mapping keys to bucket indices via a uniform hash function and resolving collisions.",
    "def merge_sort(xs):\n    if len(xs) <= 1:\n        return xs\n    mid = len(xs) // 2\n    left, right = merge_sort(xs[:mid]), merge_sort(xs[mid:])\n    out, i, j = [], 0, 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            out.append(left[i]); i += 1\n        else:\n            out.append(right[j]); j += 1\n    return out + left[i:] + right[j:]\n",
    "データベースのインデックス設計では、B-Tree構造を用いて範囲検索やソート処理を高速化し、ディスクI/Oを最小限に抑えます。",
    "Convex optimization guarantees that every local minimum is a global minimum whenever the objective function and feasible set are convex.",
]

_QWEN_EVAL_TEXTS = [
    "Modern GPU architectures hide memory latency through massive thread-level parallelism, warp scheduling, and high-bandwidth on-chip shared memory.",
    "class LRUCache:\n    def __init__(self, cap: int):\n        self.cap = cap\n        self.data = {}\n    def get(self, key: int) -> int:\n        if key not in self.data:\n            return -1\n        val = self.data.pop(key)\n        self.data[key] = val\n        return val\n",
    "機械学習モデルのエッジ展開では、重みのビット幅削減だけでなく、推論時のアクティベーションメモリやキャッシュ局所性の最適化が重要になります。",
    "Bayesian inference updates a prior probability distribution using observed evidence via Bayes' theorem to obtain a posterior distribution.",
    "TCP congestion control adjusts the sender window dynamically using slow start, congestion avoidance, and fast recovery to prevent packet collapse.",
    "コンパイラ最適化パスには、死コード削除・共通部分式除去・定数畳み込み・ループ不変コード移動などがあり、実行効率を大きく高めます。",
    "Low-rank matrix approximation via singular value decomposition captures the dominant energy of a linear map in a fraction of the original storage.",
    "The HTTP/3 protocol runs over QUIC on UDP, eliminating head-of-line blocking across independent multiplexed streams on lossy mobile networks.",
]


def _extract_logits(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.no_grad()
def _eval_qwen3(
    model: nn.Module,
    eval_ids: Sequence[torch.Tensor],
    teacher_logits: Sequence[torch.Tensor],
) -> Dict[str, Any]:
    model.eval()
    kls: List[float] = []
    nlls: List[float] = []
    top1_hits = 0
    top1_tot = 0
    t0 = time.perf_counter()
    for ids, t_log in zip(eval_ids, teacher_logits):
        s_log = _extract_logits(model(ids))
        s_f = s_log[0, :-1].float()
        t_f = t_log[0, :-1].to(s_f.device).float()
        p_t = F.softmax(t_f, dim=-1)
        log_p_t = F.log_softmax(t_f, dim=-1)
        log_p_s = F.log_softmax(s_f, dim=-1)
        kl = float((p_t * (log_p_t - log_p_s)).sum(dim=-1).mean().item())
        kls.append(max(0.0, kl))

        tgt = ids[0, 1:]
        nll = float(F.cross_entropy(s_f, tgt).item())
        nlls.append(nll)

        top1_hits += int((s_f.argmax(dim=-1) == t_f.argmax(dim=-1)).sum().item())
        top1_tot += int(tgt.numel())

    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(eval_ids))
    return {
        "mean_kl": round(float(np.mean(kls)), 5),
        "ppl": round(float(math.exp(min(20.0, float(np.mean(nlls))))), 3),
        "top1_agree_pct": round(100.0 * top1_hits / max(1, top1_tot), 2),
        "eval_ms_per_seq": round(dt_ms, 2),
    }


def _run_qwen3(args: argparse.Namespace, dev: torch.device) -> Dict[str, Any]:
    from tokenizers import Tokenizer
    from examples.qwen3.model import load_qwen3

    model_dir = args.model_dir or Path("models/Qwen3-0.6B")
    budgets = [float(x) for x in args.budgets.split(",") if x.strip()]
    bulk_indices = list(range(2, 26))

    print(
        f"=== Qwen3-0.6B Official `kiri.loop_fold` Benchmark (device={dev}, subblock={args.allow_subblock}, "
        f"K={args.max_cluster_size}, non_adj={args.allow_non_adjacent}, multi_base={args.multi_base}, "
        f"dd_align={args.data_driven_align}, qbase_rd={args.quantized_base_rd}, jc={args.joint_centroid}, "
        f"vbeta={args.vector_beta}, polish={args.polish_steps}, h_w={args.polish_hidden_weight}) ===",
        flush=True,
    )
    teacher = load_qwen3(model_dir, device=str(dev), dtype=torch.float32).eval()
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    calib_ids = [torch.tensor([tok.encode(t).ids], dtype=torch.long, device=dev) for t in _QWEN_CALIB_TEXTS]
    val_ids = [torch.tensor([tok.encode(t).ids], dtype=torch.long, device=dev) for t in _QWEN_VAL_TEXTS]
    eval_ids = [torch.tensor([tok.encode(t).ids], dtype=torch.long, device=dev) for t in _QWEN_EVAL_TEXTS]

    # Detect isomorphic structure
    reports, pairs = detect_isomorphic_blocks(teacher)
    rep_l = next(r for r in reports if r.container == "model.layers")
    print(f"Auto-detected `model.layers`: len={rep_l.length}, runs={rep_l.consecutive_runs}, subblocks={list(rep_l.subblock_runs.keys())}", flush=True)

    with torch.no_grad():
        teacher_logits = [_extract_logits(teacher(ids)).detach().cpu() for ids in eval_ids]
        t_eval = _eval_qwen3(teacher, eval_ids, teacher_logits)
    print(f"FP32 Teacher eval: PPL={t_eval['ppl']:.3f}, ms={t_eval['eval_ms_per_seq']:.1f}", flush=True)

    def _run_calib(mod: nn.Module) -> None:
        mod.eval()
        with torch.no_grad():
            for ids in calib_ids:
                mod(ids)

    def _fisher_iter(mod: nn.Module):
        for ids in calib_ids[:6]:
            yield _extract_logits(mod(ids))

    # Protect boundary layers 0, 1, 26, 27 @ 4bit on CPU float64 then move to GPU
    grams_base = {k: v.cpu() for k, v in kiri.collect_grams(teacher, _run_calib).items()}
    base_model = copy.deepcopy(teacher).eval().to("cpu")
    kiri.quantize_model(
        base_model,
        default="keep",
        rules={
            "model.layers.0.*": "4bit",
            "model.layers.1.*": "4bit",
            "model.layers.26.*": "4bit",
            "model.layers.27.*": "4bit",
        },
        grams=grams_base,
        group_size=64,
        scale_quant="uint8_row",
        device="cpu",
    )
    base_model.to(dev)
    bulk_params = sum(p.numel() for i in bulk_indices for p in teacher.model.layers[i].parameters())

    results: List[Dict[str, Any]] = []
    if not args.skip_baseline:
        print("\n--- uniform_1bit_asym ---", flush=True)
        t0 = time.perf_counter()
        m_u = copy.deepcopy(base_model).eval()
        quantize_blocks_hybrid_asymmetric(
            m_u, "model.layers", _run_calib,
            {i: "trellis_1bit" for i in bulk_indices}, {},
            teacher_blocks=teacher.model.layers,
            damp_rel=0.01, intra_block=True, scale_refit_sweeps=2,
        )
        dt = time.perf_counter() - t0
        bulk_b = sum(block_physical_bytes(m_u.model.layers[i]) for i in bulk_indices)
        bulk_bpw = 8.0 * bulk_b / bulk_params
        ev = _eval_qwen3(m_u, eval_ids, teacher_logits)
        row = {"config": "uniform_1bit_asym", "bulk_mb": round(bulk_b / 1e6, 2), "bulk_bpw": round(bulk_bpw, 3), "elapsed_s": round(dt, 1), **ev}
        results.append(row)
        print(
            f"  [RESULT] uniform_1bit_asym    bulk={bulk_b/1e6:5.2f} MB ({bulk_bpw:.3f} bpw) | "
            f"KL={ev['mean_kl']:.5f} PPL={ev['ppl']:.3f} top1={ev['top1_agree_pct']:.2f}% t={dt:.1f}s",
            flush=True,
        )
        del m_u
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    calib_teacher_taps: List[Tuple[torch.Tensor, List[torch.Tensor]]] = []
    val_teacher_taps: List[Tuple[torch.Tensor, List[torch.Tensor]]] = []
    if args.polish_steps > 0:
        with torch.no_grad():
            for ids in calib_ids:
                out, h_list = kiri.capture_block_hiddens(
                    teacher, "model.layers", lambda m, _ids=ids: m(_ids), num_taps=args.polish_taps, detach_cpu=True
                )
                calib_teacher_taps.append((_extract_logits(out).detach().cpu(), h_list))
            for ids in val_ids:
                out, h_list = kiri.capture_block_hiddens(
                    teacher, "model.layers", lambda m, _ids=ids: m(_ids), num_taps=args.polish_taps, detach_cpu=True
                )
                val_teacher_taps.append((_extract_logits(out).detach().cpu(), h_list))

    base_rep = allocate_hybrid_loop_rates(
        teacher,
        "model.layers",
        _run_calib,
        budget_bpw=budgets[0],
        block_indices=bulk_indices,
        fisher_fn=_fisher_iter,
        fisher_mode="kl_gn",
        fisher_probes=4,
        full_rank_only=args.full_rank_only,
        allow_subblock_loops=args.allow_subblock,
        max_cluster_size=args.max_cluster_size,
        allow_non_adjacent=args.allow_non_adjacent,
        max_anchor_distance=args.max_anchor_distance,
        multi_base=args.multi_base,
        data_driven_align=args.data_driven_align,
        quantized_base_rd=args.quantized_base_rd,
        vector_beta=args.vector_beta,
        align_gauge=True,
        damp_rel=0.01,
    )
    print(
        f"RD curves ready: loop_anchors={base_rep.loop_anchors}, "
        f"subblock_anchors={base_rep.subblock_anchors}, secondary_anchors={base_rep.secondary_anchors}",
        flush=True,
    )
    if base_rep.alignment_gains:
        print(f"  Sample alignment w_cos gains: {list(base_rep.alignment_gains.items())[:6]}", flush=True)

    for bpw in budgets:
        cfg = f"loopfold_{bpw:.2f}bpw"
        print(f"\n--- {cfg} ---", flush=True)
        t0 = time.perf_counter()
        mode_map = (
            base_rep.mode_by_layer
            if bpw == budgets[0]
            else _reallocate_from_report(
                base_rep, teacher.model.layers, bpw, bulk_params, vector_beta=args.vector_beta
            )
        )
        hist = dict(Counter(mode_map.values()))
        print(f"  Histogram       : {hist}", flush=True)
        print(f"  Full-loop picks : { {k: v for k, v in sorted(mode_map.items()) if v.startswith('loop_')} }", flush=True)
        print(f"  High-bit picks  : { {k: v for k, v in sorted(mode_map.items()) if v in ('trellis_1.5bit', 'trellis_2bit', 'trellis_2.5bit')} }", flush=True)

        m_w = copy.deepcopy(base_model).eval()
        quantize_blocks_hybrid_asymmetric(
            m_w, "model.layers", _run_calib,
            mode_map, base_rep.loop_anchors,
            subblock_anchors=base_rep.subblock_anchors,
            secondary_anchors=base_rep.secondary_anchors,
            teacher_blocks=teacher.model.layers,
            align_gauge=True,
            data_driven_align=args.data_driven_align,
            vector_beta=args.vector_beta,
            joint_centroid=args.joint_centroid,
            fisher_weights=base_rep.fisher_block_weights or None,
            damp_rel=0.01, intra_block=True, scale_refit_sweeps=2,
        )
        dt = time.perf_counter() - t0
        bulk_b = sum(block_physical_bytes(m_w.model.layers[i]) for i in bulk_indices)
        bulk_bpw = 8.0 * bulk_b / bulk_params
        ev = _eval_qwen3(m_w, eval_ids, teacher_logits)
        row = {
            "config": cfg,
            "bulk_mb": round(bulk_b / 1e6, 2),
            "bulk_bpw": round(bulk_bpw, 3),
            "elapsed_s": round(dt, 1),
            "mode_histogram": hist,
            "mode_by_layer": {str(k): v for k, v in sorted(mode_map.items())},
            **ev,
        }
        results.append(row)
        print(
            f"  [RESULT] {cfg:<20s} bulk={bulk_b/1e6:5.2f} MB ({bulk_bpw:.3f} bpw) | "
            f"KL={ev['mean_kl']:.5f} PPL={ev['ppl']:.3f} top1={ev['top1_agree_pct']:.2f}% t={dt:.1f}s",
            flush=True,
        )
        if args.polish_steps > 0 and len(calib_ids) >= 4:
            tp0 = time.perf_counter()

            def _comp_seq(
                id_list: Sequence[torch.Tensor],
                taps_list: Sequence[Tuple[torch.Tensor, List[torch.Tensor]]],
                ci: int,
                hw: float,
            ) -> torch.Tensor:
                ids_c = id_list[ci]
                t_lg, t_h = taps_list[ci]
                if hw > 0.0:
                    out, s_h = kiri.capture_block_hiddens(
                        m_w, "model.layers", lambda m, _ids=ids_c: m(_ids), num_taps=args.polish_taps, detach_cpu=False
                    )
                    s_lg = _extract_logits(out)[0, :-1]
                    return kiri.composite_kd_loss(s_lg, t_lg[0, :-1].to(s_lg.device), s_h, t_h, hidden_weight=hw)
                s_lg = _extract_logits(m_w(ids_c))[0, :-1]
                return kiri.composite_kd_loss(s_lg, t_lg[0, :-1].to(s_lg.device), hidden_weight=0.0)

            def _step_loss(step: int) -> torch.Tensor:
                return _comp_seq(calib_ids, calib_teacher_taps, step % len(calib_ids), args.polish_hidden_weight)

            def _val_loss() -> float:
                # Strictly disjoint _QWEN_VAL_TEXTS for leak-free monotonic early stopping
                return sum(
                    float(_comp_seq(val_ids, val_teacher_taps, ci, 0.0).item())
                    for ci in range(len(val_ids))
                ) / max(1, len(val_ids))

            kiri.polish_model(
                m_w, _step_loss, _val_loss,
                steps=args.polish_steps, lr=args.polish_lr, scale_lr_mult=2.5,
                lrq_lr_mult=args.polish_lrq_lr_mult,
                grad_accum=2, eval_every=max(10, args.polish_steps // 4),
                lrq_learn_weights=args.polish_lrq_weights, tag=f"{cfg}_pol",
            )
            dt_p = time.perf_counter() - tp0
            bulk_bp = sum(block_physical_bytes(m_w.model.layers[i]) for i in bulk_indices)
            ev_p = _eval_qwen3(m_w, eval_ids, teacher_logits)
            row_p = {
                "config": f"{cfg}+polish",
                "bulk_mb": round(bulk_bp / 1e6, 2),
                "bulk_bpw": round(8.0 * bulk_bp / bulk_params, 3),
                "elapsed_s": round(dt + dt_p, 1),
                "polish_s": round(dt_p, 1),
                "mode_histogram": hist,
                **ev_p,
            }
            results.append(row_p)
            print(
                f"  [POLISH] {cfg+'+pol':<20s} bulk={bulk_bp/1e6:5.2f} MB ({8.0*bulk_bp/bulk_params:.3f} bpw) | "
                f"KL={ev_p['mean_kl']:.5f} PPL={ev_p['ppl']:.3f} top1={ev_p['top1_agree_pct']:.2f}% (+{dt_p:.1f}s)",
                flush=True,
            )
        del m_w
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    print("\n" + "=" * 108)
    print(f"QWEN3-0.6B OFFICIAL `kiri.loop_fold` SUMMARY (device={dev}, teacher PPL={t_eval['ppl']:.3f})")
    print("=" * 108)
    for r in results:
        print(
            f"{r['config']:<22s} {r['bulk_mb']:>6.2f} MB ({r['bulk_bpw']:.3f} bpw) | "
            f"KL={r['mean_kl']:.5f} PPL={r['ppl']:.3f} top1={r['top1_agree_pct']:6.2f}% ({r['elapsed_s']:.0f}s)"
        )
    return {"model": "qwen3-0.6b", "teacher_eval": t_eval, "device": str(dev), "results": results}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["laya", "qwen3"], required=True)
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--rd-calib-limit", type=int, default=12)
    ap.add_argument("--budgets", type=str, default="1.20,1.05,1.00")
    ap.add_argument("--full-rank-only", action="store_true", default=True)
    ap.add_argument("--allow-pure-lrq", action="store_true", help="Set full_rank_only=False.")
    ap.add_argument("--no-subblock", action="store_true")
    ap.add_argument("--max-cluster-size", type=int, default=2)
    ap.add_argument("--allow-non-adjacent", action="store_true")
    ap.add_argument("--max-anchor-distance", type=int, default=4)
    ap.add_argument("--no-joint-centroid", action="store_true")
    ap.add_argument("--no-vector-beta", action="store_true")
    ap.add_argument("--no-multi-base", action="store_true")
    ap.add_argument("--no-data-driven-align", action="store_true")
    ap.add_argument("--no-quantized-base-rd", action="store_true")
    ap.add_argument("--polish-steps", type=int, default=0)
    ap.add_argument("--polish-lr", type=float, default=3e-4)
    ap.add_argument("--polish-lrq-weights", action="store_true")
    ap.add_argument("--polish-lrq-lr-mult", type=float, default=0.25)
    ap.add_argument("--polish-hidden-weight", type=float, default=0.5)
    ap.add_argument("--polish-taps", type=int, default=6)
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.allow_pure_lrq:
        args.full_rank_only = False
    args.allow_subblock = not args.no_subblock
    args.joint_centroid = not args.no_joint_centroid
    args.vector_beta = not args.no_vector_beta
    args.multi_base = not args.no_multi_base
    args.data_driven_align = not args.no_data_driven_align
    args.quantized_base_rd = not args.no_quantized_base_rd

    dev = torch.device(
        "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    )
    payload = _run_laya(args, dev) if args.model == "laya" else _run_qwen3(args, dev)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
