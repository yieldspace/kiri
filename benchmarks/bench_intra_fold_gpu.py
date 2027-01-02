#!/usr/bin/env python3
"""RTX 5090 Benchmark for Zero-Distillation Intra-Layer Structural Folding (`kiri.intra_fold`).

Evaluates all 4 zero-SGD transforms on real Qwen3-0.6B and Qwen3-1.7B (unseen 12-text PPL + KL):
  1. `smooth_swiglu_gauge` (lossless up<->down massive-activation absorption before 2bit & 4bit)
  2. `fold_kv_heads` (8 KV -> 4 KV: -50% KV cache & K/V weights, Procrustes + anchored ridge o_proj)
  3. `fold_mlp_neurons` (SwiGLU neuron folding + anchored ridge down_proj refit vs plain pruning)
  4. `factorize_joint_gated_mlp` (Joint [W_gate; W_up] Gram-weighted SVD bottleneck)
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import kiri
from examples.qwen3.model import load_qwen3, quantize_qwen3_tied_head
from examples.qwen3.recipe import _CALIB_TEXTS
from kiri.intra_fold import (
    factorize_joint_gated_mlp,
    fold_kv_heads,
    fold_mlp_neurons,
    smooth_swiglu_gauge,
)

EVAL_TEXTS: List[str] = [
    "Modern GPU architectures hide memory latency through massive thread-level parallelism, warp scheduling, and high-bandwidth on-chip shared memory.",
    "class LRUCache:\n    def __init__(self, cap: int):\n        self.cap = cap\n        self.data = {}\n    def get(self, key: int) -> int:\n        if key not in self.data:\n            return -1\n        val = self.data.pop(key)\n        self.data[key] = val\n        return val\n",
    "機械学習モデルのエッジ展開では、重みのビット幅削減だけでなく、推論時のアクティベーションメモリやキャッシュ局所性の最適化が重要になります。",
    "Bayesian inference updates a prior probability distribution using observed evidence via Bayes' theorem to obtain a posterior distribution.",
    "TCP congestion control adjusts the sender window dynamically using slow start, congestion avoidance, and fast recovery to prevent packet collapse.",
    "コンパイラ最適化パスには、死コード削除・共通部分式除去・定数畳み込み・ループ不変コード移動などがあり、実行効率を大きく高めます。",
    "Low-rank matrix approximation via singular value decomposition captures the dominant energy of a linear map in a fraction of the original storage.",
    "The HTTP/3 protocol runs over QUIC on UDP, eliminating head-of-line blocking across independent multiplexed streams on lossy mobile networks.",
    "In astrophysics, general relativity predicts that massive objects curve spacetime, causing light from distant galaxies to bend in gravitational lensing.",
    "def dijkstra(graph, start):\n    import heapq\n    dist = {start: 0}\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')):\n            continue\n        for v, w in graph[u]:\n            nd = d + w\n            if nd < dist.get(v, float('inf')):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n",
    "日本の電力網は東日本が50Hz、西日本が60Hzと周波数が異なっており、東西間の電力融通には周波数変換所が用いられています。",
    "Autoregressive speech and language decoders store past attention keys and values in a KV cache so each newly generated token takes O(T) rather than O(T^2) attention work.",
]


@torch.no_grad()
def _eval_model(model: nn.Module, eval_ids: Sequence[torch.Tensor], t_logits: Sequence[torch.Tensor] | None) -> Dict[str, Any]:
    model.eval()
    nlls, kls = [], []
    top1_h, top1_t = 0, 0
    for i, ids in enumerate(eval_ids):
        lg = model(ids)
        if isinstance(lg, tuple):
            lg = lg[0]
        sf = lg[0, :-1].float()
        tgt = ids[0, 1:]
        nlls.append(float(F.cross_entropy(sf, tgt).item()))
        if t_logits is not None:
            tf = t_logits[i][0, :-1].to(sf.device).float()
            pt = F.softmax(tf, dim=-1)
            kl = float((pt * (F.log_softmax(tf, dim=-1) - F.log_softmax(sf, dim=-1))).sum(dim=-1).mean().item())
            kls.append(max(0.0, kl))
            top1_h += int((sf.argmax(dim=-1) == tf.argmax(dim=-1)).sum().item())
            top1_t += int(tgt.numel())
    mn = float(np.mean(nlls))
    out: Dict[str, Any] = {"ppl": round(float(math.exp(min(20.0, mn))), 3), "nll": round(mn, 4)}
    if t_logits is not None:
        out["kl"] = round(float(np.mean(kls)), 5)
        out["top1_pct"] = round(100.0 * top1_h / max(1, top1_t), 2)
    return out


def _layer_params_m(model: nn.Module) -> float:
    return round(sum(p.numel() for p in model.model.layers.parameters()) / 1e6, 2)


def run_for_model(
    name: str,
    model_dir: Path,
    dev: torch.device,
    run_quant_tests: bool = True,
    skip_trellis2bit: bool = False,
) -> List[Dict[str, Any]]:
    from tokenizers import Tokenizer

    print("\n" + "=" * 105)
    print(f"ZERO-DISTILLATION INTRA-LAYER FOLDING BENCHMARK: {name} ({model_dir})")
    print("=" * 105, flush=True)

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    calib_ids = [torch.tensor([tok.encode(t).ids], dtype=torch.long, device=dev) for t in _CALIB_TEXTS]
    eval_ids = [torch.tensor([tok.encode(t).ids], dtype=torch.long, device=dev) for t in EVAL_TEXTS]

    teacher = load_qwen3(model_dir, device=str(dev), dtype=torch.float32).eval()
    with torch.no_grad():
        t_eval_logits = [teacher(ids).detach().cpu() for ids in eval_ids]
        ev_fp = _eval_model(teacher, eval_ids, None)

    rows: List[Dict[str, Any]] = []

    def _log(cfg: str, mod: nn.Module, ev: Dict[str, Any], dt: float, note: str = "") -> None:
        mb = kiri.physical_size_breakdown(mod)["total_mb"]
        pm = _layer_params_m(mod)
        row = {"model": name, "config": cfg, "layer_params_M": pm, "total_mb": mb, "elapsed_s": round(dt, 1), "note": note, **ev}
        rows.append(row)
        kl_s = f"KL={ev['kl']:.5f} top1={ev['top1_pct']:5.2f}%" if "kl" in ev else "TEACHER"
        print(f"  {cfg:<42s} layers={pm:6.1f}M total={mb:7.2f}MB | PPL={ev['ppl']:7.3f} | {kl_s} ({dt:4.1f}s) {note}", flush=True)

    _log("fp32_teacher", teacher, ev_fp, 0.0)

    def _calib_backbone(m: nn.Module) -> None:
        m.eval()
        with torch.no_grad():
            for ids in calib_ids:
                m.model(ids)

    # 1. Smooth-SwiGLU (lossless FP32 + impact on 2bit Col-Trellis & 4bit OBQ!)
    t0 = time.perf_counter()
    m_sm = copy.deepcopy(teacher).eval()
    rep_sm = smooth_swiglu_gauge(m_sm, _calib_backbone, alpha=0.5, group_size=64)
    ev_sm = _eval_model(m_sm, eval_ids, t_eval_logits)
    _log("1a_smooth_swiglu_fp32 (lossless)", m_sm, ev_sm, time.perf_counter() - t0, f"spike {rep_sm.spike_ratio_before}->{rep_sm.spike_ratio_after}")

    if run_quant_tests and not skip_trellis2bit:
        # Compare 2bit Col-Trellis WITHOUT vs WITH Smooth-SwiGLU (zero extra bytes!)
        for label, use_sm, alpha_v in (
            ("1b_trellis2bit_no_smooth", False, 0.0),
            ("1c_trellis2bit_smooth_a0.5", True, 0.5),
            ("1d_trellis2bit_smooth_a0.75", True, 0.75),
        ):
            t0 = time.perf_counter()
            mq = copy.deepcopy(teacher).eval()
            if use_sm:
                smooth_swiglu_gauge(mq, _calib_backbone, alpha=alpha_v, group_size=64)
            kiri.Recipe(mq, name=label).quantize(
                default="2bit",
                rules={
                    "model.embed_tokens": "keep",
                    "lm_head": "keep",
                    "model.layers.0.*": "4bit",
                    "model.layers.1.*": "4bit",
                    "model.layers.26.*": "4bit",
                    "model.layers.27.*": "4bit",
                },
                group_size=64,
                scale_quant="uint8_row",
                asymmetric_blocks="model.layers",
                calibrate=_calib_backbone,
            )
            quantize_qwen3_tied_head(mq, mode="4bit", group_size=128)
            _log(label, mq, _eval_model(mq, eval_ids, t_eval_logits), time.perf_counter() - t0)
            del mq; gc.collect(); torch.cuda.empty_cache()

    if run_quant_tests:
        # Compare unrotated 4bit gs=64 Asymmetric OBQ WITHOUT vs WITH Smooth-SwiGLU (zero extra bytes!)
        for label, use_sm, alpha_v in (
            ("1e_w4_gs64_no_smooth", False, 0.0),
            ("1f_w4_gs64_smooth_a0.5", True, 0.5),
            ("1g_w4_gs64_smooth_a0.25", True, 0.25),
        ):
            t0 = time.perf_counter()
            mq = copy.deepcopy(teacher).eval()
            if use_sm:
                smooth_swiglu_gauge(mq, _calib_backbone, alpha=alpha_v, group_size=64)
            kiri.Recipe(mq, name=label).quantize(
                default="4bit",
                rules={"model.embed_tokens": "keep", "lm_head": "keep"},
                group_size=64,
                asymmetric_blocks="model.layers",
                calibrate=_calib_backbone,
            )
            quantize_qwen3_tied_head(mq, mode="4bit", group_size=128)
            _log(label, mq, _eval_model(mq, eval_ids, t_eval_logits), time.perf_counter() - t0)
            del mq; gc.collect(); torch.cuda.empty_cache()
    del m_sm; gc.collect(); torch.cuda.empty_cache()

    # 2. Intra-Layer KV Head Folding (8 KV -> 4 KV: -50% KV cache!)
    for label, blk_idxs, do_proc, do_refit in (
        ("2a_kv8to4_all28_no_proc_no_refit", None, False, False),
        ("2b_kv8to4_all28_proc+refit", None, True, True),
        ("2c_kv8to4_mid20_proc+refit", list(range(4, 24)), True, True),
    ):
        t0 = time.perf_counter()
        mkv = copy.deepcopy(teacher).eval()
        rep_kv = fold_kv_heads(
            mkv, _calib_backbone,
            keep_kv_heads=4,
            blocks_attr="model.layers" if blk_idxs is not None else None,
            block_indices=blk_idxs,
            align_v_procrustes=do_proc,
            refit_o_proj=do_refit,
            damp_rel=1e-2,
        )
        _log(label, mkv, _eval_model(mkv, eval_ids, t_eval_logits), time.perf_counter() - t0, f"sim={rep_kv.mean_pair_similarity:.3f} kv=-{rep_kv.kv_cache_reduction_pct:.0f}%")
        if label == "2b_kv8to4_all28_proc+refit" and run_quant_tests:
            # Also test 2b + 4bit gs=64 Asymmetric OBQ (zero-SGD end-to-end!)
            t_q = time.perf_counter()
            kiri.Recipe(mkv, name="kv4_w4").quantize(
                default="4bit",
                rules={"model.embed_tokens": "keep", "lm_head": "keep"},
                group_size=64,
                asymmetric_blocks="model.layers",
                calibrate=_calib_backbone,
            )
            quantize_qwen3_tied_head(mkv, mode="4bit", group_size=128)
            _log("2d_kv8to4_all28 + w4_gs64_asym", mkv, _eval_model(mkv, eval_ids, t_eval_logits), time.perf_counter() - t_q, "KV cache -50%!")
        del mkv; gc.collect(); torch.cuda.empty_cache()

    # 3. Intra-Layer SwiGLU Neuron Folding & Width Compression
    for label, keep_r, do_merge, do_refit in (
        ("3a_mlp_keep0.83_plain_prune", 0.833, False, False),
        ("3b_mlp_keep0.83_fold+refit", 0.833, True, True),
        ("3c_mlp_keep0.75_fold+refit", 0.75, True, True),
    ):
        t0 = time.perf_counter()
        mmlp = copy.deepcopy(teacher).eval()
        rep_n = fold_mlp_neurons(
            mmlp, _calib_backbone,
            keep_ratio=keep_r,
            align_multiple=64,
            merge_similar=do_merge,
            refit_down_proj=do_refit,
            damp_rel=1e-2,
        )
        _log(label, mmlp, _eval_model(mmlp, eval_ids, t_eval_logits), time.perf_counter() - t0, f"{rep_n.orig_width}->{rep_n.new_width} (-{rep_n.width_reduction_pct:.1f}%)")
        del mmlp; gc.collect(); torch.cuda.empty_cache()

    # 4. Joint Gate+Up Input Bottleneck Factorization (Weighted SVD)
    for label, r_ratio in (
        ("4a_joint_gu_svd_r0.75", 0.75),
        ("4b_joint_gu_svd_r0.65", 0.65),
    ):
        t0 = time.perf_counter()
        mgu = copy.deepcopy(teacher).eval()
        rep_gu = factorize_joint_gated_mlp(mgu, _calib_backbone, rank_ratio=r_ratio, align_multiple=32)
        _log(label, mgu, _eval_model(mgu, eval_ids, t_eval_logits), time.perf_counter() - t0, f"{rep_gu.in_features}->r{rep_gu.bottleneck_rank} (gu -{rep_gu.param_reduction_pct:.1f}%)")
        del mgu; gc.collect(); torch.cuda.empty_cache()

    del teacher, t_eval_logits
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="0.6b,1.7b")
    ap.add_argument("--skip-trellis2bit", action="store_true")
    ap.add_argument("--no-quant", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("outputs/intra_fold_5090.json"))
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows: List[Dict[str, Any]] = []
    for tag in [x.strip() for x in args.models.split(",") if x.strip()]:
        if tag == "0.6b":
            all_rows.extend(run_for_model("Qwen3-0.6B", Path("models/Qwen3-0.6B"), dev, run_quant_tests=not args.no_quant, skip_trellis2bit=args.skip_trellis2bit))
        elif tag == "1.7b":
            all_rows.extend(run_for_model("Qwen3-1.7B", Path("models/Qwen3-1.7B"), dev, run_quant_tests=not args.no_quant, skip_trellis2bit=args.skip_trellis2bit))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
