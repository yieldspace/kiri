#!/usr/bin/env python3
"""Phase 1 Head-to-Head Benchmark: KIRI-Trellis vs E8 Voronoi Ladder.

Benchmark A: Synthetic Gaussian R-D Curve (512x1024, group_size=64, uint8_row)
  - E8 vs Trellis L=10 (gauss_inv) vs Trellis L=12 (gauss_inv) vs Trellis L=12 (ih4)
  - Rates: 1.0, 1.5, 2.0, 2.5 bit/weight

Benchmark B: Real 421M Model Held-Out Evaluation (`models/laya-typed-decisions`)
  - Keeps boundary/head/embedding fixed identically across all configs:
      layers {0,1,26,27}: 4bit, head.*: 4bit, tok_embeddings: 2bit, scorer/act_head: fp16, type_emb: keep
  - Sweeps the 24 bulk encoder layers (layers 2..25, 120 linear matrices, ~302M params):
      1. e8_2p0_sym
      2. trellis12_2p0_sym
      3. e8_1p5_sym
      4. trellis12_1p5_sym
      5. trellis12_1p5_asym
      6. trellis12_1p5_asym_sp025
      7. e8_1p0_sym
      8. trellis12_1p0_asym
      9. trellis12_1p0_asym_sp025
"""

from __future__ import annotations

import argparse
import copy
import json
import math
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
from examples.laya.model import LayaDecisionModel, LayaTokenizer, load_laya
from examples.laya.modernbert import _apply_rope
from examples.laya.recipe import (
    CALIB_CASES,
    DEFAULT_MODEL_DIR,
    EVAL_CASES,
    capture_teacher_refs,
    encode_cases,
    evaluate_laya,
)
from kiri.seed_vq import SeedVQLinear, SeedVQSpec, encode_seed_vq_block_obq, seed_vq_bytes
from kiri.solvers import _safe_cholesky
from kiri.trellis_vq import (
    TrellisVQLinear,
    compute_asymmetric_target,
    encode_trellis_vq_obq,
    make_trellis_spec,
    trellis_vq_bytes,
)

DEFAULT_OUT_JSON = _REPO / "outputs" / "trellis_phase1_bench.json"


def _model_physical_bytes(model: nn.Module) -> Tuple[int, int]:
    """Return (total_bytes, bulk_bytes_layers_2_to_25) with exact buffer accounting."""
    total = 0
    bulk = 0
    for name, mod in model.named_modules():
        if isinstance(mod, TrellisVQLinear):
            b = mod.physical_bytes()
            total += b
            if _is_bulk_name(name):
                bulk += b
        elif isinstance(mod, SeedVQLinear):
            b = mod.physical_bytes()
            total += b
            if _is_bulk_name(name):
                bulk += b
        elif hasattr(mod, "physical_bytes") and callable(mod.physical_bytes):
            # Only leaf custom quantized modules (avoid double counting containers)
            if len(list(mod.children())) == 0:
                b = int(mod.physical_bytes())
                total += b
                if _is_bulk_name(name):
                    bulk += b
    # Count standard leaf parameters/persistent buffers not belonging to custom quantized leaves
    counted_prefixes = tuple(
        name + "."
        for name, mod in model.named_modules()
        if isinstance(mod, (TrellisVQLinear, SeedVQLinear))
        or (hasattr(mod, "physical_bytes") and callable(mod.physical_bytes) and len(list(mod.children())) == 0)
    )
    counted_exact = {
        name
        for name, mod in model.named_modules()
        if isinstance(mod, (TrellisVQLinear, SeedVQLinear))
        or (hasattr(mod, "physical_bytes") and callable(mod.physical_bytes) and len(list(mod.children())) == 0)
    }
    for pname, p in model.named_parameters():
        if pname in counted_exact or pname.startswith(counted_prefixes):
            continue
        b = int(p.numel()) * int(p.element_size())
        total += b
        if _is_bulk_name(pname):
            bulk += b
    for bname, buf in model.named_buffers():
        if bname in counted_exact or bname.startswith(counted_prefixes):
            continue
        # Match safetensors export: skip non-persistent buffers? Keep persistent ones only.
        parts = bname.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        if parts[-1] in getattr(parent, "_non_persistent_buffers_set", set()):
            continue
        b = int(buf.numel()) * int(buf.element_size())
        total += b
        if _is_bulk_name(bname):
            bulk += b
    return total, bulk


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


def run_synthetic_benchmark() -> List[Dict[str, Any]]:
    print("\n=== Benchmark A: Synthetic Gaussian R-D (512x1024, gs=64, uint8_row) ===", flush=True)
    torch.manual_seed(0)
    n_out, in_features = 512, 1024
    w = torch.randn(n_out, in_features)
    var = float(w.double().pow(2).mean().item())
    rows: List[Dict[str, Any]] = []

    for tag, bpb in [("1p0", 8), ("1p5", 12), ("2p0", 16), ("2p5", 20)]:
        es = SeedVQSpec(
            mode=f"e8_{tag}",
            block_dim=8,
            bits_per_block=bpb,
            group_size=64,
            scale_quant="uint8_row",
            use_fwht=False,
            refine_240=True,
        )
        t0 = time.perf_counter()
        er = encode_seed_vq_block_obq(w, es, L_gram=None, gram_raw=None, scale_refit_sweeps=0)
        et_ms = (time.perf_counter() - t0) * 1000.0
        emse = float((er.weight_hat.double() - w.double()).pow(2).mean().item())
        esqnr = 10.0 * math.log10(var / emse)
        ebpw = 8.0 * seed_vq_bytes(n_out, in_features, es) / (n_out * in_features)
        rows.append({
            "family": "e8", "rate": tag, "L": 0, "codebook": "e8_lattice",
            "bpw": round(ebpw, 4), "sqnr_db": round(esqnr, 3), "delta_db_vs_e8": 0.0,
            "mse": round(emse, 6), "encode_ms": round(et_ms, 1),
        })
        print(f"  E8_{tag:<3s}                bpw={ebpw:.3f}  SQNR={esqnr:5.2f} dB            MSE={emse:.5f}  {et_ms:6.1f} ms", flush=True)

        for L, cb in [(10, "gauss_inv"), (12, "gauss_inv"), (12, "ih4")]:
            ts = make_trellis_spec(
                _rate_mode(tag), L=L, codebook_mode=cb,
                group_size=64, scale_quant="uint8_row", use_fwht=False, tile_n=256,
            )
            t0 = time.perf_counter()
            tr = encode_trellis_vq_obq(w, ts, L_gram=None, gram_raw=None, scale_refit_sweeps=2)
            tt_ms = (time.perf_counter() - t0) * 1000.0
            tmse = float((tr.weight_hat.double() - w.double()).pow(2).mean().item())
            tsqnr = 10.0 * math.log10(var / tmse)
            tbpw = 8.0 * trellis_vq_bytes(n_out, in_features, ts) / (n_out * in_features)
            rows.append({
                "family": "col_trellis", "rate": tag, "L": L, "codebook": cb,
                "bpw": round(tbpw, 4), "sqnr_db": round(tsqnr, 3), "delta_db_vs_e8": round(tsqnr - esqnr, 3),
                "mse": round(tmse, 6), "encode_ms": round(tt_ms, 1),
            })
            print(f"  ColTrellis_{tag} L={L} {cb:<9s} bpw={tbpw:.3f}  SQNR={tsqnr:5.2f} dB ({tsqnr - esqnr:+.2f})  MSE={tmse:.5f}  {tt_ms:6.1f} ms", flush=True)
    return rows


_RATE_TAG_TO_MODE = {"1p0": "1bit", "1p5": "1.5bit", "2p0": "2bit", "2p5": "2.5bit", "3p0": "3bit"}


def _rate_mode(tag: str) -> str:
    return _RATE_TAG_TO_MODE[tag]


def run_anisotropic_benchmark() -> List[Dict[str, Any]]:
    print("\n=== Benchmark A2: Correlated Anisotropic Hessian OBQ (512x512, cond~1000) ===", flush=True)
    torch.manual_seed(2028)
    n_out, K = 512, 512
    w = torch.randn(n_out, K, dtype=torch.float64)
    idx = torch.arange(K, dtype=torch.float64)
    cov = 0.85 ** (idx[:, None] - idx[None, :]).abs()
    d_scale = torch.linspace(1.0, 10.0, K, dtype=torch.float64)
    g = 0.5 * ((d_scale[:, None] * cov * d_scale[None, :]) + (d_scale[:, None] * cov * d_scale[None, :]).T)
    g_reg = g + 0.005 * torch.diagonal(g).mean() * torch.eye(K, dtype=torch.float64)
    L_g = _safe_cholesky(g_reg, base_rel=1e-10)
    y_norm = float(((w @ g) * w).sum().item())
    rows: List[Dict[str, Any]] = []

    for tag, bpb in [("1p0", 8), ("1p5", 12), ("2p0", 16), ("2p5", 20)]:
        es = SeedVQSpec(
            mode=f"e8_{tag}", block_dim=8, bits_per_block=bpb, group_size=64,
            scale_quant="uint8_row", use_fwht=True, fwht_block_size=128, refine_240=True,
        )
        t0 = time.perf_counter()
        er = encode_seed_vq_block_obq(w, es, L_gram=L_g, gram_raw=g, scale_refit_sweeps=2)
        et_ms = (time.perf_counter() - t0) * 1000.0
        ed = er.weight_hat.double() - w
        esqnr = 10.0 * math.log10(y_norm / float(((ed @ g) * ed).sum().item()))

        ts = make_trellis_spec(
            _rate_mode(tag), L=12, codebook_mode="ih4", group_size=64,
            scale_quant="uint8_row", use_fwht=True, fwht_block_size=128, tile_n=256, act_order=True,
        )
        t0 = time.perf_counter()
        tr = encode_trellis_vq_obq(w, ts, L_gram=L_g, gram_raw=g, scale_refit_sweeps=2, rtn_guard=False)
        tt_ms = (time.perf_counter() - t0) * 1000.0
        td = tr.weight_hat.double() - w
        tsqnr = 10.0 * math.log10(y_norm / float(((td @ g) * td).sum().item()))

        rows.append({
            "rate": tag,
            "e8_hsqnr_db": round(esqnr, 3),
            "col_trellis_hsqnr_db": round(tsqnr, 3),
            "delta_db": round(tsqnr - esqnr, 3),
            "e8_ms": round(et_ms, 1),
            "col_trellis_ms": round(tt_ms, 1),
        })
        print(
            f"  {tag}: E8={esqnr:5.2f} dB ({et_ms:6.1f} ms)  |  "
            f"ColTrellis L=12 ih4={tsqnr:5.2f} dB ({tt_ms:6.1f} ms)  delta={tsqnr-esqnr:+.2f} dB",
            flush=True,
        )
    return rows


def _make_chol_from_gram(gram: torch.Tensor, damp_rel: float = 0.01) -> Tuple[torch.Tensor, torch.Tensor]:
    g = 0.5 * (gram.double() + gram.double().T)
    k = g.shape[0]
    mean_diag = max(float(torch.diagonal(g).clamp_min(0.0).mean().item()), 1e-12)
    g_reg = g + (damp_rel * mean_diag) * torch.eye(k, dtype=torch.float64)
    L = _safe_cholesky(g_reg, base_rel=1e-10)
    return L, g


@torch.no_grad()
def _collect_laya_bulk_grams(
    model: LayaDecisionModel,
    calib_enc: List[Dict[str, Any]],
) -> Dict[str, torch.Tensor]:
    """Collect FP64 input Gram matrices for encoder.layers.2..25 linears."""
    grams: Dict[str, torch.Tensor] = {}
    hooks = []

    def _mk_hook(name: str):
        def _hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)
            gt = x.T @ x
            if name in grams:
                grams[name] = grams[name] + gt
            else:
                grams[name] = gt
        return _hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and _is_bulk_name(name):
            hooks.append(mod.register_forward_pre_hook(_mk_hook(name)))
    try:
        for item in calib_enc:
            model.forward_decide(
                item["input_ids"], item["full_bias"], item["slide_bias"],
                item["qtype_t"], item["marker_idx"]
            )
    finally:
        for h in hooks:
            h.remove()
    return grams


def _attn_pre_wo(attn_mod: nn.Module, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    b, s, d = x.shape
    qkv = attn_mod.Wqkv(x).reshape(b, s, 3, attn_mod.num_heads, attn_mod.head_dim)
    q = qkv[:, :, 0].transpose(1, 2)
    k = qkv[:, :, 1].transpose(1, 2)
    v = qkv[:, :, 2].transpose(1, 2)
    cos, sin = attn_mod.rope(s, x.device)
    q = _apply_rope(q, cos, sin)
    k = _apply_rope(k, cos, sin)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return y.transpose(1, 2).reshape(b, s, d)


def _accum_pair_grams(
    xs_t: List[torch.Tensor],
    xs_s: List[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    g_hat: Optional[torch.Tensor] = None
    c_mat: Optional[torch.Tensor] = None
    for xt, xs in zip(xs_t, xs_s):
        a_t = xt.reshape(-1, xt.shape[-1]).to(torch.float64)
        a_s = xs.reshape(-1, xs.shape[-1]).to(torch.float64)
        gt = a_s.T @ a_s
        ct = a_t.T @ a_s
        g_hat = gt if g_hat is None else (g_hat + gt)
        c_mat = ct if c_mat is None else (c_mat + ct)
    assert g_hat is not None and c_mat is not None
    return g_hat, c_mat


def _quantize_bulk_symmetric(
    model: LayaDecisionModel,
    grams: Dict[str, torch.Tensor],
    family: str,
    rate: str,
    L: int = 12,
    codebook_mode: str = "ih4",
    sparse_frac: float = 0.0,
) -> float:
    t0 = time.perf_counter()
    bpb_map = {"1p0": 8, "1p5": 12, "2p0": 16, "2p5": 20}
    for li in range(2, 26):
        layer = model.encoder.layers[li]
        for sub_name, parent, attr in [
            (f"encoder.layers.{li}.attn.Wqkv", layer.attn, "Wqkv"),
            (f"encoder.layers.{li}.attn.Wo", layer.attn, "Wo"),
            (f"encoder.layers.{li}.mlp.w_act", layer.mlp, "w_act"),
            (f"encoder.layers.{li}.mlp.w_gate", layer.mlp, "w_gate"),
            (f"encoder.layers.{li}.mlp.Wo", layer.mlp, "Wo"),
        ]:
            lin: nn.Linear = getattr(parent, attr)
            L_g, g_raw = _make_chol_from_gram(grams[sub_name], damp_rel=0.01)
            if family == "e8":
                spec = SeedVQSpec(
                    mode=f"e8_{rate}",
                    block_dim=8,
                    bits_per_block=bpb_map[rate],
                    group_size=64,
                    scale_quant="uint8_row",
                    use_fwht=True,
                    fwht_block_size=128,
                    refine_240=True,
                )
                res = encode_seed_vq_block_obq(
                    lin.weight.data, spec, L_gram=L_g, gram_raw=g_raw, scale_refit_sweeps=2
                )
                q_mod = SeedVQLinear(
                    in_features=lin.in_features,
                    out_features=lin.out_features,
                    spec=spec,
                    codes=res.codes,
                    scales=res.scales,
                    bias=lin.bias.data if lin.bias is not None else None,
                    scale_row=res.scale_row,
                )
                setattr(parent, attr, q_mod)
            else:
                spec_t = make_trellis_spec(
                    _rate_mode(rate),
                    L=L,
                    codebook_mode=codebook_mode,
                    group_size=64,
                    scale_quant="uint8_row",
                    use_fwht=True,
                    fwht_block_size=128,
                    sparse_outlier_frac=sparse_frac,
                )
                q_mod_t, _ = TrellisVQLinear.from_linear(
                    lin, spec_t, L_gram=L_g, gram_raw=g_raw, scale_refit_sweeps=2, rtn_guard=False
                )
                setattr(parent, attr, q_mod_t)
    return time.perf_counter() - t0


@torch.no_grad()
def _quantize_bulk_asymmetric_lockstep(
    teacher: LayaDecisionModel,
    student: LayaDecisionModel,
    calib_enc: List[Dict[str, Any]],
    rate: str,
    L: int = 12,
    codebook_mode: str = "ih4",
    sparse_frac: float = 0.0,
) -> float:
    """Lockstep sequential layer-by-layer Asymmetric OBQ (X_hat propagation)."""
    t0 = time.perf_counter()
    spec_t = make_trellis_spec(
        _rate_mode(rate),
        L=L,
        codebook_mode=codebook_mode,
        group_size=64,
        scale_quant="uint8_row",
        use_fwht=True,
        fwht_block_size=128,
        sparse_outlier_frac=sparse_frac,
    )

    # Propagate teacher and student embeddings through layers 0..1 (already 4bit in student).
    hs_t: List[torch.Tensor] = []
    hs_s: List[torch.Tensor] = []
    masks_full: List[Optional[torch.Tensor]] = []
    masks_slide: List[Optional[torch.Tensor]] = []
    for item in calib_enc:
        fb = item["full_bias"]
        sb = item["slide_bias"]
        masks_full.append(fb)
        masks_slide.append(sb)
        xt = teacher.encoder.emb_norm(teacher.encoder.tok_embeddings(item["input_ids"]))
        xs = student.encoder.emb_norm(student.encoder.tok_embeddings(item["input_ids"]))
        for li in range(2):
            xt = teacher.encoder.layers[li](xt, full_attn_mask=fb, sliding_attn_mask=sb)
            xs = student.encoder.layers[li](xs, full_attn_mask=fb, sliding_attn_mask=sb)
        hs_t.append(xt)
        hs_s.append(xs)

    def _q_asym(parent: nn.Module, attr: str, g_hat: torch.Tensor, c_mat: torch.Tensor) -> None:
        lin: nn.Linear = getattr(parent, attr)
        w_star, L_hat = compute_asymmetric_target(lin.weight.data, g_hat, c_mat, damp_rel=0.01)
        q_mod, _ = TrellisVQLinear.from_linear(
            lin, spec_t, L_gram=L_hat, gram_raw=g_hat, weight_override=w_star,
            scale_refit_sweeps=2, rtn_guard=False,
        )
        setattr(parent, attr, q_mod)

    for li in range(2, 26):
        tl = teacher.encoder.layers[li]
        sl = student.encoder.layers[li]
        is_global = bool(tl.attn.is_global)
        masks = masks_full if is_global else masks_slide

        # 1. attn.Wqkv
        at_in_t = [tl.attn_norm(x) for x in hs_t]
        at_in_s = [sl.attn_norm(x) for x in hs_s]
        g_hat, c_mat = _accum_pair_grams(at_in_t, at_in_s)
        _q_asym(sl.attn, "Wqkv", g_hat, c_mat)

        # 2. attn.Wo
        wo_in_t = [_attn_pre_wo(tl.attn, x, m) for x, m in zip(at_in_t, masks)]
        wo_in_s = [_attn_pre_wo(sl.attn, x, m) for x, m in zip(at_in_s, masks)]
        g_hat, c_mat = _accum_pair_grams(wo_in_t, wo_in_s)
        _q_asym(sl.attn, "Wo", g_hat, c_mat)

        # Advance residual after attention
        hs_t = [x + tl.attn.Wo(o) for x, o in zip(hs_t, wo_in_t)]
        hs_s = [x + sl.attn.Wo(o) for x, o in zip(hs_s, wo_in_s)]

        # 3. mlp.w_act and mlp.w_gate (share identical input)
        ml_in_t = [tl.mlp_norm(x) for x in hs_t]
        ml_in_s = [sl.mlp_norm(x) for x in hs_s]
        g_hat, c_mat = _accum_pair_grams(ml_in_t, ml_in_s)
        _q_asym(sl.mlp, "w_act", g_hat, c_mat)
        _q_asym(sl.mlp, "w_gate", g_hat, c_mat)

        # 4. mlp.Wo
        mw_in_t = [F.gelu(tl.mlp.w_act(x)) * tl.mlp.w_gate(x) for x in ml_in_t]
        mw_in_s = [F.gelu(sl.mlp.w_act(x)) * sl.mlp.w_gate(x) for x in ml_in_s]
        g_hat, c_mat = _accum_pair_grams(mw_in_t, mw_in_s)
        _q_asym(sl.mlp, "Wo", g_hat, c_mat)

        # Advance residual after MLP
        hs_t = [x + tl.mlp.Wo(o) for x, o in zip(hs_t, mw_in_t)]
        hs_s = [x + sl.mlp.Wo(o) for x, o in zip(hs_s, mw_in_s)]

        # Clear weight cache? Keep it cached for eval speed (24*5 matrices is only ~1GB in fp32)
        if (li - 1) % 6 == 0:
            print(f"    [asym] finished layer {li}/25 ({time.perf_counter()-t0:.1f}s)", flush=True)

    return time.perf_counter() - t0


def run_laya_benchmark(model_dir: Path, codebook_mode: str = "ih4", L: int = 12) -> Dict[str, Any]:
    print(f"\n=== Benchmark B: Laya-Typed-Decisions 421M (L={L}, codebook={codebook_mode}) ===", flush=True)
    tok = LayaTokenizer.from_model_dir(model_dir)
    teacher = load_laya(model_dir, device="cpu", dtype=torch.float32).eval()

    kw = dict(
        max_len=teacher.max_len,
        head_max_len=teacher.head_max_len,
        local_window=teacher.local_attention,
        hidden_size=teacher.hidden_size,
    )
    calib_enc = encode_cases(tok, CALIB_CASES, **kw)
    eval_enc = encode_cases(tok, EVAL_CASES, **kw)
    eval_refs = capture_teacher_refs(teacher, eval_enc, device=torch.device("cpu"))

    fp32_total, fp32_bulk = _model_physical_bytes(teacher)
    fp32_eval = evaluate_laya(teacher, eval_enc, eval_refs, device=torch.device("cpu"))
    print(
        f"  FP32 baseline: total={fp32_total/1e6:.2f} MB  bulk={fp32_bulk/1e6:.2f} MB  "
        f"agree={fp32_eval['agreement_pct']}%  KL={fp32_eval['mean_kl']}",
        flush=True,
    )

    # Collect teacher bulk grams once for symmetric OBQ runs.
    t_g0 = time.perf_counter()
    bulk_grams = _collect_laya_bulk_grams(teacher, calib_enc)
    bulk_params = sum(
        m.weight.numel()
        for n, m in teacher.named_modules()
        if isinstance(m, nn.Linear) and _is_bulk_name(n)
    )
    print(f"  Collected {len(bulk_grams)} bulk Gram matrices ({bulk_params/1e6:.2f}M params) in {time.perf_counter()-t_g0:.1f}s", flush=True)

    # Build one shared base model with boundary/head/embedding quantized identically across ALL runs.
    base_student = copy.deepcopy(teacher).eval()
    base_recipe = kiri.Recipe(base_student, name="laya-shared-boundary", device=torch.device("cpu"))

    def _calib_base(m: nn.Module) -> None:
        m.eval()
        with torch.no_grad():
            for item in calib_enc:
                m.forward_decide(
                    item["input_ids"], item["full_bias"], item["slide_bias"],
                    item["qtype_t"], item["marker_idx"]
                )

    t_b0 = time.perf_counter()
    base_recipe.quantize(
        default="keep",
        rules={
            "encoder.layers.0.*": "4bit",
            "encoder.layers.1.*": "4bit",
            "encoder.layers.26.*": "4bit",
            "encoder.layers.27.*": "4bit",
            "encoder.tok_embeddings": "2bit",
            "head.*": "4bit",
            "scorer.*": "fp16",
            "act_head.*": "fp16",
            "type_emb": "keep",
        },
        calibrate=_calib_base,
        group_size=64,
        fwht_block_size=128,
        scale_quant="uint8_row",
        min_in_features=16,
    )
    print(f"  Quantized shared boundary/head/embedding in {time.perf_counter()-t_b0:.1f}s", flush=True)

    configs = [
        ("e8_2p0_sym", "e8", "2p0", "sym", 0.0),
        ("trellis12_2p0_sym", "trellis", "2p0", "sym", 0.0),
        ("e8_1p5_sym", "e8", "1p5", "sym", 0.0),
        ("trellis12_1p5_sym", "trellis", "1p5", "sym", 0.0),
        ("trellis12_1p5_asym", "trellis", "1p5", "asym", 0.0),
        ("trellis12_1p5_asym_sp025", "trellis", "1p5", "asym", 0.0025),
        ("e8_1p0_sym", "e8", "1p0", "sym", 0.0),
        ("trellis12_1p0_asym", "trellis", "1p0", "asym", 0.0),
        ("trellis12_1p0_asym_sp025", "trellis", "1p0", "asym", 0.0025),
    ]

    results: List[Dict[str, Any]] = []
    for name, family, rate, obq_mode, sp_frac in configs:
        print(f"\n  --> Running config: {name}", flush=True)
        student = copy.deepcopy(base_student).eval()
        if obq_mode == "sym":
            enc_s = _quantize_bulk_symmetric(
                student, bulk_grams, family=family, rate=rate, L=L,
                codebook_mode=codebook_mode, sparse_frac=sp_frac,
            )
        else:
            enc_s = _quantize_bulk_asymmetric_lockstep(
                teacher, student, calib_enc, rate=rate, L=L,
                codebook_mode=codebook_mode, sparse_frac=sp_frac,
            )
        tot_b, bulk_b = _model_physical_bytes(student)
        bulk_bpw = 8.0 * bulk_b / bulk_params
        ev = evaluate_laya(student, eval_enc, eval_refs, device=torch.device("cpu"))
        row = {
            "config": name,
            "family": family,
            "rate": rate,
            "L": L if family == "trellis" else 0,
            "codebook": codebook_mode if family == "trellis" else "e8_lattice",
            "obq_mode": obq_mode,
            "sparse_frac": sp_frac,
            "bulk_mb": round(bulk_b / 1e6, 2),
            "total_mb": round(tot_b / 1e6, 2),
            "bulk_bpw": round(bulk_bpw, 3),
            "encode_s": round(enc_s, 2),
            **ev,
        }
        results.append(row)
        print(
            f"  [DONE] {name:<26s}  bulk={bulk_b/1e6:5.2f} MB ({bulk_bpw:.3f} bpw)  "
            f"total={tot_b/1e6:6.2f} MB  agree={ev['agreement_pct']:6.2f}% ({ev['agreement_str']})  "
            f"act={ev['act_agreement_pct']:6.2f}%  KL={ev['mean_kl']:.5f}  brier={ev['mean_brier_diff']:.5f}  "
            f"t={enc_s:.1f}s",
            flush=True,
        )
        del student

    return {
        "fp32_baseline": {
            "total_mb": round(fp32_total / 1e6, 2),
            "bulk_mb": round(fp32_bulk / 1e6, 2),
            "bulk_params": int(bulk_params),
            **fp32_eval,
        },
        "configs": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 KIRI-Trellis vs E8 benchmark")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--skip-laya", action="store_true")
    parser.add_argument("--codebook", choices=["gauss_inv", "ih4"], default="ih4")
    parser.add_argument("--L", type=int, default=12)
    args = parser.parse_args()

    payload: Dict[str, Any] = {
        "synthetic_rd": run_synthetic_benchmark(),
        "anisotropic_obq": run_anisotropic_benchmark(),
    }
    if not args.skip_laya:
        payload["laya_421m"] = run_laya_benchmark(args.model_dir, codebook_mode=args.codebook, L=args.L)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
