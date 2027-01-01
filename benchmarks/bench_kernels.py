"""Benchmark suite for KIRI fused quantized linear kernels (CPU / MPS / CUDA).

Measures latency (ms), effective weight bandwidth (GB/s), peak RAM/VRAM (MB),
and speedups vs both PyTorch eager `packed` (`use_fused_kernels=False`) and
dense `F.linear` across M in (1, 4, 16, 64) on:
  1. 4096 x 4096  (W4, W8, e8_1p5, e8_2p0, e8_2p5, e8_3p0)
  2. Whisper-like 3200 x 1280  (W4, e8_2p0, e8_3p0)
  3. 6-layer SpeechBlockStack (d_model=512, d_ff=2048), M=1 and M=16 streaming speech.

Usage:
  python benchmarks/bench_kernels.py --device auto --out outputs/bench_kernels_mps.json
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure local repo root is importable when invoked directly as a script
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from kiri.kernels import kernel_status, set_fused_kernels
from kiri.quant import QuantSpec, QuantizedLinear, weight_bytes
from kiri.seed_vq import (
    SEED_VQ_PRESETS,
    SeedVQLinear,
    SeedVQSpec,
    num_blocks,
    num_groups,
    seed_vq_bytes,
)

BATCH_SIZES = (1, 4, 16, 64)
LARGE_SCHEMES = ("w4", "w8", "e8_1p5", "e8_2p0", "e8_2p5", "e8_3p0")
WHISPER_SCHEMES = ("w4", "e8_2p0", "e8_3p0")
SPEECH_SCHEMES = ("w4", "e8_2p0", "e8_3p0")


def _resolve_device(req: str) -> torch.device:
    r = req.lower().strip()
    if r == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if r == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if r == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS requested but not available")
    return torch.device(r)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _reset_peak_mem(device: torch.device) -> float:
    """Reset peak memory counters where supported and return baseline MB."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        return float(torch.cuda.memory_allocated(device)) / (1024.0 * 1024.0)
    if device.type == "mps" and hasattr(torch, "mps"):
        try:
            return float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes, Linux in kilobytes
    scale = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return float(rss_kb) / scale


def _read_peak_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    if device.type == "mps" and hasattr(torch, "mps"):
        try:
            return float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0)
        except Exception:
            try:
                return float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0)
            except Exception:
                return 0.0
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return float(rss_kb) / scale


def _time_fn(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int,
    iters: int,
) -> Tuple[Dict[str, float], float]:
    _reset_peak_mem(device)
    with torch.no_grad():
        for _ in range(max(1, warmup)):
            fn()
        _sync(device)

        times_ms: List[float] = []
        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            fn()
            _sync(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_mb = _read_peak_mem_mb(device)
    arr = sorted(times_ms)
    n = len(arr)
    p95_idx = min(n - 1, max(0, int(0.95 * n + 0.999999) - 1))
    stats = {
        "p50_ms": float(statistics.median(arr)),
        "p95_ms": float(arr[p95_idx]),
        "mean_ms": float(sum(arr) / n),
        "min_ms": float(arr[0]),
    }
    return stats, peak_mb


def _build_quant_module(
    out_features: int,
    in_features: int,
    scheme: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    group_size: int = 128,
    has_bias: bool = True,
) -> Tuple[nn.Module, int]:
    """Construct a packed QuantizedLinear or SeedVQLinear directly on device for benchmarking."""
    scale_bits = 16 if dtype == torch.float16 else 32
    bias = torch.zeros(out_features, device=device, dtype=dtype) if has_bias else None

    if scheme in ("w4", "w8"):
        bits = 4 if scheme == "w4" else 8
        spec = QuantSpec(bits=bits, group_size=group_size, symmetric=True, scale_bits=scale_bits)
        eff_g = in_features if group_size <= 0 or group_size >= in_features else group_size
        ng = (in_features + eff_g - 1) // eff_g
        q_int = torch.randint(spec.qmin, spec.qmax + 1, (out_features, in_features), dtype=torch.int8)
        scales = (torch.rand((out_features, ng), dtype=torch.float32) * 0.05 + 0.01).to(spec.scale_dtype)
        mod = QuantizedLinear(
            in_features=in_features,
            out_features=out_features,
            spec=spec,
            q_int=q_int,
            scales=scales,
            bias=bias.cpu() if bias is not None else None,
            use_fused_kernels=True,
        ).to(device).eval()
        w_bytes = weight_bytes(out_features, in_features, spec)
        return mod, w_bytes

    if scheme in SEED_VQ_PRESETS:
        base = SEED_VQ_PRESETS[scheme]
        spec = SeedVQSpec(
            mode=base.mode,
            block_dim=base.block_dim,
            bits_per_block=base.bits_per_block,
            group_size=group_size,
            scale_bits=scale_bits,
            use_fwht=False,
        )
        b_tot = num_blocks(in_features, spec.block_dim)
        n_g = num_groups(in_features, spec)
        row_bytes = (b_tot * spec.bits_per_block + 7) // 8
        codes = torch.randint(0, 256, (out_features, row_bytes), dtype=torch.uint8)
        scales = (torch.rand((out_features, n_g), dtype=torch.float32) * 0.05 + 0.01).to(spec.scale_dtype)
        mod = SeedVQLinear(
            in_features=in_features,
            out_features=out_features,
            spec=spec,
            codes=codes,
            scales=scales,
            bias=bias.cpu() if bias is not None else None,
            use_fused_kernels=True,
        ).to(device).eval()
        w_bytes = seed_vq_bytes(out_features, in_features, spec)
        return mod, w_bytes

    raise ValueError(f"Unknown scheme: {scheme}")


def _set_use_fused(mod: nn.Module, enabled: bool) -> None:
    for m in mod.modules():
        if isinstance(m, (QuantizedLinear, SeedVQLinear)):
            m.use_fused_kernels = enabled
            if isinstance(m, SeedVQLinear):
                m.runtime_mode = "fused" if enabled else "packed"


def _effective_gbps(n_bytes: int, latency_ms: float) -> float:
    if latency_ms <= 0.0:
        return 0.0
    return (float(n_bytes) / (latency_ms * 1e-3)) / 1e9


def _bench_linear_suite(
    name: str,
    out_features: int,
    in_features: int,
    schemes: Tuple[str, ...],
    batch_sizes: Tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    suite: Dict[str, Any] = {
        "name": name,
        "out_features": out_features,
        "in_features": in_features,
        "dtype": str(dtype).replace("torch.", ""),
        "results": [],
    }
    dense_w = torch.randn((out_features, in_features), device=device, dtype=dtype) * 0.02
    dense_b = torch.zeros(out_features, device=device, dtype=dtype)
    dense_bytes = out_features * in_features * dense_w.element_size()

    dense_by_m: Dict[int, Dict[str, float]] = {}
    for m in batch_sizes:
        x = torch.randn((m, in_features), device=device, dtype=dtype)
        d_stats, d_peak = _time_fn(lambda: F.linear(x, dense_w, dense_b), device, warmup, iters)
        dense_by_m[m] = {"p50_ms": d_stats["p50_ms"], "peak_mb": d_peak}
        suite["results"].append({
            "scheme": f"dense_{str(dtype).replace('torch.', '')}",
            "M": m,
            "mode": "dense",
            "weight_bytes": dense_bytes,
            "p50_ms": d_stats["p50_ms"],
            "p95_ms": d_stats["p95_ms"],
            "mean_ms": d_stats["mean_ms"],
            "eff_weight_gbps": _effective_gbps(dense_bytes, d_stats["p50_ms"]),
            "peak_mem_mb": d_peak,
            "speedup_vs_eager_packed": None,
            "speedup_vs_dense": 1.0,
        })

    del dense_w, dense_b
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for scheme in schemes:
        mod, w_bytes = _build_quant_module(out_features, in_features, scheme, device, dtype)
        for m in batch_sizes:
            x = torch.randn((m, in_features), device=device, dtype=dtype)

            # Eager packed baseline
            _set_use_fused(mod, False)
            eager_iters = min(iters, 15 if (out_features >= 3200 and scheme.startswith("e8_")) else iters)
            eager_warmup = min(warmup, 3)
            e_stats, e_peak = _time_fn(lambda: mod(x), device, eager_warmup, eager_iters)

            # Fused kernel path
            _set_use_fused(mod, True)
            f_stats, f_peak = _time_fn(lambda: mod(x), device, warmup, iters)

            dense_p50 = dense_by_m[m]["p50_ms"]
            suite["results"].append({
                "scheme": scheme,
                "M": m,
                "mode": "fused",
                "weight_bytes": w_bytes,
                "p50_ms": f_stats["p50_ms"],
                "p95_ms": f_stats["p95_ms"],
                "mean_ms": f_stats["mean_ms"],
                "eff_weight_gbps": _effective_gbps(w_bytes, f_stats["p50_ms"]),
                "peak_mem_mb": f_peak,
                "eager_packed_p50_ms": e_stats["p50_ms"],
                "eager_packed_peak_mb": e_peak,
                "speedup_vs_eager_packed": e_stats["p50_ms"] / max(1e-9, f_stats["p50_ms"]),
                "speedup_vs_dense": dense_p50 / max(1e-9, f_stats["p50_ms"]),
            })

        del mod
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return suite


class SpeechBlock(nn.Module):
    """Streaming speech Transformer-like block (Pre-LN + QKV/O + FFN with residual)."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        make_linear: Callable[[int, int], nn.Module],
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model, dtype=dtype)
        self.qkv = make_linear(d_model, 3 * d_model)
        self.proj = make_linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model, dtype=dtype)
        self.fc1 = make_linear(d_model, d_ff)
        self.fc2 = make_linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        q, _k, _v = self.qkv(h).chunk(3, dim=-1)
        x = x + self.proj(q)
        h = self.ln2(x)
        x = x + self.fc2(F.gelu(self.fc1(h)))
        return x


class SpeechBlockStack(nn.Module):
    """6-layer speech block stack for streaming speech latency benchmarking."""

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        d_ff: int,
        make_linear: Callable[[int, int], nn.Module],
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [SpeechBlock(d_model, d_ff, make_linear, dtype=dtype) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


def _bench_speech_stack(
    device: torch.device,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
    n_layers: int = 6,
    d_model: int = 512,
    d_ff: int = 2048,
    batch_sizes: Tuple[int, ...] = (1, 16),
) -> Dict[str, Any]:
    suite: Dict[str, Any] = {
        "name": f"SpeechBlockStack_{n_layers}L_d{d_model}_ff{d_ff}",
        "n_layers": n_layers,
        "d_model": d_model,
        "d_ff": d_ff,
        "dtype": str(dtype).replace("torch.", ""),
        "results": [],
    }

    def _make_dense(in_f: int, out_f: int) -> nn.Module:
        return nn.Linear(in_f, out_f, bias=True, dtype=dtype)

    dense_stack = SpeechBlockStack(n_layers, d_model, d_ff, _make_dense, dtype=dtype).to(device).eval()
    dense_bytes = sum(
        m.weight.numel() * m.weight.element_size()
        for m in dense_stack.modules()
        if isinstance(m, nn.Linear)
    )
    dense_by_m: Dict[int, float] = {}
    for m in batch_sizes:
        x = torch.randn((m, d_model), device=device, dtype=dtype)
        d_stats, d_peak = _time_fn(lambda: dense_stack(x), device, warmup, iters)
        dense_by_m[m] = d_stats["p50_ms"]
        suite["results"].append({
            "scheme": f"dense_{str(dtype).replace('torch.', '')}",
            "M": m,
            "mode": "dense",
            "weight_bytes": dense_bytes,
            "p50_ms": d_stats["p50_ms"],
            "p95_ms": d_stats["p95_ms"],
            "mean_ms": d_stats["mean_ms"],
            "eff_weight_gbps": _effective_gbps(dense_bytes, d_stats["p50_ms"]),
            "peak_mem_mb": d_peak,
            "speedup_vs_eager_packed": None,
            "speedup_vs_dense": 1.0,
        })
    del dense_stack
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for scheme in SPEECH_SCHEMES:
        total_w_bytes = 0

        def _make_q(in_f: int, out_f: int) -> nn.Module:
            nonlocal total_w_bytes
            mod, wb = _build_quant_module(out_f, in_f, scheme, device, dtype)
            total_w_bytes += wb
            return mod

        stack = SpeechBlockStack(n_layers, d_model, d_ff, _make_q, dtype=dtype).to(device).eval()
        for m in batch_sizes:
            x = torch.randn((m, d_model), device=device, dtype=dtype)

            _set_use_fused(stack, False)
            eager_iters = min(iters, 15 if scheme.startswith("e8_") else iters)
            e_stats, e_peak = _time_fn(lambda: stack(x), device, min(warmup, 3), eager_iters)

            _set_use_fused(stack, True)
            f_stats, f_peak = _time_fn(lambda: stack(x), device, warmup, iters)

            dense_p50 = dense_by_m[m]
            suite["results"].append({
                "scheme": scheme,
                "M": m,
                "mode": "fused",
                "weight_bytes": total_w_bytes,
                "p50_ms": f_stats["p50_ms"],
                "p95_ms": f_stats["p95_ms"],
                "mean_ms": f_stats["mean_ms"],
                "eff_weight_gbps": _effective_gbps(total_w_bytes, f_stats["p50_ms"]),
                "peak_mem_mb": f_peak,
                "eager_packed_p50_ms": e_stats["p50_ms"],
                "eager_packed_peak_mb": e_peak,
                "speedup_vs_eager_packed": e_stats["p50_ms"] / max(1e-9, f_stats["p50_ms"]),
                "speedup_vs_dense": dense_p50 / max(1e-9, f_stats["p50_ms"]),
            })
        del stack
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return suite


def _print_summary(report: Dict[str, Any]) -> None:
    print(f"\n=== KIRI Fused Kernel Benchmark ({report['device']}, {report['dtype']}) ===")
    print(f"kernel_status: {report['kernel_status']}")
    for suite in report["suites"]:
        print(f"\n--- {suite['name']} ---")
        print(
            f"{'scheme':<12} {'M':>4} {'p50(ms)':>10} {'GB/s':>9} "
            f"{'peak(MB)':>9} {'vs_eager':>9} {'vs_dense':>9}"
        )
        for r in suite["results"]:
            ve = f"{r['speedup_vs_eager_packed']:.2f}x" if r.get("speedup_vs_eager_packed") else "-"
            vd = f"{r['speedup_vs_dense']:.2f}x" if r.get("speedup_vs_dense") else "-"
            print(
                f"{r['scheme']:<12} {r['M']:>4d} {r['p50_ms']:>10.3f} {r['eff_weight_gbps']:>9.2f} "
                f"{r['peak_mem_mb']:>9.1f} {ve:>9} {vd:>9}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark KIRI fused quantized linear kernels.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32"])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out", type=str, default=None, help="Output JSON path.")
    args = parser.parse_args()

    device = _resolve_device(args.device)
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    set_fused_kernels(True)

    out_path = Path(args.out) if args.out else (_REPO_ROOT / "outputs" / f"bench_kernels_{device.type}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    suites = [
        _bench_linear_suite(
            "linear_4096x4096",
            4096,
            4096,
            LARGE_SCHEMES,
            BATCH_SIZES,
            device,
            dtype,
            args.warmup,
            args.iters,
        ),
        _bench_linear_suite(
            "whisper_3200x1280",
            3200,
            1280,
            WHISPER_SCHEMES,
            BATCH_SIZES,
            device,
            dtype,
            args.warmup,
            args.iters,
        ),
        _bench_speech_stack(
            device,
            dtype,
            args.warmup,
            args.iters,
            n_layers=6,
            d_model=512,
            d_ff=2048,
            batch_sizes=(1, 16),
        ),
    ]

    report: Dict[str, Any] = {
        "device": device.type,
        "dtype": args.dtype,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "kernel_status": kernel_status(),
        "warmup": args.warmup,
        "iters": args.iters,
        "suites": suites,
    }

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_summary(report)
    print(f"\nSaved benchmark JSON to {out_path}")


if __name__ == "__main__":
    main()
