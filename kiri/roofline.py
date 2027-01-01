"""Hardware-Roofline Cost Model, Width Alignment & Live Kernel Microbenchmarker.

Provides hardware-aware latency, memory-traffic, and break-even rank estimation
across GPUs, Apple Silicon (MPS/ANE), and CPUs for KIRI v4.0 joint optimization.
"""

from __future__ import annotations

import math
import platform
import time
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Tuple, Union

from kiri.sites import BranchSite, CircuitSite, HeadSite, NeuronSite, SubspaceSite, VocabSite


def _default_dequant_overhead() -> Dict[int, float]:
    return {32: 1.0, 16: 1.0, 8: 1.15, 4: 1.35}


@dataclass(frozen=True)
class HardwareProfile:
    """Immutable hardware compute/memory roofline specification."""

    name: str
    peak_flops_fp16: float
    peak_flops_int8: float
    mem_bandwidth_bps: float
    launch_overhead_us: float
    width_align: int = 16
    supported_bits: Tuple[int, ...] = (16, 8, 4)
    dequant_overhead: Mapping[int, float] = field(default_factory=_default_dequant_overhead)
    factorize_speedup_guard: float = 0.90

    def dequant_factor(self, bits: Union[int, float]) -> float:
        b = float(bits)
        if b.is_integer() and int(b) in self.dequant_overhead:
            return float(self.dequant_overhead[int(b)])
        if b in self.dequant_overhead:
            return float(self.dequant_overhead[b])  # type: ignore[index]
        return float(self.dequant_overhead.get(int(round(b)), 1.0))


HARDWARE_PRESETS: Dict[str, HardwareProfile] = {
    "rtx_5090": HardwareProfile(
        name="rtx_5090",
        peak_flops_fp16=419.0e12,
        peak_flops_int8=838.0e12,
        mem_bandwidth_bps=1.792e12,
        launch_overhead_us=4.5,
        width_align=16,
        supported_bits=(16, 8, 4),
        dequant_overhead={32: 1.0, 16: 1.0, 8: 1.15, 4: 1.35},
        factorize_speedup_guard=0.90,
    ),
    "a100": HardwareProfile(
        name="a100",
        peak_flops_fp16=312.0e12,
        peak_flops_int8=624.0e12,
        mem_bandwidth_bps=2.039e12,
        launch_overhead_us=5.5,
        width_align=16,
        supported_bits=(16, 8, 4),
        dequant_overhead={32: 1.0, 16: 1.0, 8: 1.15, 4: 1.35},
        factorize_speedup_guard=0.90,
    ),
    "l4": HardwareProfile(
        name="l4",
        peak_flops_fp16=121.0e12,
        peak_flops_int8=242.0e12,
        mem_bandwidth_bps=300.0e9,
        launch_overhead_us=6.5,
        width_align=16,
        supported_bits=(16, 8, 4),
        dequant_overhead={32: 1.0, 16: 1.0, 8: 1.15, 4: 1.35},
        factorize_speedup_guard=0.90,
    ),
    "t4": HardwareProfile(
        name="t4",
        peak_flops_fp16=65.0e12,
        peak_flops_int8=130.0e12,
        mem_bandwidth_bps=320.0e9,
        launch_overhead_us=7.5,
        width_align=16,
        supported_bits=(16, 8, 4),
        dequant_overhead={32: 1.0, 16: 1.0, 8: 1.18, 4: 1.40},
        factorize_speedup_guard=0.90,
    ),
    "apple_m_mps": HardwareProfile(
        name="apple_m_mps",
        peak_flops_fp16=18.0e12,
        peak_flops_int8=18.0e12,
        mem_bandwidth_bps=200.0e9,
        launch_overhead_us=18.0,
        width_align=16,
        supported_bits=(16, 8, 4),
        dequant_overhead={32: 1.0, 16: 1.0, 8: 1.25, 4: 1.50},
        factorize_speedup_guard=0.90,
    ),
    "apple_m4_metal": HardwareProfile(
        name="apple_m4_metal",
        peak_flops_fp16=4.6e12,
        peak_flops_int8=4.6e12,
        mem_bandwidth_bps=120.0e9,
        launch_overhead_us=15.0,
        width_align=16,
        supported_bits=(16, 8, 4),
        dequant_overhead={32: 1.0, 16: 1.0, 8: 1.20, 4: 1.45},
        factorize_speedup_guard=0.90,
    ),
    "apple_ane_coreml": HardwareProfile(
        name="apple_ane_coreml",
        peak_flops_fp16=19.0e12,
        peak_flops_int8=38.0e12,
        mem_bandwidth_bps=150.0e9,
        launch_overhead_us=12.0,
        width_align=16,
        supported_bits=(16, 8, 4),
        dequant_overhead={32: 1.0, 16: 1.0, 8: 1.10, 4: 1.30},
        factorize_speedup_guard=0.90,
    ),
    "cpu_arm64": HardwareProfile(
        name="cpu_arm64",
        peak_flops_fp16=1.5e12,
        peak_flops_int8=3.0e12,
        mem_bandwidth_bps=100.0e9,
        launch_overhead_us=8.0,
        width_align=8,
        supported_bits=(32, 16, 8, 4),
        dequant_overhead={32: 1.0, 16: 1.05, 8: 1.10, 4: 1.40},
        factorize_speedup_guard=0.90,
    ),
    "cpu_x86_avx512": HardwareProfile(
        name="cpu_x86_avx512",
        peak_flops_fp16=2.5e12,
        peak_flops_int8=8.0e12,
        mem_bandwidth_bps=120.0e9,
        launch_overhead_us=7.0,
        width_align=16,
        supported_bits=(32, 16, 8, 4),
        dequant_overhead={32: 1.0, 16: 1.05, 8: 1.08, 4: 1.35},
        factorize_speedup_guard=0.90,
    ),
    "apple_m4_cpu": HardwareProfile(
        name="apple_m4_cpu",
        peak_flops_fp16=2.0e12,
        peak_flops_int8=4.0e12,
        mem_bandwidth_bps=120.0e9,
        launch_overhead_us=5.0,
        width_align=8,
        supported_bits=(32, 16, 8, 4),
        dequant_overhead={32: 1.0, 16: 1.05, 8: 1.10, 4: 1.35},
        factorize_speedup_guard=0.90,
    ),
    "cpu_x86_avx2": HardwareProfile(
        name="cpu_x86_avx2",
        peak_flops_fp16=1.8e12,
        peak_flops_int8=3.6e12,
        mem_bandwidth_bps=90.0e9,
        launch_overhead_us=8.0,
        width_align=8,
        supported_bits=(32, 16, 8, 4),
        dequant_overhead={32: 1.0, 16: 1.05, 8: 1.12, 4: 1.38},
        factorize_speedup_guard=0.90,
    ),
    "webgpu_m4": HardwareProfile(
        name="webgpu_m4",
        peak_flops_fp16=12.0e12,
        peak_flops_int8=12.0e12,
        mem_bandwidth_bps=120.0e9,
        launch_overhead_us=22.0,
        width_align=16,
        supported_bits=(16, 8, 4),
        dequant_overhead={32: 1.0, 16: 1.0, 8: 1.25, 4: 1.50},
        factorize_speedup_guard=0.90,
    ),
    "wasm_simd128": HardwareProfile(
        name="wasm_simd128",
        peak_flops_fp16=0.3e12,
        peak_flops_int8=0.6e12,
        mem_bandwidth_bps=40.0e9,
        launch_overhead_us=12.0,
        width_align=8,
        supported_bits=(32, 16, 8, 4),
        dequant_overhead={32: 1.0, 16: 1.05, 8: 1.15, 4: 1.40},
        factorize_speedup_guard=0.90,
    ),
}


def register_hardware_profile(
    profile: HardwareProfile,
    *,
    backend: str = "custom",
    sync_native: bool = True,
) -> HardwareProfile:
    """Register a custom HardwareProfile in Python and (when available) the C++23 TargetRegistry."""
    key = profile.name.lower().strip()
    HARDWARE_PRESETS[key] = profile
    if sync_native:
        try:
            from kiri.optimizer.native_engine import KiriOptimizer, find_native_optimizer_lib

            if find_native_optimizer_lib() is not None:
                with KiriOptimizer() as opt:
                    opt.register_target(
                        {
                            "name": key,
                            "backend": backend,
                            "peak_flops_fp16": float(profile.peak_flops_fp16),
                            "peak_flops_int8": float(profile.peak_flops_int8),
                            "mem_bandwidth_bps": float(profile.mem_bandwidth_bps),
                            "launch_overhead_us": float(profile.launch_overhead_us),
                            "width_align": int(profile.width_align),
                            "factorize_speedup_guard": float(profile.factorize_speedup_guard),
                            "dequant_overhead": {
                                str(int(k)): float(v) for k, v in profile.dequant_overhead.items()
                            },
                        }
                    )
        except Exception:
            pass
    return profile


_TARGET_ALIASES: Dict[str, str] = {
    "cuda": "rtx_5090",
    "metal": "apple_m4_metal",
    "cpu": "apple_m4_cpu",
    "webgpu": "webgpu_m4",
    "wasm": "wasm_simd128",
}


def get_hardware_profile(profile: Union[str, HardwareProfile]) -> HardwareProfile:
    """Resolve a preset name or pass through a HardwareProfile instance."""
    if isinstance(profile, HardwareProfile):
        return profile
    key = profile.lower().strip()
    key = _TARGET_ALIASES.get(key, key)
    if key not in HARDWARE_PRESETS:
        avail = ", ".join(sorted(HARDWARE_PRESETS))
        raise KeyError(f"Unknown hardware preset '{profile}'. Available: {avail}")
    return HARDWARE_PRESETS[key]


def align_width(val: int, align: int, min_val: int, max_val: int) -> int:
    """Snap width/rank to a hardware-friendly multiple while clamping & preserving max_val.

    Falls back gracefully to ``eff_align = 2`` (or ``1``) when ``max_val < 2 * align``.
    """
    hi = int(max_val)
    lo = min(int(min_val), hi)
    v = int(val)
    if v >= hi:
        return hi
    if v <= lo:
        return lo

    a = int(align)
    if a <= 1:
        eff_align = 1
    elif hi < 2 * a:
        eff_align = 2 if hi >= 4 else 1
    else:
        eff_align = a

    snapped = int(round(v / eff_align)) * eff_align
    if snapped < lo:
        return lo
    if snapped > hi:
        return hi
    return snapped


def _linear_weight_bytes(
    d_out: int,
    d_in: int,
    bits: Union[int, float],
    group_size: int = 128,
    symmetric: bool = True,
    has_bias: bool = False,
    seed_spec: Optional[object] = None,
) -> int:
    """Exact physical storage bytes matching QuantSpec / SeedVQSpec contract."""
    if d_out <= 0 or d_in <= 0:
        return 0
    if seed_spec is not None:
        from kiri.seed_vq import seed_vq_bytes

        bias_bytes = (d_out * 2) if has_bias else 0
        return int(seed_vq_bytes(d_out, d_in, seed_spec)) + bias_bytes
    b = float(bits)
    bias_bytes = (d_out * (4 if b == 32 else 2)) if has_bias else 0
    if b == 32:
        return d_out * d_in * 4 + bias_bytes
    if b == 16:
        return d_out * d_in * 2 + bias_bytes
    n_groups = math.ceil(d_in / group_size) if (group_size and group_size > 0) else 1
    meta_bytes = d_out * n_groups * 2 * (1 if symmetric else 2)
    if b == 8:
        return d_out * d_in + meta_bytes + bias_bytes
    if b == 4:
        packed_in = (d_in + 1) // 2
        return d_out * packed_in + meta_bytes + bias_bytes
    # Generic sub-byte fallback (supports fractional effective bits)
    return math.ceil(d_out * d_in * b / 8.0) + meta_bytes + bias_bytes


def linear_roofline_latency_us(
    d_out: int,
    d_in: int,
    bits: Union[int, float],
    profile: Union[str, HardwareProfile],
    batch_tokens: int = 1,
    group_size: int = 128,
    symmetric: bool = True,
    has_bias: bool = False,
    seed_spec: Optional[object] = None,
    vq_runtime_mode: str = "packed",
) -> float:
    """Estimate single Linear (d_in -> d_out) latency in microseconds via roofline model."""
    prof = get_hardware_profile(profile)
    if d_out <= 0 or d_in <= 0 or batch_tokens <= 0:
        return 0.0

    b = float(bits)
    if seed_spec is not None and vq_runtime_mode == "materialized":
        w_bytes = d_out * d_in * 2 + ((d_out * 2) if has_bias else 0)
        act_elem_bytes = 2
        peak_flops = prof.peak_flops_fp16
        dequant = 1.0
    else:
        w_bytes = _linear_weight_bytes(
            d_out,
            d_in,
            b,
            group_size=group_size,
            symmetric=symmetric,
            has_bias=has_bias,
            seed_spec=seed_spec,
        )
        act_elem_bytes = 4 if b == 32 else 2
        if b <= 8:
            peak_flops = prof.peak_flops_int8
        elif b == 16:
            peak_flops = prof.peak_flops_fp16
        else:
            peak_flops = prof.peak_flops_fp16 * 0.5
        dequant = prof.dequant_factor(b)
        if seed_spec is not None and vq_runtime_mode == "packed":
            dequant = max(dequant, 1.65)

    act_bytes = int(batch_tokens) * (int(d_in) + int(d_out)) * act_elem_bytes
    total_bytes = w_bytes + act_bytes

    flops = 2.0 * float(batch_tokens) * float(d_out) * float(d_in)
    t_mem_us = (total_bytes / max(1.0, prof.mem_bandwidth_bps)) * 1e6
    t_comp_us = (flops / max(1.0, peak_flops)) * 1e6
    return float(prof.launch_overhead_us + max(t_mem_us, t_comp_us) * dequant)


def hw_break_even_rank(
    d_out: int,
    d_in: int,
    profile: Union[str, HardwareProfile],
    bits: int = 16,
    batch_tokens: int = 1,
    hw_efficiency: float = 0.75,
    min_rank: int = 8,
    group_size: int = 128,
) -> Optional[int]:
    """Return the largest rank ``r`` where factorized (A, B) beats dense latency & params.

    Returns ``None`` if even ``min_rank`` fails to meet ``factorize_speedup_guard``
    (e.g. small layers dominated by the extra kernel launch overhead) or violates
    ``hw_efficiency * d_in * d_out``.
    """
    prof = get_hardware_profile(profile)
    d_out = int(d_out)
    d_in = int(d_in)
    if d_out <= 0 or d_in <= 0:
        return None

    r_param_cap = int(hw_efficiency * d_in * d_out) // max(1, d_in + d_out)
    hi = min(d_in, d_out, r_param_cap)
    lo = int(min_rank)
    if hi < lo:
        return None

    t_dense = linear_roofline_latency_us(
        d_out, d_in, bits, prof, batch_tokens=batch_tokens, group_size=group_size
    )
    target = t_dense * prof.factorize_speedup_guard

    def _t_fact(r: int) -> float:
        return (
            linear_roofline_latency_us(
                r, d_in, bits, prof, batch_tokens=batch_tokens, group_size=group_size
            )
            + linear_roofline_latency_us(
                d_out, r, bits, prof, batch_tokens=batch_tokens, group_size=group_size
            )
        )

    if _t_fact(lo) > target:
        return None

    best = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        if _t_fact(mid) <= target:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _linear_cost(
    d_out: int,
    d_in: int,
    bits: Union[int, float],
    prof: HardwareProfile,
    cost_metric: str,
    batch_tokens: int,
    group_size: int,
    symmetric: bool,
    has_bias: bool,
    seed_spec: Optional[object] = None,
    vq_runtime_mode: str = "packed",
) -> float:
    if d_out <= 0 or d_in <= 0:
        return 0.0
    if cost_metric == "params":
        return float(d_out * d_in + (d_out if has_bias else 0))
    if cost_metric == "bytes":
        return float(
            _linear_weight_bytes(
                d_out, d_in, bits, group_size, symmetric, has_bias, seed_spec=seed_spec
            )
        )
    if cost_metric == "flops":
        return float(2 * batch_tokens * d_out * d_in)
    if cost_metric == "latency_us":
        return linear_roofline_latency_us(
            d_out,
            d_in,
            bits,
            prof,
            batch_tokens,
            group_size,
            symmetric,
            has_bias,
            seed_spec=seed_spec,
            vq_runtime_mode=vq_runtime_mode,
        )
    raise ValueError(
        f"Unsupported cost_metric '{cost_metric}'. Expected one of: params, bytes, latency_us, flops."
    )


def site_option_cost(
    site: CircuitSite,
    k_or_rank: int,
    bits: Union[int, float],
    profile: Union[str, HardwareProfile],
    cost_metric: str = "latency_us",
    batch_tokens: int = 1,
    group_size: int = 128,
    symmetric: bool = True,
    seed_spec: Optional[object] = None,
    vq_runtime_mode: str = "packed",
) -> float:
    """Compute cost of a CircuitSite at width/rank ``k_or_rank`` and precision ``bits``."""
    prof = get_hardware_profile(profile)
    metric = cost_metric.lower()
    if metric not in {"params", "bytes", "latency_us", "flops"}:
        raise ValueError(
            f"Unsupported cost_metric '{cost_metric}'. Expected one of: params, bytes, latency_us, flops."
        )
    b: Union[int, float] = float(bits) if (isinstance(bits, float) and not bits.is_integer()) else int(bits)
    val = int(k_or_rank)

    if isinstance(site, NeuronSite):
        k = max(0, min(val, site.num_units))
        if k == 0:
            return 0.0
        n_up = 2 if site.gate_module is not None else 1
        up_bias = site.up_module.bias is not None
        gate_bias = site.gate_module is not None and site.gate_module.bias is not None
        down_bias = site.down_module.bias is not None
        k_elems = int(getattr(site, "down_kernel_elems", 1))
        total = _linear_cost(
            k, site.in_dim, b, prof, metric, batch_tokens, group_size, symmetric, up_bias,
            seed_spec=seed_spec, vq_runtime_mode=vq_runtime_mode,
        )
        if n_up == 2:
            total += _linear_cost(
                k, site.in_dim, b, prof, metric, batch_tokens, group_size, symmetric, gate_bias,
                seed_spec=seed_spec, vq_runtime_mode=vq_runtime_mode,
            )
        total += _linear_cost(
            site.out_dim, k * k_elems, b, prof, metric, batch_tokens, group_size, symmetric, down_bias,
            seed_spec=seed_spec, vq_runtime_mode=vq_runtime_mode,
        )
        return float(total)

    if isinstance(site, SubspaceSite):
        has_bias = site.module.bias is not None
        if val <= 0:
            return 0.0
        if val >= site.break_even_rank + 1 or val >= site.max_rank:
            return _linear_cost(
                site.out_dim, site.in_dim, b, prof, metric, batch_tokens, group_size, symmetric, has_bias,
                seed_spec=seed_spec, vq_runtime_mode=vq_runtime_mode,
            )
        r = val
        return _linear_cost(
            r, site.in_dim, b, prof, metric, batch_tokens, group_size, symmetric, False,
            seed_spec=seed_spec, vq_runtime_mode=vq_runtime_mode,
        ) + _linear_cost(
            site.out_dim, r, b, prof, metric, batch_tokens, group_size, symmetric, has_bias,
            seed_spec=seed_spec, vq_runtime_mode=vq_runtime_mode,
        )

    if isinstance(site, HeadSite):
        k_heads = max(0, min(val, site.num_heads))
        if k_heads == 0:
            return 0.0
        ratio = max(1, site.num_heads // max(1, site.num_kv_heads))
        k_kv = min(site.num_kv_heads, max(1, k_heads)) if ratio > 1 else max(1, k_heads)
        hd = site.head_dim
        total = 0.0
        if site.q_module is not None:
            total += _linear_cost(
                k_heads * hd, site.q_module.in_features, b, prof, metric, batch_tokens, group_size, symmetric, site.q_module.bias is not None,
                seed_spec=seed_spec, vq_runtime_mode=vq_runtime_mode,
            )
        if site.k_module is not None:
            total += _linear_cost(
                k_kv * hd, site.k_module.in_features, b, prof, metric, batch_tokens, group_size, symmetric, site.k_module.bias is not None,
                seed_spec=seed_spec, vq_runtime_mode=vq_runtime_mode,
            )
        if site.v_module is not None:
            total += _linear_cost(
                k_kv * hd, site.v_module.in_features, b, prof, metric, batch_tokens, group_size, symmetric, site.v_module.bias is not None,
                seed_spec=seed_spec, vq_runtime_mode=vq_runtime_mode,
            )
        total += _linear_cost(
            site.o_module.out_features, k_heads * hd, b, prof, metric, batch_tokens, group_size, symmetric, site.o_module.bias is not None,
            seed_spec=seed_spec, vq_runtime_mode=vq_runtime_mode,
        )
        return float(total)

    if isinstance(site, VocabSite):
        v = max(0, min(val, site.orig_vocab_size))
        if v == 0:
            return 0.0
        total = 0.0
        if site.embed_module is not None:
            if metric == "params":
                total += float(v * site.hidden_dim)
            elif metric == "bytes":
                total += float(
                    _linear_weight_bytes(
                        v, site.hidden_dim, b, group_size, symmetric, False, seed_spec=seed_spec
                    )
                )
            elif metric == "flops":
                total += 0.0
            elif metric == "latency_us":
                gather_bytes = int(batch_tokens) * site.hidden_dim * (4 if b == 32 else 2)
                total += prof.launch_overhead_us + (gather_bytes / max(1.0, prof.mem_bandwidth_bps)) * 1e6
        if site.lm_head_module is not None and not site.tied:
            has_bias = site.lm_head_module.bias is not None
            total += _linear_cost(
                v, site.hidden_dim, b, prof, metric, batch_tokens, group_size, symmetric, has_bias,
                seed_spec=seed_spec, vq_runtime_mode=vq_runtime_mode,
            )
        return float(total)

    if isinstance(site, BranchSite):
        if val <= 0:
            return 0.0
        p_cnt = int(site.param_count)
        if metric == "params":
            return float(p_cnt)
        if metric == "bytes":
            return float(_linear_weight_bytes(1, p_cnt, b, group_size, symmetric, False, seed_spec=seed_spec))
        if metric == "flops":
            return float(2 * batch_tokens * p_cnt)
        # latency_us
        return linear_roofline_latency_us(
            1, p_cnt, b, prof, batch_tokens, group_size, symmetric, False,
            seed_spec=seed_spec, vq_runtime_mode=vq_runtime_mode,
        )

    # Generic fallback
    p_cnt = site.original_params()
    if metric == "params":
        return float(p_cnt)
    if metric == "bytes":
        return float(_linear_weight_bytes(1, p_cnt, b, group_size, symmetric, False, seed_spec=seed_spec))
    if metric == "flops":
        return float(2 * batch_tokens * p_cnt)
    return linear_roofline_latency_us(
        1, p_cnt, b, prof, batch_tokens, group_size, symmetric, False,
        seed_spec=seed_spec, vq_runtime_mode=vq_runtime_mode,
    )


def _sync_device(device) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def profile_hardware_kernels(device=None, iters: int = 20) -> HardwareProfile:
    """Run a fast (~1s) live microbenchmark measuring launch, bandwidth, and matmul FLOP/s."""
    import torch

    if device is None:
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    n_iters = max(5, int(iters))
    dtype = torch.float16 if dev.type in {"cuda", "mps"} else torch.float32

    with torch.no_grad():
        # 1. Kernel launch overhead (tiny matmul)
        s_a = torch.randn(16, 16, device=dev, dtype=dtype)
        s_b = torch.randn(16, 16, device=dev, dtype=dtype)
        for _ in range(5):
            _ = s_a @ s_b
        _sync_device(dev)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = s_a @ s_b
        _sync_device(dev)
        launch_overhead_us = max(1.0, ((time.perf_counter() - t0) / n_iters) * 1e6)

        # 2. Memory bandwidth (read + write copy)
        n_elem = 16 * 1024 * 1024 if dev.type in {"cuda", "mps"} else 4 * 1024 * 1024
        buf_a = torch.empty(n_elem, device=dev, dtype=torch.float32)
        buf_b = torch.empty(n_elem, device=dev, dtype=torch.float32)
        buf_a.zero_()
        buf_b.copy_(buf_a)
        _sync_device(dev)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            buf_b.copy_(buf_a)
        _sync_device(dev)
        dt = max(1e-9, (time.perf_counter() - t0) / n_iters)
        # copy reads + writes = 2 * n_bytes
        mem_bandwidth_bps = (2.0 * n_elem * 4.0) / dt

        # 3. Peak GEMM throughput
        m = 2048 if dev.type in {"cuda", "mps"} else 512
        g_a = torch.randn(m, m, device=dev, dtype=dtype)
        g_b = torch.randn(m, m, device=dev, dtype=dtype)
        for _ in range(3):
            _ = g_a @ g_b
        _sync_device(dev)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = g_a @ g_b
        _sync_device(dev)
        dt_g = max(1e-9, (time.perf_counter() - t0) / n_iters)
        gemm_flops = (2.0 * (m ** 3)) / dt_g

    if dev.type == "cpu":
        arch = platform.machine().lower()
        name = "live_cpu_arm64" if ("arm" in arch or "aarch" in arch) else "live_cpu_x86"
        base_preset = HARDWARE_PRESETS["cpu_arm64" if "arm" in arch or "aarch" in arch else "cpu_x86_avx512"]
        peak_fp16 = max(gemm_flops, 1e9)
        peak_int8 = peak_fp16 * 2.0
    elif dev.type == "mps":
        name = "live_apple_m_mps"
        base_preset = HARDWARE_PRESETS["apple_m_mps"]
        peak_fp16 = max(gemm_flops, 1e9)
        peak_int8 = peak_fp16
    else:
        name = f"live_{torch.cuda.get_device_name(dev).lower().replace(' ', '_')}"
        base_preset = HARDWARE_PRESETS["rtx_5090"]
        peak_fp16 = max(gemm_flops, 1e9)
        peak_int8 = peak_fp16 * 2.0

    return HardwareProfile(
        name=name,
        peak_flops_fp16=peak_fp16,
        peak_flops_int8=peak_int8,
        mem_bandwidth_bps=max(mem_bandwidth_bps, 1e9),
        launch_overhead_us=launch_overhead_us,
        width_align=base_preset.width_align,
        supported_bits=base_preset.supported_bits,
        dequant_overhead=dict(base_preset.dequant_overhead),
        factorize_speedup_guard=base_preset.factorize_speedup_guard,
    )
