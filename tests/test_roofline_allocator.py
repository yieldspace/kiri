"""Tests for hardware-roofline cost model & alignment (kiri/roofline.py)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from kiri.roofline import (
    HARDWARE_PRESETS,
    HardwareProfile,
    align_width,
    get_hardware_profile,
    hw_break_even_rank,
    linear_roofline_latency_us,
    profile_hardware_kernels,
    site_option_cost,
)
from kiri.sites import BranchSite, HeadSite, NeuronSite, SubspaceSite, VocabSite


EXPECTED_PRESETS = {
    "rtx_5090",
    "a100",
    "l4",
    "t4",
    "apple_m_mps",
    "apple_ane_coreml",
    "cpu_arm64",
    "cpu_x86_avx512",
}


def test_hardware_presets_complete_and_valid():
    assert EXPECTED_PRESETS.issubset(set(HARDWARE_PRESETS.keys()))
    for name, prof in HARDWARE_PRESETS.items():
        assert isinstance(prof, HardwareProfile)
        assert prof.name == name
        assert prof.peak_flops_fp16 > 0
        assert prof.peak_flops_int8 > 0
        assert prof.mem_bandwidth_bps > 0
        assert prof.launch_overhead_us > 0
        assert prof.width_align >= 1
        assert 0.0 < prof.factorize_speedup_guard <= 1.0
        assert get_hardware_profile(name) is prof
        assert get_hardware_profile(prof) is prof
    with pytest.raises(KeyError):
        get_hardware_profile("nonexistent_gpu")


def test_align_width_normal_and_edge_cases():
    # Normal snapping to multiple of 16
    assert align_width(100, align=16, min_val=16, max_val=256) == 96
    assert align_width(105, align=16, min_val=16, max_val=256) == 112
    # Endpoint preservation for max_val even if not divisible by align
    assert align_width(199, align=16, min_val=16, max_val=199) == 199
    assert align_width(250, align=16, min_val=16, max_val=199) == 199
    # Clamping to min_val
    assert align_width(2, align=16, min_val=8, max_val=128) == 8
    # Graceful fallback when max_val < 2 * align (eff_align = 2 or 1)
    assert align_width(19, align=16, min_val=2, max_val=25) in (18, 20)
    assert align_width(2, align=16, min_val=1, max_val=3) == 2
    assert align_width(3, align=16, min_val=1, max_val=3) == 3


def test_linear_roofline_latency_monotonic_and_quant():
    prof = HARDWARE_PRESETS["rtx_5090"]
    t_b1_fp16 = linear_roofline_latency_us(4096, 4096, 16, prof, batch_tokens=1)
    t_b1_int8 = linear_roofline_latency_us(4096, 4096, 8, prof, batch_tokens=1)
    t_b1_int4 = linear_roofline_latency_us(4096, 4096, 4, prof, batch_tokens=1)
    # Bandwidth-bound decode: 4-bit < 8-bit < 16-bit even with dequant overhead
    assert t_b1_int4 < t_b1_int8 < t_b1_fp16
    # Larger batch never decreases latency
    t_b512_fp16 = linear_roofline_latency_us(4096, 4096, 16, prof, batch_tokens=512)
    assert t_b512_fp16 > t_b1_fp16
    # Bias increases bytes/latency slightly
    t_bias = linear_roofline_latency_us(4096, 4096, 16, prof, batch_tokens=1, has_bias=True)
    assert t_bias > t_b1_fp16
    # Zero dimensions return 0
    assert linear_roofline_latency_us(0, 128, 16, prof) == 0.0


def test_hw_break_even_rank():
    prof = HARDWARE_PRESETS["rtx_5090"]
    # Tiny layer: extra launch overhead prevents any factorization speedup
    assert hw_break_even_rank(32, 32, prof, bits=16, batch_tokens=1, min_rank=8) is None
    # Large layer: positive break-even rank obeying both param cap & speedup guard
    r = hw_break_even_rank(4096, 4096, prof, bits=16, batch_tokens=1, hw_efficiency=0.75, min_rank=8)
    assert r is not None
    assert 8 <= r <= int(0.75 * 4096 * 4096) // (4096 + 4096)
    t_dense = linear_roofline_latency_us(4096, 4096, 16, prof, batch_tokens=1)
    t_fact = linear_roofline_latency_us(r, 4096, 16, prof, batch_tokens=1) + linear_roofline_latency_us(4096, r, 16, prof, batch_tokens=1)
    assert t_fact <= t_dense * prof.factorize_speedup_guard + 1e-6


def test_site_option_cost_all_sites_and_metrics():
    prof = HARDWARE_PRESETS["l4"]

    up = nn.Linear(128, 512, bias=True)
    down = nn.Linear(512, 128, bias=True)
    n_site = NeuronSite(name="mlp", up_module=up, down_module=down)

    lin = nn.Linear(256, 256, bias=False)
    s_site = SubspaceSite(name="proj", module=lin)

    q = nn.Linear(128, 128, bias=False)
    k = nn.Linear(128, 64, bias=False)
    v = nn.Linear(128, 64, bias=False)
    o = nn.Linear(128, 128, bias=False)
    h_site = HeadSite(
        name="attn", q_module=q, k_module=k, v_module=v, o_module=o,
        num_heads=4, num_kv_heads=2, head_dim=32,
    )

    emb = nn.Embedding(1000, 128)
    head = nn.Linear(128, 1000, bias=True)
    v_site = VocabSite(name="vocab", embed_module=emb, lm_head_module=head, tied=False)

    b_site = BranchSite(name="branch", param_count=4096)

    for metric in ("params", "bytes", "latency_us", "flops"):
        c_n_hi = site_option_cost(n_site, 512, 16, prof, cost_metric=metric)
        c_n_lo = site_option_cost(n_site, 256, 8, prof, cost_metric=metric)
        assert c_n_hi > 0 and c_n_lo > 0
        if metric in ("params", "flops"):
            assert c_n_lo < c_n_hi
        if metric == "bytes":
            assert c_n_lo < c_n_hi

        assert site_option_cost(s_site, 64, 16, prof, cost_metric=metric) > 0
        assert site_option_cost(s_site, 256, 16, prof, cost_metric=metric) > 0
        assert site_option_cost(h_site, 2, 16, prof, cost_metric=metric) < site_option_cost(h_site, 4, 16, prof, cost_metric=metric)
        assert site_option_cost(v_site, 500, 16, prof, cost_metric=metric) <= site_option_cost(v_site, 1000, 16, prof, cost_metric=metric)
        assert site_option_cost(b_site, 0, 16, prof, cost_metric=metric) == 0.0
        assert site_option_cost(b_site, 1, 16, prof, cost_metric=metric) > 0.0

    # Exact byte formula check for symmetric INT4 odd-in Linear: ceil(33/2)=17 + 1 group * 2 bytes = 19 bytes/row
    odd_lin = nn.Linear(33, 10, bias=False)
    odd_site = SubspaceSite(name="odd", module=odd_lin)
    assert site_option_cost(odd_site, 33, 4, prof, cost_metric="bytes", group_size=128, symmetric=True) == 10 * (17 + 2)

    with pytest.raises(ValueError):
        site_option_cost(n_site, 64, 16, prof, cost_metric="invalid_metric")


def test_profile_hardware_kernels_cpu():
    prof = profile_hardware_kernels(device="cpu", iters=5)
    assert isinstance(prof, HardwareProfile)
    assert prof.name.startswith("live_cpu")
    assert prof.peak_flops_fp16 > 0
    assert prof.mem_bandwidth_bps > 0
    assert prof.launch_overhead_us > 0
