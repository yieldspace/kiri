"""Thin re-export shim delegating all fused inference kernels to `kiri_runtime.kernels`."""

from kiri_runtime.kernels import (
    fused_e8_linear,
    fused_fwht_block,
    fused_fwht_e8_linear,
    fused_fwht_e8_lrq_linear,
    fused_fwht_w4_linear,
    fused_fwht_w8_linear,
    fused_kernels_enabled,
    fused_lrq_linear,
    fused_w4_linear,
    fused_w8_linear,
    kernel_status,
    set_fused_kernels,
)

fwht_e8_linear = fused_fwht_e8_linear
fwht_e8_lrq_linear = fused_fwht_e8_lrq_linear
fwht_w4_linear = fused_fwht_w4_linear
fwht_w8_linear = fused_fwht_w8_linear

__all__ = [
    "set_fused_kernels",
    "fused_kernels_enabled",
    "kernel_status",
    "fused_w4_linear",
    "fused_w8_linear",
    "fused_e8_linear",
    "fused_fwht_e8_linear",
    "fused_fwht_e8_lrq_linear",
    "fused_fwht_w4_linear",
    "fused_fwht_w8_linear",
    "fwht_e8_linear",
    "fwht_e8_lrq_linear",
    "fwht_w4_linear",
    "fwht_w8_linear",
    "fused_fwht_block",
    "fused_lrq_linear",
]
