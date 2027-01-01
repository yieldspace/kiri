"""Thin re-export shim delegating CUDA Graph utilities to `kiri_runtime.kernels.cuda_graph`."""

from kiri_runtime.kernels.cuda_graph import (
    CUDAGraphRunner,
    capture_cuda_graph,
    prepare_for_cuda_graph,
)

__all__ = [
    "CUDAGraphRunner",
    "prepare_for_cuda_graph",
    "capture_cuda_graph",
]
