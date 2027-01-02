"""Unified Vertical C++23 Optimizer Engine Python Bridge (`kiri.optimizer.native_engine`).

Wraps `libkiri_optimizer.{dylib,so,dll}` (`engine/include/kiri_optimizer.h`) so ONE
C++23 engine owns, schedules, caches analyses for, guards (with snapshot rollback),
verifies, and executes ALL KIRI optimizations vertically across:
  - Model domain  (all 12 canonical PGO/Structure/Quantize/Refine/Lowering stages + custom)
  - Bridge domain (`export_graph` transitions live PyTorch model -> Graph IR)
  - Graph domain  (15 built-in C++23 Graph IR passes + custom C++/Python plugins)
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

_OBJECTIVE_MAP = {"latency": 0, "size": 1, "balanced": 2}

_ANALYSIS_CB = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.c_void_p,
)

_MODEL_PASS_CB = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.c_void_p,
)

_SNAPSHOT_CB = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.c_void_p,
)

_GRAPH_PASS_CB = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.c_void_p,
)

_LIBC: Optional[ctypes.CDLL] = None


def _get_libc() -> ctypes.CDLL:
    global _LIBC
    if _LIBC is not None:
        return _LIBC
    import ctypes.util

    libc_name = ctypes.util.find_library("c") or "libc.dylib"
    libc = ctypes.CDLL(libc_name)
    libc.malloc.argtypes = [ctypes.c_size_t]
    libc.malloc.restype = ctypes.c_void_p
    _LIBC = libc
    return libc


def _alloc_c_bytes(data: bytes) -> ctypes.c_char_p:
    libc = _get_libc()
    ptr = libc.malloc(len(data) + 1)
    if not ptr:
        raise MemoryError("malloc failed inside KiriOptimizer callback")
    ctypes.memmove(ptr, data, len(data))
    ctypes.memset(ptr + len(data), 0, 1)
    return ctypes.cast(ptr, ctypes.c_char_p)


def find_native_optimizer_lib() -> Optional[Path]:
    env_path = os.environ.get("KIRI_OPTIMIZER_LIB")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.is_file():
            return p

    if os.name == "nt":
        ext = ".dll"
    elif sys.platform == "darwin":
        ext = ".dylib"
    else:
        ext = ".so"
    lib_name = f"libkiri_optimizer{ext}" if os.name != "nt" else "kiri_optimizer.dll"

    # kiri/optimizer/native_engine.py -> parents[2] is repo root
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "engine" / "build" / lib_name,
        Path(__file__).resolve().parent / "_lib" / lib_name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


_BOUND_LIBS: Dict[str, ctypes.CDLL] = {}


def _load_optimizer_lib(lib_path: Optional[Union[str, Path]] = None) -> ctypes.CDLL:
    resolved = Path(lib_path).resolve() if lib_path is not None else find_native_optimizer_lib()
    if resolved is None or not resolved.is_file():
        raise FileNotFoundError(
            "Could not locate libkiri_optimizer shared library. Build with:\n"
            "  cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release && cmake --build engine/build -j\n"
            "or set `KIRI_OPTIMIZER_LIB`."
        )
    key = str(resolved)
    if key in _BOUND_LIBS:
        return _BOUND_LIBS[key]

    lib = ctypes.CDLL(key)
    vp, cp, sz, i32, i64, f64 = (
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_int64, ctypes.c_double,
    )
    p_vp, p_sz, p_f64 = ctypes.POINTER(vp), ctypes.POINTER(sz), ctypes.POINTER(f64)
    sigs = (
        ("kiri_opt_abi_version", [], i32),
        ("kiri_opt_create", [], vp),
        ("kiri_opt_destroy", [vp], None),
        ("kiri_opt_free_buffer", [vp], None),
        ("kiri_opt_list_passes_json", [vp], vp),
        ("kiri_opt_list_targets_json", [vp], vp),
        ("kiri_opt_register_target_json", [vp, cp, p_vp], i32),
        ("kiri_opt_estimate_linear_latency_us", [vp, cp, i64, i64, f64, i64, i64, i32, i32, p_f64, p_vp], i32),
        ("kiri_opt_register_analysis", [vp, cp, _ANALYSIS_CB, vp, p_vp], i32),
        ("kiri_opt_register_model_pass", [vp, cp, _MODEL_PASS_CB, vp, p_vp], i32),
        ("kiri_opt_set_model_snapshot_handler", [vp, _SNAPSHOT_CB, vp], None),
        ("kiri_opt_register_graph_pass", [vp, cp, cp, cp, i32, _GRAPH_PASS_CB, vp, p_vp], i32),
        ("kiri_opt_plan_pipeline_json", [vp, cp, p_vp, p_vp], i32),
        ("kiri_opt_run_vertical_json", [vp, cp, cp, i64, i32, i32, i32, cp, sz, cp, sz, p_vp, p_vp, p_sz, p_vp, p_sz, p_vp], i32),
        ("kiri_opt_optimize_graph_memory", [vp, cp, sz, cp, sz, cp, cp, i64, i32, i32, p_vp, p_sz, p_vp, p_sz, p_vp, p_vp], i32),
        ("kiri_opt_optimize_graph_files", [vp, cp, cp, cp, cp, cp, i64, i32, i32, p_vp, p_vp], i32),
        ("kiri_opt_verify_graph_memory", [vp, cp, sz, cp, sz, cp, p_vp], i32),
        ("kiri_opt_analyze_cost_memory", [vp, cp, sz, cp, sz, cp, i64, p_vp, p_vp], i32),
        ("kiri_opt_solve_rd_json", [cp, p_vp, p_vp], i32),
        ("kiri_opt_load_pgo_file", [vp, cp, p_vp], i32),
        ("kiri_opt_set_pgo_memory", [vp, cp, sz, p_vp], i32),
        ("kiri_opt_clear_pgo", [vp], None),
    )
    for fn_name, argtypes, restype in sigs:
        fn = getattr(lib, fn_name)
        fn.argtypes = argtypes
        fn.restype = restype

    # Optional C++23 loop-alignment symbols (present in libkiri_optimizer >= v0.8)
    optional_sigs = (
        (
            "kiri_opt_hungarian_max_assign_f64",
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p],
            ctypes.c_int,
        ),
        (
            "kiri_opt_align_gated_mlp_f32",
            [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_float, ctypes.c_float,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
            ],
            ctypes.c_int,
        ),
    )
    for fn_name, argtypes, restype in optional_sigs:
        fn = getattr(lib, fn_name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = restype

    _BOUND_LIBS[key] = lib
    return lib


def _consume_cstr(lib: ctypes.CDLL, ptr_val: Any) -> str:
    if not ptr_val:
        return ""
    addr = ptr_val.value if isinstance(ptr_val, ctypes.c_void_p) else ptr_val
    if not addr:
        return ""
    try:
        return ctypes.cast(addr, ctypes.c_char_p).value.decode("utf-8")
    finally:
        lib.kiri_opt_free_buffer(ctypes.c_void_p(addr))


def _consume_bytes(lib: ctypes.CDLL, ptr_val: ctypes.c_void_p, length: int) -> Optional[bytes]:
    if not ptr_val.value or length <= 0:
        if ptr_val.value:
            lib.kiri_opt_free_buffer(ptr_val)
        return None
    try:
        return ctypes.string_at(ptr_val.value, length)
    finally:
        lib.kiri_opt_free_buffer(ptr_val)


def _normalize_graph_bytes(graph_json: Union[str, bytes, Dict[str, Any]]) -> bytes:
    if isinstance(graph_json, bytes):
        return graph_json
    if isinstance(graph_json, str):
        return graph_json.encode("utf-8")
    return json.dumps(graph_json).encode("utf-8")


@dataclass
class OptimizeOutput:
    graph_json: bytes
    weights_bytes: Optional[bytes]
    report: Dict[str, Any]

    def graph_dict(self) -> Dict[str, Any]:
        return json.loads(self.graph_json.decode("utf-8"))


@dataclass
class VerticalOutput:
    report: Dict[str, Any]
    graph_json: Optional[bytes] = None
    weights_bytes: Optional[bytes] = None

    def graph_dict(self) -> Optional[Dict[str, Any]]:
        return json.loads(self.graph_json.decode("utf-8")) if self.graph_json else None


class KiriOptimizer:
    """Unified Vertical C++23 Optimizer Engine managing Model + Bridge + Graph domains."""

    def __init__(self, lib_path: Optional[Union[str, Path]] = None) -> None:
        self._handle = None
        self._callbacks: List[Any] = []
        self._lib = _load_optimizer_lib(lib_path)
        self._handle = self._lib.kiri_opt_create()
        if not self._handle:
            raise RuntimeError("kiri_opt_create() returned NULL")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.kiri_opt_destroy(self._handle)
            self._handle = None
        if hasattr(self, "_callbacks"):
            self._callbacks.clear()

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "KiriOptimizer":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # --- Introspection & Target Registry (Single Source of Truth) ---

    def list_passes(self) -> List[Dict[str, Any]]:
        txt = _consume_cstr(self._lib, self._lib.kiri_opt_list_passes_json(self._handle))
        return json.loads(txt)

    def list_targets(self) -> List[Dict[str, Any]]:
        txt = _consume_cstr(self._lib, self._lib.kiri_opt_list_targets_json(self._handle))
        return json.loads(txt)

    def register_target(self, spec: Dict[str, Any]) -> str:
        err_p = ctypes.c_void_p()
        rc = self._lib.kiri_opt_register_target_json(
            self._handle, json.dumps(spec).encode("utf-8"), ctypes.byref(err_p)
        )
        if rc != 0:
            raise ValueError(_consume_cstr(self._lib, err_p) or f"register_target failed ({rc})")
        return str(spec["name"])

    def estimate_linear_latency_us(
        self,
        target: str,
        d_out: int,
        d_in: int,
        bits: float,
        *,
        batch_tokens: int = 1,
        group_size: int = 128,
        symmetric: bool = True,
        has_bias: bool = False,
    ) -> float:
        out_lat = ctypes.c_double(0.0)
        err_p = ctypes.c_void_p()
        rc = self._lib.kiri_opt_estimate_linear_latency_us(
            self._handle, target.encode("utf-8"),
            int(d_out), int(d_in), float(bits),
            int(batch_tokens), int(group_size),
            1 if symmetric else 0, 1 if has_bias else 0,
            ctypes.byref(out_lat), ctypes.byref(err_p),
        )
        if rc != 0:
            raise RuntimeError(_consume_cstr(self._lib, err_p) or f"estimate_linear_latency_us failed ({rc})")
        return float(out_lat.value)

    # --- Unified Registration (Analyses, Model/Bridge Passes, Snapshots, Graph Passes) ---

    def register_analysis(
        self,
        name: str,
        fn: Callable[[Dict[str, str]], Any],
    ) -> None:
        @_ANALYSIS_CB
        def _trampoline(_an_ptr, req_ptr, out_err_pp, _ud):
            try:
                req = json.loads(req_ptr.decode("utf-8")) if req_ptr else {}
                fn(req)
                return 0
            except Exception as exc:
                out_err_pp[0] = _alloc_c_bytes(f"{type(exc).__name__}: {exc}".encode("utf-8"))
                return 1

        self._callbacks.append(_trampoline)
        err_p = ctypes.c_void_p()
        rc = self._lib.kiri_opt_register_analysis(
            self._handle, name.encode("utf-8"), _trampoline, None, ctypes.byref(err_p)
        )
        if rc != 0:
            raise RuntimeError(_consume_cstr(self._lib, err_p) or f"register_analysis failed ({rc})")

    def register_model_pass(
        self,
        name: str,
        fn: Callable[[Dict[str, str]], Any],
        *,
        domain: str = "model",
        aliases: Sequence[str] = (),
        phase: str = "custom",
        order: int = 100,
        is_lossy: bool = False,
        requires: Sequence[str] = (),
        invalidates: Sequence[str] = (),
        description: str = "",
    ) -> None:
        """Register a Model- or Bridge-domain pass into the C++23 vertical orchestrator.

        `fn(options_dict)` may return:
          - `None` or `bool` (`changed`), OR
          - `dict` with optional keys `"changed"` (bool), `"metrics"` (dict),
            `"invalidates"` (list[str]), or for Bridge passes `"__graph_path__"` / `"__weights_path__"`.
        """
        spec = {
            "name": name,
            "domain": domain,
            "aliases": list(aliases),
            "phase": phase,
            "order": int(order),
            "is_lossy": bool(is_lossy),
            "requires_analyses": list(requires),
            "invalidates_analyses": list(invalidates),
            "description": description,
        }

        @_MODEL_PASS_CB
        def _trampoline(_name_ptr, opts_ptr, out_changed_p, out_metrics_pp, out_inv_pp, out_err_pp, _ud):
            try:
                opts = json.loads(opts_ptr.decode("utf-8")) if opts_ptr else {}
                res = fn(opts)
                changed = True
                metrics: Dict[str, Any] = {}
                dyn_inv: List[str] = []
                if res is None:
                    changed = True
                elif isinstance(res, bool):
                    changed = res
                elif isinstance(res, Mapping):
                    changed = bool(res.get("changed", True))
                    if isinstance(res.get("metrics"), Mapping):
                        metrics = dict(res["metrics"])
                    else:
                        metrics = {k: v for k, v in res.items() if k not in ("changed", "invalidates")}
                    if isinstance(res.get("invalidates"), (list, tuple)):
                        dyn_inv = [str(x) for x in res["invalidates"]]
                out_changed_p[0] = 1 if changed else 0
                if metrics:
                    out_metrics_pp[0] = _alloc_c_bytes(json.dumps(metrics, default=str).encode("utf-8"))
                else:
                    out_metrics_pp[0] = None
                if dyn_inv:
                    out_inv_pp[0] = _alloc_c_bytes(json.dumps(dyn_inv).encode("utf-8"))
                else:
                    out_inv_pp[0] = None
                return 0
            except Exception as exc:
                out_err_pp[0] = _alloc_c_bytes(f"{type(exc).__name__}: {exc}".encode("utf-8"))
                return 1

        self._callbacks.append(_trampoline)
        err_p = ctypes.c_void_p()
        rc = self._lib.kiri_opt_register_model_pass(
            self._handle, json.dumps(spec).encode("utf-8"), _trampoline, None, ctypes.byref(err_p)
        )
        if rc != 0:
            raise RuntimeError(_consume_cstr(self._lib, err_p) or f"register_model_pass failed ({rc})")

    def set_snapshot_handler(
        self,
        capture_fn: Callable[[], Tuple[int, float]],
        restore_fn: Callable[[int], None],
        drop_fn: Callable[[int], None],
        measure_fn: Callable[[int], float],
    ) -> None:
        @_SNAPSHOT_CB
        def _trampoline(action, handle_p, score_p, out_err_pp, _ud):
            try:
                if action == 0:
                    h, sc = capture_fn()
                    handle_p[0] = int(h)
                    score_p[0] = float(sc)
                elif action == 1:
                    restore_fn(int(handle_p[0]))
                elif action == 2:
                    drop_fn(int(handle_p[0]))
                elif action == 3:
                    score_p[0] = float(measure_fn(int(handle_p[0])))
                return 0
            except Exception as exc:
                out_err_pp[0] = _alloc_c_bytes(f"{type(exc).__name__}: {exc}".encode("utf-8"))
                return 1

        self._callbacks.append(_trampoline)
        self._lib.kiri_opt_set_model_snapshot_handler(self._handle, _trampoline, None)

    def register_pass(
        self,
        name: str,
        fn: Callable[[Dict[str, Any], Dict[str, str]], Optional[Dict[str, Any]]],
        *,
        phase: str = "custom",
        description: str = "",
        is_module_pass: bool = False,
    ) -> None:
        """Register a Graph-domain Python pass into the C++23 PassManager pipeline DSL."""

        @_GRAPH_PASS_CB
        def _trampoline(ir_ptr, ir_len, opts_ptr, out_ir_pp, out_len_p, out_err_pp, _ud):
            try:
                raw_ir = ctypes.string_at(ir_ptr, ir_len).decode("utf-8") if ir_ptr and ir_len else "{}"
                raw_opts = opts_ptr.decode("utf-8") if opts_ptr else "{}"
                doc = json.loads(raw_ir)
                opts = json.loads(raw_opts)
                res = fn(doc, opts)
                if res is None:
                    out_ir_pp[0] = None
                    out_len_p[0] = 0
                    return 0
                out_bytes = json.dumps(res).encode("utf-8")
                out_ir_pp[0] = _alloc_c_bytes(out_bytes)
                out_len_p[0] = len(out_bytes)
                return 0
            except Exception as exc:
                out_err_pp[0] = _alloc_c_bytes(f"{type(exc).__name__}: {exc}".encode("utf-8"))
                return 1

        self._callbacks.append(_trampoline)
        err_p = ctypes.c_void_p()
        rc = self._lib.kiri_opt_register_graph_pass(
            self._handle,
            name.encode("utf-8"),
            phase.encode("utf-8"),
            description.encode("utf-8"),
            1 if is_module_pass else 0,
            _trampoline,
            None,
            ctypes.byref(err_p),
        )
        if rc != 0:
            raise RuntimeError(_consume_cstr(self._lib, err_p) or f"register_pass failed ({rc})")

    # --- Unified Vertical Planning & Execution ---

    def plan_pipeline(self, pass_names: Sequence[str]) -> List[Dict[str, Any]]:
        out_p = ctypes.c_void_p()
        err_p = ctypes.c_void_p()
        rc = self._lib.kiri_opt_plan_pipeline_json(
            self._handle, json.dumps(list(pass_names)).encode("utf-8"),
            ctypes.byref(out_p), ctypes.byref(err_p),
        )
        if rc != 0:
            raise RuntimeError(_consume_cstr(self._lib, err_p) or f"plan_pipeline failed ({rc})")
        return json.loads(_consume_cstr(self._lib, out_p) or "[]")

    def run_vertical(
        self,
        dsl: str,
        *,
        target: str = "apple_m4_cpu",
        batch_tokens: int = 1,
        objective: str = "latency",
        verify_each: bool = True,
        reset_analyses: bool = False,
        graph_json: Optional[Union[str, bytes, Dict[str, Any]]] = None,
        weights_bytes: Optional[bytes] = None,
    ) -> VerticalOutput:
        g_bytes = _normalize_graph_bytes(graph_json) if graph_json is not None else None
        out_rep_p = ctypes.c_void_p()
        out_g_p = ctypes.c_void_p()
        out_g_len = ctypes.c_size_t(0)
        out_w_p = ctypes.c_void_p()
        out_w_len = ctypes.c_size_t(0)
        out_err_p = ctypes.c_void_p()
        rc = self._lib.kiri_opt_run_vertical_json(
            self._handle,
            dsl.encode("utf-8"),
            target.encode("utf-8"),
            int(batch_tokens),
            _OBJECTIVE_MAP.get(objective.lower(), 0),
            1 if verify_each else 0,
            1 if reset_analyses else 0,
            g_bytes, len(g_bytes) if g_bytes else 0,
            weights_bytes if weights_bytes else None, len(weights_bytes) if weights_bytes else 0,
            ctypes.byref(out_rep_p),
            ctypes.byref(out_g_p), ctypes.byref(out_g_len),
            ctypes.byref(out_w_p), ctypes.byref(out_w_len),
            ctypes.byref(out_err_p),
        )
        if rc != 0:
            raise RuntimeError(_consume_cstr(self._lib, out_err_p) or f"run_vertical failed ({rc})")
        rep = json.loads(_consume_cstr(self._lib, out_rep_p) or "{}")
        out_g = _consume_bytes(self._lib, out_g_p, out_g_len.value)
        out_w = _consume_bytes(self._lib, out_w_p, out_w_len.value)
        return VerticalOutput(report=rep, graph_json=out_g, weights_bytes=out_w)

    # --- Direct Graph IR Operations & Global RD Solver ---

    def verify(
        self,
        graph_json: Union[str, bytes, Dict[str, Any]],
        weights_bytes: Optional[bytes] = None,
        *,
        target: str = "apple_m4_cpu",
    ) -> Tuple[bool, List[Dict[str, Any]]]:
        g_bytes = _normalize_graph_bytes(graph_json)
        diags_p = ctypes.c_void_p()
        rc = self._lib.kiri_opt_verify_graph_memory(
            self._handle, g_bytes, len(g_bytes),
            weights_bytes if weights_bytes else None, len(weights_bytes) if weights_bytes else 0,
            target.encode("utf-8") if target else None,
            ctypes.byref(diags_p),
        )
        return (rc == 0), json.loads(_consume_cstr(self._lib, diags_p) or "[]")

    def analyze_cost(
        self,
        graph_json: Union[str, bytes, Dict[str, Any]],
        weights_bytes: Optional[bytes] = None,
        *,
        target: str = "apple_m4_cpu",
        batch_tokens: int = 1,
    ) -> Dict[str, Any]:
        g_bytes = _normalize_graph_bytes(graph_json)
        cost_p = ctypes.c_void_p()
        err_p = ctypes.c_void_p()
        rc = self._lib.kiri_opt_analyze_cost_memory(
            self._handle, g_bytes, len(g_bytes),
            weights_bytes if weights_bytes else None, len(weights_bytes) if weights_bytes else 0,
            target.encode("utf-8"), int(batch_tokens),
            ctypes.byref(cost_p), ctypes.byref(err_p),
        )
        if rc != 0:
            raise RuntimeError(_consume_cstr(self._lib, err_p) or f"analyze_cost failed ({rc})")
        return json.loads(_consume_cstr(self._lib, cost_p))

    def optimize(
        self,
        graph_json: Union[str, bytes, Dict[str, Any]],
        weights_bytes: Optional[bytes] = None,
        *,
        pipeline: str = "O3",
        target: str = "apple_m4_cpu",
        batch_tokens: int = 1,
        objective: str = "latency",
        verify_each: bool = True,
    ) -> OptimizeOutput:
        g_bytes = _normalize_graph_bytes(graph_json)
        out_g_p = ctypes.c_void_p()
        out_g_len = ctypes.c_size_t(0)
        out_w_p = ctypes.c_void_p()
        out_w_len = ctypes.c_size_t(0)
        out_rep_p = ctypes.c_void_p()
        out_err_p = ctypes.c_void_p()
        rc = self._lib.kiri_opt_optimize_graph_memory(
            self._handle,
            g_bytes, len(g_bytes),
            weights_bytes if weights_bytes else None, len(weights_bytes) if weights_bytes else 0,
            pipeline.encode("utf-8"), target.encode("utf-8"),
            int(batch_tokens), _OBJECTIVE_MAP.get(objective.lower(), 0),
            1 if verify_each else 0,
            ctypes.byref(out_g_p), ctypes.byref(out_g_len),
            ctypes.byref(out_w_p), ctypes.byref(out_w_len),
            ctypes.byref(out_rep_p), ctypes.byref(out_err_p),
        )
        if rc != 0:
            raise RuntimeError(_consume_cstr(self._lib, out_err_p) or f"optimize failed ({rc})")
        out_g = _consume_bytes(self._lib, out_g_p, out_g_len.value) or b""
        out_w = _consume_bytes(self._lib, out_w_p, out_w_len.value)
        rep = json.loads(_consume_cstr(self._lib, out_rep_p) or "{}")
        return OptimizeOutput(graph_json=out_g, weights_bytes=out_w, report=rep)

    def optimize_files(
        self,
        graph_path: Union[str, Path],
        weights_path: Optional[Union[str, Path]] = None,
        out_dir: Optional[Union[str, Path]] = None,
        *,
        pipeline: str = "O3",
        target: str = "apple_m4_cpu",
        batch_tokens: int = 1,
        objective: str = "latency",
        verify_each: bool = True,
    ) -> Dict[str, Any]:
        gp = Path(graph_path)
        wp = str(Path(weights_path)) if weights_path is not None else ""
        od = str(Path(out_dir)) if out_dir is not None else str(gp.parent)
        out_rep_p = ctypes.c_void_p()
        out_err_p = ctypes.c_void_p()
        rc = self._lib.kiri_opt_optimize_graph_files(
            self._handle,
            str(gp).encode("utf-8"),
            wp.encode("utf-8") if wp else None,
            od.encode("utf-8"),
            pipeline.encode("utf-8"), target.encode("utf-8"),
            int(batch_tokens), _OBJECTIVE_MAP.get(objective.lower(), 0),
            1 if verify_each else 0,
            ctypes.byref(out_rep_p), ctypes.byref(out_err_p),
        )
        if rc != 0:
            raise RuntimeError(_consume_cstr(self._lib, out_err_p) or f"optimize_files failed ({rc})")
        return json.loads(_consume_cstr(self._lib, out_rep_p) or "{}")

    def load_pgo_file(self, pgo_path: Union[str, Path]) -> None:
        err_p = ctypes.c_void_p()
        rc = self._lib.kiri_opt_load_pgo_file(
            self._handle, str(Path(pgo_path)).encode("utf-8"), ctypes.byref(err_p)
        )
        if rc != 0:
            raise RuntimeError(_consume_cstr(self._lib, err_p) or f"load_pgo_file failed ({rc})")

    def set_pgo_memory(self, pgo_bytes: bytes) -> None:
        err_p = ctypes.c_void_p()
        rc = self._lib.kiri_opt_set_pgo_memory(
            self._handle, pgo_bytes, len(pgo_bytes), ctypes.byref(err_p)
        )
        if rc != 0:
            raise RuntimeError(_consume_cstr(self._lib, err_p) or f"set_pgo_memory failed ({rc})")

    def clear_pgo(self) -> None:
        self._lib.kiri_opt_clear_pgo(self._handle)

    def solve_rd(
        self,
        sites: List[Dict[str, Any]],
        *,
        objective: str = "latency",
        budget_cost: float = 0.0,
        max_distortion: float = -1.0,
        refine_local: bool = True,
        max_bisect_iters: int = 80,
    ) -> Dict[str, Any]:
        return solve_rd(
            sites,
            objective=objective,
            budget_cost=budget_cost,
            max_distortion=max_distortion,
            refine_local=refine_local,
            max_bisect_iters=max_bisect_iters,
            _lib=self._lib,
        )


def resolve_auto_target(runtime_device: str = "auto") -> str:
    """Resolve a C++23 optimizer target alias from `runtime_device` / available runtime backends."""
    dev = str(runtime_device or "auto").lower().strip()
    if dev in ("cuda", "metal", "cpu", "webgpu", "wasm"):
        return dev
    try:
        from kiri_runtime import Session

        avail = set(Session.available_backends())
        if "cuda" in avail:
            return "cuda"
        if "metal" in avail:
            return "metal"
    except Exception:
        pass
    return "cpu"


def optimize_graph(
    graph_json: Union[str, bytes, Dict[str, Any]],
    weights_bytes: Optional[bytes] = None,
    *,
    pipeline: str = "O3",
    target: str = "apple_m4_cpu",
    batch_tokens: int = 1,
    objective: str = "latency",
    verify_each: bool = True,
) -> OptimizeOutput:
    with KiriOptimizer() as opt:
        return opt.optimize(
            graph_json, weights_bytes,
            pipeline=pipeline, target=target, batch_tokens=batch_tokens,
            objective=objective, verify_each=verify_each,
        )


def solve_rd(
    sites: List[Dict[str, Any]],
    *,
    objective: str = "latency",
    budget_cost: float = 0.0,
    max_distortion: float = -1.0,
    refine_local: bool = True,
    enable_swap_repair: bool = True,
    max_swap_iters: int = 200,
    max_bisect_iters: int = 80,
    exact_int_cost: bool = False,
    strict_zero_budget: bool = False,
    _lib: Optional[ctypes.CDLL] = None,
) -> Dict[str, Any]:
    lib = _lib or _load_optimizer_lib()
    req = {
        "objective": objective,
        "budget_cost": float(budget_cost),
        "max_distortion": float(max_distortion),
        "refine_local": bool(refine_local),
        "enable_swap_repair": bool(enable_swap_repair),
        "max_swap_iters": int(max_swap_iters),
        "max_bisect_iters": int(max_bisect_iters),
        "exact_int_cost": bool(exact_int_cost),
        "strict_zero_budget": bool(strict_zero_budget),
        "sites": sites,
    }
    sol_p = ctypes.c_void_p()
    err_p = ctypes.c_void_p()
    rc = lib.kiri_opt_solve_rd_json(
        json.dumps(req).encode("utf-8"), ctypes.byref(sol_p), ctypes.byref(err_p)
    )
    if rc != 0:
        raise RuntimeError(_consume_cstr(lib, err_p) or f"solve_rd failed ({rc})")
    return json.loads(_consume_cstr(lib, sol_p) or "{}")


def hungarian_max_assign_native(score_nxn: Any) -> Optional[Any]:
    """Call C++23 `kiri_opt_hungarian_max_assign_f64` if native lib is available; else None."""
    try:
        import numpy as np

        lib = _load_optimizer_lib()
        fn = getattr(lib, "kiri_opt_hungarian_max_assign_f64", None)
        if fn is None:
            return None
        arr = np.ascontiguousarray(score_nxn, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
            return None
        n = int(arr.shape[0])
        out_perm = np.empty(n, dtype=np.int32)
        rc = fn(ctypes.c_void_p(arr.ctypes.data), n, ctypes.c_void_p(out_perm.ctypes.data))
        return out_perm if rc == 0 else None
    except Exception:
        return None


def align_gated_mlp_native(
    w_act_base: Any,
    w_gate_base: Any,
    wo_base: Any,
    w_act_tgt: Any,
    w_gate_tgt: Any,
    wo_tgt: Any,
    *,
    allow_signed_scale: bool = True,
    scale_min: float = 0.1,
    scale_max: float = 10.0,
) -> Optional[Tuple[Any, Any, Any, float, float]]:
    """Call C++23 `kiri_opt_align_gated_mlp_f32` if native lib is available; else None."""
    try:
        import numpy as np

        lib = _load_optimizer_lib()
        fn = getattr(lib, "kiri_opt_align_gated_mlp_f32", None)
        if fn is None:
            return None
        wa_b = np.ascontiguousarray(w_act_base, dtype=np.float32)
        wg_b = np.ascontiguousarray(w_gate_base, dtype=np.float32)
        wo_b = np.ascontiguousarray(wo_base, dtype=np.float32)
        wa_t = np.ascontiguousarray(w_act_tgt, dtype=np.float32)
        wg_t = np.ascontiguousarray(w_gate_tgt, dtype=np.float32)
        wo_t = np.ascontiguousarray(wo_tgt, dtype=np.float32)
        d_ff, d_model = int(wa_b.shape[0]), int(wa_b.shape[1])
        out_perm = np.empty(d_ff, dtype=np.int32)
        out_gg = np.empty(d_ff, dtype=np.float32)
        out_go = np.empty(d_ff, dtype=np.float32)
        cos_b = ctypes.c_double(0.0)
        cos_a = ctypes.c_double(0.0)
        rc = fn(
            ctypes.c_void_p(wa_b.ctypes.data),
            ctypes.c_void_p(wg_b.ctypes.data),
            ctypes.c_void_p(wo_b.ctypes.data),
            ctypes.c_void_p(wa_t.ctypes.data),
            ctypes.c_void_p(wg_t.ctypes.data),
            ctypes.c_void_p(wo_t.ctypes.data),
            d_ff,
            d_model,
            1 if allow_signed_scale else 0,
            float(scale_min),
            float(scale_max),
            ctypes.c_void_p(out_perm.ctypes.data),
            ctypes.c_void_p(out_gg.ctypes.data),
            ctypes.c_void_p(out_go.ctypes.data),
            ctypes.byref(cos_b),
            ctypes.byref(cos_a),
        )
        if rc != 0:
            return None
        return out_perm, out_gg, out_go, float(cos_b.value), float(cos_a.value)
    except Exception:
        return None


def export_optimized_bundle(
    functions: Mapping[str, Mapping[str, Any]],
    out_dir: Union[str, Path],
    *,
    opt_level: Optional[str] = "O3",
    opt_passes: Optional[str] = None,
    opt_target: str = "apple_m4_cpu",
    opt_batch: int = 1,
    opt_objective: str = "latency",
    **bundle_kwargs: Any,
) -> Dict[str, Any]:
    from kiri_runtime import export_kiri_bundle

    result = export_kiri_bundle(functions, out_dir, **bundle_kwargs)
    pipeline_str = opt_passes or opt_level
    if pipeline_str:
        with KiriOptimizer() as opt:
            comp_rep = opt.optimize_files(
                result["graph_path"], result["weights_path"], Path(out_dir),
                pipeline=pipeline_str, target=opt_target,
                batch_tokens=opt_batch, objective=opt_objective, verify_each=True,
            )
        result["compiler_report"] = comp_rep
        result["graph"] = json.loads(Path(result["graph_path"]).read_text(encoding="utf-8"))
        result["weight_bytes"] = int(Path(result["weights_path"]).stat().st_size)
    return result


__all__ = [
    "KiriOptimizer",
    "OptimizeOutput",
    "VerticalOutput",
    "find_native_optimizer_lib",
    "resolve_auto_target",
    "optimize_graph",
    "solve_rd",
    "hungarian_max_assign_native",
    "align_gated_mlp_native",
    "export_optimized_bundle",
]
