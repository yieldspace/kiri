"""KIRI CLI — Unified Rich-powered interface with 8 orthogonal commands.

Commands:
    kiri build <recipe_or_file>   Load -> [optimize/polish] -> [eval] -> export -> [C++23 opt] -> [verify/bench]
    kiri opt <bundle_or_graph>    Optimize an existing Graph IR bundle with the C++23 compiler
    kiri run <bundle> [input]     Run a bundle via kiri-runtime with model-aware UI (LLM/ASR/TTS/tensor)
    kiri bench <target>           Benchmark a Graph IR bundle or ONNX model
    kiri export <recipe_or_file>  Export a model recipe/adapter to ONNX or CoreML
    kiri info <bundle>            Inspect a Graph IR bundle (kiri_graph.json + model.safetensors)
    kiri list <what> [recipe]     Discover recipes, profiles, passes, targets, or stages
    kiri calibrate                Measure live hardware TTI parameters and emit TargetSpec JSON
    kiri doctor                   Verify Python, PyTorch, kiri-runtime backends, and C++23 optimizer
    kiri skills [install]         Print or install the bundled KIRI agent skill

Pass `--json` to any command for clean, ANSI-free JSON output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

from rich import box
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


# ---------------------------------------------------------------------------
# Rich Console & Argument Parser
# ---------------------------------------------------------------------------


def _make_console(*, stderr: bool = False) -> Console:
    stream = sys.stderr if stderr else sys.stdout
    return Console(file=stream, highlight=False, soft_wrap=True)


def _fmt_bytes(n: int | float) -> str:
    v = float(n)
    if v >= 1e9:
        return f"{v / 1e9:.2f} GB"
    if v >= 1e6:
        return f"{v / 1e6:.2f} MB"
    if v >= 1e3:
        return f"{v / 1e3:.1f} KB"
    return f"{int(v)} B"


def _emit_json(data: Any, *, out_path: str | Path | None = None) -> None:
    txt = json.dumps(data, indent=2, ensure_ascii=False)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt + "\n", encoding="utf-8")
    sys.stdout.write(txt + "\n")
    sys.stdout.flush()


class _RichArgumentParser(argparse.ArgumentParser):
    """ArgumentParser rendering styled Rich help panels and grouped option tables."""

    def print_help(self, file: Any = None) -> None:
        out = file if file is not None else sys.stdout
        con = Console(file=out, highlight=False, soft_wrap=True)

        title = Text("KIRI", style="bold cyan")
        title.append(" — PyTorch Compression & Graph IR Optimizer", style="bold white")
        if self.prog == "kiri":
            con.print(Panel(title, subtitle="Use --json on any command for machine-readable output", border_style="cyan"))
        else:
            con.print(Panel(Text(self.format_usage().strip(), style="bold white"), title=f"[cyan]{self.prog}[/cyan]", border_style="cyan"))

        if self.description:
            con.print(f"\n  {self.description}\n", style="dim")

        for grp in self._action_groups:
            actions = [a for a in grp._group_actions if a.help is not argparse.SUPPRESS]
            if not actions:
                continue
            # Render subcommand list nicely
            sub_action = next((a for a in actions if isinstance(a, argparse._SubParsersAction)), None)
            if sub_action is not None:
                tbl = Table(title="Commands", box=box.ROUNDED, border_style="blue", header_style="bold cyan", show_edge=True)
                tbl.add_column("Command", style="bold green", no_wrap=True, min_width=14)
                tbl.add_column("Description", style="white")
                for choice_action in sub_action._get_subactions():
                    tbl.add_row(choice_action.dest, choice_action.help or "")
                con.print(tbl)
                continue

            tbl = Table(
                title=grp.title.title() if grp.title else "Options",
                box=box.SIMPLE_HEAVY,
                header_style="bold cyan",
                pad_edge=False,
            )
            tbl.add_column("Flag / Arg", style="bold green", no_wrap=True, min_width=24)
            tbl.add_column("Description", style="white")
            for a in actions:
                if a.option_strings:
                    flag_txt = ", ".join(a.option_strings)
                    if a.metavar:
                        flag_txt += f" {a.metavar}"
                    elif a.choices is not None:
                        flag_txt += " {" + "|".join(str(c) for c in a.choices) + "}"
                    elif a.nargs not in (0, None) or (not isinstance(a, (argparse._StoreTrueAction, argparse._StoreFalseAction, argparse._HelpAction, argparse._VersionAction))):
                        if a.dest and a.dest.upper() not in ("HELP",):
                            flag_txt += f" {a.dest.upper()}"
                else:
                    flag_txt = a.metavar or a.dest
                    if a.choices is not None:
                        flag_txt = "{" + "|".join(str(c) for c in a.choices) + "}"
                desc = (a.help or "")
                if a.default not in (None, argparse.SUPPRESS, False, []) and "%(default)s" in desc:
                    desc = desc % {"default": a.default}
                elif a.default not in (None, argparse.SUPPRESS, False, []) and isinstance(a.default, (str, int, float)):
                    desc = f"{desc} [dim](default: {a.default})[/dim]"
                tbl.add_row(flag_txt, desc)
            con.print(tbl)

        if self.epilog:
            con.print(f"\n[dim]{self.epilog}[/dim]")

    def error(self, message: str) -> None:
        con = _make_console(stderr=True)
        con.print(f"[bold red]error:[/bold red] {message}")
        con.print(f"[dim]{self.format_usage().strip()}[/dim]")
        raise SystemExit(2)


# ---------------------------------------------------------------------------
# Helpers & Precision Parsing
# ---------------------------------------------------------------------------


_PRECISION_ALIASES = {
    "auto": "auto",
    "fp16": "fp16", "f16": "fp16", "16bit": "fp16", "dense": "fp16",
    "8bit": "8bit", "8": "8bit", "int8": "8bit",
    "4bit": "4bit", "4": "4bit", "int4": "4bit",
    "3bit": "3bit", "3.0bit": "3bit", "3": "3bit",
    "2.5bit": "2.5bit", "2.5": "2.5bit",
    "2bit": "2bit", "2.0bit": "2bit", "2": "2bit",
    "1.5bit": "1.5bit", "1.5": "1.5bit",
    "1bit": "1bit", "1.0bit": "1bit", "1": "1bit",
    "trellis-3bit": "trellis-3bit",
    "trellis-2.5bit": "trellis-2.5bit",
    "trellis-2bit": "trellis-2bit",
    "trellis-1.5bit": "trellis-1.5bit",
    "trellis-1bit": "trellis-1bit",
}


def _parse_precision(val: str) -> str:
    key = str(val).strip().lower()
    if key in _PRECISION_ALIASES:
        return _PRECISION_ALIASES[key]
    raise argparse.ArgumentTypeError(
        f"Invalid precision {val!r}; choose from: auto, fp16, 8bit, 4bit, 3bit, 2.5bit, 2bit, 1.5bit, 1bit, trellis-1bit..trellis-3bit"
    )


def _parse_kv_arg(raw: str) -> tuple[str, object]:
    from kiri.optimizer.profile import _coerce_cli_value

    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"Expected KEY=VAL, got {raw!r}")
    k, v = raw.split("=", 1)
    return k.strip(), _coerce_cli_value(v)


def _is_graph_bundle(path: Path) -> bool:
    from kiri.runner import is_graph_bundle

    return is_graph_bundle(path)


def _resolve_graph_path(path: Path) -> Path:
    from kiri.runner import resolve_bundle_paths

    return resolve_bundle_paths(path)[1]


def _opt_kwargs_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "opt_level": args.opt_level,
        "passes": args.passes,
        "precision": args.precision,
        "embedding_precision": args.embedding_precision,
        "hot_vocab_ratio": args.hot_vocab_ratio,
        "hot_embedding_precision": args.hot_embedding_precision,
        "cold_embedding_precision": args.cold_embedding_precision,
        "auto_fp16": args.auto_fp16,
        "low_rank_residual": args.low_rank_residual,
        "entropy_weight": args.entropy_weight,
        "effort": args.effort,
        "min_layer_size": args.min_layer_size,
        "scale_format": args.scale_format,
        "layer_rules": args.layer_rules,
        "embedding_rules": args.embedding_rules,
        "protect": args.protect,
        "group_size": args.group_size,
        "size_budget": args.size_budget,
        "latency_budget": args.latency_budget,
        "no_shared_rotation": args.no_shared_rotation,
        "no_error_compensation": args.no_error_compensation,
        "no_rotation": args.no_rotation,
        "no_constant_folding": args.no_constant_folding,
        "fold_loops": args.fold_loops,
        "loop_min_similarity": args.loop_min_similarity,
        "loop_cluster_size": args.loop_cluster_size,
        "loop_max_distance": args.loop_max_distance,
        "keep_mlp_width": args.keep_mlp_width,
        "merge_parallel_linears": args.merge_parallel_linears,
        "conv1x1_to_linear": args.conv1x1_to_linear,
        "keep_conv_channels": args.keep_conv_channels,
        "drop_redundant_blocks": args.drop_redundant_blocks,
        "keep_block_ratio": args.keep_block_ratio,
        "bypass_scope": args.bypass_scope,
        "share_kv_stride": args.share_kv_stride,
        "lm_head_rank": args.lm_head_rank,
        "low_rank_weight_budget": args.low_rank_weight_budget,
        "share_linear_basis": args.share_linear_basis,
        "shared_basis_rank_ratio": args.shared_basis_rank_ratio,
        "dedup_scaled_weights": args.dedup_scaled_weights,
        "specialize_decode": args.specialize_decode,
        "generate_draft": args.generate_draft,
        "draft_keep_ratio": args.draft_keep_ratio,
        "draft_bypass_scope": args.draft_bypass_scope,
        "draft_kv_stride": args.draft_kv_stride,
        "draft_lm_head_vocab": args.draft_lm_head_vocab,
        "draft_early_exit": args.draft_early_exit,
        "draft_keep_layers": args.draft_keep_layers,
        "verify_max_tokens": args.verify_max_tokens,
        "threads": args.threads,
    }


def _print_pass_profile(con: Console, compiler_report: Mapping[str, Any] | None) -> None:
    if not compiler_report:
        return
    passes = compiler_report.get("passes") or []
    if not passes:
        return
    tbl = Table(title="Pass Timing Breakdown", box=box.ROUNDED, border_style="blue", header_style="bold cyan")
    tbl.add_column("Pass", style="bold white")
    tbl.add_column("Time (ms)", justify="right", style="cyan")
    tbl.add_column("Ops", justify="right")
    tbl.add_column("Status", justify="center")
    for pr in passes:
        changed = bool(pr.get("changed"))
        status = "[green]changed[/green]" if changed else "[dim]—[/dim]"
        tbl.add_row(
            str(pr.get("name", "")),
            f"{float(pr.get('elapsed_ms', 0.0)):.2f}",
            f"{pr.get('ops_before', 0)} → {pr.get('ops_after', 0)}",
            status,
        )
    con.print(tbl)


# ---------------------------------------------------------------------------
# Shared Benchmark Engine (exported for kiri.kit & kiri.optimizer.engine)
# ---------------------------------------------------------------------------


def benchmark_graph_bundle(
    graph_path: str | Path,
    *,
    weights_path: str | Path | None = None,
    device: str = "auto",
    function: str | None = None,
    warmup: int | None = None,
    iters: int | None = None,
    seq_len: int | None = None,
    generate: int = 0,
    prompt: str = "1,2,3,4",
) -> dict[str, object]:
    """Benchmark or generate on a Graph IR bundle via `kiri_runtime.Session`."""
    import numpy as np
    from kiri.runner import build_fn_inputs
    from kiri_runtime import Session

    eff_warmup = warmup if warmup is not None else (1 if generate > 0 else 5)
    eff_iters = iters if iters is not None else (3 if generate > 0 else 20)

    with Session.load(graph_path, weights_path=weights_path, device=device) as bs:
        if generate > 0:
            prompt_ids = [int(x.strip()) for x in prompt.split(",") if x.strip()]
            out_tokens: list[int] = []
            for _ in range(max(0, eff_warmup)):
                out_tokens = [
                    int(t) for t in bs.generate(prompt_ids, max_new_tokens=generate, temperature=0.0, reset=True)
                ]
            times_ms: list[float] = []
            for _ in range(max(1, eff_iters)):
                t0 = time.perf_counter()
                out_tokens = [
                    int(t) for t in bs.generate(prompt_ids, max_new_tokens=generate, temperature=0.0, reset=True)
                ]
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            arr = np.asarray(times_ms, dtype=np.float64)
            median_ms = float(np.median(arr))
            min_ms = float(np.min(arr))
            gen_count = len(out_tokens)
            ms_per_tok = (median_ms / gen_count) if gen_count > 0 else 0.0
            tok_per_s = (1000.0 * gen_count / median_ms) if (gen_count > 0 and median_ms > 0.0) else 0.0
            return {
                "mode": "generate",
                "prompt_len": len(prompt_ids),
                "generated_tokens": gen_count,
                "tokens_preview": out_tokens[:16],
                "median_ms": median_ms,
                "min_ms": min_ms,
                "ms_per_tok": ms_per_tok,
                "tok_per_s": tok_per_s,
                **bs.stats(),
            }

        fn_name = function or bs.default_function
        is_ar = str(bs.pipeline.get("type", "")).lower() == "autoregressive"
        inputs, input_shapes = build_fn_inputs(
            bs._fn_docs[fn_name],
            bs._input_specs[fn_name],
            seq_len=seq_len,
            is_ar=is_ar,
            seed=0,
            random_floats=True,
        )
        for _ in range(max(0, eff_warmup)):
            bs.call(fn_name, inputs)
        times_ms = []
        for _ in range(max(1, eff_iters)):
            t0 = time.perf_counter()
            bs.call(fn_name, inputs)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(times_ms, dtype=np.float64)
        return {
            "mode": "function",
            "function": fn_name,
            "input_shapes": input_shapes,
            "median_ms": float(np.median(arr)),
            "min_ms": float(np.min(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            **bs.stats(),
        }


# ---------------------------------------------------------------------------
# Option Groups Builder (shared between `build` and `opt`)
# ---------------------------------------------------------------------------


def _add_opt_flags(p: argparse.ArgumentParser) -> None:
    g_cmp = p.add_argument_group("Compression & Precision")
    g_cmp.add_argument(
        "--precision",
        type=_parse_precision,
        default=None,
        metavar="MODE",
        help="Weight precision: auto | fp16 | 8bit | 4bit | 3bit | 2.5bit | 2bit | 1.5bit | 1bit | trellis-1bit..3bit",
    )
    g_cmp.add_argument(
        "--embedding-precision",
        type=_parse_precision,
        default=None,
        metavar="MODE",
        help="Embedding & tied output head precision (same choices as --precision)",
    )
    g_cmp.add_argument(
        "--hot-vocab-ratio",
        type=float,
        default=None,
        metavar="RATIO",
        help="Fraction of frequent vocab rows kept at higher precision (e.g. 0.1; enables frequency-split embedding)",
    )
    g_cmp.add_argument(
        "--hot-embedding-precision",
        type=_parse_precision,
        default=None,
        metavar="MODE",
        help="Precision for hot vocabulary rows in frequency-split embedding (default: fp16)",
    )
    g_cmp.add_argument(
        "--cold-embedding-precision",
        type=_parse_precision,
        default=None,
        metavar="MODE",
        help="Precision for cold vocabulary rows in frequency-split embedding (default: 2bit)",
    )
    g_cmp.add_argument("--auto-fp16", action="store_true", help="Automatically lower activations/weights to FP16 (keeps norms/softmax/I/O FP32)")
    g_cmp.add_argument("--group-size", type=int, default=None, help="Weights per quantization scale group (default: 128)")
    g_cmp.add_argument("--scale-format", choices=("fp16", "compact"), default=None, help="Scale storage format for 1-3bit layers: fp16 or compact 8-bit (default: fp16)")
    g_cmp.add_argument("--low-rank-residual", type=int, default=None, metavar="RANK", help="Low-rank residual rank for accuracy recovery on 1-3bit layers")
    g_cmp.add_argument("--entropy-weight", type=float, default=None, help="Entropy penalty weight for smaller compressed archives on 1-3bit layers")
    g_cmp.add_argument("--effort", choices=("fast", "balanced", "max"), default="balanced", help="Compression search effort")
    g_cmp.add_argument("--min-layer-size", type=int, default=None, metavar="PARAMS", help="Minimum parameter count required to quantize a layer (default: 256)")
    g_cmp.add_argument("--layer-rules", default=None, metavar="RULES", help="Per-layer precision overrides, e.g. 'dec.*:3bit:rank=16|enc.*:2bit'")
    g_cmp.add_argument("--embedding-rules", default=None, metavar="RULES", help="Per-embedding precision overrides")
    g_cmp.add_argument("--protect", default=None, metavar="GLOBS", help="Comma-separated layer patterns to keep unquantized and unpruned")
    g_cmp.add_argument("--no-shared-rotation", action="store_true", help="Disable sharing input Hadamard rotation across parallel linear layers")
    g_cmp.add_argument("--no-error-compensation", action="store_true", help="Disable Hessian-guided quantization error compensation")
    g_cmp.add_argument("--no-rotation", action="store_true", help="Disable Hadamard rotation before 1-3bit quantization")

    g_tgt = p.add_argument_group("Target & Budgets")
    g_tgt.add_argument("-O", "--opt-level", default="O3", metavar="LVL", help="Optimization preset: O0 | O1 | O2 | O3 | Os | Oz | none")
    g_tgt.add_argument("--goal", choices=("speed", "size", "balanced"), default="speed", help="Optimization objective")
    g_tgt.add_argument("--target", default="auto", help="Target hardware (auto | cpu | metal | cuda | <preset>)")
    g_tgt.add_argument("--target-file", default=None, metavar="JSON", help="Custom hardware profile JSON from `kiri calibrate`")
    g_tgt.add_argument("--size-budget", default=None, metavar="BUDGET", help="Target size for --precision auto (e.g. 0.25, 350MB, 1.2GB)")
    g_tgt.add_argument("--latency-budget", default=None, metavar="TIME", help="Target latency for --precision auto (e.g. 5ms, 500us)")
    g_tgt.add_argument("--batch-size", type=int, default=1, help="Expected tokens/rows per call for cost model")
    g_tgt.add_argument("--threads", type=int, default=0, help="Max CPU worker threads for compression (0=auto)")

    g_str = p.add_argument_group("Structural Optimization & Loop Folding")
    g_str.add_argument("--calibration-data", default=None, metavar="PATH", help="Calibration stats .safetensors for accuracy-aware optimization")
    g_str.add_argument("--fold-loops", action="store_true", help="Share weights across similar repeated transformer blocks via loop folding")
    g_str.add_argument("--loop-min-similarity", type=float, default=None, metavar="COS", help="Minimum weight cosine similarity to fold a block into a loop (default: 0.75)")
    g_str.add_argument("--loop-cluster-size", type=int, default=None, metavar="K", help="Maximum blocks sharing one loop base (default: 2)")
    g_str.add_argument("--loop-max-distance", type=int, default=None, metavar="DIST", help="Maximum layer distance for non-adjacent loop matching (default: 1)")
    g_str.add_argument("--merge-parallel-linears", action="store_true", help="Merge parallel linear layers sharing an input (e.g. Q/K/V, Gate/Up) before quantization")
    g_str.add_argument("--keep-mlp-width", type=float, default=None, metavar="RATIO", help="Fraction of MLP/FFN hidden width to keep (e.g. 0.75)")
    g_str.add_argument("--conv1x1-to-linear", action="store_true", help="Convert 1x1 Conv1d layers into quantized Linear layers")
    g_str.add_argument("--keep-conv-channels", type=float, default=None, metavar="RATIO", help="Fraction of Conv1d hidden channels to keep (e.g. 0.75)")
    g_str.add_argument("--drop-redundant-blocks", type=float, default=None, metavar="THRESH", help="Drop residual blocks whose relative output change is <= threshold")
    g_str.add_argument("--keep-block-ratio", type=float, default=None, metavar="RATIO", help="Fraction of residual blocks to keep (e.g. 0.8)")
    g_str.add_argument("--bypass-scope", choices=("all", "attn", "mlp"), default=None, help="Residual bypass scope: all, attn (attention only), or mlp (MLP only)")
    g_str.add_argument("--share-kv-stride", type=int, default=None, metavar="K", help="Cross-Layer KV sharing stride across attention layers (e.g. 2)")
    g_str.add_argument("--lm-head-rank", type=int, default=None, metavar="RANK", help="Low-rank SVD bottleneck rank for large-vocab lm_head")
    g_str.add_argument("--low-rank-weight-budget", type=float, default=None, metavar="RATIO", help="Fraction of dense linear weight bytes to keep via global rate-distortion SVD (e.g. 0.75)")
    g_str.add_argument("--share-linear-basis", action="store_true", help="Share a common input-projection basis across same-width linear layers")
    g_str.add_argument("--shared-basis-rank-ratio", type=float, default=None, metavar="RATIO", help="Fraction of input width kept in shared linear basis (default: 0.5; implies --share-linear-basis)")
    g_str.add_argument("--dedup-scaled-weights", action="store_true", help="Deduplicate scalar-multiple weights (W2 = alpha * W1) into one shared weight + scale")
    g_str.add_argument("--specialize-decode", action="store_true", help="Emit a dedicated T=1 decode-specialized function with simplified seq-axis ops and minimized arena")
    g_str.add_argument("--generate-draft", action="store_true", help="Generate zero-extra-byte self-speculative draft function in the same bundle")
    g_str.add_argument("--draft-keep-ratio", type=float, default=None, metavar="RATIO", help="Fraction of residual sub-blocks kept in generated draft (default: 0.5)")
    g_str.add_argument("--draft-bypass-scope", choices=("all", "attn", "mlp"), default=None, help="Residual bypass scope for generated draft (default: all)")
    g_str.add_argument("--draft-kv-stride", type=int, default=None, metavar="K", help="Cross-Layer KV sharing stride inside generated draft (default: 1)")
    g_str.add_argument("--draft-lm-head-vocab", type=int, default=None, metavar="V", help="Shortlist lm_head vocab size for draft (e.g. 8192)")
    g_str.add_argument("--draft-early-exit", type=int, default=None, metavar="N", help="Keep only first N layers in draft (Early-Exit / LayerSkip)")
    g_str.add_argument("--draft-keep-layers", default=None, metavar="INDICES", help="Comma-separated calibrated layer indices to keep in draft")
    g_str.add_argument("--verify-max-tokens", type=int, default=None, metavar="M", help="Max batched verify tokens per step (default: 8)")
    g_str.add_argument("--no-constant-folding", action="store_true", help="Disable folding constant activation channels when --calibration-data is given")

    g_dbg = p.add_argument_group("Debug & Output")
    g_dbg.add_argument("--passes", default=None, metavar="DSL", help="Custom comma-separated pass pipeline DSL")
    g_dbg.add_argument("--verify-each", action="store_true", help="Verify Graph IR invariants after every pass")
    g_dbg.add_argument("--profile-passes", action="store_true", help="Show per-pass wall-clock timing breakdown")
    g_dbg.add_argument("--json", dest="as_json", action="store_true", help="Emit clean ANSI-free JSON output")


# ---------------------------------------------------------------------------
# Subcommand Handlers (8 orthogonal commands)
# ---------------------------------------------------------------------------


_SKILL_NAME = "kiri-optimize"
_AGENT_SKILL_DIRS = {
    "antigravity": Path(".agents/skills"),
    "claude": Path(".claude/skills"),
    "codex": Path(".codex/skills"),
    "cursor": Path(".cursor/skills"),
}


def _locate_skill_dir(name: str = _SKILL_NAME) -> Path:
    import site
    import sysconfig

    candidates = [
        Path(__file__).resolve().parents[1] / "skills" / name,
        Path(__file__).resolve().parent / "_bundled_skills" / name,
        Path(sys.prefix) / "share" / "kiri" / "skills" / name,
        Path(sysconfig.get_path("data")) / "share" / "kiri" / "skills" / name,
    ]
    user_base = getattr(site, "USER_BASE", None)
    if user_base:
        candidates.append(Path(user_base) / "share" / "kiri" / "skills" / name)
    for cand in candidates:
        if (cand / "SKILL.md").is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise SystemExit(f"Could not locate bundled skill {name!r} (checked: {searched})")


def _collect_skill_files(skill_dir: Path) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    skill_md = skill_dir / "SKILL.md"
    if skill_md.is_file():
        out.append(("SKILL.md", skill_md))
    refs_dir = skill_dir / "references"
    if refs_dir.is_dir():
        for p in sorted(refs_dir.glob("*.md")):
            if p.is_file():
                out.append((f"references/{p.name}", p))
    return out


def _cmd_skills(args: argparse.Namespace) -> None:
    import shutil

    skill_dir = _locate_skill_dir(_SKILL_NAME)
    files = _collect_skill_files(skill_dir)

    if getattr(args, "skills_action", None) == "install":
        if args.dir:
            base_dir = Path(args.dir).expanduser()
        else:
            rel = _AGENT_SKILL_DIRS[args.agent]
            base_dir = (Path.home() / rel) if args.is_global else (Path.cwd() / rel)
        dest = base_dir / _SKILL_NAME
        if dest.resolve() == skill_dir.resolve():
            raise SystemExit(f"Refusing to install skill onto its own source directory: {dest}")
        if dest.exists():
            if not args.force:
                raise SystemExit(f"Destination already exists: {dest} (pass --force to overwrite)")
            shutil.rmtree(dest)
        installed: list[str] = []
        for rel_name, src_path in files:
            target_file = dest / rel_name
            target_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, target_file)
            installed.append(rel_name)
        payload = {
            "name": _SKILL_NAME,
            "source": str(skill_dir),
            "destination": str(dest),
            "files": installed,
        }
        if args.as_json:
            _emit_json(payload)
            return
        con = _make_console()
        body = (
            f"[bold green]✓ Installed[/bold green] [cyan]{_SKILL_NAME}[/cyan]\n"
            f"Destination: [white]{dest}[/white]\n"
            f"Files: [dim]{', '.join(installed)}[/dim]"
        )
        con.print(Panel(body, title="[cyan]KIRI Skill Installer[/cyan]", border_style="green"))
        return

    if args.path_only:
        if args.as_json:
            _emit_json({"name": _SKILL_NAME, "path": str(skill_dir)})
        else:
            sys.stdout.write(f"{skill_dir}\n")
            sys.stdout.flush()
        return

    if args.as_json:
        _emit_json(
            {
                "name": _SKILL_NAME,
                "path": str(skill_dir),
                "files": {rel: p.read_text(encoding="utf-8") for rel, p in files},
            }
        )
        return

    selected = files if args.all else [f for f in files if f[0] == "SKILL.md"]
    if args.all:
        chunks = [f"<!-- file: {rel} -->\n{p.read_text(encoding='utf-8').rstrip()}" for rel, p in selected]
        text = "\n\n---\n\n".join(chunks) + "\n"
    else:
        text = selected[0][1].read_text(encoding="utf-8")

    if args.raw or not sys.stdout.isatty():
        sys.stdout.write(text)
        sys.stdout.flush()
        return

    from rich.markdown import Markdown

    _make_console().print(Markdown(text))


def _cmd_doctor(args: argparse.Namespace) -> None:
    import platform
    import kiri

    info: dict[str, Any] = {
        "kiri_version": getattr(kiri, "__version__", "?"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception as exc:
        info["torch_error"] = str(exc)
    try:
        from kiri.kit import import_kiri_runtime

        kr = import_kiri_runtime()
        info["kiri_runtime_version"] = getattr(kr, "__version__", "?")
        info["kiri_runtime_backends"] = list(kr.Session.available_backends())
        if hasattr(kr, "kernel_status"):
            info["kernel_status"] = kr.kernel_status()
    except Exception as exc:
        info["kiri_runtime_error"] = str(exc)
    try:
        from kiri.optimizer.native_engine import find_native_optimizer_lib

        lib = find_native_optimizer_lib()
        info["cpp_optimizer_lib"] = str(lib) if lib else None
    except Exception as exc:
        info["cpp_optimizer_error"] = str(exc)

    if args.as_json:
        _emit_json(info)
        return

    con = _make_console()
    tbl = Table(title="KIRI Environment Doctor", box=box.ROUNDED, border_style="cyan", header_style="bold cyan")
    tbl.add_column("Component", style="bold white", no_wrap=True)
    tbl.add_column("Status", justify="center", width=6)
    tbl.add_column("Details", style="white")

    tbl.add_row("KIRI", "[green]✓[/green]", f"v{info['kiri_version']}  (Python {info['python']}, {info['platform']})")
    if "torch" in info:
        accel = []
        if info.get("cuda_available"):
            accel.append("CUDA")
        if info.get("mps_available"):
            accel.append("MPS")
        tbl.add_row("PyTorch", "[green]✓[/green]", f"v{info['torch']}  ({', '.join(accel) if accel else 'CPU only'})")
    else:
        tbl.add_row("PyTorch", "[red]✗[/red]", str(info.get("torch_error", "unavailable")))

    if "kiri_runtime_version" in info:
        ks = info.get("kernel_status") or {}
        k_on = bool(ks.get("enabled", False))
        feats = ", ".join(ks.get("cpu_features") or [])
        backs = ", ".join(info.get("kiri_runtime_backends") or [])
        tbl.add_row(
            "kiri-runtime",
            "[green]✓[/green]" if k_on else "[yellow]![/yellow]",
            f"v{info['kiri_runtime_version']}  backends={rich_escape(f'[{backs}]')}  kernels={'on' if k_on else 'off'}" + (f"  ({feats})" if feats else ""),
        )
    else:
        tbl.add_row("kiri-runtime", "[red]✗[/red]", str(info.get("kiri_runtime_error", "unavailable")))

    cpp_lib = info.get("cpp_optimizer_lib")
    if cpp_lib:
        tbl.add_row("C++23 Optimizer", "[green]✓[/green]", str(cpp_lib))
    else:
        tbl.add_row("C++23 Optimizer", "[yellow]![/yellow]", str(info.get("cpp_optimizer_error") or "not built"))

    con.print(tbl)


def _cmd_list(args: argparse.Namespace) -> None:
    what = args.what
    con = _make_console()

    if what == "recipes":
        from kiri.kit import list_adapters

        rows = list_adapters()
        if args.as_json:
            _emit_json(rows)
            return
        tbl = Table(title=f"Registered Recipes ({len(rows)})", box=box.ROUNDED, border_style="blue", header_style="bold cyan")
        tbl.add_column("Recipe", style="bold green", no_wrap=True)
        tbl.add_column("Default Function", style="cyan", no_wrap=True)
        tbl.add_column("Description", style="white")
        for r in rows:
            tbl.add_row(r["name"], r["default_function"], r["description"])
        con.print(tbl)
        return

    if what == "profiles":
        if not args.recipe:
            raise SystemExit("kiri list profiles requires a <recipe_or_file> argument")
        from kiri.kit import get_adapter

        ad = get_adapter(args.recipe)
        if args.show:
            if args.show in ad.profiles:
                data = dict(ad.profiles[args.show])
            else:
                raise SystemExit(f"Unknown profile {args.show!r} for recipe {ad.name!r}; available: {ad.list_profiles()}")
            if args.as_json:
                _emit_json(data)
            else:
                con.print(Panel(json.dumps(data, indent=2, ensure_ascii=False), title=f"[cyan]{ad.name} :: {args.show}[/cyan]", border_style="cyan"))
            return

        names = ad.list_profiles()
        rows_p = []
        for pn in names:
            desc = ""
            if pn in ad.profiles and isinstance(ad.profiles[pn], Mapping):
                desc = str(ad.profiles[pn].get("description", ""))
            rows_p.append({"name": pn, "default": pn == names[0], "description": desc})
        if args.as_json:
            _emit_json({"recipe": ad.name, "profiles": rows_p})
            return
        tbl = Table(title=f"Profiles for {ad.name} ({len(rows_p)})", box=box.ROUNDED, border_style="blue", header_style="bold cyan")
        tbl.add_column("Profile", style="bold green", no_wrap=True)
        tbl.add_column("Default", justify="center", width=8)
        tbl.add_column("Description", style="white")
        for r in rows_p:
            tbl.add_row(r["name"], "[cyan]★[/cyan]" if r["default"] else "", r["description"])
        con.print(tbl)
        return

    if what == "passes":
        from kiri.optimizer.native_engine import KiriOptimizer

        with KiriOptimizer() as opt:
            rows = opt.list_passes()
        if args.domain:
            rows = [r for r in rows if str(r.get("domain", "")).lower() == args.domain]
        if args.as_json:
            _emit_json(rows)
            return
        tbl = Table(title=f"Optimizer Passes ({len(rows)})", box=box.ROUNDED, border_style="blue", header_style="bold cyan")
        tbl.add_column("Domain", style="cyan", no_wrap=True)
        tbl.add_column("Name", style="bold green", no_wrap=True)
        tbl.add_column("Phase", style="white", no_wrap=True)
        tbl.add_column("Flags", style="yellow", no_wrap=True)
        tbl.add_column("Description", style="white")
        for p in rows:
            flags = [f for f in ("module" if p.get("is_module_pass") else "", "lossy" if p.get("is_lossy") else "") if f]
            tbl.add_row(
                str(p.get("domain", "graph")),
                str(p["name"]),
                str(p.get("phase", "")),
                ",".join(flags),
                str(p.get("description", "")),
            )
        con.print(tbl)
        return

    if what == "targets":
        from kiri.optimizer.native_engine import KiriOptimizer

        with KiriOptimizer() as opt:
            rows = opt.list_targets()
        if args.as_json:
            _emit_json(rows)
            return
        tbl = Table(title=f"Registered Hardware Targets ({len(rows)})", box=box.ROUNDED, border_style="blue", header_style="bold cyan")
        tbl.add_column("Target", style="bold green", no_wrap=True)
        tbl.add_column("Backend", style="cyan", no_wrap=True)
        tbl.add_column("Launch (µs)", justify="right")
        tbl.add_column("Bandwidth (GB/s)", justify="right")
        for t in rows:
            tbl.add_row(
                str(t["name"]),
                str(t["backend"]),
                f"{float(t['launch_overhead_us']):.1f}",
                f"{float(t['mem_bandwidth_bps']) / 1e9:.0f}",
            )
        con.print(tbl)
        return


def _cmd_info(args: argparse.Namespace) -> None:
    target = Path(args.target)
    if _is_graph_bundle(target):
        gpath = _resolve_graph_path(target)
        g = json.loads(gpath.read_text(encoding="utf-8"))
        wpath = gpath.parent / "model.safetensors"
        wbytes = int(wpath.stat().st_size) if wpath.is_file() else 0
        backends: list[str] = []
        try:
            from kiri_runtime import Session

            backends = list(Session.available_backends())
        except Exception:
            pass
        from kiri.runner import detect_bundle_task

        task = detect_bundle_task(g, gpath.parent)
        info: dict[str, Any] = {
            "kind": "graph_ir",
            "task": task,
            "version": g.get("version", 2),
            "name": g.get("name", "?"),
            "graph_path": str(gpath),
            "weights_bytes": wbytes,
            "pipeline": (g.get("pipeline") or {}).get("type") if isinstance(g.get("pipeline"), dict) else None,
            "available_backends": backends,
            "functions": {},
        }
        for fname, fn in (g.get("functions") or {}).items():
            info["functions"][fname] = {
                "ops": len(fn.get("ops", [])),
                "arena_bytes": int(fn.get("arena_bytes", 0)),
                "inputs": len(fn.get("inputs", [])),
                "outputs": len(fn.get("outputs", [])),
            }
        if args.as_json:
            _emit_json(info)
            return

        con = _make_console()
        hdr = f"[bold]{info['name']}[/bold]  (Graph IR v{info['version']})  •  Task: [bold magenta]{info['task']}[/bold magenta]\n"
        hdr += f"Weights: [cyan]{_fmt_bytes(wbytes)}[/cyan]  •  Backends: [green]{', '.join(backends) or 'none'}[/green]"
        if info["pipeline"]:
            hdr += f"  •  Pipeline: [yellow]{info['pipeline']}[/yellow]"
        con.print(Panel(hdr, title=f"[cyan]{gpath}[/cyan]", border_style="cyan"))

        tbl = Table(box=box.ROUNDED, border_style="blue", header_style="bold cyan")
        tbl.add_column("Function", style="bold green", no_wrap=True)
        tbl.add_column("Ops", justify="right")
        tbl.add_column("Arena", justify="right", style="cyan")
        tbl.add_column("I/O", justify="center")
        for fn_name, meta in info["functions"].items():
            tbl.add_row(fn_name, str(meta["ops"]), _fmt_bytes(meta["arena_bytes"]), f"{meta['inputs']} → {meta['outputs']}")
        con.print(tbl)
        return

    raise FileNotFoundError(
        f"Not a KIRI Graph IR bundle (missing kiri_graph.json): {target}"
    )


def _cmd_calibrate(args: argparse.Namespace) -> None:
    from kiri.optimizer.tti_calibrate import calibrate_target

    if args.as_json:
        spec = calibrate_target(device=args.device, name=args.name, save_path=args.out, sync_native=True, quick=args.quick)
        _emit_json(spec)
        return

    con = _make_console()
    with con.status(f"[cyan]Calibrating hardware target ({args.device})...[/cyan]"):
        spec = calibrate_target(device=args.device, name=args.name, save_path=args.out, sync_native=True, quick=args.quick)

    tbl = Table(title=f"Calibrated Target: {spec.get('name', '?')}", box=box.ROUNDED, border_style="green", header_style="bold cyan")
    tbl.add_column("Metric", style="bold white")
    tbl.add_column("Value", justify="right", style="cyan")
    tbl.add_row("Backend", str(spec.get("backend", "?")))
    tbl.add_row("Memory Bandwidth", f"{float(spec.get('mem_bandwidth_bps', 0)) / 1e9:.1f} GB/s")
    tbl.add_row("Peak FP16 Compute", f"{float(spec.get('peak_flops_fp16', 0)) / 1e12:.2f} TFLOP/s")
    tbl.add_row("Launch Overhead", f"{float(spec.get('launch_overhead_us', 0)):.1f} µs")
    if args.out:
        tbl.add_row("Saved To", str(args.out))
    con.print(tbl)


def _cmd_export(args: argparse.Namespace) -> None:
    import torch
    from kiri.kit import get_adapter
    from kiri.runtime import export_coreml, export_onnx

    con = _make_console()
    ad = get_adapter(args.recipe)
    eff_ckpt = args.ckpt if args.ckpt is not None else ad.default_ckpt
    if not eff_ckpt:
        raise SystemExit(f"kiri export {args.recipe!r} requires --ckpt <path> (no default_ckpt defined)")
    model = ad.load(eff_ckpt)
    shape = tuple(int(x) for x in args.input_shape.split(","))
    ex = torch.ones(shape, dtype=torch.long) if args.input_dtype == "int64" else torch.randn(shape, dtype=torch.float32)

    if args.format == "onnx":
        dyn = {"input": {0: "batch"}} if args.dynamic else None
        rep = export_onnx(
            model, (ex,), args.out,
            input_names=["input"], output_names=["output"],
            dynamic_axes=dyn, opset_version=args.opset,
            quantize=args.quantize, verify=args.verify,
        )
    else:
        rep = export_coreml(
            model, (ex,), args.out,
            input_names=["input"], precision=args.precision,
            verify=args.verify,
        )
    data = rep.__dict__
    if args.as_json:
        _emit_json(data)
        return
    tbl = Table(title=f"Exported {args.format.upper()}", box=box.ROUNDED, border_style="green", header_style="bold cyan")
    tbl.add_column("Field", style="bold white")
    tbl.add_column("Value", style="cyan")
    for k, v in data.items():
        tbl.add_row(str(k), str(v))
    con.print(tbl)


def _cmd_bench(args: argparse.Namespace) -> None:
    target = Path(args.target)
    if _is_graph_bundle(target):
        gpath = _resolve_graph_path(target)
        rep = benchmark_graph_bundle(
            gpath,
            weights_path=args.weights,
            device=args.device,
            function=args.function,
            warmup=args.warmup,
            iters=args.iters,
            seq_len=args.seq_len,
            generate=args.generate,
            prompt=args.prompt,
        )
        if args.as_json:
            _emit_json(rep, out_path=args.out)
            return
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        con = _make_console()
        tbl = Table(title=f"Benchmark ({rep.get('mode', 'function')})", box=box.ROUNDED, border_style="green", header_style="bold cyan")
        tbl.add_column("Metric", style="bold white")
        tbl.add_column("Value", justify="right", style="cyan")
        tbl.add_row("Backend", f"{rep.get('backend', '?')} ({rep.get('device_name', '?')})")
        if rep.get("mode") == "generate":
            tbl.add_row("Generated Tokens", str(rep.get("generated_tokens", 0)))
            tbl.add_row("Throughput", f"[bold green]{float(rep.get('tok_per_s', 0)):.2f} tok/s[/bold green]")
            tbl.add_row("Latency / Token", f"{float(rep.get('ms_per_tok', 0)):.2f} ms")
        else:
            tbl.add_row("Function", str(rep.get("function", "?")))
            tbl.add_row("Median / Min / P95", f"{float(rep['median_ms']):.3f} / {float(rep['min_ms']):.3f} / {float(rep['p95_ms']):.3f} ms")
        tbl.add_row("Arena Bytes", _fmt_bytes(int(rep.get("total_arena_bytes", 0) or 0)))
        tbl.add_row("CPU Fallback Ops", str(rep.get("total_cpu_fallback_ops", 0)))
        tbl.add_row("Runtime Heap Allocs", str(rep.get("total_run_alloc_count", 0)))
        con.print(tbl)
        return

    # Standalone ONNX benchmark
    if not (target.is_file() and target.suffix == ".onnx"):
        raise FileNotFoundError(
            f"Target must be a KIRI Graph IR bundle (kiri_graph.json) or .onnx file: {target}"
        )
    import torch
    from kiri.runtime import bench_edge

    shape = tuple(int(x) for x in args.input_shape.split(","))
    ex = torch.ones(shape, dtype=torch.long) if args.input_dtype == "int64" else torch.randn(shape, dtype=torch.float32)
    backends = tuple(b.strip() for b in args.backends.split(",") if b.strip())
    res = bench_edge(target, (ex,), backends=backends, iters=args.iters or 50)
    if args.as_json:
        _emit_json(res, out_path=args.out)
        return
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    con = _make_console()
    con.print(Panel(json.dumps(res, indent=2, ensure_ascii=False), title=f"[cyan]Edge Benchmark: {target}[/cyan]", border_style="green"))


def _cmd_opt(args: argparse.Namespace) -> None:
    from kiri.kit import build_opt_pipeline
    from kiri.optimizer import resolve_auto_target
    from kiri.optimizer.native_engine import KiriOptimizer

    target_path = Path(args.graph)
    gpath = _resolve_graph_path(target_path) if target_path.is_dir() else target_path

    with KiriOptimizer() as opt:
        eff_target = resolve_auto_target(args.target)
        if args.target_file:
            tj = json.loads(Path(args.target_file).read_text(encoding="utf-8"))
            eff_target = str(opt.register_target(tj))
        if args.calibration_data:
            opt.load_pgo_file(args.calibration_data)
        pipeline = build_opt_pipeline(**_opt_kwargs_from_args(args), has_calibration_data=bool(args.calibration_data))
        obj_map = {"speed": "latency", "latency": "latency", "size": "size", "balanced": "balanced"}
        rep = opt.optimize_files(
            gpath,
            weights_path=args.weights,
            out_dir=args.out,
            pipeline=pipeline,
            target=eff_target,
            batch_tokens=args.batch_size,
            objective=obj_map.get(args.goal, "latency"),
            verify_each=args.verify_each,
        )

    if args.as_json:
        if args.profile_passes:
            _print_pass_profile(_make_console(stderr=True), rep)
        _emit_json(rep, out_path=args.report_json)
        return
    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_json).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    con = _make_console()
    b_ops = (rep.get("before") or {}).get("op_count", "?")
    a_ops = (rep.get("after") or {}).get("op_count", "?")
    ok = bool(rep.get("verified", False))
    badge = "[green]✓ verified[/green]" if ok else "[yellow]! unverified[/yellow]"
    tbl = Table(title=f"Optimization Complete ({badge})", box=box.ROUNDED, border_style="green" if ok else "yellow", header_style="bold cyan")
    tbl.add_column("Field", style="bold white")
    tbl.add_column("Value", style="cyan")
    tbl.add_row("Target", eff_target)
    tbl.add_row("Pipeline", pipeline)
    tbl.add_row("Ops", f"{b_ops} → {a_ops}")
    if args.out:
        tbl.add_row("Output", str(args.out))
    con.print(tbl)
    if args.profile_passes:
        _print_pass_profile(con, rep)


def _cmd_run(args: argparse.Namespace) -> None:
    from kiri.runner import (
        LLMRunner,
        detect_bundle_task,
        get_runner,
        load_bundle_doc,
        resolve_bundle_paths,
    )
    from kiri_runtime import Session

    bundle_dir, gpath = resolve_bundle_paths(args.bundle)
    doc = load_bundle_doc(gpath)
    task = detect_bundle_task(doc, bundle_dir) if args.task == "auto" else args.task
    runner = get_runner(task)
    con = _make_console()

    with Session.load(gpath, weights_path=args.weights, device=args.device) as bs:
        # Interactive LLM chat REPL
        want_chat = task == "llm" and (
            args.chat or (args.input is None and args.prompt is None and args.prompt_ids is None)
        )
        if want_chat:
            if not isinstance(runner, LLMRunner):
                raise SystemExit("Interactive chat is only supported for LLM bundles")
            from kiri.runner import _load_tokenizer

            tok = _load_tokenizer(bundle_dir, args.tokenizer)
            if tok is None:
                raise SystemExit(
                    f"Interactive chat requires tokenizer.json in {bundle_dir} (or pass --tokenizer / --prompt-ids)"
                )
            con.print(
                Panel(
                    f"[bold]{doc.get('name', bundle_dir.name)}[/bold]  •  Backend: [green]{bs.backend}[/green] ({bs.device_name})\n"
                    "[dim]Type /reset to clear history, /exit to quit.[/dim]",
                    title="[cyan]KIRI Chat[/cyan]",
                    border_style="cyan",
                )
            )
            history: list[tuple[str, str]] = []
            while True:
                try:
                    user_text = input("\nYou > ").strip()
                except (EOFError, KeyboardInterrupt):
                    con.print("\n[dim]Bye.[/dim]")
                    return
                if not user_text:
                    continue
                if user_text in ("/exit", "/quit"):
                    con.print("[dim]Bye.[/dim]")
                    return
                if user_text == "/reset":
                    history.clear()
                    bs.reset_state()
                    con.print("[dim]History cleared.[/dim]")
                    continue
                turn = runner.chat_turn(
                    bs,
                    bundle_dir,
                    history,
                    user_text,
                    tokenizer=tok,
                    system=args.system,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    repetition_penalty=args.repetition_penalty,
                    seed=args.seed,
                    no_think=args.no_think,
                )
                con.print(
                    Panel(
                        turn["text"] or "[dim](empty)[/dim]",
                        title="[green]Assistant[/green]",
                        subtitle=f"[dim]{turn['tok_per_s']:.1f} tok/s • {turn['ms_per_tok']:.1f} ms/tok • {turn['generated_tokens']} toks[/dim]",
                        border_style="green",
                    )
                )
            return

        # Route positional `input` to the detected modality
        prompt_val = args.prompt if args.prompt is not None else (args.input if task == "llm" else None)
        audio_val = args.audio if args.audio is not None else (args.input if task == "asr" else None)
        text_val = args.text if args.text is not None else (args.input if task == "tts" else None)

        res = runner.run(
            bs,
            bundle_dir,
            prompt=prompt_val,
            prompt_ids=args.prompt_ids,
            system=args.system,
            tokenizer_path=args.tokenizer,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
            raw_prompt=args.raw_prompt,
            no_think=args.no_think,
            audio=audio_val,
            text=text_val,
            voice=args.voice,
            style=args.style,
            ref_audio=args.ref_audio,
            steps=args.steps,
            cfg=args.cfg,
            duration=args.duration,
            function=args.function,
            inputs=args.inputs,
            seq_len=args.seq_len,
            out_path=args.out,
        )

    if args.as_json:
        _emit_json(res)
        return

    if task == "llm":
        body = res["text"] if res.get("text") is not None else str(res.get("tokens", []))
        con.print(
            Panel(
                body or "[dim](empty)[/dim]",
                title="[green]LLM Output[/green]",
                subtitle=f"[dim]{res['tok_per_s']:.1f} tok/s • {res['ms_per_tok']:.1f} ms/tok • {res['generated_tokens']} toks • {res['backend']}[/dim]",
                border_style="green",
            )
        )
    elif task == "asr":
        con.print(
            Panel(
                res["text"] or "[dim](empty)[/dim]",
                title="[green]ASR Transcript[/green]",
                subtitle=f"[dim]{res['audio_duration_s']:.2f}s audio • RTFx {res['rtfx']:.1f}× • {res['backend']}[/dim]",
                border_style="green",
            )
        )
    elif task == "tts":
        tbl = Table(title="TTS Synthesis Complete", box=box.ROUNDED, border_style="green", header_style="bold cyan")
        tbl.add_column("Field", style="bold white")
        tbl.add_column("Value", style="cyan")
        tbl.add_row("Output WAV", str(res["output_path"]))
        tbl.add_row("Duration / SR", f"{res['duration_s']:.2f}s  @  {res['sample_rate']} Hz  ({res['frames']} frames)")
        tbl.add_row("Elapsed / RTF", f"{res['elapsed_s']:.2f}s  (RTF {res['rtf']:.2f})")
        tbl.add_row("RMS", f"{res['rms']:.4f}")
        tbl.add_row("Backend", f"{res['backend']} ({res['device_name']})")
        con.print(tbl)
    else:
        tbl = Table(
            title=f"Tensor Run: {res['function']} ({res['elapsed_ms']:.2f} ms, {res['backend']})",
            box=box.ROUNDED,
            border_style="green",
            header_style="bold cyan",
        )
        tbl.add_column("Output", style="bold green")
        tbl.add_column("Shape", style="cyan")
        tbl.add_column("Dtype", style="white")
        tbl.add_column("Min / Max / Mean", justify="right")
        tbl.add_column("Finite", justify="center")
        tbl.add_column("Preview", style="dim")
        for oname, meta in res["outputs"].items():
            tbl.add_row(
                oname,
                str(meta["shape"]),
                str(meta["dtype"]),
                f"{meta['min']:.4g} / {meta['max']:.4g} / {meta['mean']:.4g}",
                "[green]✓[/green]" if meta["finite"] else "[red]✗[/red]",
                str(meta["preview"]),
            )
        con.print(tbl)
        if res.get("saved_to"):
            con.print(f"[dim]Saved outputs to: {res['saved_to']}[/dim]")


def _cmd_build(args: argparse.Namespace) -> None:
    from kiri.kit import get_adapter

    ad = get_adapter(args.recipe)
    eff_ckpt = args.ckpt if args.ckpt is not None else ad.default_ckpt
    if not eff_ckpt:
        raise SystemExit(f"kiri build {args.recipe!r} requires --ckpt <path> (no default_ckpt defined)")
    if not args.out:
        raise SystemExit("kiri build requires -o/--out <dir>")

    load_kwargs: dict[str, Any] = {}
    if args.dac_weights:
        load_kwargs["dac_weights"] = args.dac_weights
    export_kwargs: dict[str, Any] = {}
    if args.max_seq_len is not None:
        export_kwargs["max_seq_len"] = args.max_seq_len
    if args.mode:
        export_kwargs["mode"] = args.mode
    for kv in (args.export_arg or []):
        k, v = _parse_kv_arg(kv)
        export_kwargs[k] = v

    res = ad.build(
        eff_ckpt,
        args.out,
        profile=args.profile,
        activation_dtype=args.dtype,
        target=args.target,
        target_file=args.target_file,
        runtime_device=args.device,
        goal=args.goal,
        batch_size=args.batch_size,
        calibration_data=args.calibration_data,
        collect_calibration=args.collect_calibration,
        verify=args.verify,
        bench=args.bench,
        verify_each=args.verify_each,
        polish=args.polish,
        run_eval=args.eval,
        opt_device=args.opt_device,
        overrides=list(args.overrides or []),
        export_kwargs=export_kwargs,
        load_kwargs=load_kwargs,
        **_opt_kwargs_from_args(args),
    )

    if args.as_json:
        if args.profile_passes:
            _print_pass_profile(_make_console(stderr=True), res.get("compiler_report"))
        _emit_json(res, out_path=args.report_json)
        return
    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_json).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    con = _make_console()
    tbl = Table(title=f"Build Complete: {res['adapter']}", box=box.ROUNDED, border_style="green", header_style="bold cyan")
    tbl.add_column("Field", style="bold white")
    tbl.add_column("Value", style="cyan")
    tbl.add_row("Bundle", str(res["bundle_dir"]))
    tbl.add_row("Profile / Polish", f"{res.get('profile') or '—'}  (pytorch_opt={res.get('pytorch_optimized')}, polish={res.get('polish')})")
    tbl.add_row("Weights", f"{_fmt_bytes(res['raw_weight_bytes'])} → [bold green]{_fmt_bytes(res['opt_weight_bytes'])}[/bold green]  ({res['compression_ratio']}×)")
    tbl.add_row("Functions / Target", f"{res['num_functions']} fn (default={res['default_function']})  •  {res['target']}")
    tbl.add_row("C++23 Pipeline", str(res["pipeline"]))
    con.print(tbl)

    if args.profile_passes:
        _print_pass_profile(con, res.get("compiler_report"))

    if res.get("eval"):
        con.print(Panel(json.dumps(res["eval"], indent=2, ensure_ascii=False), title="[cyan]Evaluation[/cyan]", border_style="blue"))

    if res.get("verify"):
        ver = res["verify"]
        vt = Table(title="Verification Parity", box=box.ROUNDED, border_style="blue", header_style="bold cyan")
        vt.add_column("Function", style="bold green")
        vt.add_column("Result", style="white")
        for k, v in ver.items():
            if k == "runtime":
                continue
            vt.add_row(str(k), json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v))
        con.print(vt)

    if res.get("bench"):
        b = res["bench"]
        con.print(Panel(json.dumps(b, indent=2, ensure_ascii=False), title="[cyan]Benchmark[/cyan]", border_style="green"))


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    import kiri

    raw = list(sys.argv[1:] if argv is None else argv)

    ap = _RichArgumentParser(
        prog="kiri",
        description="Unified CLI for PyTorch compression, Graph IR optimization, verification, and benchmarking.",
        epilog="Examples:\n  kiri doctor\n  kiri list recipes\n  kiri build <recipe> --ckpt <path> -o out --precision 4bit --auto-fp16 --verify\n  kiri opt out/kiri_graph.json -o out_opt --size-budget 350MB --precision auto --fold-loops\n  kiri run out_opt \"hello\"\n  kiri bench out_opt --device auto --generate 32\n  kiri skills install --agent antigravity",
    )
    ap.add_argument("-V", "--version", action="version", version=f"kiri {getattr(kiri, '__version__', '?')}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. build
    p_bld = sub.add_parser("build", help="Load, optimize/polish, export, verify & bench a model recipe or .py script")
    g_bio = p_bld.add_argument_group("Inputs & Output")
    g_bio.add_argument("recipe", help="Registered recipe name or path to a .py ModelAdapter / Optimizer file")
    g_bio.add_argument("--ckpt", default=None, help="Checkpoint path or HF model ID")
    g_bio.add_argument("-o", "--out", default=None, help="Output bundle directory")
    g_bio.add_argument("--dtype", choices=("f32", "f16"), default="f32", help="Export activation dtype")
    g_bio.add_argument("--device", choices=("auto", "cpu", "cuda", "metal"), default="auto", help="Runtime backend for verify/bench")
    g_bio.add_argument("--dac-weights", default=None, help="Optional companion codec weights path")
    g_bio.add_argument("--max-seq-len", type=int, default=None, help="Optional max sequence length")
    g_bio.add_argument("--mode", default=None, help="Optional export mode (e.g. streaming | offline)")
    g_bio.add_argument("--export-arg", action="append", default=[], metavar="KEY=VAL", help="Extra export keyword argument (repeatable)")
    g_bio.add_argument("--report-json", default=None, metavar="PATH", help="Write full build report JSON to path")

    g_py = p_bld.add_argument_group("PyTorch Optimize & Polish")
    g_py.add_argument("--profile", default=None, help="Named recipe profile (see `kiri list profiles <recipe>`)")
    g_py.add_argument("--polish", action="store_true", help="Run PyTorch optimization + Frozen-Code Polish before export")
    g_py.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VAL", help="Override profile setting (repeatable)")
    g_py.add_argument("--opt-device", choices=("auto", "cpu", "cuda", "mps"), default="auto", help="Device for PyTorch optimize/polish")
    g_py.add_argument("--eval", action="store_true", help="Run recipe task evaluation hook")
    g_py.add_argument("--collect-calibration", action="store_true", help="Collect calibration stats using recipe hooks")
    g_py.add_argument("--verify", action="store_true", help="Verify bundle parity against PyTorch")
    g_py.add_argument("--bench", action="store_true", help="Benchmark exported/optimized bundle")
    _add_opt_flags(p_bld)
    p_bld.set_defaults(func=_cmd_build)

    # 2. opt
    p_opt = sub.add_parser("opt", help="Optimize an existing Graph IR bundle directory or kiri_graph.json")
    g_oio = p_opt.add_argument_group("Inputs & Output")
    g_oio.add_argument("graph", help="Path to bundle directory or kiri_graph.json")
    g_oio.add_argument("-w", "--weights", default=None, help="Optional path to model.safetensors")
    g_oio.add_argument("-o", "--out", default=None, help="Output directory for optimized bundle")
    g_oio.add_argument("--report-json", default=None, metavar="PATH", help="Write optimization report JSON to path")
    _add_opt_flags(p_opt)
    p_opt.set_defaults(func=_cmd_opt)

    # 3. run
    p_run = sub.add_parser("run", help="Run a Graph IR bundle via kiri-runtime with model-aware interface (LLM/ASR/TTS/tensor)")
    p_run.add_argument("bundle", help="Bundle directory or kiri_graph.json")
    p_run.add_argument("input", nargs="?", default=None, help="Prompt (LLM), audio path (ASR), text (TTS), or omit for chat/tensor")
    p_run.add_argument("--task", choices=("auto", "llm", "asr", "tts", "tensor"), default="auto", help="Override auto-detected task interface")
    p_run.add_argument("--device", choices=("auto", "cpu", "cuda", "metal"), default="auto", help="kiri-runtime backend")
    p_run.add_argument("-w", "--weights", default=None, help="Optional path to model.safetensors")
    p_run.add_argument("-o", "--out", default=None, metavar="PATH", help="Output file path (WAV for TTS, .npz/.npy for tensor)")
    p_run.add_argument("--json", dest="as_json", action="store_true", help="Emit clean ANSI-free JSON output")

    g_llm = p_run.add_argument_group("LLM Options")
    g_llm.add_argument("--chat", action="store_true", help="Start interactive multi-turn chat REPL")
    g_llm.add_argument("--prompt", default=None, help="Explicit text prompt")
    g_llm.add_argument("--prompt-ids", default=None, metavar="IDS", help="Comma-separated raw token IDs")
    g_llm.add_argument("--system", default=None, help="Optional system prompt for chat templates")
    g_llm.add_argument("--tokenizer", default=None, metavar="PATH", help="Explicit tokenizer.json path")
    g_llm.add_argument("--max-tokens", type=int, default=128, help="Max new tokens to generate")
    g_llm.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0=greedy)")
    g_llm.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling top-p")
    g_llm.add_argument("--top-k", type=int, default=0, help="Top-k sampling (0=disabled)")
    g_llm.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty")
    g_llm.add_argument("--seed", type=int, default=0, help="Random seed")
    g_llm.add_argument("--raw-prompt", action="store_true", help="Skip chat template wrapping")
    g_llm.add_argument("--no-think", action="store_true", help="Skip thinking block when supported by model")

    g_asr = p_run.add_argument_group("ASR Options")
    g_asr.add_argument("--audio", default=None, metavar="PATH", help="Input audio file path")

    g_tts = p_run.add_argument_group("TTS Options")
    g_tts.add_argument("--text", default=None, help="Text to synthesize")
    g_tts.add_argument("--voice", default=None, help="Voice description caption")
    g_tts.add_argument("--style", default=None, help="Style description caption")
    g_tts.add_argument("--ref-audio", default=None, metavar="PATH", help="Reference speaker audio WAV")
    g_tts.add_argument("--steps", type=int, default=16, help="Diffusion / flow integration steps")
    g_tts.add_argument("--cfg", type=float, default=3.0, help="Classifier-free guidance scale")
    g_tts.add_argument("--duration", type=float, default=0.0, help="Manual duration in seconds (0=auto)")

    g_tns = p_run.add_argument_group("Tensor Options")
    g_tns.add_argument("--function", default=None, help="Function name to execute")
    g_tns.add_argument("--input", dest="inputs", action="append", default=[], metavar="NAME=SPEC", help="Input spec: .npy, .npz:key, csv, zeros, ones, randn")
    g_tns.add_argument("--seq-len", type=int, default=None, help="Override symbolic sequence dims")
    p_run.set_defaults(func=_cmd_run)

    # 4. bench
    p_bnc = sub.add_parser("bench", help="Benchmark a Graph IR bundle or ONNX model")
    g_bnc = p_bnc.add_argument_group("Benchmark Options")
    g_bnc.add_argument("target", help="Bundle directory, kiri_graph.json, or .onnx file")
    g_bnc.add_argument("-w", "--weights", default=None, help="Optional path to model.safetensors (bundles)")
    g_bnc.add_argument("--device", choices=("auto", "cpu", "cuda", "metal"), default="auto", help="Runtime backend (bundles)")
    g_bnc.add_argument("--function", default=None, help="Function name for single-call benchmark (bundles)")
    g_bnc.add_argument("--seq-len", type=int, default=None, help="Override symbolic sequence dims (bundles)")
    g_bnc.add_argument("--generate", type=int, default=0, help="Generate N tokens via Session.generate()")
    g_bnc.add_argument("--prompt", default="1,2,3,4", help="Comma-separated prompt token IDs for --generate")
    g_bnc.add_argument("--warmup", type=int, default=None, help="Warmup iterations")
    g_bnc.add_argument("--iters", type=int, default=None, help="Measured iterations")
    g_bnc.add_argument("--backends", default="auto", help="Comma-separated edge backends (ONNX)")
    g_bnc.add_argument("--input-shape", default="1,16", help="Dummy input shape (ONNX)")
    g_bnc.add_argument("--input-dtype", choices=("float32", "int64"), default="float32", help="Dummy input dtype (ONNX)")
    g_bnc.add_argument("-o", "--out", default=None, metavar="PATH", help="Write benchmark JSON report to path")
    g_bnc.add_argument("--json", dest="as_json", action="store_true", help="Emit clean ANSI-free JSON output")
    p_bnc.set_defaults(func=_cmd_bench)

    # 4. export
    p_exp = sub.add_parser("export", help="Export a model recipe/adapter to ONNX or CoreML")
    g_exp = p_exp.add_argument_group("Export Options")
    g_exp.add_argument("recipe", help="Recipe name or .py ModelAdapter file")
    g_exp.add_argument("--ckpt", default=None, help="Source model checkpoint path (optional if recipe defines default_ckpt)")
    g_exp.add_argument("--format", choices=("onnx", "coreml"), required=True, help="Target export format")
    g_exp.add_argument("-o", "--out", required=True, help="Output file/package path")
    g_exp.add_argument("--input-shape", default="1,16", help="Dummy input shape")
    g_exp.add_argument("--input-dtype", choices=("float32", "int64"), default="float32", help="Dummy input dtype")
    g_exp.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    g_exp.add_argument("--quantize", choices=("int8_dynamic", "int4_ort"), default=None, help="ONNX quantization option")
    g_exp.add_argument("--precision", choices=("fp16", "int8", "int4_linear", "int4_palettize"), default="fp16", help="CoreML precision")
    g_exp.add_argument("--dynamic", action="store_true", help="Enable dynamic batch axis (ONNX)")
    g_exp.add_argument("--verify", action="store_true", help="Verify exported artifact against PyTorch")
    g_exp.add_argument("--json", dest="as_json", action="store_true", help="Emit clean ANSI-free JSON output")
    p_exp.set_defaults(func=_cmd_export)

    # 5. info
    p_inf = sub.add_parser("info", help="Inspect a Graph IR bundle")
    p_inf.add_argument("target", help="Bundle directory or kiri_graph.json")
    p_inf.add_argument("--json", dest="as_json", action="store_true", help="Emit clean ANSI-free JSON output")
    p_inf.set_defaults(func=_cmd_info)

    # 6. list
    p_lst = sub.add_parser("list", help="List recipes, profiles, compiler passes, or hardware targets")
    p_lst.add_argument("what", choices=("recipes", "profiles", "passes", "targets"), help="Resource to list")
    p_lst.add_argument("recipe", nargs="?", default=None, help="Recipe name or .py file (required for `profiles`)")
    p_lst.add_argument("--domain", choices=("model", "bridge", "graph"), default=None, help="Filter passes by domain")
    p_lst.add_argument("--show", default=None, metavar="PROFILE", help="Show full configuration of one profile")
    p_lst.add_argument("--json", dest="as_json", action="store_true", help="Emit clean ANSI-free JSON output")
    p_lst.set_defaults(func=_cmd_list)

    # 7. calibrate
    p_cal = sub.add_parser("calibrate", help="Measure live hardware TTI parameters and emit TargetSpec JSON")
    p_cal.add_argument("--device", choices=("auto", "cpu", "cuda", "metal"), default="auto", help="Target device to benchmark")
    p_cal.add_argument("--name", default=None, help="Custom target name")
    p_cal.add_argument("--quick", action="store_true", help="Use smaller microbenchmarks for fast calibration")
    p_cal.add_argument("-o", "--out", default=None, metavar="PATH", help="Write calibrated target JSON to path")
    p_cal.add_argument("--json", dest="as_json", action="store_true", help="Emit clean ANSI-free JSON output")
    p_cal.set_defaults(func=_cmd_calibrate)

    # 8. doctor
    p_doc = sub.add_parser("doctor", help="Check installed kiri, kiri-runtime, backends, and C++23 optimizer")
    p_doc.add_argument("--json", dest="as_json", action="store_true", help="Emit clean ANSI-free JSON output")
    p_doc.set_defaults(func=_cmd_doctor)

    # 9. skills
    p_skl = sub.add_parser("skills", help="Print or install the bundled KIRI agent skill")
    p_skl.add_argument("--all", action="store_true", help="Include all reference Markdown files with SKILL.md")
    p_skl.add_argument("--raw", action="store_true", help="Print raw Markdown without Rich rendering")
    p_skl.add_argument("--path", dest="path_only", action="store_true", help="Print the resolved skill directory path")
    p_skl.add_argument("--json", dest="as_json", action="store_true", help="Emit clean ANSI-free JSON output")
    skl_sub = p_skl.add_subparsers(dest="skills_action")
    p_skl_inst = skl_sub.add_parser("install", help="Copy the bundled skill into an agent skills directory")
    p_skl_inst.add_argument("-o", "--dir", default=None, metavar="PATH", help="Install directly into <PATH>/kiri-optimize")
    p_skl_inst.add_argument("-g", "--global", dest="is_global", action="store_true", help="Install under user home directory")
    p_skl_inst.add_argument("--agent", choices=("antigravity", "claude", "codex", "cursor"), default="antigravity", help="Target agent layout")
    p_skl_inst.add_argument("--force", action="store_true", help="Overwrite existing destination directory")
    p_skl_inst.add_argument("--json", dest="as_json", action="store_true", help="Emit clean ANSI-free JSON output")
    p_skl.set_defaults(func=_cmd_skills)

    if not raw:
        ap.print_help()
        return

    args = ap.parse_args(raw)
    args.func(args)


if __name__ == "__main__":
    main()
