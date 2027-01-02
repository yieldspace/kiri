# KIRI CLI Reference

The `kiri` CLI provides **10 orthogonal commands**. By default, every command renders styled Rich tables and panels; pass **`--json`** to any command for clean, ANSI-free JSON suitable for scripts and agents.

```bash
kiri -V, --version         # Print KIRI version
kiri --help                # Show all commands
kiri <command> --help      # Show grouped options for one command
```

| Command | Purpose |
|---|---|
| `kiri build` | Load a model recipe or `.py` script, optionally optimize/polish & eval in PyTorch, export Graph IR, run C++23 optimization, verify parity, and benchmark |
| `kiri opt` | Optimize an existing Graph IR bundle directory or `kiri_graph.json` with the C++23 compiler |
| `kiri run` | Execute a Graph IR bundle via `kiri-runtime` with an interface adapted to the detected task (`llm`, `asr`, `tts`, or `tensor`) |
| `kiri bench` | Auto-detect and benchmark a Graph IR bundle or `.onnx` model |
| `kiri export` | Export a model recipe/adapter to `onnx` or `coreml` |
| `kiri info` | Inspect a Graph IR bundle (`kiri_graph.json` + `model.safetensors`) |
| `kiri list` | Discover `recipes`, `profiles`, `passes`, or `targets` |
| `kiri calibrate` | Measure live hardware TTI parameters and emit a TargetSpec JSON file |
| `kiri doctor` | Check Python, PyTorch, `kiri-runtime` backends/kernels, and C++23 optimizer availability |
| `kiri skills [install]` | Print the bundled agent skill (`--all`, `--raw`, `--path`, `--json`) or install it into an agent skills directory |

---

## 1. `kiri build <recipe_or_file>`

Unified end-to-end build pipeline:

```text
load() -> [optimize() / polish] -> [evaluate()] -> export() -> [C++23 opt] -> [verify / bench]
```

Accepts either a registered recipe name (from `kiri list recipes`) or a `.py` file containing a `kiri.ModelAdapter` subclass/instance (or `path.py:SelectorName`).

### Inputs & Output

| Flag | Description |
|---|---|
| `--ckpt PATH` | Checkpoint path or model ID (optional if the recipe sets `default_ckpt` or wraps an `Optimizer`). |
| `-o`, `--out DIR` | Output bundle directory (required). |
| `--dtype f32\|f16` | Export activation dtype (default: `f32`). |
| `--device auto\|cpu\|cuda\|metal` | Runtime backend used for `--verify` and `--bench` (default: `auto`). |
| `--dac-weights PATH` | Optional companion codec weights path (when supported by the recipe). |
| `--max-seq-len N` | Optional max sequence length passed to the exporter. |
| `--mode MODE` | Optional export mode passed to the exporter (e.g. `streaming` or `offline`). |
| `--export-arg KEY=VAL` | Extra export keyword argument, repeatable (parses `bool`, `none`, `int`, `float`, `str`). |
| `--report-json PATH` | Write the full JSON build report to a file. |

### PyTorch Optimize, Polish & Verification

| Flag | Description |
|---|---|
| `--profile NAME` | Named recipe profile (see `kiri list profiles <recipe>`). |
| `--polish` | Run PyTorch optimization + frozen-code polish before exporting Graph IR. |
| `--set KEY=VAL` | Override a profile setting, repeatable (e.g. `--set polish.steps=0`). |
| `--opt-device auto\|cpu\|cuda\|mps` | Device used for PyTorch optimization/polish (default: `auto`). |
| `--eval` | Run the recipe's task evaluation hook and include results in the report. |
| `--collect-calibration` | Automatically collect calibration stats using the recipe's calibration hooks. |
| `--verify` | Verify exported/optimized bundle parity against PyTorch via `Session`. |
| `--bench` | Benchmark the resulting bundle after export/optimization. |

All C++23 compression, budget, target, structural, and debug flags documented in [flags_and_levers.md](./flags_and_levers.md) also apply here. Pass `-O none` (with no explicit C++23 precision/structural flags) to skip the C++23 pass stage after a PyTorch-side optimization/polish.

### Examples

```bash
# Zero-SGD C++23 optimization + parity check + benchmark
kiri build my_adapter.py --ckpt path/to/ckpt -o out_bundle \
  --precision 4bit --embedding-precision 2bit --scale-format compact \
  --auto-fp16 --verify --bench

# Profile-driven PyTorch optimization + polish + eval (skip C++23 re-quantization)
kiri build my_recipe.py --ckpt path/to/ckpt -o out_bundle \
  --profile balanced --polish --eval -O none --verify --json
```

---

## 2. `kiri opt <bundle_or_graph>`

Runs the C++23 Graph IR optimizer directly on an existing bundle directory or `kiri_graph.json` without needing PyTorch model code.

| Flag | Description |
|---|---|
| `-w`, `--weights PATH` | Optional explicit path to `model.safetensors`. |
| `-o`, `--out DIR` | Output directory for the optimized bundle. |
| `--report-json PATH` | Write the optimization report JSON to a file. |
| `--profile-passes` | Print per-pass wall-clock time and `ops_before → ops_after` breakdown (written to `stderr` when `--json` is used). |
| `--verify-each` | Validate Graph IR invariants after every pass. |
| `--json` | Emit clean ANSI-free JSON. |

See [flags_and_levers.md](./flags_and_levers.md) for `--precision`, `--embedding-precision`, `--hot-vocab-ratio`, `--hot-embedding-precision`, `--cold-embedding-precision`, `--layer-rules`, `--embedding-rules`, `--protect`, `--group-size`, `--scale-format`, `--low-rank-residual`, `--entropy-weight`, `--effort`, `--min-layer-size`, `--size-budget`, `--latency-budget`, `--goal`, `--target`, `--target-file`, `--calibration-data`, `--fold-loops`, `--loop-min-similarity`, `--loop-cluster-size`, `--loop-max-distance`, `--merge-parallel-linears`, `--keep-mlp-width`, `--conv1x1-to-linear`, `--keep-conv-channels`, `--drop-redundant-blocks`, `--keep-block-ratio`, `--bypass-scope`, `--share-kv-stride`, `--lm-head-rank`, `--low-rank-weight-budget`, `--share-linear-basis`, `--shared-basis-rank-ratio`, `--dedup-scaled-weights`, `--specialize-decode`, `--generate-draft`, `--no-constant-folding`, `--no-error-compensation`, `--no-rotation`, `--no-shared-rotation`, `--passes`, and `-O`.

```bash
kiri opt out_bundle -o out_opt \
  --precision auto --size-budget 0.25 \
  --embedding-precision 2bit --scale-format compact \
  --auto-fp16 --calibration-data calib.safetensors \
  --target auto --goal balanced --profile-passes
```

---

## 3. `kiri bench <target>`

Auto-detects whether `<target>` is a Graph IR bundle (`kiri_graph.json` or directory containing it) or an `.onnx` file.

| Flag | Applies To | Description |
|---|---|---|
| `-w`, `--weights PATH` | Bundle | Optional explicit path to `model.safetensors`. |
| `--device auto\|cpu\|cuda\|metal` | Bundle | Runtime backend (default: `auto`). |
| `--function NAME` | Bundle | Function to benchmark for single-call mode. |
| `--seq-len N` | Bundle | Override symbolic sequence dimensions. |
| `--generate N` | Bundle | Generate `N` tokens via `Session.generate()` (autoregressive bundles). |
| `--prompt IDS` | Bundle | Comma-separated prompt token IDs for `--generate` (default: `1,2,3,4`). |
| `--warmup N` | Bundle | Warmup iterations (default: `1` generate / `5` function). |
| `--iters N` | Both | Measured iterations (default: `3` generate / `20` function / `50` edge). |
| `--backends LIST` | ONNX | Comma-separated edge backends (default: `auto`). |
| `--input-shape SHAPE` | ONNX | Comma-separated dummy input shape (default: `1,16`). |
| `--input-dtype float32\|int64` | ONNX | Dummy input dtype (default: `float32`). |
| `-o`, `--out PATH` | Both | Write benchmark JSON report to a file. |
| `--json` | Both | Emit clean ANSI-free JSON. |

```bash
kiri bench out_opt --device auto --function main --seq-len 64
kiri bench out_opt --device auto --generate 32 --prompt 1,2,3,4 --json
kiri bench model.onnx --backends onnxruntime --input-shape 1,16 --iters 50
```

---

## 4. `kiri export <recipe_or_file>`

Exports a model recipe or `.py` `ModelAdapter` to an external runtime format (`onnx` or `coreml`).

| Flag | Description |
|---|---|
| `--ckpt PATH` | Source model checkpoint path (optional if the recipe sets `default_ckpt`). |
| `--format onnx\|coreml` | Target format (required). |
| `-o`, `--out PATH` | Output file or package path (required). |
| `--input-shape SHAPE` | Dummy input shape (default: `1,16`). |
| `--input-dtype float32\|int64` | Dummy input dtype (default: `float32`). |
| `--opset N` | ONNX opset version (default: `17`). |
| `--quantize int8_dynamic\|int4_ort` | Optional ONNX quantization mode. |
| `--precision fp16\|int8\|int4_linear\|int4_palettize` | CoreML precision (default: `fp16`). |
| `--dynamic` | Enable dynamic batch axis (ONNX). |
| `--verify` | Verify exported artifact against PyTorch. |
| `--json` | Emit clean ANSI-free JSON. |

```bash
kiri export my_adapter.py --ckpt path/to/ckpt --format onnx -o model.onnx --dynamic --verify
kiri export my_adapter.py --ckpt path/to/ckpt --format coreml -o model.mlpackage --precision fp16 --verify
```

---

## 5. `kiri info <bundle>`

Shows a summary panel and per-function table (`ops`, `arena`, I/O counts, weights size, available backends) for a Graph IR bundle (`kiri_graph.json` + `model.safetensors`).

```bash
kiri info out_opt
kiri info out_opt --json
```

---

## 6. `kiri list <what> [recipe]`

Single discovery command for all registered recipes, profiles, compiler passes, and hardware targets.

| Invocation | Description |
|---|---|
| `kiri list recipes` | List all registered model recipes and default functions. |
| `kiri list profiles <recipe>` | List profiles for a recipe name or `.py` file. |
| `kiri list profiles <recipe> --show PROFILE [--set K=V]` | Print resolved configuration for one profile. |
| `kiri list passes [--domain model\|bridge\|graph]` | List compiler passes (optionally filtered by domain). |
| `kiri list targets` | List registered hardware targets, launch overhead, and memory bandwidth. |

```bash
kiri list passes --domain graph
kiri list targets
kiri list profiles my_recipe.py --show balanced --set polish.steps=0 --json
```

---

## 7. `kiri calibrate`

Runs microbenchmarks on the local `kiri-runtime` backend to measure memory bandwidth, peak FP16 throughput, and kernel launch overhead, emitting a `TargetSpec` JSON file for `kiri opt --target-file` / `kiri build --target-file`.

| Flag | Description |
|---|---|
| `--device auto\|cpu\|cuda\|metal` | Device to benchmark (default: `auto`). |
| `--name NAME` | Custom target name stored in the JSON spec. |
| `--quick` | Use smaller microbenchmarks for faster calibration. |
| `-o`, `--out PATH` | Write the calibrated TargetSpec JSON to a file. |
| `--json` | Emit clean ANSI-free JSON. |

```bash
kiri calibrate --device auto --name my_gpu -o target.json
kiri opt out_bundle -o out_opt --target-file target.json --goal speed
```

---

## 8. `kiri doctor`

Checks installed versions and availability of Python, PyTorch (CUDA/MPS), `kiri-runtime` (backends, fused kernel flags, CPU SIMD features), and the C++23 optimizer library.

```bash
kiri doctor
kiri doctor --json
```

---

## 9. `kiri skills [install]`

Prints the bundled agent skill Markdown directly (for pipes or AI agents) or installs it into an agent's skills directory.

| Invocation / Flag | Description |
|---|---|
| `kiri skills` | Print `SKILL.md` (Rich-rendered on TTY, raw Markdown when piped). |
| `kiri skills --all` | Include all `references/*.md` files separated by `<!-- file: ... -->` markers. |
| `kiri skills --raw` | Force plain Markdown without Rich formatting. |
| `kiri skills --path` | Print the resolved path of the bundled skill directory. |
| `kiri skills --json` | Emit `{"name", "path", "files": {...}}` as clean JSON. |
| `kiri skills install` | Install into `.agents/skills/kiri-optimize` (default `--agent antigravity`). |
| `--agent antigravity\|claude\|codex\|cursor` | Select target agent skills directory layout. |
| `-g`, `--global` | Install under the user home directory (`~/...`) instead of the current directory. |
| `-o`, `--dir PATH` | Install directly into `<PATH>/kiri-optimize` (overrides `--agent`/`--global`). |
| `--force` | Overwrite an existing destination directory. |

```bash
kiri skills --all --raw
kiri skills install --agent claude --global
kiri skills install -o /path/to/skills --force --json
```

---

## 10. `kiri run <bundle> [input]`

Runs a Graph IR bundle through `kiri-runtime` (`Session`) and adapts both the flags and Rich output panel to the detected modality (`llm`, `asr`, `tts`, or `tensor`). Use `--task {auto,llm,asr,tts,tensor}` to override detection.

| Common Flag | Description |
|---|---|
| `--task auto\|llm\|asr\|tts\|tensor` | Override auto-detected modality interface. |
| `--device auto\|cpu\|cuda\|metal` | Runtime backend (default: `auto`). |
| `-w`, `--weights PATH` | Optional explicit path to `model.safetensors`. |
| `-o`, `--out PATH` | Output file path (WAV for `tts`, `.npz`/`.npy` for `tensor`). |
| `--json` | Emit clean ANSI-free JSON. |

### Modality-Specific Options

- **LLM (`llm`)**: positional prompt text or `--prompt`, `--chat` (interactive REPL with `/reset` & `/exit`), `--prompt-ids 1,2,3,4`, `--system`, `--tokenizer`, `--max-tokens` (default `128`), `--temperature` (default `0.0`), `--top-p`, `--top-k`, `--repetition-penalty`, `--seed`, `--raw-prompt`, `--no-think`.
- **ASR (`asr`)**: positional audio file path or `--audio PATH`.
- **TTS (`tts`)**: positional text or `--text`, `--voice`, `--style`, `--ref-audio PATH`, `--steps` (default `16`), `--cfg` (default `3.0`), `--duration` (`0.0` = auto).
- **Tensor (`tensor`)**: `--function NAME`, repeatable `--input NAME=SPEC` (`.npy`, `.npz:key`, comma-separated values, `zeros`, `ones`, `randn`), `--seq-len N`.

```bash
kiri run llm_bundle "Hello!" --max-tokens 64 --no-think
kiri run llm_bundle --chat
kiri run asr_bundle speech.wav
kiri run tts_bundle "Hello world." --steps 16 -o out.wav
kiri run generic_bundle --function main --input x=randn -o out.npz
```
