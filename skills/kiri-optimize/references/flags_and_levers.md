# Optimization Flags & SDK Levers Reference

Every precision mode, CLI flag (`kiri opt` / `kiri build`), structural pass, and Python SDK lever (`kiri.Recipe` / `kiri.*`) explained from first principles so you can design an optimization pipeline for any PyTorch model.

---

## 1. Precision Modes

KIRI supports intuitive precision names across both the CLI and `kiri.Recipe` / `kiri.quantize_model`:

| Mode | Scheme | Effective Bits/Weight (typical)* | Compute / Bandwidth Profile | Quality Sensitivity & Typical Use |
|---|---|---|---|---|
| `auto` | Cost-model & budget solver | Varies | Adapts to `--size-budget`, `--latency-budget`, `--target`, and `--goal` | Best starting point on `kiri opt` / `kiri build` when you have a hard target budget |
| `keep` | Unmodified (usually FP32) | 32 | Highest bandwidth, zero decode overhead | Tiny layers, numerical invariants, or layers that fail under compression |
| `fp16` | Dense IEEE FP16 | 16 | Fast matmul on GPU/Metal tensor cores; 2× smaller than FP32 | Near-lossless baseline for sensitive heads, boundary layers, or final decoder stages |
| `8bit` | Symmetric integer group quant | ~8.1–8.25 | Fast unpack + integer/FP dot product; ~4× smaller than FP32 | Very low distortion; safe default for accuracy-critical projections |
| `4bit` | Symmetric integer group quant | ~4.1–4.25 | Strong balance of fast integer decode and compact size | Standard high-quality choice for attention, boundary layers, and sensitive MLPs |
| `3bit` | E8 lattice vector quant | ~3.1–3.25 | Slightly heavier lattice lookup than `4bit`, smaller footprint | Bridge between `4bit` and `2.5bit` for moderately sensitive linear/embedding layers |
| `2.5bit` | E8 lattice vector quant | ~2.6–2.75 | Memory-bandwidth friendly at small batch sizes | Workhorse mode for bulk intermediate MLP/FFN layers |
| `2bit` | E8 lattice vector quant | ~2.1–2.25 | Very compact; benefits strongly from OBQ + polish | Error-tolerant bulk layers and large vocabulary embedding tables |
| `1.5bit` | E8 lattice vector quant | ~1.6–1.75 | Extreme compression; sensitive to outliers | Secondary/conditioning layers, embeddings with redundancy, or aggressive budgets |
| `1bit` | E8 lattice vector quant (`k=2`) | ~1.1–1.25 | Fast L1-resident 256-entry lookup (`1 uint8 / 8 weights`, zero bit-unpacking) | Ultra-compact layers, heavily redundant weights, or `.cross_residual(...)` delta branches |

\*Effective bits/weight includes group scale overhead. Using `--group-size 128` reduces overhead (~0.125 bpw with `f16` scales, ~0.06 bpw with `uint8_row`), while `--group-size 64` doubles scale overhead in exchange for noticeably better outlier containment.

### Integer Group Quantization (`4bit`, `8bit`) vs. Lattice Quantization (`1bit`–`3bit`)

- **`4bit` / `8bit`** store independent scalar quantized integers per weight. They preserve sharp per-weight outliers well and decode very cheaply, making them ideal for error-amplifying layers.
- **`1bit`–`3bit`** use **E8 lattice vector quantization** (optionally rotated with Walsh-Hadamard transform `FWHT`). Encoding 8 weights jointly dramatically improves rate-distortion below 4 bits compared to scalar rounding, especially when combined with Hessian-guided OBQ and `scale_quant="uint8_row"`.

---

## 2. Quantization & Precision CLI Flags (`kiri opt` / `kiri build`)

| Flag | Values / Format | What It Does & Tradeoffs |
|---|---|---|
| `--precision MODE` | `auto\|fp16\|8bit\|4bit\|3bit\|2.5bit\|2bit\|1.5bit\|1bit` | Default weight precision for linear layers. |
| `--embed-precision MODE` | Same as `--precision` | Quantizes embeddings and tied output heads as a **single shared buffer** (avoids doubling storage). |
| `--layer-rules PATTERN` | `'pat1:mode[:rank=R]\|pat2:mode'` | Per-layer glob overrides (e.g. `'attn.*:4bit\|mlp.*:2.5bit\|blocks.0.*:3bit:rank=16'`). Later matching rules override earlier ones, so list general patterns first and specific exceptions last. |
| `--embed-rules PATTERN` | `'pat1:mode\|pat2:mode'` | Per-embedding glob overrides. |
| `--protect PATTERNS` | Comma-separated globs | Exempts matching layers from quantization and structural pruning. |
| `--group-size N` | Integer (CLI default: `128`, SDK default: `64`) | Weights sharing one scale factor. Smaller groups (`64`) improve accuracy on spiky/outlier layers; larger groups (`128`+) reduce scale bytes and slightly speed up decode. |
| `--scale-quant FORMAT` | `f16\|uint8_row` | Storage format for E8 (`1bit`–`3bit`) group scales. `uint8_row` quantizes group scales to `uint8` plus one FP16 scale per output row, cutting scale storage by **~50%** across CPU, CUDA, Metal, and WebGPU with negligible distortion. |
| `--residual-rank R` | Integer | Adds a rank-`R` FP16 low-rank residual branch to `1bit`–`3bit` layers to absorb dominant weight outliers. Raises effective bits/weight slightly; effective when raising a layer to `4bit` costs too much. |
| `--entropy-weight LAMBDA` | Float (default: `0.0`) | Entropy regularization (`ecvq_lambda`) for `1bit`–`3bit` lattice codes. Higher values produce more compressible code distributions (smaller LZMA/zstd archives) at a modest MSE tradeoff. |
| `--quant-effort LEVEL` | `fast\|balanced\|max` | Controls search depth when encoding quantized weights. Use `fast` for rapid iteration and `balanced`/`max` for final builds. |
| `--min-quant-params N` | Integer (default: `256`) | Minimum parameter count required to quantize a layer. Skips tiny projections where scale/metadata overhead exceeds savings. |
| `--no-obq` | Flag | Disables Hessian-guided Optimal Brain Quantization error compensation (falls back to faster but less accurate RTN). |
| `--no-fwht` | Flag | Disables Fast Walsh-Hadamard rotation before `1bit`–`3bit` lattice encoding. Only disable for diagnostics or layers with strongly axis-aligned structure. |
| `--no-shared-fwht` | Flag | Disables hoisting a shared FWHT input rotation across sibling linears that share the same input tensor. |
| `--fp16` | Flag | Runs absmax-guarded mixed-precision lowering (`graph-mixed-precision`) to FP16 while keeping norms, softmax, and graph I/O in FP32. |

---

## 3. Optimization Level, Goal, Budget & Target Flags

| Flag | Values / Format | What It Does |
|---|---|---|
| `-O`, `--opt-level` | `O0\|O1\|O2\|O3\|Os\|Oz` | Selects the base graph optimization pipeline preset (`O0` minimal, `O3` aggressive speed/fusion, `Os`/`Oz` size-focused). |
| `--goal` | `speed\|size\|balanced` | Objective driving cost-model decisions (fusion legality, auto precision selection, scheduling). |
| `--size-budget` | Ratio (`0.25`) or bytes (`350MB`, `1.2GB`) | Target weight budget used when `--precision auto` solves bit allocation across layers. |
| `--latency-budget` | Duration (`5ms`, `500us`, `0.02s`) | Target latency constraint used when `--precision auto` selects precisions and fusions. |
| `--target` | `auto\|cpu\|metal\|cuda\|<named>` | Hardware cost model (see `kiri list targets` for registered presets such as bandwidth and kernel launch overhead). |
| `--target-file PATH` | JSON file | Loads a custom measured target spec produced by `kiri calibrate --device <dev> -o target.json`. Prefer this over generic presets when tuning latency on specific hardware. |
| `--batch-size N` | Integer (default: `1`) | Expected tokens/rows per call for the cost model. Small batches (`1`–`4`) are usually memory-bandwidth bound (favoring aggressive bit reduction); large batches are more compute bound (favoring fast unpack/FP16). |
| `--threads N` | Integer (`0` = auto) | Max CPU worker threads used during offline quantization. |

---

## 4. Structural & Graph-IR Optimization Flags

Run `kiri list passes` to inspect every registered pass in your installation.

| Flag | Underlying Pass | What It Does & When to Use |
|---|---|---|
| `--calib PATH` | PGO loader | Supplies calibration stats `.safetensors` for OBQ, constant folding, width/conv pruning, block bypass, and FP16 absmax guards. |
| `--collect-calib` | `kiri build` hook | Collects calibration stats automatically using the adapter's `calib_batches()` / `calib_forward()`. |
| `--fuse-siblings` | `horizontal-linear-fuse` | Horizontally fuses sibling dense linears that share the same input (e.g., Q/K/V or Gate/Up projections) before quantization, reducing kernel launches and enabling shared input rotation. |
| `--prune-width RATIO` | `graph-width-carve` | Rate-distortion-guided FFN/MLP intermediate width pruning; `RATIO` is the fraction of channels to keep (e.g. `0.75`). Requires representative `--calib` stats for accuracy safety. |
| `--optimize-conv` | `graph-conv1d-opt` | Lowers pointwise `1×1` `Conv1d` ops into dense `Linear` ops so they can benefit from linear fusion and quantization. |
| `--prune-conv RATIO` | `graph-conv1d-opt` | RD-guided `Conv1d` hidden channel keep ratio (e.g. `0.75`). |
| `--skip-blocks RATIO` | `graph-block-bypass` | Bypasses residual blocks whose relative output change is at or below `RATIO`. Conservative safety threshold for dropping near-identity blocks. |
| `--keep-blocks RATIO` | `graph-block-bypass` | Rate-distortion fraction of residual blocks to retain (e.g. `0.8`). Use when targeting a fixed depth reduction. |
| `--no-const-fold` | Disables `graph-const-fold` | By default, supplying `--calib` enables folding dead/near-constant channels into downstream biases. Pass `--no-const-fold` if debugging or if calibration coverage is narrow. |
| `--passes DSL` | Custom pipeline | Overrides `-O` with an explicit comma-separated pass pipeline (names from `kiri list passes`). |
| `--verify-each` | Debug gate | Validates Graph IR invariants after every single pass (use when authoring custom `--passes` or diagnosing compiler errors). |
| `--profile-passes` | Timing report | Prints per-pass wall-clock time and `ops_before -> ops_after` changes to `stderr`. |

### Key Structural Interactions

- **Order matters when combining structural cuts and quantization**: fold constants, prune width/conv/blocks, and fuse siblings *before* quantizing so OBQ compensates the final active topology rather than discarded channels.
- **Keep `--protect` consistent**: any layer you exempt from quantization with `--protect` is also protected from structural pruning.
- **Calibrate on realistic distributions**: narrow calibration sets cause `graph-const-fold` or `graph-block-bypass` to mistake rarely activated channels/blocks for dead ones.

---

## 5. Python SDK (`kiri.Recipe` & `kiri.*`) Levers

Use `kiri.kit` (re-exported at top-level `import kiri`) when you want programmatic control in Python—especially for multi-stage models, correlated submodules, or custom training-free/low-cost refinement losses.

### `Recipe.quantize(...)` / `kiri.quantize_model(...)`

```python
recipe.quantize(
    default="2.5bit",
    rules={"*attn*": "4bit", "*blocks.0.*": "4bit", "*embed*": "2bit"},
    calibrate=lambda m: [m(x) for x in calib_batches],
    group_size=64,
    fwht_block_size=128,
    scale_quant="uint8_row",
    ecvq_lambda=0.0,
    min_in_features=16,
)
```

- `calibrate` runs forward hooks via `kiri.collect_grams` to estimate input Gram matrices $E[x^T x]$ for Cholesky OBQ. When omitted, quantization runs without input activation weighting.
- **Rule precedence**: `fnmatchcase` matching in dictionary insertion order; **later matching rules win** (place broad defaults first, specific overrides last).
- `fwht_block_size` automatically halves down to `>= 8` when `in_features` is not divisible by the requested block size.
- `min_in_features` skips tiny projections (`< 16` by default) where quantization overhead outweighs savings.

### `Recipe.cross_residual(...)` / `kiri.apply_cross_residual(...)`

Exploits weight similarity between two structurally matching submodules (`target` and `base`):

$$y = \text{base}(x) \odot \alpha + \text{delta}(x)$$

- Stores `base` **once** (automatically deduplicated by storage pointer on export) and encodes only the residual `target - alpha * base` as a low-bit delta (`delta_mode="1bit"` or `"1.5bit"`, with optional separate `emb_delta_mode`).
- **When to use**: check cosine similarity between corresponding weight matrices of `target` and `base` first. Use cross-residual only when similarity is high (typically `cos >= 0.75`); below that, independent quantization usually achieves better rate-distortion.
- **Per-row scaling (`alpha`)**: remains trainable during `polish_model`, allowing quick adaptation to slight magnitude drift.
- **Note**: quantize `base` *before* calling `cross_residual` if you want `delta` to absorb `base`'s quantization error directly.

### `Recipe.polish(...)` / `kiri.polish_model(...)`

Frozen-code, validation-guarded refinement:

```python
recipe.polish(
    loss_fn=lambda step_idx: compute_loss(step_idx),
    val_fn=lambda: eval_validation_loss(),
    module=submodule,          # defaults to whole recipe.model
    steps=200,
    lr=3e-4,
    scale_lr_mult=4.0,
    grad_accum=4,
    eval_every=40,
    tag="stage",
)
```

- **What stays frozen**: all discrete quantized codes (size and weight layout remain strictly unchanged).
- **What updates**: per-group scales (magnitude-normalized LR `lr * scale_lr_mult * median(|scale|)`), layer biases, `CrossResidual.alpha`, and small floating-point parameters (`numel < max_trainable_param_elems`, default `120_000`, e.g. norms and learned gain scalars). Large embeddings stay frozen except `CrossResidualEmbedding.alpha`.
- **Monotonic safety**: evaluates `val_fn()` before step 1 (`val_init`) and restores the exact best validation snapshot at the end—result is guaranteed never worse than Zero-SGD initialization.
- **Tuning guidance**:
  - **`4bit` layers with noisy/stochastic losses** (e.g. diffusion timesteps, multi-term perceptual objectives): use a **lower LR** (`5e-5`–`1e-4`), smaller `scale_lr_mult` (`1.5`–`2.5`), and larger `grad_accum` (`8`+) so gradient noise does not destabilize tightly spaced integer scales.
  - **`1bit`–`3bit` layers with smooth deterministic losses**: higher `lr` (`2e-4`–`5e-4`) and `scale_lr_mult` (`3.0`–`6.0`) converge quickly.
  - **Overfitting signal**: if `train` drops rapidly while `val` climbs after the first eval checkpoint, reduce `steps`, increase calibration variety, or add regularization in `loss_fn`.

### Perceptual & Sensitivity-Weighted Loss Utilities

- `kiri.hf_mr_stft_loss(pred, target, hf_boost=4.0)`: multi-resolution STFT loss (`256/512/1024/2048` FFTs) weighted linearly toward Nyquist (`1 + hf_boost * f/f_nyq`) to prevent high-frequency rolloff/muffling in waveform outputs.
- `kiri.compute_jacobian_metric(decoder_fn, latents, loss_fn=None, num_clips=8, max_frames=40, noise_std=0.02, damp=0.25)`: estimates a `[D, D]` empirical perceptual Jacobian metric $M = E[g_z^T g_z]$ of a downstream decoder with respect to latent inputs. Useful whenever uniform latent MSE under-weights directions that strongly affect the final decoded output (for instance, high eigenvalue anisotropy across latent channels).

### Export & Tracing Primitives

- `kiri.GraphFn(name, module, inputs, outputs, dynamic={}, max_dims={}, state_pairs=None, preferred_backend="auto", activation_dtype=None)`: declares one function inside a Graph IR v2 bundle.
- `kiri.ModelAdapter`: base class for standalone adapters consumed by `kiri build <adapter.py>`.
- `kiri.TraceableRMSNorm(orig_or_weight, eps=1e-5)`: converts 1D or 2D `(H, Dh)` RMSNorm weights into a Graph-IR-traceable module.
- `kiri.ConstTensor(value)`: emits a constant tensor inside a traced graph.
- `kiri.OneHotStepTable(table)`: traceable position-indexed lookup table `[max_len, dim]` for step-by-step autoregressive decoding.
- `kiri.TraceableResidualBypass(block)`: traceable wrapper for residual bypass blocks (`identity`, `affine`, `low_rank`, `const`).
- `kiri.choose_safe_trace_len(preferred, avoid, min_len=5, max_len=None)`: picks a dummy trace sequence length that will not collide with static feature dimensions during symbolic shape inference.
- `kiri.prepare_for_export(model, use_fused_kernels=False)`: moves a model to CPU eval mode, normalizes FP16 dense weights for tracing, and re-ties matching embedding/output buffers.
