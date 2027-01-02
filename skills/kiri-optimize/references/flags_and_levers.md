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
| `3bit` | **Col-Trellis** (`nn.Linear`, Python SDK) / E8 (`nn.Embedding`, `cross_residual`, CLI) | ~3.1–3.25 | Hardware GEMM on CUDA/Metal (`M >= 16`); higher distortion headroom below `4bit` | Bridge between `4bit` and `2.5bit` for moderately sensitive linear/embedding layers |
| `2.5bit` | **Col-Trellis** (`nn.Linear`, Python SDK) / E8 (`nn.Embedding`, `cross_residual`, CLI) | ~2.6–2.75 | Hardware GEMM on CUDA/Metal (`M >= 16`); strong rate-distortion balance | Workhorse mode for bulk intermediate MLP/FFN layers |
| `2bit` | **Col-Trellis** (`nn.Linear`, Python SDK) / E8 (`nn.Embedding`, `cross_residual`, CLI) | ~2.1–2.25 | Very compact; benefits strongly from OBQ + Fisher allocation + polish | Error-tolerant bulk layers and large vocabulary embedding tables |
| `1.5bit` | **Col-Trellis** (`nn.Linear`, Python SDK) / E8 (`nn.Embedding`, `cross_residual`, CLI) | ~1.6–1.75 | Fast CUDA split-K MMA (`M >= 16`) & Metal `simdgroup_float8x8`; strong at sub-2-bit | Secondary/bulk layers, mixed-rate anchor budget, aggressive compression |
| `1bit` | **Col-Trellis** (`nn.Linear`, Python SDK) / E8 (`nn.Embedding`, `cross_residual`, CLI) | ~1.1–1.25 | Ultra-compact; Col-Trellis best paired with Fisher mixed-rate allocation or asymmetric OBQ | Ultra-compact bulk layers, heavily redundant weights, or `.cross_residual(...)` delta branches |
| `e8-1bit`..`e8-3bit` | Explicit **E8 lattice vector quant** (`nn.Linear`, Python SDK) | ~1.1–3.25 | Fast `M=1` GEMV (L1-resident 256-entry lookup at `e8-1bit`, zero bit-unpacking) | Use when explicitly opting out of Col-Trellis for `M=1` GEMV latency or legacy E8 compatibility |
| `zipf_4_1`, `zipf_4_1.5`, `zipf_2.5_1`, `zipf_2.5_1.5` | Frequency-split **ZipfMixedEmbedding** (`nn.Embedding`, Python SDK) | Varies by `zipf_hot_k` | Keeps top-`zipf_hot_k` frequent tokens at higher precision, cold tokens at `1bit`/`1.5bit` | Large vocabulary embeddings when `token_counts` are collected during calibration |

\*Effective bits/weight includes group scale overhead. Using `--group-size 128` reduces overhead (~0.125 bpw with `f16` scales, ~0.06 bpw with `uint8_row`), while `--group-size 64` doubles scale overhead in exchange for noticeably better outlier containment.

> **Canonical naming only:** Legacy aliases (`trellis_1p0`..`trellis_3p0`, `trellis-1.5bit`, `t1.5bit`, `e8_1p5`, `w4`, `w8`, etc.) have been removed and raise `ValueError`. Always use `1bit`..`3bit`, `e8-1bit`..`e8-3bit`, `4bit`, `8bit`, `fp16`, `keep`, or `zipf_*`.

### Integer Group Quantization (`4bit`, `8bit`) vs. Col-Trellis (`1bit`–`3bit`) vs. Explicit E8 (`e8-1bit`–`e8-3bit`)

- **`4bit` / `8bit`** store independent scalar quantized integers per weight. They preserve sharp per-weight outliers well and decode very cheaply, making them ideal for error-amplifying layers.
- **`1bit`–`3bit` (Col-Trellis default for `nn.Linear`)** encode weights with an output-axis bitshift-trellis (`L=12`, `ih4` codebook, column activation-order permutation, optional `FWHT` rotation), achieving much lower quantization distortion than scalar rounding or E8 at sub-2-bit budgets. On CUDA (`M >= 16`, warp-level split-K Tensor Core MMA) and Apple Metal (`M >= 16`, `simdgroup_float8x8`), Col-Trellis runs faster than or close to E8 with far lower numerical error.
- **`e8-1bit`–`e8-3bit` (explicit E8 lattice)** use 8D E8 lattice vector quantization (also the default for `nn.Embedding`, `cross_residual`, and the C++23 CLI). Prefer explicit E8 on `nn.Linear` only when `M=1` GEMV latency dominates or when targeting E8-only backends.

---

## 2. Quantization & Precision CLI Flags (`kiri opt` / `kiri build`)

| Flag | Values / Format | What It Does & Tradeoffs |
|---|---|---|
| `--precision MODE` | `auto\|fp16\|8bit\|4bit\|3bit\|2.5bit\|2bit\|1.5bit\|1bit\|trellis-1bit..trellis-3bit` | Default weight precision for linear layers (`1bit`–`3bit` emit `e8_linear` in C++23 `graph-quantize`; `trellis-1bit`..`trellis-3bit` emit native C++23 Col-Trellis `trellis_linear`). |
| `--embedding-precision MODE` | Same as `--precision` | Quantizes embeddings and tied output heads as a **single shared buffer** (avoids doubling storage). |
| `--hot-vocab-ratio RATIO` | Float (e.g. `0.1`) | Enables frequency-split embedding (`graph-zipf-embed`): keeps the top `RATIO` most-frequent vocabulary rows (using PGO `token_freq` when available, else BPE low-ID order) at `--hot-embedding-precision` and compresses cold rows at `--cold-embedding-precision` (`zipf_embedding` pair auto-fused via `zipf_scatter` at runtime). |
| `--hot-embedding-precision MODE` | `fp16\|8bit\|4bit` (default: `fp16`) | Precision for hot vocabulary rows in frequency-split embedding. |
| `--cold-embedding-precision MODE` | `4bit\|3bit..1bit` (default: `2bit`) | Precision for cold vocabulary rows in frequency-split embedding. |
| `--layer-rules PATTERN` | `'pat1:mode[:rank=R]\|pat2:mode'` | Per-layer glob overrides (e.g. `'attn.*:4bit\|mlp.*:2.5bit\|blocks.0.*:3bit:rank=16'`). Later matching rules override earlier ones, so list general patterns first and specific exceptions last. |
| `--embedding-rules PATTERN` | `'pat1:mode\|pat2:mode'` | Per-embedding glob overrides. |
| `--protect PATTERNS` | Comma-separated globs | Exempts matching layers from quantization and structural pruning. |
| `--group-size N` | Integer (CLI default: `128`, SDK default: `64`) | Weights sharing one scale factor. Smaller groups (`64`) improve accuracy on spiky/outlier layers; larger groups (`128`+) reduce scale bytes and slightly speed up decode. |
| `--scale-format FORMAT` | `fp16\|compact` | Storage format for `1bit`–`3bit` group scales. `compact` quantizes group scales to `uint8` plus one FP16 scale per output row (`uint8_row`), cutting scale storage by **~50%** across CPU, CUDA, Metal, and WebGPU with negligible distortion. |
| `--low-rank-residual R` | Integer | Adds a rank-`R` FP16 low-rank residual branch to `1bit`–`3bit` layers to absorb dominant weight outliers. Raises effective bits/weight slightly; effective when raising a layer to `4bit` costs too much. |
| `--entropy-weight LAMBDA` | Float (default: `0.0`) | Entropy penalty (`ecvq_lambda`) for `1bit`–`3bit` lattice codes. Higher values produce more compressible code distributions (smaller LZMA/zstd archives) at a modest MSE tradeoff. |
| `--effort LEVEL` | `fast\|balanced\|max` | Controls search depth when encoding quantized weights. Use `fast` for rapid iteration and `balanced`/`max` for final builds. |
| `--min-layer-size N` | Integer (default: `256`) | Minimum parameter count required to quantize a layer. Skips tiny projections where scale/metadata overhead exceeds savings. |
| `--no-error-compensation` | Flag | Disables Hessian-guided quantization error compensation (falls back to faster but less accurate round-to-nearest). |
| `--no-rotation` | Flag | Disables Fast Walsh-Hadamard rotation before `1bit`–`3bit` lattice encoding. Only disable for diagnostics or layers with strongly axis-aligned structure. |
| `--no-shared-rotation` | Flag | Disables sharing input Hadamard rotation across parallel `e8_linear` / `trellis_linear` ops that share the same input tensor. |
| `--auto-fp16` | Flag | Runs absmax-guarded mixed-precision lowering (`graph-mixed-precision`) to FP16 while keeping norms, softmax, and graph I/O in FP32. |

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
| `--calibration-data PATH` | PGO loader | Supplies calibration stats `.safetensors` for error compensation, constant folding, width/conv pruning, block bypass, and FP16 absmax guards. |
| `--collect-calibration` | `kiri build` hook | Collects calibration stats automatically using the adapter's `calib_batches()` / `calib_forward()`. |
| `--fold-loops` | `graph-loop-fold` | Offline C++23 Graph IR pass that detects isomorphic residual blocks, checks exact data-free MLP/GQA gauge alignment, and folds redundant blocks onto shared centroid base weights (paired with `weight-dedup`). |
| `--loop-min-similarity COS` | `graph-loop-fold` | Minimum post-alignment weight cosine similarity required to fold a block into a loop (default: `0.75`). |
| `--loop-cluster-size K` | `graph-loop-fold` | Maximum number of repeated blocks sharing one loop base (`2` = pairwise, `3`–`4` = K-layer clusters). |
| `--loop-max-distance DIST` | `graph-loop-fold` | Maximum layer distance for non-adjacent loop matching (`1` = adjacent only, `4`–`6` = periodic global-to-global loops). |
| `--merge-parallel-linears` | `horizontal-linear-fuse` | Horizontally merges parallel dense **or already-quantized (`w4_linear`, `w8_linear`, `e8_linear`, `trellis_linear`)** linears sharing the same input (e.g., Q/K/V or Gate/Up projections) bit-exactly, reducing kernel launches and input reads. Paired with `fuse-norm-linear` (absorbs dense RMSNorm `gamma` and strips unit `gamma` after `.absorb_rms_norms()`). |
| `--keep-mlp-width RATIO` | `graph-width-carve` | Rate-distortion-guided FFN/MLP intermediate width pruning; `RATIO` is the fraction of channels to keep (e.g. `0.75`). Requires representative `--calibration-data` stats for accuracy safety. |
| `--conv1x1-to-linear` | `graph-conv1d-opt` | Lowers pointwise `1×1` `Conv1d` ops into dense `Linear` ops so they can benefit from linear fusion and quantization. |
| `--keep-conv-channels RATIO` | `graph-conv1d-opt` | RD-guided `Conv1d` hidden channel keep ratio (e.g. `0.75`). |
| `--drop-redundant-blocks THRESH` | `graph-block-bypass` | Drops residual blocks whose relative output change is at or below `THRESH`. Conservative safety threshold for bypassing near-identity blocks. |
| `--keep-block-ratio RATIO` | `graph-block-bypass` | Rate-distortion fraction of residual blocks/sub-blocks to retain (e.g. `0.8`). Use `--bypass-scope attn` to selectively skip Attention sub-blocks (KV-cache safe) while preserving MLPs. |
| `--bypass-scope SCOPE` | `graph-block-bypass` | Selects residual sub-block scope: `all` (default), `attn` (Attention only), or `mlp` (MLP only). |
| `--share-kv-stride K` | `graph-kv-share` | Cross-Layer KV Sharing (CLA/YOCO Graph IR wiring): every `K`-th attention layer shares its K/V tensors into the next `K-1` layers, eliminating follower `k_proj`/`v_proj` compute and KV cache writes with zero new opcodes. |
| `--lm-head-rank R` | `graph-lm-head-opt` | Splits large-vocab `lm_head` linears into a two-stage rank-`R` bottleneck via C++23 Gram-weighted SVD (uses PGO Gram when available, else unweighted SVD). |
| `--low-rank-weight-budget RATIO` | `graph-low-rank` | Target fraction of dense linear weight bytes to keep (e.g. `0.75`) via C++23 global rate-distortion Gram-SVD allocation across layers. |
| `--share-linear-basis` | `graph-shared-basis` | Extracts a common right projection basis `V [R, K]` across same-input-width dense linear layers and lowers them to `shared_basis_linear` (`mode="row"`). |
| `--shared-basis-rank-ratio RATIO` | `graph-shared-basis` | Fraction of input width kept in the shared linear basis (default: `0.5`; implies `--share-linear-basis`). |
| `--dedup-scaled-weights` | `weight-dedup<dedup_scaled=1>` | Losslessly deduplicates weights that differ only by a scalar factor (`W2 = alpha * W1`) into one shared matrix plus a `scale` op (also automatic under `--goal size` / `-Os` / `-Oz`). |
| `--specialize-decode` | `specialize-fn` | Generates a dedicated `T=1` decode-specialized function alongside the general function, folding trivial sequence-axis transposes/reductions/slices and shrinking the decode static arena. |
| `--generate-draft` | `graph-gen-draft` | Self-speculative multi-function generator: emits batched `verify_step` (`+0 B`, `[1, S, V]` logits) and `draft_decode_step` sharing the exact same `model.safetensors`, configurable via `--draft-keep-ratio`, `--draft-early-exit`, `--draft-keep-layers`, `--draft-lm-head-vocab` (Shortlist `lm_head` for 10–18× faster draft head), `--draft-bypass-scope`, `--draft-kv-stride`, and `--verify-max-tokens`. Executed losslessly via `Session.generate_speculative(...)` (hybrid Prompt/N-gram lookup + neural draft + `kv_truncate` rollback). |
| `--no-constant-folding` | Disables `graph-const-fold` | By default, supplying `--calibration-data` enables folding dead/near-constant channels into downstream biases. Pass `--no-constant-folding` if debugging or if calibration coverage is narrow. |
| `--passes DSL` | Custom pipeline | Overrides `-O` with an explicit comma-separated pass pipeline (names from `kiri list passes`). |
| `--verify-each` | Debug gate | Validates Graph IR invariants after every single pass (use when authoring custom `--passes` or diagnosing compiler errors). |
| `--profile-passes` | Timing report | Prints per-pass wall-clock time and `ops_before -> ops_after` changes to `stderr`. |

### Key Structural Interactions

- **Built-in `-O3` / `-Os` / `-Oz` compiler passes (automatic, zero flags required)**: `-O3` automatically runs **Equality Saturation (`egraph-opt`)** (bidirectional transpose sinking/hoisting, compile-time constant folding, boundary `cast` absorption, linear algebra, epilogue fusion), **Demanded-Elements pruning (`demanded-elements`)** (zero-bias removal & backward `slice` row pruning for dense and quantized linears), **Generic Elementwise Chain Fusion (`fuse-elementwise`)** (RPN bytecode fusion on CPU/WASM/Metal/CUDA, automatically skipped on WebGPU while preserving `FusedSwiglu` and `FusedResidualRmsNorm`), **Cache-Locality Scheduling (`schedule-locality`)**, and **In-Place Last-Use Arena Aliasing** in `plan_static_arena`.
- **Order matters when combining structural cuts and quantization**: fold constants, prune width/conv/blocks, and fuse siblings *before* quantizing so OBQ compensates the final active topology rather than discarded channels.
- **Keep `--protect` consistent**: any layer you exempt from quantization with `--protect` is also protected from structural pruning.
- **Calibrate on realistic distributions**: narrow calibration sets cause `graph-const-fold` or `graph-block-bypass` to mistake rarely activated channels/blocks for dead ones.

---

## 5. Python SDK (`kiri.Recipe` & `kiri.*`) Levers

Use `kiri.kit` (re-exported at top-level `import kiri`) when you want programmatic control in Python—especially for multi-stage models, correlated submodules, or custom training-free/low-cost refinement losses.

### `Recipe.quantize(...)` / `kiri.quantize_model(...)`

```python
recipe.quantize(
    default="1.5bit",
    rules={"*blocks.0.*": "4bit", "*embed*": "zipf_4_1"},
    calibrate=lambda m: [m(x) for x in calib_batches],
    group_size=64,
    fwht_block_size=128,
    scale_quant="uint8_row",
    ecvq_lambda=0.0,
    min_in_features=16,
    # KIRI-Trellis options (nn.Linear default for 1bit..3bit)
    trellis_L=12,
    trellis_codebook="ih4",
    trellis_tile_n=256,
    sparse_outlier_frac=0.0,
    # Low-rank residual (LRQLinear) for Trellis/quantized linears
    lrq_rank=0,
    lrq_bits=8,
    # Sequential error-absorbing OBQ over a block stack (Recipe.quantize)
    asymmetric_blocks=None,
    asymmetric_damp=0.01,
    # Frequency-split embeddings
    zipf_hot_k=4096,
    # Sensitivity-driven mixed-rate allocation (Recipe.quantize)
    budget_bytes=None,       # specify at most one of budget_bytes / budget_bpw / budget_like_mode
    budget_bpw=None,
    budget_like_mode=None,
    rate_candidates=("1bit", "1.5bit", "2bit", "2.5bit"),
    fisher_fn=None,
    fisher_mode="kl_gn",     # "kl_gn" | "mse_gn" | "loss"
    fisher_probes=4,
    allocation_mode="analytical",  # "analytical" | "empirical"
)
```

- `calibrate` runs forward hooks via `kiri.collect_grams` to estimate input Gram matrices $E[x^T x]$ for Cholesky OBQ (and `collect_token_counts` when a `zipf_*` embedding rule is present). When omitted, quantization runs without input activation weighting.
- **Rule precedence**: `fnmatchcase` matching in dictionary insertion order; **later matching rules win** (place broad defaults first, specific overrides last).
- `fwht_block_size` automatically halves down to `>= 8` when `in_features` is not divisible by the requested block size.
- `min_in_features` skips tiny projections (`< 16` by default) where quantization overhead outweighs savings.
- **`lrq_rank` / `lrq_bits` (`LRQLinear` with `TrellisVQSpec`)**: adds a quantized low-rank residual branch to absorb dominant error. In empirical testing on `1bit` Col-Trellis, applying `lrq_rank=16` uniformly across every layer cut worst-case `max_kl` spikes by >50%, but overfit mean KL/agreement on small calibration sets (and added eager matmul latency) compared to Fisher-guided mixed-rate allocation. Use `lrq_rank` selectively on high-outlier layers with broad calibration data rather than uniformly across an entire stack.

### Mixed-Rate Allocation (`kiri.collect_output_fisher`, `kiri.allocate_trellis_rates`)

```python
grams = kiri.collect_grams(model, calib_fn)
fisher = kiri.collect_output_fisher(
    model,
    lambda m: (m(x) for x in calib_batches),
    mode="kl_gn",      # "kl_gn" (softmax KL Gauss-Newton) | "mse_gn" | "loss"
    num_probes=4,
)
report = kiri.allocate_trellis_rates(
    model,
    budget_like_mode="1.5bit",   # or budget_bytes=... / budget_bpw=...
    candidates=("1bit", "1.5bit", "2bit", "2.5bit"),
    grams=grams,
    output_fisher=fisher,
    fixed_rules={"*blocks.0.*": "4bit"},
    distortion_mode="analytical",  # or "empirical"
    group_size=64,
    scale_quant="uint8_row",
)
# report is TrellisAllocationReport(rules, bytes_by_layer, rate_histogram, avg_bpw, ...)
```

- **Why `kl_gn` Fisher matters**: Forward-only input Hessians ignore downstream output scale amplification and can invert layer importance rankings. `kl_gn` estimates the exact diagonal output Fisher via Hutchinson Rademacher probes (zero labels required), weighting each layer's distortion by both input variance and output sensitivity.
- **Byte accounting**: `kiri.linear_mode_bytes(...)` matches `TrellisVQLinear`, `QuantizedLinear`, and `SeedVQLinear` buffer layouts byte-for-byte, and `allocate_trellis_rates` solves global Pareto / convex-hull Lagrangian + swap repair via `kiri.allocator.allocate_hardware_budget`.
- **Candidate ladder**: Under tight sub-2-bit budgets, keeping `candidates=("1bit", "1.5bit", "2bit", "2.5bit")` (pure Col-Trellis) often beats adding `4bit`, which can consume too much budget on a single layer.

### Sequential Asymmetric OBQ & Trellis Refinement

- **`kiri.quantize_blocks_asymmetric(model, blocks_attr, run_calib_fn, *, default="1.5bit", rules=None, damp_rel=0.01, intra_block=True, lrq_rank=0, lrq_bits=8, ...)`**: captures per-block `(args, kwargs)` templates from the teacher and quantizes `blocks[0..L-1]` in lockstep `(X_teacher, X_student)` using closed-form error-absorbing targets (`compute_asymmetric_target`). Also invoked automatically when `asymmetric_blocks=...` is passed to `Recipe.quantize(...)`.
- **`kiri.refine_trellis_codes(module, step_loss_fn, val_loss_fn, *, grams=None, rounds=2, ste_steps=20, scale_steps=30, ste_lr=2e-4, scale_lr=3e-4, grad_accum=2, eval_every=15, ...)`**: alternates STE updates with Viterbi trellis re-encoding and frozen-code scale polish, keeping the best validation snapshot.

### `Recipe.cross_residual(...)` / `kiri.apply_cross_residual(...)`

Exploits weight similarity between two structurally matching submodules (`target` and `base`):

$$y = \text{base}(x) \odot \alpha + \text{delta}(x)$$

- Stores `base` **once** (automatically deduplicated by storage pointer on export) and encodes only the residual `target - alpha * base` as a low-bit delta (`delta_mode="1bit"` or `"1.5bit"`, with optional separate `emb_delta_mode`).
- **When to use**: check cosine similarity between corresponding weight matrices of `target` and `base` first. Use cross-residual only when similarity is high (typically `cos >= 0.75`); below that, independent quantization usually achieves better rate-distortion.
- **Per-row scaling (`alpha`)**: remains trainable during `polish_model`, allowing quick adaptation to slight magnitude drift.
- **Note**: quantize `base` *before* calling `cross_residual` if you want `delta` to absorb `base`'s quantization error directly.

### Inter-Layer Loop Folding (`Recipe.fold_loops(...)` / `kiri.loop_fold`)

Automatically detects unrolled repeated blocks and sub-blocks in a pretrained model and folds them into shared-weight loops jointly optimized alongside Col-Trellis quantization under a single byte/bpw budget:

```python
recipe = (
    kiri.Recipe(model, name="my-model")
    # Quantize boundary layers & embeddings first (layers not inside block_indices)
    .quantize(
        default="keep",
        rules={"encoder.layers.0.*": "4bit", "encoder.layers.1.*": "4bit", "*embed*": "zipf_4_1"},
        calibrate=calib_fn,
    )
    # Automatically detect isomorphic full-block & sub-block (.mlp) loops,
    # apply exact lossless gauge alignment, solve Fisher RD allocation, and
    # run lockstep sequential asymmetric OBQ over bulk layers:
    .fold_loops(
        "encoder.layers",
        calibrate=calib_fn,
        budget_bpw=1.15,              # or budget_bytes=... / budget_like_mode="1bit"
        block_indices=list(range(2, 26)),
        fisher_fn=lambda m: (m(x) for x in calib_batches),
        fisher_mode="kl_gn",
        full_rank_only=True,          # True: iso-1bit full-rank accuracy; False: sub-1bit (<1.0 bpw) + speedup
        allow_subblock_loops=True,    # also unlock `.mlp` sub-block looping across alternating-attention stacks
        max_cluster_size=2,           # 2 = pairwise; 3..4 = K-layer clusters sharing one base
        multi_base=True,              # causal 2-anchor linear combination (`alpha_0 * W_b1 + alpha_1 * W_b2 + delta`)
        data_driven_align=True,       # Hessian-weighted activation-space lossless gauge alignment
        quantized_base_rd=True,       # evaluate RD loop distortion against actual 1-bit quantized base
        joint_centroid=True,          # Hessian-weighted Joint-Centroid base + Joint-OBQ across exact-reuse followers
        vector_beta=True,             # Empirical-Bayes per-channel residual gate `beta`
        allow_non_adjacent=False,     # True: similarity-ranked matching across non-adjacent isomorphic layers
        max_anchor_distance=4,        # max layer distance when allow_non_adjacent=True
        align_gauge=True,             # exact lossless GeGLU/SwiGLU & MHA/GQA Attention Procrustes alignment
    )
)
```

#### Available Hybrid Loop Modes

| Mode | Scope | Effective Cost | Rank | Description |
|---|---|---:|---|---|
| `loop_exact` | Full block | ~0.0003 bpw | Full | `SharedLoopBlock` reuses previous isomorphic block with target's own LayerNorms + closed-form asymmetric residual gates `(beta_attn, beta_mlp)` |
| `loop_ia3` | Full block | ~0.005–0.01 bpw | Full | `DiagonalAdaptedLoopLinear` double-sided input/output diagonal scaling `diag(s_out) @ W_base @ diag(s_in)` (+ optional 2-anchor multi-base), fitted via closed-form Hessian ALS |
| `loop_lrq4_r16` / `r32` / `r64` | Full block | ~0.10–0.38 bpw | Full | Gauge-aligned shared base (or 2-anchor multi-base) + nibble-packed INT4 weighted-SVD low-rank delta (`QuantizedLowRankLinear(bits=4)`, 50% smaller than INT8) |
| `loop_lrq_r16` / `r32` / `r64` | Full block | ~0.20–0.74 bpw | Full | Gauge-aligned shared base (or 2-anchor multi-base) + INT8 weighted-SVD low-rank delta (`QuantizedLowRankLinear(bits=8)`) |
| `loop_1bit_cr` | Full block | ~1.22 bpw | Full | Gauge-aligned shared base + 1-bit Col-Trellis Cross-Residual delta (`CrossResidualLinear`) |
| `sub_loop_exact` | Sub-block (e.g. `.mlp`) | ~0.40 bpw | Full | `SharedLoopSubBlock` reuses previous layer's `.mlp` with closed-form gate `beta`, while `.attn` stays full-rank `trellis_1bit` |
| `sub_loop_ia3` | Sub-block | ~0.41 bpw | Full | `.mlp` uses `DiagonalAdaptedLoopLinear` anchored on previous `.mlp`; `.attn` at `trellis_1bit` |
| `sub_loop_lrq4_r16` / `r32` | Sub-block | ~0.47–0.54 bpw | Full | Gauge-aligned `.mlp` anchored on previous `.mlp` + packed INT4 low-rank delta; `.attn` at `trellis_1bit` |
| `sub_loop_lrq_r16` / `r32` | Sub-block | ~0.53–0.66 bpw | Full | Gauge-aligned `.mlp` anchored on previous `.mlp` + INT8 low-rank delta; `.attn` at `trellis_1bit` |
| `sub_loop_1bit_cr` | Sub-block | ~1.21 bpw | Full | Gauge-aligned `.mlp` + 1-bit Col-Trellis Cross-Residual delta; `.attn` at `trellis_1bit` |
| `pure_lrq4_r16` / `r32` / `r64` | Full block | ~0.10–0.37 bpw | Low | Independent packed INT4 weighted-SVD (`QuantizedLowRankLinear(bits=4)`, enabled when `full_rank_only=False`) |
| `pure_lrq_r16` / `r32` / `r64` | Full block | ~0.19–0.73 bpw | Low | Independent INT8 weighted-SVD (`QuantizedLowRankLinear(bits=8)`, enabled when `full_rank_only=False`) |
| `trellis_1bit`..`2.5bit` | Full block | ~1.21–2.71 bpw | Full | Independent full-rank `TrellisVQLinear` |

#### Standalone `kiri.loop_fold` Primitives

- `kiri.detect_isomorphic_blocks(model, max_period=8)` & `kiri.select_similarity_anchors(...)`: walks any `nn.ModuleList` / `nn.Sequential` to report period-1 consecutive runs, period-$P$ repeating macro-loops (e.g. `[local, local, global] × N`), and sub-block consecutive runs (e.g. `.mlp`), and optionally ranks non-adjacent isomorphic pairs by post-alignment cosine similarity.
- `kiri.align_block_gauge(base_block, tgt_block)` (plus `align_gated_mlp_weights`, `align_attention_weights`): data-free exact lossless coordinate alignment (GeGLU/SwiGLU/plain-FFN neuron permutation + signed continuous scale; fused or separate **MHA & GQA** 2-level KV-group/Q-head permutation + per-KV-group `V/Wo` Orthogonal Procrustes with QK-Norm & V-bias support).
- `kiri.compute_joint_centroid_target(w_base_star, g_base, follower_terms, damp_rel=0.01)`: closed-form Hessian-weighted cluster centroid weight and joint Cholesky OBQ factor across base + gauge-aligned followers.
- `kiri.collect_block_output_fisher(model, blocks_attr, fisher_fn, *, block_indices=None, mode="kl_gn", num_probes=4)`: Hutchinson Rademacher block-output Gauss-Newton Fisher diagonal (zero labels required).
- `kiri.allocate_hybrid_loop_rates(model, blocks_attr, run_calib_fn, ...)`: returns a `LoopFoldReport` with global Pareto/Lagrangian per-block mode assignments (`mode_by_layer`, `loop_anchors`, `subblock_anchors`, `alignment_gains`, `fisher_block_weights`).
- `kiri.quantize_blocks_hybrid_asymmetric(model, blocks_attr, run_calib_fn, mode_by_layer, loop_anchors, *, subblock_anchors=None, joint_centroid=True, vector_beta=True, ...)`: lockstep `(X_teacher, X_student)` error-absorbing sequential OBQ over all heterogeneous modes with Joint-Centroid OBQ and per-channel `vector_beta` gate fitting.
- `kiri.fold_blocks_hybrid(...)`: one-call allocation + execution returning `LoopFoldReport` (including `joint_centroid_bases`).
- **Offline C++23 `graph-loop-fold`**: supports `min_cosine`, `max_cluster_size`, `max_distance`, `centroid=1`, `align_gauge=1` (Gated-MLP, Plain-FFN, and MHA/GQA Attention), and `keep_own_norms=1` directly on zero-PyTorch Graph IR bundles.
- **Practical guidance**:
  - **Prefer `full_rank_only=True` at `~1.05–1.25 bpw`**: reclaiming budget from low-Fisher late layers via `loop_exact` / `sub_loop_exact` / `loop_lrq_r16` and reallocating it to `1.5bit` on high-Fisher early layers yields large iso-byte accuracy and KL improvements over uniform `1bit` because every layer stays full-rank for asymmetric error absorption.
  - **Use `max_cluster_size=3..4` + `joint_centroid=True` (and optionally `full_rank_only=False` or `allow_non_adjacent=True`) at `<1.0 bpw`**: lets 1 shared centroid base serve 2–3 followers with Joint-OBQ optimization and per-channel `vector_beta` gates.
  - **All loop modules export natively to Graph IR and are Polish-compatible**: `SharedLoopBlock`, `SharedLoopSubBlock`, `DiagonalAdaptedLoopLinear`, and `QuantizedLowRankLinear` (INT4/INT8, single or 2-anchor multi-base) store shared bases as non-registered references (0 double-counting in `state_dict()`, `physical_size_breakdown`, and exported `model.safetensors`) and trace into standard `kiri-runtime` ops (`trellis_linear`, `w4_linear`, `w8_linear`, `mul`, `add`). Default `kiri.polish_model` trains shared-base scales, per-channel `beta`, diagonal `s_in`/`s_out`, `extra_alphas`, norms, and `u_scale`/`v_scale`/`alpha` while keeping discrete codes frozen; pass `lrq_learn_weights=True, lrq_lr_mult=0.25` to jointly QAT-STE polish `QuantizedLowRankLinear`'s `(U, V)` factors and repack them back into INT4/INT8 with zero extra bytes. Use `kiri.capture_block_hiddens(...)` + `kiri.composite_kd_loss(..., hidden_weight=0.5)` to combine intermediate block hidden-state MSE with output logit KL during Polish.

### Zero-Distillation Intra-Layer Folding & Gauge Smoothing (C++23 Core, `kiri.intra_fold`)

All four intra-layer transforms run their heavy numerical kernels directly in C++23 (`engine/src/kiri_intra_fold.cpp`, using Apple Accelerate / CBLAS / LAPACK or multithreaded fallbacks), require zero SGD, and produce standard `nn.Linear` / attention layers with **zero new Graph IR runtime opcodes**:

| `kiri.Recipe` Method | Standalone Function | What It Does |
|---|---|---|
| `.smooth_mlp_gauge(calibrate, alpha=0.5, group_size=64, ...)` | `kiri.smooth_swiglu_gauge` | Exact lossless `up_proj <-> down_proj` diagonal gauge scaling that absorbs massive SwiGLU activation spikes inside each quantization group (0 extra bytes, exact FP32 invariance). Best paired with unrotated `4bit`/`8bit` quantization (avoid high `alpha` with FWHT-enabled Col-Trellis 2-bit, since FWHT already spreads activation outliers and large `W_down` scales increase 2-bit weight dynamic range). |
| `.fold_kv_heads(calibrate, keep_kv_heads=..., align_v_procrustes=True, refit_o_proj=True, ...)` | `kiri.fold_kv_heads` | Intra-layer GQA/MHA KV-head merging (`num_kv_heads -> keep_kv_heads`) using C++23 Orthogonal Procrustes V/Wo rotation, exact bitmask-DP balanced clustering, lossless Q/O permutation, energy-weighted K/V centroids, and FP64 Tikhonov-anchored closed-form `o_proj` ridge refit. Cuts KV cache & K/V weights proportionally. |
| `.fold_mlp_neurons(calibrate, keep_ratio=0.75, merge_similar=True, refit_down_proj=True, ...)` | `kiri.fold_mlp_neurons` | Intra-layer SwiGLU/GeGLU neuron folding & width compression (`d_ff -> keep_width`): output-energy ranking (`||W_down[:, k]|| * RMS(a_k)`), correlated dropped-neuron projection onto kept neurons, and FP64 Tikhonov-anchored `down_proj` ridge refit. |
| `.factorize_mlp_inputs(calibrate, rank_ratio=0.65, ...)` | `kiri.factorize_joint_gated_mlp` | Gram-weighted joint `[W_gate; W_up]` SVD into `JointGatedMLP` (`shared_in -> gate_proj / up_proj -> down_proj`), preserving exact SwiGLU/GeGLU nonlinearity with a shared low-rank input projection. |
| `.absorb_rms_norms(...)` | `kiri.absorb_rms_norms` | Losslessly absorbs Transformer `RMSNorm.weight` (`γ`) into downstream Q/K/V and Gate/Up weights (`W' = W · diag(γ)`, setting `γ = 1.0` so C++23 `fuse-norm-linear` strips the norm weight at export). |
| `.factorize_lm_head(calibrate, rank_ratio=0.5, ...)` | `kiri.factorize_lm_head` | C++23 Gram-weighted SVD low-rank bottleneck (`BottleneckLinear`) for large-vocab `lm_head` projections (`D -> r -> V`). |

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

- `kiri.GraphFn(name, module, inputs, outputs, dynamic={}, max_dims={}, state_pairs=None, preferred_backend="auto", activation_dtype=None)`: declares one function inside a Graph IR bundle.
- `kiri.ModelAdapter`: base class for standalone adapters consumed by `kiri build <adapter.py>`.
- `kiri.TraceableRMSNorm(orig_or_weight, eps=1e-5)`: converts 1D or 2D `(H, Dh)` RMSNorm weights into a Graph-IR-traceable module.
- `kiri.ConstTensor(value)`: emits a constant tensor inside a traced graph.
- `kiri.OneHotStepTable(table)`: traceable position-indexed lookup table `[max_len, dim]` for step-by-step autoregressive decoding.
- `kiri.TraceableResidualBypass(block)`: traceable wrapper for residual bypass blocks (`identity`, `affine`, `low_rank`, `const`).
- `kiri.choose_safe_trace_len(preferred, avoid, min_len=5, max_len=None)`: picks a dummy trace sequence length that will not collide with static feature dimensions during symbolic shape inference.
- `kiri.prepare_for_export(model, use_fused_kernels=False)`: moves a model to CPU eval mode, normalizes FP16 dense weights for tracing, and re-ties matching embedding/output buffers.
