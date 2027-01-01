# KIRI-Trellis v1 Specification (Output-Axis Bitshift-Trellis Core)

**Status:** Phase 2 Finalized — Ready for Phase 3 (`kiri-runtime` multi-backend implementation)  
**Reference Prototype:** [trellis_vq.py](../kiri/trellis_vq.py) · [kiri_cpu_trellis_kernels.cpp](../kiri/kernels/cpu/kiri_cpu_trellis_kernels.cpp)  
**Unit Tests:** [test_trellis_vq.py](../tests/test_trellis_vq.py) (`29/29 passed`)  
**Benchmark Script:** [bench_trellis_vs_e8.py](../benchmarks/bench_trellis_vs_e8.py) · Raw JSON: `trellis_phase1_bench.json`

---

## 1. Executive Decision & Canonical Defaults

KIRI-Trellis v1 replaces the 8-dimensional E8 Voronoi ladder as KIRI's next-generation sub-4-bit quantization core with an **Output-Axis Bitshift-Trellis (`Col-Trellis`)** paired with **exact 1-column Reverse-Cholesky OBQ** and a **0-byte procedural `ih4` codebook**.

| Parameter | Canonical Default | Supported Range | Rationale |
|---|---|---|---|
| **Layout Axis** | Output-axis (`N_out`) tiled | Fixed in v1 | Eliminates state-stitching vs. OBQ coupling conflict (Section 2.2) |
| **Tile Height (`tile_n`)** | `256` rows | Any integer `> 0` | 128 unconstrained steps per tile; 0% steering loss; ideal GPU workgroup size |
| **Vector Dim (`V`)** | `2` weights / step | Fixed in v1 | Minimal branchless state width, matches `ih4` 32-bit hash (2 × 4 nibbles) |
| **Window Width (`L`)** | `12` bits | `{10, 11, 12, 14}` | `L=12` delivers +0.98 to +1.47 dB over E8; `L=10` is fast-encode option |
| **Rate (`k_bits`)** | `2..6` (`1.0..3.0` bpw) | `2 <= k_bits <= 6, k_bits < L` | Modes: `trellis_1p0` (2), `1p5` (3), `2p0` (4), `2p5` (5), `3p0` (6) |
| **Codebook (`codebook_mode`)** | `"ih4"` (0-byte ALU) | `{"ih4", "gauss_inv"}` | `ih4` ties/beats Acklam $\Phi^{-1}$ at every rate with zero LUT requirement |
| **Seed (`trellis_seed`)** | `0x5452454C` (`"TREL"`) | Any `uint32` | Cross-platform deterministic overflow-free hash seed |
| **Group Size (`group_size`)** | `64` (along input `K`) | Any integer `> 0` | Standard outlier containment; `128` supported for lower scale overhead |
| **Scale Format (`scale_quant`)** | `"uint8_row"` | `{"f16", "uint8_row"}` | ~50% smaller scale bytes vs FP16, bit-identical to `seed_vq` formula |
| **Pre-Rotation (`use_fwht`)** | `true` (`fwht_block_size=128`) | `{true, false}` | Gaussianizes heavy-tailed weights; reuses existing `fwht_signs` / `pre_rotated` |
| **Column Order (`act_order`)** | `true` (offline only) | `{true, false}` | Zero-`g_idx` ascending salience; writes directly to canonical `orig_k` |
| **Sparse Outliers (`sp_*`)** | Disabled (`sparse_nnz=0`) | Optional CSR lane | Zero runtime cost when absent; opt-in for LLM Super Weights |

---

## 2. Phase 1 Empirical Evidence

### 2.1 Benchmark A — Synthetic Gaussian R-D (`512 × 1024`, `group_size=64`, `uint8_row`, `use_fwht=False`)

| Rate | Family | `L` | Codebook | Eff. bpw | SQNR (dB) | Δ dB vs E8 | MSE | Encode (ms) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `1.0` | E8 (`refine_240`) | — | `e8_lattice` | 1.141 | 5.07 | — | 0.31152 | 58.8 |
| `1.0` | Col-Trellis | 10 | `gauss_inv` | 1.172 | 5.66 | **+0.60** | 0.27163 | 111.8 |
| `1.0` | Col-Trellis | 12 | `gauss_inv` | 1.203 | 5.86 | **+0.79** | 0.25973 | 505.6 |
| `1.0` | **Col-Trellis** | **12** | **`ih4`** | **1.203** | **5.87** | **+0.80** | **0.25931** | 531.8 |
| `1.5` | E8 (`refine_240`) | — | `e8_lattice` | 1.641 | 7.52 | — | 0.17698 | 45.6 |
| `1.5` | Col-Trellis | 10 | `gauss_inv` | 1.672 | 8.40 | **+0.88** | 0.14460 | 104.0 |
| `1.5` | Col-Trellis | 12 | `gauss_inv` | 1.703 | 8.68 | **+1.16** | 0.13558 | 394.0 |
| `1.5` | **Col-Trellis** | **12** | **`ih4`** | **1.703** | **8.70** | **+1.17** | **0.13508** | 397.9 |
| `2.0` | E8 (`refine_240`) | — | `e8_lattice` | 2.141 | 10.30 | — | 0.09332 | 44.9 |
| `2.0` | Col-Trellis | 10 | `gauss_inv` | 2.172 | 11.09 | **+0.79** | 0.07788 | 100.5 |
| `2.0` | Col-Trellis | 12 | `gauss_inv` | 2.172 | 11.49 | **+1.19** | 0.07098 | 368.2 |
| `2.0` | **Col-Trellis** | **12** | **`ih4`** | **2.172** | **11.49** | **+1.19** | **0.07102** | 367.2 |
| `2.5` | E8 (`refine_240`) | — | `e8_lattice` | 2.641 | 13.25 | — | 0.04735 | 33.0 |
| `2.5` | Col-Trellis | 10 | `gauss_inv` | 2.672 | 13.69 | **+0.44** | 0.04280 | 92.6 |
| `2.5` | Col-Trellis | 12 | `gauss_inv` | 2.672 | 14.24 | **+0.99** | 0.03768 | 349.8 |
| `2.5` | **Col-Trellis** | **12** | **`ih4`** | **2.672** | **14.24** | **+0.98** | **0.03774** | 349.0 |

**Key takeaway:** `ih4` (pure integer hash + 8×4-bit nibble sum, 0-byte LUT) matches or slightly exceeds Acklam $\Phi^{-1}$ (`gauss_inv`) at every single bitrate.

### 2.2 Critical Ablation — Why Output-Axis (`Col-Trellis`) Instead of Row-Axis Trellis

On real `models/laya-typed-decisions` matrices (`1.5bit`, `FWHT=128`, `group_size=64`), running the Trellis along the input axis $K$ created a fundamental conflict with Reverse-Cholesky OBQ:
- **Small macro-blocks (`mb=4..16`)**: At `L=12, k=3` (`state_bits=9`), steering back to `target_end_state` burned 37.5–100% of steps, killing Viterbi shaping.
- **Large macro-blocks (`mb=128..256`)**: Deferring off-diagonal Hessian compensation inside `mb` caused OBQ lag.

| Layer (`laya-typed-decisions`) | E8 1.5b OBQ | Row-Trellis `mb=16` | Row-Trellis `mb=64` | Row-Trellis `mb=256` | **Col-Trellis (1-col OBQ)** |
|---|---:|---:|---:|---:|---:|
| `encoder.layers.10.attn.Wqkv` (`3072×1024`) | 17.59 dB | 16.41 dB | 17.56 dB | 16.61 dB | **18.75 dB (+1.16)** |
| `encoder.layers.10.attn.Wo` (`1024×1024`) | 13.81 dB | 12.37 dB | 12.98 dB | 11.61 dB | **15.12 dB (+1.31)** |
| `encoder.layers.10.mlp.Wo` (`1024×2624`) | 17.73 dB | 16.16 dB | 17.03 dB | 16.09 dB | **18.99 dB (+1.26)** |

### 2.3 Benchmark A2 — Correlated Anisotropic Hessian OBQ (`512 × 512`, `cond ≈ 1000`, `FWHT=128`)

| Rate | E8 OBQ H-SQNR (dB) | E8 (ms) | Col-Trellis L=12 `ih4` H-SQNR (dB) | Col-Trellis (ms) | Δ dB |
|---|---:|---:|---:|---:|---:|
| `1.0` | 8.92 | 82.2 | **10.05** | 296.2 | **+1.13 dB** |
| `1.5` | 11.90 | 78.8 | **13.37** | 226.7 | **+1.47 dB** |
| `2.0` | 14.97 | 71.5 | **16.40** | 203.6 | **+1.43 dB** |
| `2.5` | 18.12 | 64.9 | **19.27** | 193.8 | **+1.16 dB** |

### 2.4 Benchmark B — Real 421M `laya-typed-decisions` Held-Out Evaluation

Shared fixed boundary across all 9 runs (`layers.{0,1,26,27}: 4bit`, `head.*: 4bit`, `tok_embeddings: 2bit`, `scorer/act_head: fp16`, `type_emb: keep`; bulk = `layers.2..25`, 120 linear matrices, `294.13M` params, `1176.70 MB` FP32; total model FP32 = `1685.18 MB`).

| Config | Bulk MB | Bulk bpw | Total MB | Agreement (23) | Act Agree | Mean KL | Brier Diff | Encode (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 Baseline | 1176.70 | 32.000 | 1685.18 | 100.00% | 100.00% | 0.00000 | 0.00000 | — |
| `e8_2p0_sym` | 78.82 | 2.144 | 137.46 | 82.61% (19/23) | 100.00% | 0.05429 | 0.02753 | 106.6 |
| **`trellis12_2p0_sym`** | **80.01** | **2.176** | **138.64** | **91.30% (21/23)** | **100.00%** | **0.03932** (-27.6%) | **0.01837** (-33.3%) | 195.6 |
| `e8_1p5_sym` | 60.44 | 1.644 | 119.07 | 73.91% (17/23) | 100.00% | 0.11077 | 0.05443 | 138.5 |
| **`trellis12_1p5_sym`** | **62.81** | **1.708** | **121.45** | **86.96% (20/23)** | **100.00%** | **0.05121** (-53.8%) | **0.02836** (-47.9%) | 198.5 |
| **`trellis12_1p5_asym`** | **62.81** | **1.708** | **121.45** | 73.91% (17/23) | **100.00%** | **0.04883** (-55.9%) | 0.02920 | 293.2 |
| `trellis12_1p5_asym_sp025` | 66.75 | 1.815 | 125.38 | 82.61% (19/23) | 100.00% | **0.04674** (-57.8%) | **0.02592** | 332.1 |
| `e8_1p0_sym` | 42.06 | 1.144 | 100.69 | 60.87% (14/23) | 100.00% | 0.14629 | 0.08204 | 135.4 |
| **`trellis12_1p0_asym`** | **44.43** | **1.208** | **103.06** | **69.57% (16/23)** | **100.00%** | **0.09569** (-34.6%) | **0.05364** (-34.6%) | 402.1 |
| `trellis12_1p0_asym_sp025` | 48.36 | 1.315 | 107.00 | 69.57% (16/23) | 100.00% | 0.13124 | 0.06589 | 399.5 |

**Headline Findings:**
1. **`trellis12_1p5_sym` (62.81 MB) beats `e8_2p0_sym` (78.82 MB)** on both Agreement (`86.96%` vs `82.61%`) and Mean KL (`0.05121` vs `0.05429`) while being **20.3% smaller**.
2. **`trellis12_1p0_asym` (44.43 MB, 1.208 bpw) beats `e8_1p5_sym` (60.44 MB, 1.644 bpw)** on Mean KL (`0.09569` vs `0.11077`) and Brier (`0.05364` vs `0.05443`) while being **26.5% smaller** (26.5× compression over FP32 bulk!).
3. **Asymmetric OBQ** (Zero-SGD, zero runtime overhead) lowers `1.5bit` Mean KL by an additional `-4.6%` (`0.05121 → 0.04883`), though on small eval sets (`n=23`) borderline argmax flips can swing `agreement_pct` by `±4.3%`.
4. **0.25% Sparse Outlier CSR lane (`+0.107 bpw`)** should remain **opt-in** (`sparse_nnz=0` default): it slightly improved FWHT-smoothed ModernBERT at `1.5bit` (`KL 0.04883 → 0.04674`) but **hurt** at `1.0bit` (`0.09569 → 0.13124`). Reserve it for LLM architectures with verified Super Weight spikes (e.g., `down_proj`).

---

## 3. Exact Binary & Mathematical Specification

### 3.1 Output-Axis Tiled Layout (`codes`)

For a weight matrix $W \in \mathbb{R}^{N \times K}$ with tile height `tile_n` (default `256`), window width `L`, step bits `k_bits` (`state_bits = L - k_bits`), and vector dimension `V = 2`:

```text
n_full          = N / tile_n
rem             = N % tile_n
tile_steps(r)   = (r + 1) / 2
tile_bytes(r)   = ((L - k_bits) + tile_steps(r) * k_bits + 7) / 8

tb_full         = tile_bytes(tile_n)
tb_last         = (rem > 0) ? tile_bytes(rem) : 0
full_region     = n_full * K * tb_full
total_bytes     = full_region + K * tb_last + 4   // +4 trailing zero pad bytes
```

For tile `p` and input column `k ∈ [0, K)`:
- Full tile (`p < n_full`): `offset = (p * K + k) * tb_full`
- Tail tile (`p == n_full, rem > 0`): `offset = full_region + k * tb_last`

**Exact `tile_bytes(256)` at `L=12` (128 steps per full tile):**

| Mode | `k_bits` | `state_bits` | Bits / Tile-Col | `tile_bytes(256)` | Code bpw (full tile) |
|---|---:|---:|---:|---:|---:|
| `trellis_1p0` | 2 | 10 | 266 | **34 B** | 1.063 bpw |
| `trellis_1p5` | 3 | 9 | 393 | **50 B** | 1.563 bpw |
| `trellis_2p0` | 4 | 8 | 520 | **65 B** | 2.031 bpw |
| `trellis_2p5` | 5 | 7 | 647 | **81 B** | 2.531 bpw |
| `trellis_3p0` | 6 | 6 | 774 | **97 B** | 3.031 bpw |

*(For `group_size=64` with `uint8_row` scales, add `~0.141 bpw` for `K >= 1024`; with `group_size=128`, add `~0.078 bpw`.)*

### 3.2 LSB-First Bitstream & 4-Op Branchless Window Extraction

Each `(tile, k)` byte slice packs:
- Bits `[0, state_bits)`: initial state $s_0$
- Bits `[state_bits + t * k_bits, state_bits + (t + 1) * k_bits)`: emitted symbol $b_t$ for $t = 0, \dots, \text{tile\_steps} - 1$

By induction on the bitshift transition $w_t = s_t \mid (b_t \ll \text{state\_bits}),\; s_{t+1} = w_t \gg k_{\text{bits}}$, extracting the $L$-bit codebook index $w_t$ at step $t$ requires zero branching and zero state tracking:

```c
// Requires 4 trailing zero bytes past the end of `codes` buffer (little-endian).
uint32_t bit_pos = (uint32_t)t * (uint32_t)k_bits;
uint32_t word;
memcpy(&word, tile_col_ptr + (bit_pos >> 3), sizeof(uint32_t));
uint32_t w = (word >> (bit_pos & 7u)) & ((1u << L) - 1u);
```

### 3.3 Exact 0-Byte Procedural Codebook (`ih4` Default & `gauss_inv` Option)

**Hash function (overflow-free, bit-identical across C99 / C++20 / CUDA / Metal / WGSL / WASM / Python):**
```c
static inline uint32_t trellis_hash32(uint32_t x, uint32_t seed) {
    uint32_t h = (x ^ (seed * 0x9E3779B9u)) * 0x9E3779B1u + 0x85EBCA6Bu;
    h = (h ^ (h >> 16)) * 0x7FEB352Du;
    h = (h ^ (h >> 15)) * 0x846CA68Bu;
    return h ^ (h >> 16);
}
```

**Mode `"ih4"` (default, 0-byte inline ALU — exact unit variance $\text{Var}=1.0$):**
```c
static inline void trellis_decode_ih4(uint32_t w, uint32_t seed, float* u0, float* u1) {
    uint32_t h = trellis_hash32(w, seed);
    int s0 = (int)((h >>  0) & 0xFu) + (int)((h >>  4) & 0xFu)
           + (int)((h >>  8) & 0xFu) + (int)((h >> 12) & 0xFu);
    int s1 = (int)((h >> 16) & 0xFu) + (int)((h >> 20) & 0xFu)
           + (int)((h >> 24) & 0xFu) + (int)((h >> 28) & 0xFu);
    const float SCALE = 0.10846522890932808f; // 1.0f / sqrtf(85.0f)
    *u0 = ((float)s0 - 30.0f) * SCALE;
    *u1 = ((float)s1 - 30.0f) * SCALE;
}
```

**Mode `"gauss_inv"` (optional):** Two independent hashes (`seed` and `seed ^ 0xA5A55A5Au`), mapped to `u = (double(h) + 0.5) / 4294967296.0`, transformed via Peter J. Acklam rational approximation of $\Phi^{-1}(u)$ and cast to `float32`.

**Optional L1 / Shared-Memory LUT:** For `L=12`, the materialized `[4096, 2]` table occupies **32 KB (FP32)** or **16 KB (FP16)**; for `L=10`, **8 KB (FP32)** or **4 KB (FP16)**.

### 3.4 Scale Layout (`f16` and `uint8_row`)

Matches `kiri_runtime.layers.seed_vq` bit-for-bit:
- `n_groups = (K + group_size - 1) / group_size`, group index for input column `k` is `g = k / group_size`.
- **`scale_mode = 0` (`"f16"`)**: `scales[N, n_groups]` (`f16`). Effective scale is `f16_to_f32(scales[r, g])`.
- **`scale_mode = 1` (`"uint8_row"`)**: `scales[N, n_groups]` (`u8`) + `scale_row[N]` (`f16`). Effective scale is:
  ```c
  f16_to_f32(f32_to_f16_rne(f16_to_f32(scale_row[r]) * (float)scales[r, g] * (1.0f / 255.0f)))
  ```

### 3.5 FWHT Compatibility & Optional Extensions

1. **FWHT (`fwht_signs`, `pre_rotated`)**: Identical contract to `e8_linear`. When `fwht_signs` is present and `pre_rotated == false`, apply block sign-FWHT (`fwht_block_size`) to input `x` before the matmul. Sibling linears share one hoisted `shared_fwht` activation buffer.
2. **Optional CSR Sparse Outlier Lane (`sparse_nnz > 0`)**:
   - Subtracts FP16-rounded global top-$k$ Hessian-weighted entries **before** FWHT during encoding.
   - Tensors: `sp_row_ptr` (`i32`, `[N + 1]`), `sp_col_idx` (`u16`, `[nnz]`), `sp_vals` (`f16`, `[nnz]`).
   - Output adds $y_r \mathrel{+}= \sum_{p=\text{rp}[r]}^{\text{rp}[r+1]-1} \text{sp\_vals}[p] \cdot x_{\text{sp\_col\_idx}[p]}$ (in unrotated input space, or skip when absent).
   - **Implementation note for `kiri-runtime`:** `kiri_graph_ir.hpp` currently supports `{f32, f16, bf16, i8, u8, i32, i64}`; add `KIRI_DTYPE_U16` in `dtype_nbytes` / `parse_dtype` (or allow raw `u8` view of length `2 * nnz`).
3. **LRQ / CALDERA Composability**: Optional `lrq_u`, `lrq_v` (and optional `lrq_u_scales`, `lrq_v_scales`) follow the exact `e8_linear` low-rank residual contract: $y \mathrel{+}= \text{lrq\_u}(\text{lrq\_v}(x))$.
4. **Asymmetric OBQ**: Purely offline encoding transform (`W_star = W + W @ ((C - G_hat) @ G_hat_reg^{-1})`) — **zero runtime schema or kernel change**.

---

## 4. Graph IR v2 Op Schema (`trellis_linear`)

Follows `kiri-runtime/core/kiri_graph_executor.cpp` conventions (`e8_linear` sibling):

```json
{
  "op": "trellis_linear",
  "inputs": ["x"],
  "outputs": ["y"],
  "weights": {
    "codes":        "layer0.attn.wqkv.codes",
    "scales":       "layer0.attn.wqkv.scales",
    "scale_row":    "layer0.attn.wqkv.scale_row",
    "fwht_signs":   "layer0.attn.wqkv.fwht_signs",
    "bias":         "layer0.attn.wqkv.bias",
    "lrq_u":        "optional",
    "lrq_v":        "optional",
    "sp_row_ptr":   "optional (i32, [N+1])",
    "sp_col_idx":   "optional (u16, [nnz])",
    "sp_vals":      "optional (f16, [nnz])"
  },
  "attrs": {
    "L": 12,
    "V": 2,
    "k_bits": 3,
    "tile_n": 256,
    "group_size": 64,
    "codebook_mode": "ih4",
    "trellis_seed": 1414677836,
    "fwht_block_size": 128,
    "pre_rotated": false
  }
}
```

**Validation invariants:**
- `codes.dtype == u8` and `codes.numel() == (n_full * tb_full + tb_last) * K + 4`
- `L in {10, 11, 12, 14}`, `V == 2`, `2 <= k_bits <= 6`, `k_bits < L`
- `scales` is `f16` `[N, n_groups]`, or `u8` `[N, n_groups]` with `scale_row` (`f16`, `[N]`)
- `sp_row_ptr`, `sp_col_idx`, `sp_vals` must all be present together or all absent.

---

## 5. Phase 3 `kiri-runtime` Implementation Blueprint

Why the output-axis layout is **faster and simpler** to implement across all 5 backends than E8:
- **Coalesced 1D tile-column stream:** For each tile `p` (`256` output rows) and input column `k`, the packed slice is only **34–97 contiguous bytes** (1–2 cache lines).
- **Zero cross-thread reduction:** A GPU workgroup of 128 threads owns one `tile_n = 256` tile. Thread `t ∈ [0, 128)` owns the fixed output pair `(r0 + 2t, r0 + 2t + 1)` across the entire `K` loop, broadcasts scalar `x[k]`, extracts its single `L`-bit window with 4 ops, decodes `(u0, u1)` via inline `ih4` ALU (or 16 KB shared-mem LUT), multiplies by register-resident group scales, and accumulates directly into `(acc0, acc1)`.

| Target | Files to Add / Update | Decode Strategy |
|---|---|---|
| Shared Header | `core/kiri_trellis_decode.hpp` (new) | Exact `trellis_hash32`, `trellis_decode_ih4`, `trellis_extract_window` |
| Graph IR / Exec | `core/kiri_graph_ir.hpp`, `core/kiri_graph_executor.cpp` | Add `KIRI_DTYPE_U16` + `OpKind::TrellisLinear` validation/dispatch |
| CPU (NEON/AVX2) | `core/kiri_cpu_kernels.cpp` | Process 1 tile × `k` outer loop; cache `acc[256]` in registers/L1 |
| Apple Metal | `core/metal/kiri_metal_kernels.metal`, `kiri_metal_executor.mm` | 128-thread threadgroup/tile, `ih4` inline or 16 KB threadgroup LUT |
| CUDA | `core/cuda/kiri_cuda_kernels.cu`, `kiri_cuda_executor.cu` | 128-thread block/tile, `ih4` inline or 16 KB `__shared__` LUT |
| WASM SIMD128 | `core/kiri_wasm_simd.hpp`, `kiri_cpu_kernels.cpp` | 4-lane SIMD window extraction + inline `ih4` ALU |
| Browser WebGPU | `bindings/web/src/kernels.wgsl`, `webgpu_runtime.mjs` | `@workgroup_size(128)`, `ih4` inline ALU (zero LUT bind group) |

---

## 6. Deterministic Golden Test Vectors (Phase 3 Cross-Platform Parity)

Generated directly by the Phase 1 C++20 reference decoder (`L=12, V=2, k_bits=3, codebook="ih4", seed=0x5452454C`):

- **`ih4` LUT (`[4096, 2]`, float32 little-endian) SHA-256:**  
  `6cf6615a41b49d201024bcddd396b40dabea9a4c0be0b257a444f4ae82ccd626`
- **Sample `ih4` entries `[w, u0, u1]`:**
  - `w=0`: `[0.216930, 0.216930]`
  - `w=1`: `[0.433861, 0.108465]`
  - `w=17`: `[0.216930, 0.433861]`
  - `w=255`: `[-0.216930, -0.867722]`
  - `w=1024`: `[0.108465, -1.084652]`
  - `w=4095`: `[-0.867722, -1.301583]`
- **Packed bitstream decode parity test (`N=4, K=8, tile_n=4, group_size=4, scale_quant="uint8_row", use_fwht=False`):**
  - `codes` (hex, 20 bytes incl. 4 zero tail bytes): `0234fc55686bbb52a02f6061d05f962600000000`
  - `scales` (`uint8 [4, 2]`): `[[239, 255], [176, 255], [235, 255], [255, 250]]`
  - `scale_row` (`fp16` raw bits): `[15151, 15927, 15175, 15013]` (`[0.897949, 1.553711, 0.909668, 0.830566]`)
  - Expected decoded row 0: `[-0.821751, 0.091306, 0.913057, 1.278280, 0.097396, -0.097396, -1.753133, 0.097396]`
  - Expected decoded row 3: `[-0.540525, 1.801751, -0.360350, -0.270263, 0.706719, 1.236758, -0.795059, -0.706719]`
  - Acceptance threshold across all 5 backends: `max_abs_err < 1e-5` (FP32) / `< 1e-3` (FP16).
