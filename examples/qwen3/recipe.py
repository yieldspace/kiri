#!/usr/bin/env python3
"""Optimize Qwen/Qwen3-0.6B (596M params, EN/JA/Code + Thinking Mode) for Browser WebGPU & Edge.

Uses KIRI's canonical 12-stage optimization pipeline (`01 -> 12`) + shared tied 4-bit/8-bit
`embed_tokens` / `lm_head` quantization (151,936 vocab stored ONCE in `model.safetensors`!):

  - `hero` (~215 MB phys / ~180 MB LZMA, 5.5x-6.6x vs FP16, 100% WebGPU-native):
      Boundary L0-2 & L25-27 protected (`Attn w4+LRQ16`, `MLP e8_2p0+LRQ24`),
      Middle L3-24 (`Attn/MLP e8_2p0+LRQ16`), tied 4-bit `embed_tokens`+`lm_head` (~82 MB),
      2-iter LRQ + packed recalib + 200-step Scale/LN-only Polish on EN+JA+Code+Thinking.
  - `compact` (~185 MB phys / ~155 MB LZMA):
      Middle MLP `e8_1p5+LRQ12`, Boundary `e8_2p0+LRQ24`, tied 4-bit `embed_tokens`+`lm_head` (~82 MB).

Run:
    python3 examples/optimize_qwen3.py --profile hero --out outputs/qwen3_0.6b \
        --export-bundle outputs/qwen3_0.6b_bundle --graph-opt O3 --target auto --runtime-device auto --verify-bundle --bench-bundle
    kiri run examples/optimize_qwen3.py --profile hero --export-bundle outputs/qwen3_0.6b_bundle --verify-bundle --bench-bundle
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence

import torch
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import kiri
from kiri.optimizer import Optimizer, Profile, Rule
from examples.qwen3 import (
    Qwen3ForCausalLM,
    extract_qwen3_sites,
    generate_qwen3_greedy,
    load_qwen3,
    quantize_qwen3_tied_head,
)


MODEL_DIR = Path(os.environ.get("KIRI_QWEN3_DIR", str(_REPO / "models" / "Qwen3-0.6B")))
_BOUNDARY_LAYERS = (0, 1, 2, 25, 26, 27)


def _qwen3_rules(
    *,
    mid_mlp: str = "e8_2p0",
    mid_mlp_lrq: int = 16,
    boundary_mlp: str = "e8_2p0",
    boundary_mlp_lrq: int = 24,
    mid_attn: str = "e8_2p0",
    mid_attn_lrq: int = 16,
    boundary_attn: str = "w4",
    boundary_attn_lrq: int = 16,
) -> Dict[str, Rule]:
    rules: Dict[str, Rule] = {
        "model.layers.*.mlp.*": Rule(mode=mid_mlp, lrq_rank=mid_mlp_lrq, weight=1.0),
        "model.layers.*.self_attn.*": Rule(mode=mid_attn, lrq_rank=mid_attn_lrq, weight=1.5),
    }
    for i in _BOUNDARY_LAYERS:
        rules[f"model.layers.{i}.mlp.*"] = Rule(mode=boundary_mlp, lrq_rank=boundary_mlp_lrq, weight=2.0)
        rules[f"model.layers.{i}.self_attn.*"] = Rule(mode=boundary_attn, lrq_rank=boundary_attn_lrq, weight=2.5)
    return rules


hero = (
    Profile.release()
    .override(
        description=(
            "Qwen3-0.6B Browser WebGPU Hero (~315 MB phys with tied W4 head, near-FP16 EN/JA/Code/Think quality): "
            "All 28 layers W4 (g=128, boundary L0-2/25-27 +LRQ16), tied 4-bit embed/lm_head (~80 MB), Scale/LN Polish."
        ),
        contrast_beta=0.0,
        protect=["model.embed_tokens", "lm_head"],
        rules=_qwen3_rules(
            mid_mlp="w4",
            mid_mlp_lrq=0,
            boundary_mlp="w4",
            boundary_mlp_lrq=16,
            mid_attn="w4",
            mid_attn_lrq=0,
            boundary_attn="w4",
            boundary_attn_lrq=16,
        ),
    )
    .stage(
        "quantization",
        ffn="w4",
        attn="w4",
        group_size=128,
        fwht_block_size=128,
        lrq_rank=0,
        lrq_alt_iters=2,
        scale_refit_sweeps=2,
        ecvq_lambda=0.0,
        recalibrate_packed=True,
    )
    .stage("frozen_code_polish", steps=100, lr=1.0e-4, calib_count=64, eval_every=50, lrq_learn_weights=False)
)

ultra = (
    Profile.release()
    .override(
        description=(
            "Qwen3-0.6B Ultra-Small (~215 MB phys with tied W4 head): "
            "Boundary L0-2/25-27 W4(Attn)+E8_2.0+LRQ24(MLP), Mid E8_2.0+LRQ16, 2-iter LRQ + Scale/LN Polish."
        ),
        contrast_beta=0.0,
        protect=["model.embed_tokens", "lm_head"],
        rules=_qwen3_rules(),
    )
    .stage(
        "quantization",
        ffn="e8_2p0",
        attn="e8_2p0",
        group_size=128,
        fwht_block_size=128,
        lrq_rank=16,
        lrq_alt_iters=2,
        scale_refit_sweeps=2,
        ecvq_lambda=0.0,
        recalibrate_packed=True,
    )
    .stage("frozen_code_polish", steps=200, lr=1.5e-4, calib_count=64, eval_every=50, lrq_learn_weights=False)
)

compact = (
    ultra
    .override(
        description=(
            "Qwen3-0.6B Ultra-Compact (~185 MB phys / ~155 MB LZMA with tied W4 head): "
            "Boundary E8_2.0+LRQ24, Mid MLP E8_1.5+LRQ12, Mid Attn E8_2.0+LRQ12, 2-iter LRQ + Scale/LN Polish."
        ),
        rules_replace=_qwen3_rules(
            mid_mlp="e8_1p5",
            mid_mlp_lrq=12,
            boundary_mlp="e8_2p0",
            boundary_mlp_lrq=24,
            mid_attn="e8_2p0",
            mid_attn_lrq=12,
            boundary_attn="e8_2p0",
            boundary_attn_lrq=16,
        ),
    )
    .stage(
        "quantization",
        ffn="e8_1p5",
        attn="e8_2p0",
        group_size=128,
        fwht_block_size=128,
        lrq_rank=12,
        lrq_alt_iters=2,
        scale_refit_sweeps=2,
        ecvq_lambda=0.02,
        recalibrate_packed=True,
    )
    .stage("frozen_code_polish", steps=250, lr=1.5e-4, calib_count=64, eval_every=50, lrq_learn_weights=False)
)


# ---------------------------------------------------------------------------
# Diverse EN + JA + Code + Reasoning Calibration & Strictly Disjoint Eval
# ---------------------------------------------------------------------------

_CALIB_TEXTS: List[str] = [
    # English technical / systems / science
    "<|im_start|>user\nExplain how a static memory arena achieves zero runtime heap allocations in a neural network inference engine.<|im_end|>\n<|im_start|>assistant\n<think>\nThe user asks about static memory arenas in inference engines. Key points: liveness analysis, interval graph coloring, single contiguous allocation at load time, pointer offsets per tensor.\n</think>\nA static memory arena analyzes tensor lifetimes ahead of time and assigns non-overlapping memory offsets inside one preallocated buffer. Because every intermediate activation reuses existing slots, the runtime executes forward passes with zero malloc or garbage-collection overhead.<|im_end|>",
    "<|im_start|>user\nWhat is the difference between WebGPU and WebAssembly SIMD128 for in-browser AI inference?<|im_end|>\n<|im_start|>assistant\n<think>\nCompare WebGPU (massively parallel GPU compute shaders, high memory bandwidth for matmul) vs WASM SIMD128 (portable CPU 128-bit vector execution, low launch latency for tiny steps).\n</think>\nWebGPU runs parallel compute shaders directly on the GPU, making it ideal for large matrix multiplications and encoder workloads. WebAssembly SIMD128 runs portably on CPU cores with near-zero launch latency, making it a strong fallback and great for lightweight token-by-token decoding.<|im_end|>",
    "<|im_start|>user\nWrite a concise Rust function that computes the dot product of two f32 slices.<|im_end|>\n<|im_start|>assistant\n<think>\nSimple idiomatic Rust iterator zip + map + sum.\n</think>\n```rust\npub fn dot(a: &[f32], b: &[f32]) -> f32 {\n    assert_eq!(a.len(), b.len());\n    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()\n}\n```<|im_end|>",
    "<|im_start|>user\nCompare 9.11 and 9.9. Which number is larger?<|im_end|>\n<|im_start|>assistant\n<think>\n9.9 equals 9.90. Comparing tenths: 9 > 1, so 9.9 > 9.11.\n</think>\n9.9 is larger than 9.11, because 9.9 is equivalent to 9.90 and 0.90 > 0.11.<|im_end|>",
    "<|im_start|>user\nExplain rotary positional embeddings (RoPE) intuitively.<|im_end|>\n<|im_start|>assistant\n<think>\nRoPE rotates pairs of dimensions in Q and K by an angle proportional to token position m, so the dot product depends only on relative offset m - n.\n</think>\nRoPE rotates each pair of query and key dimensions by an angle proportional to the token's position. Because rotation preserves norms and angles subtract in dot products, attention scores naturally depend on relative token distance.<|im_end|>",
    "<|im_start|>user\nWrite a Python generator that yields Fibonacci numbers indefinitely.<|im_end|>\n<|im_start|>assistant\n```python\ndef fib():\n    a, b = 0, 1\n    while True:\n        yield a\n        a, b = b, a + b\n```<|im_end|>",
    "<|im_start|>user\nWhy does Grouped Query Attention (GQA) speed up autoregressive LLM decoding?<|im_end|>\n<|im_start|>assistant\n<think>\nDecode is memory-bandwidth bound by reading the KV cache. GQA shares K and V heads across groups of Q heads, cutting KV cache size and memory traffic proportionally.\n</think>\nAutoregressive decoding is memory-bandwidth bound by loading past keys and values every step. Grouped Query Attention shares each KV head across multiple query heads, shrinking the KV cache footprint and dramatically increasing tokens per second.<|im_end|>",
    "<|im_start|>user\nSolve for x: 3x + 7 = 22.<|im_end|>\n<|im_start|>assistant\n<think>\nSubtract 7 from both sides: 3x = 15. Divide by 3: x = 5.\n</think>\nx = 5.<|im_end|>",
    # Japanese & Bilingual JA/EN
    "<|im_start|>user\nブラウザ上でローカルAIを動かすメリットを3つ挙げてください。<|im_end|>\n<|im_start|>assistant\n<think>\nプライバシー保護、サーバーコスト不要・オフライン動作、低レイテンシの3点が分かりやすい。\n</think>\n1. **プライバシー保護**: データが外部サーバーへ一切送信されません。\n2. **オフライン動作とゼロ運用コスト**: 一度キャッシュすれば機内モードでも動き、GPUサーバー費がかかりません。\n3. **低レイテンシ**: ネットワーク往復なしで即座に応答が返ります。<|im_end|>",
    "<|im_start|>user\nPythonとRustを組み合わせて高速な推論ライブラリを作る際の設計ポイントを教えてください。<|im_end|>\n<|im_start|>assistant\n<think>\nC ABI境界を薄くし、ゼロコピーでバッファを受け渡し、PythonからはNumPy配列をそのまま渡せる設計が良い。\n</think>\nコア推論エンジンを薄い C ABI で公開し、メモリ確保を事前計画（Static Arena）にまとめると、Python（ctypes/NumPy）からも Rust からもゼロコピーかつ最小のオーバーヘッドで呼び出せます。<|im_end|>",
    "<|im_start|>user\n日本語と英語を混ぜて、エッジAIの未来について短いコメントを書いてください。<|im_end|>\n<|im_start|>assistant\nEdge AI is rapidly shifting from cloud APIs to on-device runtimes. スマートフォンやブラウザの WebGPU 上で、リアルタイム音声認識やローカル LLM が当たり前のように動く時代がすぐそこまで来ています。<|im_end|>",
    "<|im_start|>user\n東京から大阪まで新幹線でどれくらいかかりますか？<|im_end|>\n<|im_start|>assistant\n東海道新幹線の「のぞみ」を利用すると、東京駅から新大阪駅まで約2時間30分です。<|im_end|>",
    # Reasoning, algorithms, general knowledge, SQL, C++
    "<|im_start|>user\nIf a train travels at 80 km/h for 2 hours and 15 minutes, how far does it go?<|im_end|>\n<|im_start|>assistant\n<think>\n2 hours 15 minutes = 2.25 hours. Distance = 80 * 2.25 = 180 km.\n</think>\nThe train travels 180 kilometers.<|im_end|>",
    "<|im_start|>user\nWrite a SQL query to find the top 5 customers by total order amount in 2026.<|im_end|>\n<|im_start|>assistant\n```sql\nSELECT customer_id, SUM(amount) AS total_spent\nFROM orders\nWHERE order_date >= '2026-01-01' AND order_date < '2027-01-01'\nGROUP BY customer_id\nORDER BY total_spent DESC\nLIMIT 5;\n```<|im_end|>",
    "<|im_start|>user\nExplain the time and space complexity of merge sort.<|im_end|>\n<|im_start|>assistant\nMerge sort runs in O(n log n) time in the best, average, and worst cases because it recursively halves the array and merges in linear time. Its space complexity is O(n) for the auxiliary merge buffer.<|im_end|>",
    "<|im_start|>user\nWrite a C++20 function that clamps every element of a std::span<float> to [-1, 1].<|im_end|>\n<|im_start|>assistant\n```cpp\n#include <algorithm>\n#include <span>\n\nvoid clamp_unit(std::span<float> xs) {\n    for (float& v : xs) v = std::clamp(v, -1.0f, 1.0f);\n}\n```<|im_end|>",
    "<|im_start|>user\nWhat causes the seasons on Earth?<|im_end|>\n<|im_start|>assistant\nEarth's seasons are caused by the roughly 23.5-degree axial tilt of its rotational axis relative to its orbital plane around the Sun, changing solar elevation and day length across the year.<|im_end|>",
    "<|im_start|>user\n量子化（Quantization）がLLMのメモリ使用量と推論速度を改善する理由を簡潔に説明してください。<|im_end|>\n<|im_start|>assistant\n重みを FP16（16bit）から 2〜4bit へ圧縮することでモデル容量とメモリ帯域消費を 4〜8 分の 1 に削減できます。LLM のトークン生成はメモリ帯域律速のため、読み出し量が減るほどそのまま高速化に直結します。<|im_end|>",
    "<|im_start|>user\nSummarize the HTTP status codes 200, 301, 404, and 500.<|im_end|>\n<|im_start|>assistant\n- **200 OK**: Request succeeded.\n- **301 Moved Permanently**: Resource moved to a new URL.\n- **404 Not Found**: Requested resource does not exist.\n- **500 Internal Server Error**: Unexpected server-side failure.<|im_end|>",
    "<|im_start|>user\nWrite a quick JavaScript snippet using the WebGPU API to request an adapter and device.<|im_end|>\n<|im_start|>assistant\n```js\nconst adapter = await navigator.gpu?.requestAdapter();\nconst device = await adapter?.requestDevice();\n```<|im_end|>",
    "<|im_start|>user\nA bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?<|im_end|>\n<|im_start|>assistant\n<think>\nLet ball = x, bat = x + 1.00. Total: 2x + 1.00 = 1.10 => 2x = 0.10 => x = 0.05.\n</think>\nThe ball costs $0.05 (5 cents), and the bat costs $1.05.<|im_end|>",
    "<|im_start|>user\n「猫に小判」の意味と英語での近い表現を教えてください。<|im_end|>\n<|im_start|>assistant\n「猫に小判」は、価値のわからない人に貴重なものを与えても無駄であるという意味です。英語では \"casting pearls before swine\" が近い表現です。<|im_end|>",
    "<|im_start|>user\nExplain the difference between TCP and UDP.<|im_end|>\n<|im_start|>assistant\nTCP is connection-oriented and guarantees ordered, reliable delivery via acknowledgments and retransmissions. UDP is connectionless and lightweight, offering lower latency without delivery guarantees, ideal for real-time audio/video.<|im_end|>",
    "<|im_start|>user\nConvert 25 degrees Celsius to Fahrenheit.<|im_end|>\n<|im_start|>assistant\n<think>\nF = C * 9/5 + 32 = 25 * 1.8 + 32 = 45 + 32 = 77.\n</think>\n25°C is 77°F.<|im_end|>",
]

_EVAL_TEXTS: List[str] = [
    "<|im_start|>user\nWhy is binary search O(log n) while linear search is O(n)?<|im_end|>\n<|im_start|>assistant\nBinary search eliminates half of the remaining sorted elements on every comparison, so at most log2(n) steps are needed, whereas linear search inspects elements one by one.<|im_end|>",
    "<|im_start|>user\nWrite a short Python function to check if a string is a palindrome.<|im_end|>\n<|im_start|>assistant\n```python\ndef is_palindrome(s: str) -> bool:\n    clean = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return clean == clean[::-1]\n```<|im_end|>",
    "<|im_start|>user\n日本の四季を英語と日本語で紹介してください。<|im_end|>\n<|im_start|>assistant\n日本には春（Spring）・夏（Summer）・秋（Autumn）・冬（Winter）の四季があり、桜や紅葉など季節ごとに異なる自然と文化を楽しめます。<|im_end|>",
    "<|im_start|>user\nIf 5 machines take 5 minutes to make 5 widgets, how long would 100 machines take to make 100 widgets?<|im_end|>\n<|im_start|>assistant\n<think>\nEach machine makes 1 widget in 5 minutes. So 100 machines working in parallel make 100 widgets in 5 minutes.\n</think>\n5 minutes.<|im_end|>",
]

_STATE: Dict[str, Any] = {}


def _get_tokenizer():
    if "tok" not in _STATE:
        from tokenizers import Tokenizer

        _STATE["tok"] = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    return _STATE["tok"]


def _encode_texts(texts: Sequence[str], max_len: int = 160) -> List[torch.Tensor]:
    tok = _get_tokenizer()
    out: List[torch.Tensor] = []
    for t in texts:
        ids = tok.encode(t).ids[:max_len]
        if len(ids) >= 8:
            out.append(torch.tensor([ids], dtype=torch.long))
    return out


def load_calib(_teacher: Qwen3ForCausalLM) -> List[torch.Tensor]:
    return _encode_texts(_CALIB_TEXTS, max_len=192)


def load_polish_calib(_teacher: Qwen3ForCausalLM, _dev: torch.device, max_count: int = 64) -> List[torch.Tensor]:
    batches = _encode_texts(_CALIB_TEXTS, max_len=192)
    return batches[:max_count] if max_count else batches


def load_qwen3_model(device: torch.device) -> Qwen3ForCausalLM:
    dt = torch.float16 if device.type == "cuda" else torch.float32
    return load_qwen3(MODEL_DIR, device=device, dtype=dt)


def qwen3_forward(m: Qwen3ForCausalLM, batch: torch.Tensor) -> torch.Tensor:
    dev = next(m.parameters()).device
    return m(batch.to(dev))


def qwen3_loss(s_logits: torch.Tensor, t_logits: torch.Tensor, _batch: torch.Tensor) -> torch.Tensor:
    # Top-k / full-vocab KL distillation in FP32
    s_lp = F.log_softmax(s_logits.float(), dim=-1)
    t_p = F.softmax(t_logits.detach().float(), dim=-1)
    return F.kl_div(s_lp, t_p, reduction="batchmean") / max(1, s_logits.shape[1])


@torch.no_grad()
def eval_qwen3(model: Qwen3ForCausalLM, device: torch.device) -> Dict[str, Any]:
    model.eval()
    eval_batches = _encode_texts(_EVAL_TEXTS, max_len=192)
    tot_nll, tot_toks = 0.0, 0
    for b in eval_batches:
        ids = b.to(device)
        logits = model(ids).float()
        shift_l = logits[:, :-1, :].contiguous()
        shift_y = ids[:, 1:].contiguous()
        loss = F.cross_entropy(shift_l.view(-1, shift_l.shape[-1]), shift_y.view(-1), reduction="sum")
        tot_nll += float(loss.item())
        tot_toks += int(shift_y.numel())
    ppl = math.exp(min(20.0, tot_nll / max(1, tot_toks)))

    # Quick live generation sanity check (EN + JA)
    tok = _get_tokenizer()
    prompt_en = "<|im_start|>user\nWhich is larger: 9.11 or 9.9? Answer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    t0 = time.perf_counter()
    gen_ids = generate_qwen3_greedy(model, tok.encode(prompt_en).ids, max_new_tokens=32)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_s = max(time.perf_counter() - t0, 1e-6)
    gen_txt = tok.decode(gen_ids, skip_special_tokens=True).replace("\n", " ")[:100]
    print(f"    [sample EN] ({len(gen_ids)/dt_s:.1f} tok/s) {gen_txt!r}", flush=True)
    return {
        "eval_ppl": round(ppl, 3),
        "tok_per_sec": round(len(gen_ids) / dt_s, 1),
        "sample_en": gen_txt,
    }


_QWEN_CFG: Dict[str, Any] = {"head_bits": 4, "max_seq_len": 512}


def _post_optimize_qwen3(model: Qwen3ForCausalLM, _prof: Profile, _dev: torch.device) -> Qwen3ForCausalLM:
    head_bits = int(_QWEN_CFG["head_bits"])
    print(f"\n[qwen3] Quantizing tied embed_tokens + lm_head to shared W{head_bits}...", flush=True)
    head_info = quantize_qwen3_tied_head(model, bits=head_bits, group_size=128)
    print(f"  [tied head] {head_info}", flush=True)
    return model


def _export_qwen3(model: Qwen3ForCausalLM, out_dir: str | Path, *, activation_dtype: str = "f32") -> Dict[str, Any]:
    from examples.qwen3.export import export_qwen3_bundle

    tok_path = MODEL_DIR / "tokenizer.json"
    return export_qwen3_bundle(
        model,
        out_dir,
        max_seq_len=int(_QWEN_CFG["max_seq_len"]),
        activation_dtype=activation_dtype,
        tokenizer_json_path=tok_path if tok_path.is_file() else None,
        preferred_backend="webgpu",
    )


def _verify_qwen3(model: Qwen3ForCausalLM, out_dir: str | Path, *, device: str = "auto") -> Dict[str, Any]:
    from examples.qwen3.export import verify_qwen3_bundle

    return verify_qwen3_bundle(model, out_dir, max_new_tokens=8, device=device)


opt = Optimizer(
    name="qwen3-0.6b",
    model=load_qwen3_model,
    calib=load_calib,
    polish_calib=load_polish_calib,
    forward=qwen3_forward,
    loss=qwen3_loss,
    eval=eval_qwen3,
    sites=lambda m: extract_qwen3_sites(m, min_neuron_ratio=0.25, min_subspace_ratio=1.0),
    profiles={"hero": hero, "ultra": ultra, "compact": compact},
    default_profile="hero",
    official_refs={"fp32_mb": 2384.0, "fp16_mb": 1192.0},
    post_optimize=_post_optimize_qwen3,
    export_bundle=_export_qwen3,
    verify_bundle=_verify_qwen3,
    bundle_bench_kwargs={"generate": 16, "prompt": "151644,872,198,9707,151645,198,151644,77091,198"},
)


def main(argv: Sequence[str] | None = None) -> Any:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--head-bits", type=int, default=4, choices=[4, 8], help="Tied embed_tokens/lm_head bits (4 or 8)")
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--polish-steps", type=int, default=None)
    q_args, remaining = ap.parse_known_args(list(argv) if argv is not None else None)

    _QWEN_CFG["head_bits"] = int(q_args.head_bits)
    _QWEN_CFG["max_seq_len"] = int(q_args.max_seq_len)
    if q_args.polish_steps is not None:
        remaining = ["--set", f"frozen_code_polish.steps={q_args.polish_steps}", *remaining]

    return kiri.run(opt, argv=remaining)



# ---------------------------------------------------------------------------
# Unified `kiri build` Recipe Registration
# ---------------------------------------------------------------------------

from kiri.kit import ModelAdapter, register_adapter


def _is_kiri_ckpt(path: Path) -> bool:
    return path.is_dir() and (path / "kiri_structure.json").is_file()


@register_adapter
class Qwen3Recipe(ModelAdapter):
    name = "qwen3"
    description = "Qwen3ForCausalLM single-function prefill + KV-cache decode_step"
    default_function = "decode_step"

    def optimizer(self):
        return opt

    def load(self, ckpt, **kwargs):
        from examples.qwen3.model import load_qwen3

        p = Path(ckpt).expanduser()
        if _is_kiri_ckpt(p):
            return kiri.load(p, device="cpu")
        return load_qwen3(p, device="cpu", dtype=torch.float32)

    def export(self, model, out_dir, *, activation_dtype: str = "f32", **kwargs):
        from examples.qwen3.export import export_qwen3_bundle

        return export_qwen3_bundle(model, out_dir, activation_dtype=activation_dtype, **kwargs)

    def verify(self, model, bundle_dir, *, device: str = "auto", **kwargs):
        from examples.qwen3.export import verify_qwen3_bundle

        return verify_qwen3_bundle(model, bundle_dir, device=device)

    def evaluate(self, model, **kwargs):
        dev = torch.device(kwargs.get("device", "cpu"))
        return eval_qwen3(model, load_calib(model, dev), dev)

    def bench_kwargs(self):
        return {"generate": 8, "prompt": "1,2,3,4"}


adapter = Qwen3Recipe()

if __name__ == "__main__":
    main()
