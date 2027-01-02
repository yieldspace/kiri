#!/usr/bin/env python3
"""Optimize Qwen/Qwen3-0.6B (596M params) using `kiri.Recipe` and `ModelAdapter`.

Run:
    kiri build qwen3 --ckpt models/Qwen3-0.6B -o outputs/qwen3_0.6b_bundle --profile hero --polish --verify --bench
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import kiri
from kiri.kit import ModelAdapter, register_adapter
from examples.qwen3.model import (
    Qwen3ForCausalLM,
    load_qwen3,
    quantize_qwen3_tied_head,
)

MODEL_DIR = Path(os.environ.get("KIRI_QWEN3_DIR", str(_REPO / "models" / "Qwen3-0.6B")))

QWEN3_PROFILES: Dict[str, Dict[str, Any]] = {
    "hero": {
        "description": "Qwen3-0.6B ~314 MB pure W4 (group_size=64, 64-text Sequential Asymmetric OBQ + tied 4-bit head; -42.5% KL vs legacy hero, full WebGPU/CUDA speed)",
        "default": "4bit",
        "group_size": 64,
        "head_bits": 4,
        "head_group_size": 128,
        "asymmetric": True,
        "polish_steps": 64,
        "polish_lr": 5e-5,
        "polish_scale_lr_mult": 1.5,
        "polish_hidden_weight": 0.5,
    },
    "hero-iso": {
        "description": "Qwen3-0.6B exact 307.6 MB pure W4 (group_size=128, 64-text Sequential Asymmetric OBQ + tied 4-bit head; -24.4% KL at zero extra bytes)",
        "default": "4bit",
        "group_size": 128,
        "head_bits": 4,
        "head_group_size": 128,
        "asymmetric": True,
        "polish_steps": 64,
        "polish_lr": 5e-5,
        "polish_scale_lr_mult": 1.5,
        "polish_hidden_weight": 0.5,
    },
    "compact": {
        "description": "Qwen3-0.6B ~215 MB compact 2bit Col-Trellis bulk + 4bit boundaries & tied 4-bit head + Sequential Asymmetric OBQ",
        "default": "2bit",
        "rules": {
            "model.layers.0.*": "4bit",
            "model.layers.1.*": "4bit",
            "model.layers.26.*": "4bit",
            "model.layers.27.*": "4bit",
        },
        "group_size": 64,
        "head_bits": 4,
        "head_group_size": 128,
        "asymmetric": True,
        "polish_steps": 64,
        "polish_lr": 1e-4,
        "polish_scale_lr_mult": 2.0,
        "polish_hidden_weight": 0.5,
    },
}

# Diverse 64-text calibration corpus (EN CS/Science + Code + Math + Japanese + ChatML Q&A).
# Strictly disjoint from validation (_VAL_TEXTS) and held-out evaluation benchmarks.
_CALIB_TEXTS: List[str] = [
    # English CS / Systems / ML
    "In computer science, dynamic programming solves optimization problems by caching results of overlapping subproblems in a table.",
    "The Fourier transform decomposes a time-domain signal into sinusoidal frequency components, enabling fast convolution via pointwise multiplication.",
    "Distributed consensus protocols such as Raft and Paxos preserve linearizability across replicated state machines despite network partitions.",
    "Vector quantization compresses high-dimensional weight vectors by mapping blocks of parameters to nearest lattice points in a structured codebook.",
    "Operating systems use virtual memory page tables and translation lookaside buffers (TLBs) to isolate process address spaces while keeping translation fast.",
    "HTTP/2 multiplexes multiple request and response streams over a single TCP connection with header compression (HPACK) to reduce page load latency.",
    "Transformer language models combine multi-head self-attention with position-wise gated feed-forward networks, residual connections, and RMS normalization.",
    "Relational databases enforce ACID transactions—atomicity, consistency, isolation, and durability—using write-ahead logging and multiversion concurrency control.",
    "Neural network quantization reduces memory bandwidth pressure during autoregressive decoding, where generating one token at a time is strongly memory-bound.",
    "Rotary positional embeddings (RoPE) encode relative token distances directly into attention dot products by rotating query and key pairs in 2D subspaces.",
    "Garbage collectors automatically reclaim unreachable heap objects using techniques such as generational mark-and-sweep, copying collection, and reference counting.",
    "WebGPU exposes modern GPU compute shaders and explicit pipeline state objects directly to web applications with lower CPU overhead than WebGL.",
    # Code (Python / Rust / SQL / C++ / JS)
    "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "SELECT department, COUNT(*) AS headcount, AVG(salary) AS avg_sal FROM employees WHERE active = 1 GROUP BY department ORDER BY headcount DESC;",
    "fn dot_product(a: &[f32], b: &[f32]) -> f32 {\n    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()\n}\n",
    "class Stack:\n    def __init__(self):\n        self._items = []\n    def push(self, x):\n        self._items.append(x)\n    def pop(self):\n        return self._items.pop()\n",
    "def gcd(a: int, b: int) -> int:\n    while b:\n        a, b = b, a % b\n    return abs(a)\n",
    "pub fn factorial(n: u64) -> u64 {\n    (1..=n).product()\n}\n",
    "def flatten(nested):\n    out = []\n    for item in nested:\n        if isinstance(item, list):\n            out.extend(flatten(item))\n        else:\n            out.append(item)\n    return out\n",
    "template <typename T>\nT clamp_val(T x, T lo, T hi) {\n    return x < lo ? lo : (x > hi ? hi : x);\n}\n",
    "async function fetchJson(url) {\n  const resp = await fetch(url);\n  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);\n  return await resp.json();\n}\n",
    "def word_freq(text: str) -> dict[str, int]:\n    counts = {}\n    for w in text.lower().split():\n        counts[w] = counts.get(w, 0) + 1\n    return counts\n",
    # Math & Reasoning
    "To compare two decimal numbers such as 3.14 and 3.9, align the decimal points and compare digits from left to right: since 9 > 1 in the tenths place, 3.9 is larger.",
    "When 3 printers print 3 pages in 3 minutes, each printer takes 3 minutes per page, so 10 printers working in parallel print 10 pages in 3 minutes.",
    "Singular value decomposition factors any real matrix A into U * Sigma * V^T, where U and V have orthonormal columns and Sigma holds nonnegative singular values.",
    "In probability theory, Bayes' theorem expresses the posterior probability P(H|E) as P(E|H) * P(H) / P(E), updating prior beliefs given observed evidence.",
    "For multiplication of two-digit integers, distribute across place values: 14 * 23 = 14 * 20 + 14 * 3 = 280 + 42 = 322.",
    "Gradient descent minimizes a differentiable loss function by iteratively stepping parameters in the opposite direction of the local gradient scaled by a learning rate.",
    "Convex functions satisfy Jensen's inequality, ensuring that any local minimum over a convex feasible region is automatically a global minimum.",
    "A prime number is an integer greater than 1 with no positive divisors other than 1 and itself; trial division up to sqrt(n) tests primality in O(sqrt(n)) time.",
    "The sum of the first n positive integers equals n * (n + 1) / 2. For n = 100, this yields 100 * 101 / 2 = 5050.",
    "In linear algebra, the determinant of a 2x2 matrix [[a, b], [c, d]] is a*d - b*c; the matrix is invertible if and only if its determinant is nonzero.",
    # Japanese (Tech / Science / General)
    "日本語の自然言語処理では、サブワード分割によってテキストをトークン列に変換し、自己注意機構を用いて文脈表現を学習します。",
    "量子力学における重ね合わせの原理は、線形演算子の固有状態の線形結合もまた有効な物理状態であることを示しています。",
    "現代の半導体製造では、極端紫外線リソグラフィ（EUV）を用いてナノメートル単位の微細なトランジスタ回路をシリコンウエハ上に形成します。",
    "暗号化通信プロトコルTLS 1.3では、鍵交換に楕円曲線ディフィー・ヘルマン鍵共有を用い、ハンドシェイクの往復回数を削減して安全性と速度を両立しています。",
    "日本の地理では、本州・北海道・九州・四国の主要四島を中心に多数の島々から成り、富士山は標高3776メートルで国内最高峰です。",
    "光合成は植物の葉緑体で行われ、太陽光エネルギーを用いて水と二酸化炭素からブドウ糖と酸素を生成する重要な生化学反応です。",
    "新幹線は専用の標準軌路線と自動列車制御装置（ATC）を組み合わせることで、高い定時性と安全性を維持しながら高速輸送を実現しています。",
    "深層学習の推論をスマートフォンやブラウザ上で高速に動かすには、重みの量子化に加えてメモリ帯域とキャッシュ効率の最適化が不可欠です。",
    "経済学における需要と供給の法則では、市場価格が上昇すると需要量は減少し供給量は増加するため、均衡価格へと収束する傾向があります。",
    "統計学では、標本平均の不偏分散を求める際に自由度n-1で割ることで、母分散の過小推定を補正します。",
    # Science / World Knowledge / Prose
    "Photosynthesis converts solar energy, water, and carbon dioxide into glucose and oxygen within plant chloroplasts via light-dependent reactions and the Calvin cycle.",
    "In European geography, London lies on the River Thames, Vienna and Budapest lie along the Danube, and Rome is crossed by the Tiber.",
    "In thermodynamics, the second law states that the total entropy of an isolated system never decreases over time during spontaneous processes.",
    "DNA consists of two antiparallel polynucleotide strands wound into a double helix, where adenine pairs with thymine and cytosine pairs with guanine.",
    "Plate tectonics explains earthquakes, volcanic arcs, and mountain building through the slow movement of rigid lithospheric plates over the ductile asthenosphere.",
    "The printing press popularized by Johannes Gutenberg in the fifteenth century dramatically lowered the cost of reproducing books across Europe.",
    "Antibiotics target bacterial cell wall synthesis, ribosomes, or DNA replication, and are ineffective against viral infections such as influenza.",
    "Ocean currents redistribute thermal energy from equatorial latitudes toward the poles, moderating coastal climates across Western Europe and Japan.",
    # ChatML Instruction-Following & Concise Q&A Format
    "<|im_start|>user\nExplain the difference between a list and a tuple in Python in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nA Python list is mutable and can be modified after creation, whereas a tuple is immutable.<|im_end|>",
    "<|im_start|>user\nWhat is 15 * 12?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n15 * 12 = 180.<|im_end|>",
    "<|im_start|>user\nWhich is larger: 2.15 or 2.8?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n2.8 is larger than 2.15 because 8 tenths is greater than 1 tenth.<|im_end|>",
    "<|im_start|>user\n日本の最高峰の山は何ですか？一文で答えてください。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n日本の最高峰は標高3776メートルの富士山です。<|im_end|>",
    "<|im_start|>user\nWrite a one-line Python expression to reverse a string `s`.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`s[::-1]`<|im_end|>",
    "<|im_start|>user\nSummarize what DNS does.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nDNS translates human-readable domain names into numerical IP addresses so computers can route network traffic.<|im_end|>",
    "<|im_start|>user\nTCPとUDPの主な違いを簡潔に教えてください。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nTCPは接続確立と再送制御により信頼性を保証する一方、UDPはコネクションレスで低遅延・軽量な通信を行います。<|im_end|>",
    "<|im_start|>user\nIf a train travels 180 km in 2 hours, what is its average speed?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nIts average speed is 90 km/h.<|im_end|>",
    "<|im_start|>user\nName the three primary colors of additive light.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe three primary colors of additive light are red, green, and blue (RGB).<|im_end|>",
    "<|im_start|>user\nWhat does HTTP status code 404 mean?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHTTP 404 Not Found means the server could not locate the requested resource at that URL.<|im_end|>",
    "<|im_start|>user\n地球から最も近い恒星は何ですか？<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n地球から最も近い恒星は太陽です（太陽以外ではプロキシマ・ケンタウリ）。<|im_end|>",
    "<|im_start|>user\nConvert 25 degrees Celsius to Fahrenheit.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n25°C × 9/5 + 32 = 77°F.<|im_end|>",
    "<|im_start|>user\nWhy is binary search O(log n)?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nEach comparison halves the remaining search interval, so at most log2(n) steps are needed.<|im_end|>",
    "<|im_start|>user\nGitで直前のコミットメッセージを確認するコマンドは？<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`git log -1` で直前のコミットを確認できます。<|im_end|>",
]

_VAL_TEXTS: List[str] = [
    "Hash tables achieve average O(1) lookup time by mapping keys to bucket indices via a uniform hash function and resolving collisions.",
    "def merge_sort(xs):\n    if len(xs) <= 1:\n        return xs\n    mid = len(xs) // 2\n    left, right = merge_sort(xs[:mid]), merge_sort(xs[mid:])\n    out, i, j = [], 0, 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            out.append(left[i]); i += 1\n        else:\n            out.append(right[j]); j += 1\n    return out + left[i:] + right[j:]\n",
    "データベースのインデックス設計では、B-Tree構造を用いて範囲検索やソート処理を高速化し、ディスクI/Oを最小限に抑えます。",
    "Cholesky factorization decomposes a symmetric positive-definite matrix H into L * L^T, enabling numerically stable linear solves in half the cost of LU.",
    "The Mediterranean climate is characterized by dry, warm summers and mild, rainy winters shaped by subtropical high-pressure systems.",
    "When evaluating a quadratic expression ax^2 + bx + c, the discriminant b^2 - 4ac determines whether the roots are real and distinct, repeated, or complex.",
    "Rust's borrow checker enforces memory safety at compile time by ensuring either one mutable reference or any number of immutable references exist simultaneously.",
    "機械学習の過学習を防ぐには、正則化・ドロップアウト・早期終了・検証データでのモデル選択といった手法を組み合わせて用います。",
]


def _encode_texts(texts: Sequence[str], model_dir: Path, device: torch.device) -> List[torch.Tensor]:
    tok_path = model_dir / "tokenizer.json"
    if tok_path.is_file():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_path))
        return [torch.tensor([tok.encode(t).ids], dtype=torch.long, device=device) for t in texts]
    return [torch.randint(1, 60, (1, 16), dtype=torch.long, device=device) for _ in range(min(4, len(texts)))]


def _encode_calib(model_dir: Path, device: torch.device) -> List[torch.Tensor]:
    return _encode_texts(_CALIB_TEXTS, model_dir, device)


@torch.no_grad()
def eval_qwen3(model: Qwen3ForCausalLM, batches: Sequence[torch.Tensor], device: torch.device) -> Dict[str, Any]:
    model.eval()
    nlls: List[float] = []
    for ids in batches:
        ids = ids.to(device)
        out = model(ids)
        logits = out[0] if isinstance(out, tuple) else out
        nll = float(F.cross_entropy(logits[0, :-1].float(), ids[0, 1:]).item())
        nlls.append(nll)
    mean_nll = sum(nlls) / max(1, len(nlls))
    return {"nll": round(mean_nll, 4), "ppl": round(float(torch.exp(torch.tensor(min(20.0, mean_nll))).item()), 3)}


@register_adapter
class Qwen3Recipe(ModelAdapter):
    name = "qwen3"
    description = "Qwen3ForCausalLM single-function prefill + KV-cache decode_step"
    default_function = "decode_step"
    default_ckpt = str(MODEL_DIR)
    profiles = QWEN3_PROFILES

    def __init__(self) -> None:
        super().__init__()
        self._ckpt_dir: Path = MODEL_DIR

    def load(self, ckpt: Any, **kwargs: Any) -> Qwen3ForCausalLM:
        self._ckpt_dir = Path(ckpt).expanduser()
        return load_qwen3(self._ckpt_dir, device="cpu", dtype=torch.float32)

    def optimize(
        self,
        model: Qwen3ForCausalLM,
        *,
        profile: Optional[str] = None,
        polish: bool = False,
        device: str = "auto",
        **kwargs: Any,
    ) -> Qwen3ForCausalLM:
        prof = QWEN3_PROFILES.get(profile or "hero", QWEN3_PROFILES["hero"])
        dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
        model = model.to(dev).eval()
        ckpt_dir = Path(kwargs.get("ckpt_dir") or self._ckpt_dir)
        calib_batches = _encode_texts(_CALIB_TEXTS, ckpt_dir, dev)

        teacher_calib_taps: List[Tuple[torch.Tensor, List[torch.Tensor]]] = []
        teacher_val_taps: List[Tuple[torch.Tensor, List[torch.Tensor]]] = []
        val_batches: List[torch.Tensor] = []
        if polish:
            val_batches = _encode_texts(_VAL_TEXTS, ckpt_dir, dev)
            with torch.no_grad():
                for ids in calib_batches:
                    out, h_list = kiri.capture_block_hiddens(
                        model, "model.layers", lambda m, _i=ids: m(_i), num_taps=6, detach_cpu=True
                    )
                    teacher_calib_taps.append((out.detach().cpu(), h_list))
                for ids in val_batches:
                    out, h_list = kiri.capture_block_hiddens(
                        model, "model.layers", lambda m, _i=ids: m(_i), num_taps=6, detach_cpu=True
                    )
                    teacher_val_taps.append((out.detach().cpu(), h_list))

        rules = dict(prof.get("rules") or {})
        rules["model.embed_tokens"] = "keep"
        rules["lm_head"] = "keep"
        use_asym = bool(prof.get("asymmetric", True))
        kiri.Recipe(model, name="qwen3").quantize(
            default=str(prof.get("default", "4bit")),
            rules=rules,
            group_size=int(prof.get("group_size", 64)),
            scale_quant="uint8_row",
            asymmetric_blocks="model.layers" if use_asym else None,
            calibrate=lambda m: [m.model(b) for b in calib_batches],
        )
        quantize_qwen3_tied_head(
            model,
            bits=int(prof.get("head_bits", 4)),
            group_size=int(prof.get("head_group_size", 128)),
        )

        if polish and teacher_calib_taps and teacher_val_taps:
            hw = float(prof.get("polish_hidden_weight", 0.5))

            def _comp_loss(
                id_list: Sequence[torch.Tensor],
                taps: Sequence[Tuple[torch.Tensor, List[torch.Tensor]]],
                ci: int,
                hidden_w: float,
            ) -> torch.Tensor:
                ic = id_list[ci]
                t_lg, t_h = taps[ci]
                if hidden_w > 0.0:
                    out, s_h = kiri.capture_block_hiddens(
                        model, "model.layers", lambda m, _i=ic: m(_i), num_taps=6, detach_cpu=False
                    )
                    return kiri.composite_kd_loss(out[0, :-1], t_lg[0, :-1].to(out.device), s_h, t_h, hidden_weight=hidden_w)
                out = model(ic)
                return kiri.composite_kd_loss(out[0, :-1], t_lg[0, :-1].to(out.device), hidden_weight=0.0)

            steps = int(prof.get("polish_steps", 64))
            kiri.polish_model(
                model.model,  # Polish transformer backbone only; preserves exact tied embed/lm_head!
                lambda s: _comp_loss(calib_batches, teacher_calib_taps, s % len(calib_batches), hw),
                lambda: sum(float(_comp_loss(val_batches, teacher_val_taps, ci, 0.0).item()) for ci in range(len(val_batches))) / len(val_batches),
                steps=steps,
                lr=float(prof.get("polish_lr", 5e-5)),
                scale_lr_mult=float(prof.get("polish_scale_lr_mult", 1.5)),
                grad_accum=4,
                eval_every=max(8, steps // 4),
                tag=f"qwen3_{profile or 'hero'}_pol",
            )

        return model.to("cpu").eval()

    def export(self, model: Qwen3ForCausalLM, out_dir: Any, *, activation_dtype: str = "f32", **kwargs: Any) -> Dict[str, Any]:
        from examples.qwen3.export import export_qwen3_bundle

        tok_p = kwargs.pop("tokenizer_json_path", None)
        if tok_p is None:
            cand = self._ckpt_dir / "tokenizer.json"
            if cand.is_file():
                tok_p = cand
        return export_qwen3_bundle(model, out_dir, activation_dtype=activation_dtype, tokenizer_json_path=tok_p, **kwargs)

    def verify(self, model: Qwen3ForCausalLM, bundle_dir: Any, *, device: str = "auto", **kwargs: Any) -> Dict[str, Any]:
        from examples.qwen3.export import verify_qwen3_bundle

        return verify_qwen3_bundle(model, bundle_dir, device=device)

    def evaluate(self, model: Qwen3ForCausalLM, **kwargs: Any) -> Dict[str, Any]:
        dev = torch.device(kwargs.get("device", "cpu"))
        return eval_qwen3(model.to(dev), _encode_texts(_VAL_TEXTS, self._ckpt_dir, dev), dev)

    def bench_kwargs(self) -> Dict[str, Any]:
        return {"generate": 8, "prompt": "1,2,3,4"}


adapter = Qwen3Recipe()
