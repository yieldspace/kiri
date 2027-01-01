"""Model-aware inference runners for `kiri-runtime` Graph IR bundles (`kiri run`).

Dispatches automatically based on bundle `pipeline`, `metadata`, and `functions`:
    - `llm`    : Autoregressive text generation & interactive chat (`BundleSession.generate`)
    - `asr`    : Speech recognition from audio files (streaming transducer / TDT / enc-dec)
    - `tts`    : Speech synthesis to WAV (RF-DiT + DACVAE / ChibiTTS)
    - `tensor` : Generic single-function tensor invocation for any Graph IR bundle
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Type, Union
import wave

import numpy as np

__all__ = [
    "BundleRunner",
    "LLMRunner",
    "ASRRunner",
    "TTSRunner",
    "TensorRunner",
    "detect_bundle_task",
    "register_runner",
    "get_runner",
    "list_runners",
    "IR_TO_NP_DTYPE",
    "is_graph_bundle",
    "build_fn_inputs",
    "resolve_bundle_paths",
    "load_bundle_doc",
]

IR_TO_NP_DTYPE: Dict[str, Any] = {
    "f32": np.float32,
    "float32": np.float32,
    "f16": np.float16,
    "float16": np.float16,
    "i8": np.int8,
    "int8": np.int8,
    "u8": np.uint8,
    "uint8": np.uint8,
    "i32": np.int32,
    "int32": np.int32,
    "i64": np.int64,
    "int64": np.int64,
}
_IR_TO_NP_DTYPE = IR_TO_NP_DTYPE


def is_graph_bundle(path: Union[str, Path]) -> bool:
    p = Path(path)
    return (p.is_file() and p.name == "kiri_graph.json") or (
        p.is_dir() and (p / "kiri_graph.json").is_file()
    )


def resolve_bundle_paths(bundle: Union[str, Path]) -> Tuple[Path, Path]:
    """Return `(bundle_dir, graph_path)` for a bundle directory or `kiri_graph.json`."""
    p = Path(bundle).expanduser()
    if p.is_dir():
        g = p / "kiri_graph.json"
        if not g.is_file():
            raise FileNotFoundError(f"No kiri_graph.json found in directory: {p}")
        return p, g
    if p.is_file():
        return p.parent, p
    raise FileNotFoundError(f"Bundle path not found: {p}")


def load_bundle_doc(bundle: Union[str, Path]) -> Dict[str, Any]:
    _, gpath = resolve_bundle_paths(bundle)
    return json.loads(gpath.read_text(encoding="utf-8"))


def detect_bundle_task(graph_doc: Mapping[str, Any], bundle_dir: Optional[Union[str, Path]] = None) -> str:
    """Classify a Graph IR document into `'llm'`, `'asr'`, `'tts'`, or `'tensor'`."""
    _ = bundle_dir
    pipe = graph_doc.get("pipeline") if isinstance(graph_doc.get("pipeline"), Mapping) else {}
    meta = graph_doc.get("metadata") if isinstance(graph_doc.get("metadata"), Mapping) else {}
    fns = set((graph_doc.get("functions") or {}).keys()) if isinstance(graph_doc.get("functions"), Mapping) else {"main"}

    explicit = str(meta.get("task", "")).strip().lower()
    if explicit in ("llm", "asr", "tts", "tensor"):
        return explicit

    pipe_type = str(pipe.get("type", "")).strip().lower()
    arch = f"{meta.get('architecture', '')} {meta.get('arch', '')} {graph_doc.get('name', '')}".lower()

    # 1. TTS
    if (
        "tts" in arch
        or "irodori" in arch
        or {"dit_velocity_step", "dac_decode"}.issubset(fns)
        or {"text_encoder", "prosody_decoder", "acoustic_stack"}.issubset(fns)
    ):
        return "tts"

    # 2. ASR
    if (
        pipe_type in ("streaming_transducer", "streaming_cached", "tdt_greedy", "rnnt_greedy")
        or any(tok in arch for tok in ("asr", "haas", "whisper", "conformer", "zipformer"))
        or {"encoder_chunk", "joiner"}.issubset(fns)
        or ("encoder" in fns and "decode_step" in fns and "mel" in str(graph_doc.get("functions", {}).get("encoder", {}).get("inputs", "")).lower())
    ):
        return "asr"

    # 3. LLM
    if pipe_type == "autoregressive" or "chat_template" in meta:
        return "llm"

    # 4. Generic tensor graph
    return "tensor"


# ---------------------------------------------------------------------------
# Audio & Tokenizer Utilities
# ---------------------------------------------------------------------------


def _load_audio_mono(path: Union[str, Path], target_sr: int = 16000) -> Tuple[np.ndarray, float]:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")
    try:
        import soundfile as sf

        wav, sr = sf.read(str(p), dtype="float32", always_2d=False)
    except Exception:
        with wave.open(str(p), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            wav = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width {sw} bytes for {p}")
        if ch > 1:
            wav = wav.reshape(-1, ch).mean(axis=1)

    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    dur_s = float(len(wav)) / max(1, int(sr))
    if int(sr) != int(target_sr) and len(wav) > 0:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(int(target_sr), int(sr))
        wav = resample_poly(wav, int(target_sr) // g, int(sr) // g).astype(np.float32)
    return wav, dur_s


def _save_wav_mono(path: Union[str, Path], wav: np.ndarray, sr: int) -> Path:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    arr = np.clip(arr, -1.0, 1.0)
    try:
        import soundfile as sf

        sf.write(str(p), arr, int(sr), subtype="PCM_16")
    except Exception:
        pcm = (arr * 32767.0).astype(np.int16)
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm.tobytes())
    return p


def _load_tokenizer(bundle_dir: Path, tokenizer_path: Optional[Union[str, Path]] = None) -> Any:
    cand = Path(tokenizer_path).expanduser() if tokenizer_path else (bundle_dir / "tokenizer.json")
    if not cand.is_file():
        return None
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(cand))


# ---------------------------------------------------------------------------
# Base Class & Runner Registry
# ---------------------------------------------------------------------------


class BundleRunner:
    task: str = ""
    description: str = ""

    def run(self, bs: Any, bundle_dir: Path, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError


_RUNNER_REGISTRY: Dict[str, BundleRunner] = {}


def register_runner(cls_or_inst: Union[Type[BundleRunner], BundleRunner]) -> Any:
    inst = cls_or_inst() if isinstance(cls_or_inst, type) else cls_or_inst
    if not inst.task:
        raise ValueError(f"{cls_or_inst} must define a non-empty `task`")
    _RUNNER_REGISTRY[inst.task.lower()] = inst
    return cls_or_inst


def get_runner(task: str) -> BundleRunner:
    key = str(task).strip().lower()
    if key not in _RUNNER_REGISTRY:
        raise KeyError(f"Unknown runner task {task!r}; available: {sorted(_RUNNER_REGISTRY)}")
    return _RUNNER_REGISTRY[key]


def list_runners() -> List[Dict[str, str]]:
    return [{"task": k, "description": v.description} for k, v in sorted(_RUNNER_REGISTRY.items())]


# ---------------------------------------------------------------------------
# 1. LLM Runner
# ---------------------------------------------------------------------------


@register_runner
class LLMRunner(BundleRunner):
    task = "llm"
    description = "Autoregressive text generation and interactive chat"

    def _format_prompt(
        self,
        bs: Any,
        tokenizer: Any,
        prompt: str,
        *,
        system: Optional[str] = None,
        raw_prompt: bool = False,
        no_think: bool = False,
    ) -> List[int]:
        meta = bs.metadata
        if raw_prompt or "chat_template" not in meta:
            return list(tokenizer.encode(prompt).ids)
        # ChatML (Qwen3-compatible)
        tmpl = str(meta.get("chat_template", "")).lower()
        if tmpl == "chatml" or "im_start_id" in meta:
            parts: List[str] = []
            if system:
                parts.append(f"<|im_start|>system\n{system}<|im_end|>\n")
            parts.append(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
            if no_think and meta.get("think_start_id") is not None and meta.get("think_end_id") is not None:
                parts.append("<think>\n\n</think>\n\n")
            return list(tokenizer.encode("".join(parts)).ids)
        return list(tokenizer.encode(prompt).ids)

    def _encode_history(
        self,
        bs: Any,
        tokenizer: Any,
        history: Sequence[Tuple[str, str]],
        *,
        system: Optional[str] = None,
        no_think: bool = False,
    ) -> List[int]:
        parts: List[str] = []
        if system:
            parts.append(f"<|im_start|>system\n{system}<|im_end|>\n")
        for role, content in history:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        if no_think and bs.metadata.get("think_start_id") is not None:
            parts.append("<think>\n\n</think>\n\n")
        return list(tokenizer.encode("".join(parts)).ids)

    def chat_turn(
        self,
        bs: Any,
        bundle_dir: Path,
        history: List[Tuple[str, str]],
        user_text: str,
        *,
        tokenizer: Any = None,
        system: Optional[str] = None,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        seed: int = 0,
        no_think: bool = False,
    ) -> Dict[str, Any]:
        tok = tokenizer if tokenizer is not None else _load_tokenizer(bundle_dir)
        if tok is None:
            raise FileNotFoundError(f"No tokenizer.json found in {bundle_dir}; pass --tokenizer or --prompt-ids")
        history.append(("user", user_text))
        prompt_ids = self._encode_history(bs, tok, history, system=system, no_think=no_think)
        t0 = time.perf_counter()
        gen_ids = bs.generate(
            prompt_ids,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            repetition_penalty=float(repetition_penalty),
            seed=int(seed),
            reset=True,
        )
        elapsed_s = time.perf_counter() - t0
        stop_ids = set(int(x) for x in (bs.pipeline.get("stop_ids") or ()))
        if bs.pipeline.get("eos_id") is not None:
            stop_ids.add(int(bs.pipeline["eos_id"]))
        clean_ids = [int(t) for t in gen_ids if int(t) not in stop_ids]
        text = tok.decode(clean_ids, skip_special_tokens=True)
        history.append(("assistant", text))
        n = len(gen_ids)
        return {
            "task": "llm",
            "prompt": user_text,
            "text": text,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": n,
            "elapsed_s": round(elapsed_s, 4),
            "ms_per_tok": round((elapsed_s * 1000.0 / n) if n else 0.0, 2),
            "tok_per_s": round((n / elapsed_s) if elapsed_s > 0 else 0.0, 2),
            "backend": bs.backend,
            "device_name": bs.device_name,
        }

    def run(
        self,
        bs: Any,
        bundle_dir: Path,
        *,
        prompt: Optional[str] = None,
        prompt_ids: Optional[str] = None,
        system: Optional[str] = None,
        tokenizer_path: Optional[Union[str, Path]] = None,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        seed: int = 0,
        raw_prompt: bool = False,
        no_think: bool = False,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        tok = _load_tokenizer(bundle_dir, tokenizer_path)
        if prompt_ids is not None:
            ids = [int(x.strip()) for x in str(prompt_ids).split(",") if x.strip()]
        else:
            if tok is None:
                raise FileNotFoundError(
                    f"No tokenizer.json found in {bundle_dir}; pass --tokenizer PATH or --prompt-ids 1,2,3,4"
                )
            if prompt is None:
                raise ValueError("LLM run requires a prompt text, --prompt-ids, or --chat")
            ids = self._format_prompt(bs, tok, prompt, system=system, raw_prompt=raw_prompt, no_think=no_think)

        t0 = time.perf_counter()
        gen_ids = bs.generate(
            ids,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            repetition_penalty=float(repetition_penalty),
            seed=int(seed),
            reset=True,
        )
        elapsed_s = time.perf_counter() - t0
        stop_ids = set(int(x) for x in (bs.pipeline.get("stop_ids") or ()))
        if bs.pipeline.get("eos_id") is not None:
            stop_ids.add(int(bs.pipeline["eos_id"]))
        clean_ids = [int(t) for t in gen_ids if int(t) not in stop_ids]
        text = tok.decode(clean_ids, skip_special_tokens=True) if tok is not None else None
        n = len(gen_ids)
        return {
            "task": "llm",
            "prompt": prompt,
            "prompt_tokens": len(ids),
            "generated_tokens": n,
            "tokens": [int(t) for t in gen_ids],
            "text": text,
            "elapsed_s": round(elapsed_s, 4),
            "ms_per_tok": round((elapsed_s * 1000.0 / n) if n else 0.0, 2),
            "tok_per_s": round((n / elapsed_s) if elapsed_s > 0 else 0.0, 2),
            "backend": bs.backend,
            "device_name": bs.device_name,
        }


# ---------------------------------------------------------------------------
# 2. ASR Runner
# ---------------------------------------------------------------------------


@register_runner
class ASRRunner(BundleRunner):
    task = "asr"
    description = "Speech-to-text transcription from audio files"

    def run(
        self,
        bs: Any,
        bundle_dir: Path,
        *,
        audio: Optional[Union[str, Path]] = None,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        if not audio:
            raise ValueError("ASR run requires an audio file path (`kiri run <bundle> audio.wav`)")
        pipe_type = str(bs.pipeline.get("type", "")).lower()
        meta = bs.metadata
        sr = int((meta.get("config") or {}).get("sample_rate", meta.get("sample_rate", 16000)))
        wav, dur_s = _load_audio_mono(audio, target_sr=sr)

        t0 = time.perf_counter()
        if pipe_type == "streaming_transducer":
            try:
                from kiri_recipes.chibi.export_v2 import recognize_streaming_bundle
            except ImportError as exc:
                raise ImportError(
                    "Streaming transducer ASR recognition requires `kiri-recipes` "
                    "(`uv pip install -e ../kiri-recipes` or `pip install kiri-recipes`)."
                ) from exc

            out = recognize_streaming_bundle(bs, wav)
            text = str(out.get("text", ""))
            tokens = out.get("tokens", [])
        elif pipe_type in ("streaming_cached", "tdt_greedy", "rnnt_greedy"):
            raise RuntimeError(
                f"ASR pipeline {pipe_type!r} requires a bundle-specific mel frontend not bundled as standalone NumPy ops yet."
            )
        else:
            # Generic encoder-decoder ASR fallback
            tok = _load_tokenizer(bundle_dir)
            if "mel" in str(bs._input_specs.get("encoder", {})):
                raise RuntimeError(
                    "Encoder-decoder ASR bundle expects mel spectrogram input; provide a mel frontend or use `kiri run --task tensor`."
                )
            enc = bs.call("encoder", {next(iter(bs._input_specs["encoder"].keys())): wav.reshape(1, -1)})
            _ = enc
            gen_ids = bs.generate([int(meta.get("bos_id", 0))], max_new_tokens=128)
            tokens = [int(t) for t in gen_ids]
            text = tok.decode(tokens, skip_special_tokens=True) if tok is not None else " ".join(str(t) for t in tokens)

        elapsed_s = time.perf_counter() - t0
        return {
            "task": "asr",
            "audio": str(audio),
            "text": text,
            "tokens": tokens,
            "audio_duration_s": round(dur_s, 3),
            "elapsed_s": round(elapsed_s, 4),
            "rtfx": round((dur_s / elapsed_s) if elapsed_s > 0 else 0.0, 2),
            "backend": bs.backend,
            "device_name": bs.device_name,
        }


# ---------------------------------------------------------------------------
# 3. TTS Runner (Irodori-TTS-v5 & ChibiTTS via pure BundleSession + NumPy)
# ---------------------------------------------------------------------------


def _irodori_timestep_emb(t: float, dim: int) -> np.ndarray:
    half = dim // 2
    freqs = 1000.0 * np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / float(half))
    args = np.float32(t) * freqs
    return np.concatenate([np.cos(args), np.sin(args)], axis=0).reshape(1, dim).astype(np.float32)


def _irodori_biases(seq_len: int, local_window: int = 128) -> Tuple[np.ndarray, np.ndarray]:
    full = np.zeros((1, 1, seq_len, seq_len), dtype=np.float32)
    half_w = local_window // 2
    idx = np.arange(seq_len)
    dist = np.abs(idx[:, None] - idx[None, :])
    slide = np.where(dist <= half_w, 0.0, -1e9).astype(np.float32).reshape(1, 1, seq_len, seq_len)
    return full, slide


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


@register_runner
class TTSRunner(BundleRunner):
    task = "tts"
    description = "Text-to-speech synthesis to WAV"

    def _run_irodori(
        self,
        bs: Any,
        bundle_dir: Path,
        *,
        text: str,
        voice: Optional[str] = None,
        style: Optional[str] = None,
        ref_audio: Optional[Union[str, Path]] = None,
        steps: int = 16,
        cfg: float = 3.0,
        seed: int = 101,
        duration: float = 0.0,
        out_path: Union[str, Path] = "out.wav",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        tok = _load_tokenizer(bundle_dir)
        if tok is None:
            raise FileNotFoundError(f"No tokenizer.json found in {bundle_dir}")

        meta = bs.metadata
        mcfg = meta.get("model_config") or {}
        te_cfg = meta.get("text_encoder_config") or {}
        dac_cfg = meta.get("dacvae_config") or {}
        sr = int(dac_cfg.get("sample_rate", 48000))
        hop = int(dac_cfg.get("hop_length", 1920))
        fps = float(sr) / float(hop)
        local_win = int(te_cfg.get("local_attention", 128))
        latent_dim = int(mcfg.get("latent_dim", 32))
        t_dim = int(mcfg.get("timestep_embed_dim", 512))
        m_dim = int(mcfg.get("model_dim", 1280))
        n_heads = int(mcfg.get("num_heads", 20))
        head_dim = m_dim // n_heads
        spk_ps = int(mcfg.get("speaker_patch_size", 4))
        text_dim = int(mcfg.get("text_dim", 512))
        cap_dim = int(mcfg.get("caption_dim", 512))
        spk_dim = int(mcfg.get("speaker_dim", 768))
        pre_dim = int(mcfg.get("prefix_dim", 768))

        def _enc_toks(s: str, max_len: int) -> np.ndarray:
            ids = list(tok.encode(s).ids)[:max_len]
            if not ids:
                ids = [0]
            return np.asarray([ids], dtype=np.int64)

        # 1. Text encode
        t_ids = _enc_toks(text, 256)
        fb, sb = _irodori_biases(t_ids.shape[1], local_win)
        text_state = bs.call("text_encode", {"text_ids": t_ids, "full_bias": fb, "slide_bias": sb})["text_state"]

        # 2. Voice caption
        has_voice = bool(voice and voice.strip())
        if has_voice:
            v_ids = _enc_toks(voice, 128)
            vfb, vsb = _irodori_biases(v_ids.shape[1], local_win)
            voice_state = bs.call("voice_encode", {"voice_ids": v_ids, "full_bias": vfb, "slide_bias": vsb})["voice_state"]
            voice_vec = voice_state.mean(axis=1)
        else:
            voice_state = np.zeros((1, 1, cap_dim), dtype=np.float32)
            voice_vec = np.zeros((1, cap_dim), dtype=np.float32)

        # 3. Style caption
        has_style = bool(style and style.strip())
        if has_style:
            s_ids = _enc_toks(style, 128)
            sfb, ssb = _irodori_biases(s_ids.shape[1], local_win)
            style_state = bs.call("style_encode", {"style_ids": s_ids, "full_bias": sfb, "slide_bias": ssb})["style_state"]
            style_vec = style_state.mean(axis=1)
        else:
            style_state = np.zeros((1, 1, cap_dim), dtype=np.float32)
            style_vec = np.zeros((1, cap_dim), dtype=np.float32)

        # 4. Reference speaker audio (optional)
        has_spk = bool(ref_audio)
        if has_spk:
            ref_wav, _ = _load_audio_mono(ref_audio, target_sr=sr)
            rem = len(ref_wav) % hop
            if rem != 0:
                ref_wav = np.pad(ref_wav, (0, hop - rem))
            ref_wav = ref_wav[: min(len(ref_wav), 288000)]
            ref_lat = bs.call("dac_encode", {"wav_padded": ref_wav.reshape(1, 1, -1)})["latent"]
            # Patch frames by spk_ps
            t_r = ref_lat.shape[1]
            p_rem = t_r % spk_ps
            if p_rem != 0:
                ref_lat = np.pad(ref_lat, ((0, 0), (0, spk_ps - p_rem), (0, 0)))
            n_p = min(ref_lat.shape[1] // spk_ps, 256)
            ref_patches = ref_lat[:, : n_p * spk_ps, :].reshape(1, n_p, spk_ps * latent_dim).astype(np.float32)
            spk_raw = bs.call("speaker_encode", {"ref_patches": ref_patches})["speaker_state"]
            spk_mean = spk_raw.mean(axis=1, keepdims=True)
            spk_state = np.concatenate([spk_mean, spk_raw], axis=1)
            spk_vec = spk_mean[:, 0, :]
        else:
            null_spk = meta.get("null_speaker")
            if isinstance(null_spk, list) and len(null_spk) == spk_dim:
                spk_vec = np.asarray([null_spk], dtype=np.float32)
            else:
                spk_vec = np.zeros((1, spk_dim), dtype=np.float32)
            spk_state = np.zeros((1, 1, spk_dim), dtype=np.float32)

        # 5. Duration prediction
        if duration > 0.0:
            n_frames = max(4, min(600, int(round(duration * fps))))
        else:
            dur_out = bs.call(
                "duration_states",
                {
                    "text_state": text_state,
                    "speaker_vec": spk_vec,
                    "voice_vec": voice_vec,
                    "style_vec": style_vec,
                },
            )
            tok_frames = _softplus(dur_out["token_logits"].reshape(-1))
            bc_path = bundle_dir / "bracket_codes.npy"
            if bc_path.is_file():
                raw_bc = bc_path.read_bytes()
                bc = np.load(str(bc_path)) if raw_bc[:6] == b"\x93NUMPY" else np.frombuffer(raw_bc, dtype=np.uint8)
                ids_flat = t_ids.reshape(-1)
                valid_bc = ids_flat < len(bc)
                silent = np.zeros_like(tok_frames, dtype=bool)
                silent[valid_bc] = bc[ids_flat[valid_bc]] > 0
                tok_frames = np.where(silent, 0.0, tok_frames)
            n_frames = max(16, min(600, int(round(float(tok_frames.sum())))))

        # 6. Build conditional and unconditional context projections
        prefix_dummy = np.zeros((1, 1, pre_dim), dtype=np.float32)
        pr_cos = np.ones((1, 1, 1, head_dim // 2, 1), dtype=np.float32)
        pr_sin = np.zeros((1, 1, 1, head_dim // 2, 1), dtype=np.float32)

        ctx_cond = bs.call(
            "dit_project_context",
            {
                "text": text_state,
                "speaker": spk_state,
                "voice": voice_state,
                "style": style_state,
                "prefix": prefix_dummy,
                "prefix_cos": pr_cos,
                "prefix_sin": pr_sin,
            },
        )
        k_cond, v_ctx_cond = ctx_cond["k_ctx"], ctx_cond["v_ctx"]

        use_cfg = float(cfg) > 1.0
        if use_cfg:
            ctx_uncond = bs.call(
                "dit_project_context",
                {
                    "text": np.zeros((1, 1, text_dim), dtype=np.float32),
                    "speaker": np.zeros((1, 1, spk_dim), dtype=np.float32),
                    "voice": np.zeros((1, 1, cap_dim), dtype=np.float32),
                    "style": np.zeros((1, 1, cap_dim), dtype=np.float32),
                    "prefix": prefix_dummy,
                    "prefix_cos": pr_cos,
                    "prefix_sin": pr_sin,
                },
            )
            k_uncond, v_uncond = ctx_uncond["k_ctx"], ctx_uncond["v_ctx"]

        def _make_bias(st: int, ss: int, sv: int, sy: int, sp: int, *, active_s: bool, active_v: bool, active_y: bool, active_t: bool) -> np.ndarray:
            s_tot = st + ss + sv + sy + sp
            mask = np.zeros((s_tot,), dtype=bool)
            off = 0
            if active_t:
                mask[off : off + st] = True
            off += st
            if active_s:
                mask[off : off + ss] = True
            off += ss
            if active_v:
                mask[off : off + sv] = True
            off += sv
            if active_y:
                mask[off : off + sy] = True
            # prefix slot stays masked off
            full_mask = np.concatenate([np.ones((n_frames,), dtype=bool), mask], axis=0)
            return np.where(full_mask, 0.0, -1e9).astype(np.float32).reshape(1, 1, 1, -1).repeat(n_frames, axis=2)

        bias_cond = _make_bias(
            text_state.shape[1], spk_state.shape[1], voice_state.shape[1], style_state.shape[1], 1,
            active_t=True, active_s=has_spk, active_v=has_voice, active_y=has_style,
        )
        bias_uncond = _make_bias(
            1, 1, 1, 1, 1,
            active_t=False, active_s=False, active_v=False, active_y=False,
        ) if use_cfg else None

        # 7. Euler RF-DiT integration (t: 1.0 -> 0.0)
        rng = np.random.default_rng(int(seed))
        x = rng.standard_normal((1, n_frames, latent_dim)).astype(np.float32)
        n_steps = max(1, int(steps))
        pos_off = np.array([0], dtype=np.int64)
        for i in range(n_steps):
            t_cur = 1.0 - float(i) / float(n_steps)
            t_nxt = 1.0 - float(i + 1) / float(n_steps)
            dt = t_cur - t_nxt
            t_emb = _irodori_timestep_emb(t_cur, t_dim)
            v_c = bs.call(
                "dit_velocity_step",
                {"x_t": x, "t_emb": t_emb, "pos_offset": pos_off, "attn_bias": bias_cond, "k_ctx": k_cond, "v_ctx": v_ctx_cond},
            )["velocity"]
            if use_cfg and bias_uncond is not None:
                v_u = bs.call(
                    "dit_velocity_step",
                    {"x_t": x, "t_emb": t_emb, "pos_offset": pos_off, "attn_bias": bias_uncond, "k_ctx": k_uncond, "v_ctx": v_uncond},
                )["velocity"]
                vel = v_u + float(cfg) * (v_c - v_u)
            else:
                vel = v_c
            x = (x - dt * vel).astype(np.float32)

        # 8. Chunked DACVAE decode (respecting max_dims T=150)
        max_dac = int((bs._fn_docs.get("dac_decode", {}).get("max_dims") or {}).get("T", 150))
        wav_parts: List[np.ndarray] = []
        chunk = max(16, max_dac)
        for i0 in range(0, n_frames, chunk):
            i1 = min(n_frames, i0 + chunk)
            y_part = bs.call("dac_decode", {"latent": x[:, i0:i1, :]})["wav"].reshape(-1)
            wav_parts.append(y_part)
        wav_out = np.concatenate(wav_parts, axis=0) if wav_parts else np.zeros((0,), dtype=np.float32)
        saved = _save_wav_mono(out_path, wav_out, sr)
        elapsed_s = time.perf_counter() - t0
        dur_s = float(len(wav_out)) / float(sr)
        rms = float(np.sqrt(np.mean(wav_out.astype(np.float64) ** 2))) if len(wav_out) else 0.0
        return {
            "task": "tts",
            "text": text,
            "output_path": str(saved),
            "sample_rate": sr,
            "frames": n_frames,
            "duration_s": round(dur_s, 3),
            "elapsed_s": round(elapsed_s, 3),
            "rtf": round((elapsed_s / dur_s) if dur_s > 0 else 0.0, 2),
            "rms": round(rms, 4),
            "steps": n_steps,
            "backend": bs.backend,
            "device_name": bs.device_name,
        }

    def run(
        self,
        bs: Any,
        bundle_dir: Path,
        *,
        text: Optional[str] = None,
        voice: Optional[str] = None,
        style: Optional[str] = None,
        ref_audio: Optional[Union[str, Path]] = None,
        steps: int = 16,
        cfg: float = 3.0,
        seed: int = 101,
        duration: float = 0.0,
        out_path: Optional[Union[str, Path]] = None,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        if not text:
            raise ValueError("TTS run requires text to synthesize (`kiri run <bundle> \"こんにちは\"`)")
        fns = set(bs.function_names)
        dest = Path(out_path) if out_path else Path("kiri_out.wav")
        if {"dit_velocity_step", "dac_decode"}.issubset(fns):
            return self._run_irodori(
                bs, bundle_dir, text=text, voice=voice, style=style,
                ref_audio=ref_audio, steps=steps, cfg=cfg, seed=seed,
                duration=duration, out_path=dest,
            )
        raise RuntimeError(
            f"TTS bundle functions {sorted(fns)} do not include a built-in standalone vocoder driver; "
            "use `kiri run --task tensor --function <fn>` to inspect individual stages."
        )


# ---------------------------------------------------------------------------
# 4. Generic Tensor Runner
# ---------------------------------------------------------------------------


def _parse_tensor_spec(spec_str: str, shape: Sequence[int], np_dt: Any, seed: int = 0) -> np.ndarray:
    s = str(spec_str).strip()
    low = s.lower()
    if low == "zeros":
        return np.zeros(tuple(shape), dtype=np_dt)
    if low == "ones":
        return np.ones(tuple(shape), dtype=np_dt)
    if low == "randn":
        rng = np.random.default_rng(seed)
        if np_dt in (np.int64, np.int32, np.int8, np.uint8):
            return rng.integers(0, 4, size=tuple(shape), dtype=np_dt)
        return rng.standard_normal(tuple(shape)).astype(np_dt)
    if ".npz:" in s:
        fpath, key = s.rsplit(":", 1)
        data = np.load(fpath)
        return np.asarray(data[key], dtype=np_dt)
    p = Path(s).expanduser()
    if p.is_file() and p.suffix == ".npy":
        return np.asarray(np.load(str(p)), dtype=np_dt)
    # Comma-separated numeric literals
    vals = [float(x.strip()) if np.issubdtype(np_dt, np.floating) else int(x.strip()) for x in s.split(",") if x.strip()]
    arr = np.asarray(vals, dtype=np_dt)
    if shape and int(arr.size) == int(np.prod(shape)):
        arr = arr.reshape(tuple(shape))
    return arr


def build_fn_inputs(
    fn_doc: Mapping[str, Any],
    in_specs: Mapping[str, Mapping[str, Any]],
    *,
    seq_len: Optional[int] = None,
    is_ar: bool = False,
    overrides: Optional[Mapping[str, str]] = None,
    seed: int = 0,
    random_floats: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, List[int]]]:
    """Resolve symbolic shapes and construct NumPy input feeds for a Graph IR function."""
    max_dims = fn_doc.get("max_dims", {}) or {}
    rng = np.random.default_rng(seed)
    ov = overrides or {}
    feeds: Dict[str, np.ndarray] = {}
    shapes: Dict[str, List[int]] = {}
    for name, spec in in_specs.items():
        sym_shape = spec.get("sym_shape") or spec.get("shape") or []
        resolved: List[int] = []
        for d in sym_shape:
            if isinstance(d, str):
                hi = int(max_dims.get(d, 16))
                val = int(seq_len) if seq_len is not None else (1 if is_ar else min(hi, 16))
                resolved.append(max(1, min(val, hi)))
            else:
                resolved.append(int(d))
        np_dt = IR_TO_NP_DTYPE.get(str(spec.get("dtype", "f32")).lower(), np.float32)
        if name in ov:
            feeds[name] = _parse_tensor_spec(ov[name], resolved, np_dt, seed=seed)
        elif np_dt in (np.int64, np.int32):
            feeds[name] = np.zeros(resolved, dtype=np_dt) if "pos" in name.lower() else np.ones(resolved, dtype=np_dt)
        elif np_dt in (np.int8, np.uint8):
            feeds[name] = np.zeros(resolved, dtype=np_dt)
        elif random_floats:
            feeds[name] = (rng.standard_normal(resolved) * 0.1).astype(np_dt)
        else:
            feeds[name] = np.zeros(resolved, dtype=np_dt)
        shapes[name] = resolved
    return feeds, shapes


@register_runner
class TensorRunner(BundleRunner):
    task = "tensor"
    description = "Generic single-function tensor execution"

    def run(
        self,
        bs: Any,
        bundle_dir: Path,
        *,
        function: Optional[str] = None,
        inputs: Optional[Sequence[str]] = None,
        seq_len: Optional[int] = None,
        seed: int = 0,
        out_path: Optional[Union[str, Path]] = None,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        _ = bundle_dir
        fn_name = function or bs.default_function
        overrides: Dict[str, str] = {}
        for item in (inputs or ()):
            if "=" not in item:
                raise ValueError(f"Expected --input NAME=SPEC, got {item!r}")
            k, v = item.split("=", 1)
            overrides[k.strip()] = v.strip()

        feeds, _ = build_fn_inputs(
            bs._fn_docs[fn_name],
            bs._input_specs[fn_name],
            seq_len=seq_len,
            overrides=overrides,
            seed=seed,
            random_floats=False,
        )

        t0 = time.perf_counter()
        outs = bs.call(fn_name, feeds)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        saved_to: Optional[str] = None
        if out_path:
            op = Path(out_path).expanduser()
            op.parent.mkdir(parents=True, exist_ok=True)
            if op.suffix == ".npy" and len(outs) == 1:
                np.save(str(op), next(iter(outs.values())))
            else:
                if op.suffix != ".npz":
                    op = op.with_suffix(".npz")
                np.savez(str(op), **outs)
            saved_to = str(op)

        summary: Dict[str, Any] = {}
        for k, arr in outs.items():
            a = np.asarray(arr)
            flat = a.reshape(-1)
            summary[k] = {
                "shape": list(a.shape),
                "dtype": str(a.dtype),
                "min": float(np.min(a)) if a.size else 0.0,
                "max": float(np.max(a)) if a.size else 0.0,
                "mean": float(np.mean(a)) if a.size else 0.0,
                "finite": bool(np.all(np.isfinite(a))),
                "preview": [round(float(x), 4) for x in flat[:6]],
            }

        return {
            "task": "tensor",
            "function": fn_name,
            "elapsed_ms": round(elapsed_ms, 3),
            "backend": bs.backend,
            "device_name": bs.device_name,
            "outputs": summary,
            "saved_to": saved_to,
        }
