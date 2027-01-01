"""KIRI v5.1 Lossless Reversible Preconditioner & Entropy Archive Codec (`KIRICDC1`).

Achieves 0.00pt accuracy loss (100% bit-exact `torch.equal` roundtrip) by
applying mathematically exact bijective preconditioners tailored to each KIRI
tensor family BEFORE entropy coding (`lzma` / `zlib` / optional `zstd`):

  1. **0-Byte Procedural E8 Shell-Rank Bijection (`e8_shell_rank`)**:
     For `e8_1p5` (k=3, 12-bit), `e8_2p0` (k=4, 16-bit), and `e8_2p5` (k=5, 20-bit),
     maps every E8 codeword to its stable norm-sorted shell rank (0 = origin,
     1..240 = shell-1 roots, ...) and splits ranks into byte planes `[hi | ... | lo]`.
     Because FWHT-rotated weights follow a Gaussian distribution, inner shells
     dominate heavily, slashing LZMA/zlib/zstd bitrate with ZERO codebook bytes stored.
     For `e8_3p0` (k=6, 24-bit), splits 24-bit words into 3 byte planes `[b2 | b1 | b0]`.
  2. **INT4 Symmetric Nibble Zigzag (`int4_nibble`)**:
     Unpacks packed `uint8` pairs into nibbles `0..15`, centers around 8, and applies
     zigzag mapping (`0, -1, +1, -2, +2 -> 0, 1, 2, 3, 4`) so zero-peaked W4 weights
     compress tightly.
  3. **INT8 Zigzag (`int8_zigzag`)**:
     Bijectively maps signed `int8` weights (`W8`, `QuantizedEmbedding`) into `uint8`
     symbols peaked at `0`.
  4. **Byte Shuffle (`byte_shuffle`)**:
     Groups exponent/sign bytes of FP16/BF16/FP32/INT16/INT32 tensors (`scales`,
     `scale_row`, `bias`, `LayerNorm`, `conv1`/`conv2`) contiguously.
  5. **Strict Per-Tensor No-Bloat Guard**:
     If `len(compressed) >= len(raw_bytes)`, stores the raw tensor uncompressed.
"""

from __future__ import annotations

import hashlib
import json
import lzma
import math
import os
import shutil
import struct
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from kiri.seed_vq import (
    _E8_MODE_TO_K,
    decode_e8_codes,
    pack_block_codes,
    unpack_block_codes,
)

MAGIC = b"KIRICDC1"
DEFAULT_ARCHIVE_FILENAME = "model.kiri.bin"

try:
    import zstandard as _zstd  # type: ignore[import-not-found]
except Exception:
    _zstd = None


# ---------------------------------------------------------------------------
# Dtype serialization helpers (preserves bfloat16, float16, int8, uint8, etc.)
# ---------------------------------------------------------------------------

_DTYPE_TO_STR: Dict[torch.dtype, str] = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float64: "float64",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.bool: "bool",
}
_STR_TO_DTYPE: Dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_STR.items()}

_E8_BITS_BY_K: Dict[int, int] = {3: 12, 4: 16, 5: 20, 6: 24}
_SHELL_RANK_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}


def _tensor_to_raw_bytes(t: torch.Tensor) -> bytes:
    tc = t.detach().cpu().contiguous()
    if tc.numel() == 0:
        return b""
    # View raw storage bytes via 1D reshape so 0-D scalars (e.g. num_batches_tracked) & bf16 serialize losslessly!
    return tc.reshape(-1).view(torch.uint8).numpy().tobytes()


def _expected_tensor_bytes(dtype: torch.dtype, shape: Tuple[int, ...]) -> Tuple[int, int]:
    for dim in shape:
        if int(dim) < 0:
            raise ValueError(f"Negative dimension in tensor shape: {shape}")
    numel = math.prod(int(d) for d in shape) if shape else 1
    elem_size = int(torch.empty((), dtype=dtype).element_size())
    return int(numel), int(numel * elem_size)


def _raw_bytes_to_tensor(raw: bytes, dtype: torch.dtype, shape: Tuple[int, ...]) -> torch.Tensor:
    expected_numel, expected_bytes = _expected_tensor_bytes(dtype, shape)
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Truncated or corrupted raw tensor payload: expected {expected_bytes} bytes "
            f"for {dtype}{shape}, got {len(raw)} bytes"
        )
    if expected_numel == 0:
        return torch.empty(shape, dtype=dtype)
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    return torch.from_numpy(arr).view(dtype).reshape(shape).contiguous()


# ---------------------------------------------------------------------------
# 1. Exact 0-Byte Procedural E8 Shell-Rank Bijection
# ---------------------------------------------------------------------------


def _get_e8_shell_rank_luts(k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Procedurally build & cache `(code_to_rank: int32, rank_to_code: int32)` for k in {3, 4, 5}."""
    if k in _SHELL_RANK_CACHE:
        return _SHELL_RANK_CACHE[k]
    if k not in (3, 4, 5):
        raise ValueError(f"Shell-rank LUT only defined for k in (3, 4, 5), got k={k}")
    n_codes = 1 << (4 * k)
    chunk = 65536
    norms_parts: List[np.ndarray] = []
    for start in range(0, n_codes, chunk):
        end = min(n_codes, start + chunk)
        c_t = torch.arange(start, end, dtype=torch.int64)
        u = decode_e8_codes(c_t, k=k, dtype=torch.float32)
        n2 = (u * u).sum(dim=-1).numpy()
        # Quantize exact squared norm (E8 points live in E8+0.25 => 8*||u||^2 is exact int!)
        n2_key = np.rint(n2 * 8.0).astype(np.int64)
        norms_parts.append(n2_key)
    norms_all = np.concatenate(norms_parts, axis=0)
    # Deterministic stable sort by (norm2, codeword) -> guaranteed exact bijection!
    rank_to_code = np.argsort(norms_all, kind="stable").astype(np.int32)
    code_to_rank = np.empty(n_codes, dtype=np.int32)
    code_to_rank[rank_to_code] = np.arange(n_codes, dtype=np.int32)
    _SHELL_RANK_CACHE[k] = (code_to_rank, rank_to_code)
    return code_to_rank, rank_to_code


def _unpack_codes_np(packed: np.ndarray, n_blocks: int, bpb: int) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(packed))
    return unpack_block_codes(t, n_blocks, bpb).numpy().astype(np.int32, copy=False)


def _pack_codes_np(codes: np.ndarray, bpb: int) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(codes, dtype=np.int64))
    return pack_block_codes(t, bpb).numpy().astype(np.uint8, copy=False)


def e8_shell_rank_encode(packed: torch.Tensor, k: int, n_blocks: int) -> Tuple[bytes, Dict[str, Any]]:
    """Map packed E8 codes `(n_out, packed_bytes)` -> byte-planed shell-rank stream."""
    bpb = _E8_BITS_BY_K[int(k)]
    arr = packed.detach().cpu().contiguous().numpy()
    codes = _unpack_codes_np(arr, int(n_blocks), bpb)  # (n_out, n_blocks)
    if k in (3, 4, 5):
        code_to_rank, _ = _get_e8_shell_rank_luts(k)
        ranks = code_to_rank[codes].reshape(-1).astype(np.uint32, copy=False)
        use_lut = True
    else:
        # k == 6 (24-bit): byte-plane split directly (avoid 16M-entry LUT)
        ranks = codes.reshape(-1).astype(np.uint32, copy=False)
        use_lut = False

    n_planes = (bpb + 7) // 8
    planes: List[bytes] = []
    for p in range(n_planes - 1, -1, -1):
        shift = p * 8
        plane = ((ranks >> shift) & 0xFF).astype(np.uint8)
        planes.append(plane.tobytes())
    payload = b"".join(planes)
    meta = {
        "k": int(k),
        "bpb": int(bpb),
        "n_blocks": int(n_blocks),
        "n_planes": int(n_planes),
        "use_lut": bool(use_lut),
    }
    return payload, meta


def e8_shell_rank_decode(payload: bytes, shape: Tuple[int, ...], meta: Dict[str, Any]) -> torch.Tensor:
    """Exact inverse of `e8_shell_rank_encode` -> `uint8[n_out, packed_bytes]`."""
    k = int(meta["k"])
    bpb = int(meta["bpb"])
    n_blocks = int(meta["n_blocks"])
    n_planes = int(meta["n_planes"])
    use_lut = bool(meta.get("use_lut", k in (3, 4, 5)))
    if len(shape) != 2 or n_blocks < 0 or n_planes <= 0:
        raise ValueError(f"Invalid e8_shell_rank metadata: shape={shape}, meta={meta}")
    n_out = int(shape[0])
    total = n_out * n_blocks
    expected_len = total * n_planes
    if len(payload) != expected_len:
        raise ValueError(
            f"Corrupted e8_shell_rank payload: expected {expected_len} bytes, got {len(payload)}"
        )

    ranks = np.zeros(total, dtype=np.uint32)
    off = 0
    for idx, p in enumerate(range(n_planes - 1, -1, -1)):
        plane = np.frombuffer(payload, dtype=np.uint8, count=total, offset=off)
        off += total
        ranks |= plane.astype(np.uint32) << (p * 8)

    if use_lut:
        if k not in (3, 4, 5):
            raise ValueError(f"Unsupported e8_shell_rank LUT level k={k}")
        _, rank_to_code = _get_e8_shell_rank_luts(k)
        if ranks.size > 0 and int(ranks.max()) >= len(rank_to_code):
            raise ValueError(f"Corrupted e8_shell_rank index >= {len(rank_to_code)}")
        codes = rank_to_code[ranks.astype(np.int32)].reshape(n_out, n_blocks)
    else:
        codes = ranks.astype(np.int32).reshape(n_out, n_blocks)

    packed = _pack_codes_np(codes, bpb)
    if packed.size != math.prod(int(s) for s in shape):
        raise ValueError(f"Decoded E8 packed size mismatch for shape {shape}")
    return torch.from_numpy(packed.copy()).reshape(shape).contiguous()


# ---------------------------------------------------------------------------
# 2. INT4 Nibble Zigzag, INT8 Zigzag, and Byte Shuffle
# ---------------------------------------------------------------------------


def int4_nibble_encode(packed: torch.Tensor) -> bytes:
    """Unpack packed uint8 nibble pairs `(lo, hi)` and zigzag around 8 -> uint8 in `0..15`."""
    arr = packed.detach().cpu().contiguous().numpy().reshape(-1)
    lo = (arr & 0x0F).astype(np.int32)
    hi = ((arr >> 4) & 0x0F).astype(np.int32)
    nib = np.empty(arr.size * 2, dtype=np.int32)
    nib[0::2] = lo
    nib[1::2] = hi
    d = nib - 8
    zz = ((d << 1) ^ (d >> 31)).astype(np.uint8)
    return zz.tobytes()


def int4_nibble_decode(payload: bytes, shape: Tuple[int, ...]) -> torch.Tensor:
    """Exact inverse of `int4_nibble_encode` -> packed `uint8` tensor of `shape`."""
    expected_len = (math.prod(int(s) for s in shape) if shape else 1) * 2
    if len(payload) != expected_len:
        raise ValueError(
            f"Corrupted int4_nibble payload: expected {expected_len} bytes, got {len(payload)}"
        )
    zz = np.frombuffer(payload, dtype=np.uint8).astype(np.int32)
    d = (zz >> 1) ^ -(zz & 1)
    nib = (d + 8).astype(np.uint8)
    lo = nib[0::2]
    hi = nib[1::2]
    packed = (lo | (hi << 4)).astype(np.uint8)
    return torch.from_numpy(packed.copy()).reshape(shape).contiguous()


def int8_zigzag_encode(t: torch.Tensor) -> bytes:
    """Bijective signed int8 -> uint8 zigzag (`0, -1, +1, -2, +2 -> 0, 1, 2, 3, 4`)."""
    arr = t.detach().cpu().contiguous().numpy().reshape(-1).astype(np.int16)
    zz = ((arr << 1) ^ (arr >> 15)).astype(np.uint8)
    return zz.tobytes()


def int8_zigzag_decode(payload: bytes, shape: Tuple[int, ...]) -> torch.Tensor:
    """Exact inverse of `int8_zigzag_encode` -> `int8` tensor of `shape`."""
    expected_len = math.prod(int(s) for s in shape) if shape else 1
    if len(payload) != expected_len:
        raise ValueError(
            f"Corrupted int8_zigzag payload: expected {expected_len} bytes, got {len(payload)}"
        )
    zz = np.frombuffer(payload, dtype=np.uint8).astype(np.int16)
    val = ((zz >> 1) ^ -(zz & 1)).astype(np.int8)
    return torch.from_numpy(val.copy()).reshape(shape).contiguous()


def byte_shuffle_encode(t: torch.Tensor) -> Tuple[bytes, int]:
    """Group bytes by position `(N, itemsize) -> (itemsize, N)` for multi-byte tensors."""
    itemsize = int(t.element_size())
    raw = _tensor_to_raw_bytes(t)
    if itemsize <= 1 or len(raw) == 0:
        return raw, itemsize
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, itemsize)
    return np.ascontiguousarray(arr.T).tobytes(), itemsize


def byte_shuffle_decode(payload: bytes, dtype: torch.dtype, shape: Tuple[int, ...], itemsize: int) -> torch.Tensor:
    """Exact inverse of `byte_shuffle_encode`."""
    _expected_numel, expected_bytes = _expected_tensor_bytes(dtype, shape)
    if len(payload) != expected_bytes:
        raise ValueError(
            f"Corrupted byte_shuffle payload: expected {expected_bytes} bytes, got {len(payload)}"
        )
    if itemsize <= 1 or len(payload) == 0:
        return _raw_bytes_to_tensor(payload, dtype, shape)
    if itemsize != int(torch.empty((), dtype=dtype).element_size()):
        raise ValueError(f"Mismatched byte_shuffle itemsize={itemsize} for dtype={dtype}")
    arr = np.frombuffer(payload, dtype=np.uint8).reshape(itemsize, -1)
    unshuf = np.ascontiguousarray(arr.T).tobytes()
    return _raw_bytes_to_tensor(unshuf, dtype, shape)


# ---------------------------------------------------------------------------
# 3. Entropy Codec Backends
# ---------------------------------------------------------------------------


def _validate_codec(codec: str) -> str:
    c = str(codec or "none").lower().strip()
    if c == "auto":
        c = "lzma"
    if c not in ("none", "lzma", "zlib", "zstd"):
        raise ValueError(f"Unsupported compression codec: {codec!r}")
    if c == "zstd" and _zstd is None:
        raise ImportError("zstandard is not installed; use codec='lzma' or 'zlib'.")
    return c


def _compress_bytes(data: bytes, codec: str, preset: int) -> Tuple[bytes, str]:
    c = _validate_codec(codec)
    if len(data) == 0 or c == "none":
        return data, "none"
    if c == "lzma":
        return lzma.compress(data, format=lzma.FORMAT_XZ, preset=max(0, min(9, int(preset)))), "lzma"
    if c == "zlib":
        return zlib.compress(data, level=max(1, min(9, int(preset)))), "zlib"
    cctx = _zstd.ZstdCompressor(level=max(1, min(22, int(preset))))
    return cctx.compress(data), "zstd"


def _decompress_bytes(data: bytes, codec: str) -> bytes:
    if codec == "none" or len(data) == 0:
        return data
    if codec == "lzma":
        return lzma.decompress(data)
    if codec == "zlib":
        return zlib.decompress(data)
    if codec == "zstd":
        if _zstd is None:
            raise ImportError("zstandard is required to load a zstd-compressed KIRI archive.")
        dctx = _zstd.ZstdDecompressor()
        return dctx.decompress(data)
    raise ValueError(f"Unsupported compression codec in archive: {codec!r}")


# ---------------------------------------------------------------------------
# 4. Tensor Classification & Archive Save / Load
# ---------------------------------------------------------------------------


def _infer_e8_info(key: str, tensor: torch.Tensor, module_descriptors: Optional[Dict[str, Dict[str, Any]]]) -> Optional[Tuple[int, int]]:
    """Return `(k, n_blocks)` if `key` is an E8 SeedVQ `.codes` tensor, else `None`."""
    if not key.endswith(".codes") or tensor.dtype != torch.uint8 or tensor.ndim != 2:
        return None
    if not module_descriptors:
        return None
    mod_path = key[: -len(".codes")]
    desc = module_descriptors.get(mod_path)
    if not desc or desc.get("type") not in ("SeedVQLinear", "SeedVQConv1d"):
        return None
    spec = desc.get("spec") or {}
    mode = str(spec.get("mode", ""))
    if mode not in _E8_MODE_TO_K:
        return None
    k = _E8_MODE_TO_K[mode]
    if k < 3:
        return None
    b_dim = int(spec.get("block_dim", 8))
    if desc["type"] == "SeedVQLinear":
        n_in = int(desc["in_features"])
    else:
        ks = desc.get("kernel_size", 1)
        kv = int(ks[0]) if isinstance(ks, list) else int(ks)
        n_in = (int(desc["in_channels"]) // max(1, int(desc.get("groups", 1)))) * kv
    n_blocks = int(math.ceil(n_in / max(1, b_dim)))
    return k, n_blocks


def _choose_transform(
    key: str,
    tensor: torch.Tensor,
    module_descriptors: Optional[Dict[str, Dict[str, Any]]],
) -> Tuple[str, bytes, Dict[str, Any]]:
    if tensor.numel() == 0:
        return "raw", b"", {}

    e8_info = _infer_e8_info(key, tensor, module_descriptors)
    if e8_info is not None:
        k, n_blocks = e8_info
        payload, meta = e8_shell_rank_encode(tensor, k=k, n_blocks=n_blocks)
        # Safety check: guarantee bit-exactness even for unusual trailing padding bits
        chk = e8_shell_rank_decode(payload, tuple(int(s) for s in tensor.shape), meta)
        if torch.equal(chk, tensor.detach().cpu().contiguous()):
            return "e8_shell_rank", payload, meta

    if key.endswith(".qweight_packed") and tensor.dtype == torch.uint8:
        return "int4_nibble", int4_nibble_encode(tensor), {}

    if tensor.dtype == torch.int8:
        return "int8_zigzag", int8_zigzag_encode(tensor), {}

    itemsize = int(tensor.element_size())
    if itemsize in (2, 4, 8):
        payload, it_sz = byte_shuffle_encode(tensor)
        return "byte_shuffle", payload, {"itemsize": it_sz}

    return "raw", _tensor_to_raw_bytes(tensor), {}


def save_compressed_state_dict(
    tensors: Dict[str, torch.Tensor],
    out_path: str | Path,
    *,
    module_descriptors: Optional[Dict[str, Dict[str, Any]]] = None,
    codec: str = "lzma",
    preset: int = 6,
) -> Dict[str, Any]:
    """Save a state dict losslessly and atomically to a `KIRICDC1` binary archive."""
    t0 = time.perf_counter()
    resolved_codec = _validate_codec(codec)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    manifest_tensors: List[Dict[str, Any]] = []
    chunks: List[bytes] = []
    raw_total = 0
    comp_total = 0
    by_transform: Dict[str, Dict[str, int]] = {}
    cur_offset = 0
    payload_hasher = hashlib.sha256()

    for key, t in tensors.items():
        tc = t.detach().cpu().contiguous()
        dt_str = _DTYPE_TO_STR.get(tc.dtype)
        if dt_str is None:
            raise TypeError(f"Unsupported tensor dtype {tc.dtype} for key '{key}'")
        shape = [int(s) for s in tc.shape]
        raw_bytes = _tensor_to_raw_bytes(tc)
        raw_len = len(raw_bytes)
        raw_crc32 = zlib.crc32(raw_bytes) & 0xFFFFFFFF
        raw_total += raw_len

        transform, pre_bytes, t_meta = _choose_transform(key, tc, module_descriptors)
        comp_bytes, used_codec = _compress_bytes(pre_bytes, codec=resolved_codec, preset=preset)

        # Strict per-tensor monotonic no-bloat guard
        if raw_len == 0 or len(comp_bytes) >= raw_len:
            transform = "raw"
            used_codec = "none"
            t_meta = {}
            final_bytes = raw_bytes
        else:
            final_bytes = comp_bytes

        comp_len = len(final_bytes)
        comp_total += comp_len
        if final_bytes:
            payload_hasher.update(final_bytes)
        stat = by_transform.setdefault(transform, {"count": 0, "raw": 0, "comp": 0})
        stat["count"] += 1
        stat["raw"] += raw_len
        stat["comp"] += comp_len

        manifest_tensors.append({
            "key": key,
            "dtype": dt_str,
            "shape": shape,
            "transform": transform,
            "transform_meta": t_meta,
            "codec": used_codec,
            "raw_bytes": raw_len,
            "comp_bytes": comp_len,
            "offset": cur_offset,
            "crc32": int(raw_crc32),
        })
        chunks.append(final_bytes)
        cur_offset += comp_len

    header_json = json.dumps(
        {
            "version": 1,
            "codec": resolved_codec,
            "preset": int(preset),
            "raw_bytes": int(raw_total),
            "compressed_bytes": int(comp_total),
            "payload_sha256": payload_hasher.hexdigest(),
            "tensors": manifest_tensors,
        },
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")

    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(MAGIC)
            f.write(struct.pack("<Q", len(header_json)))
            f.write(header_json)
            for ch in chunks:
                if ch:
                    f.write(ch)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(path))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    file_bytes = int(path.stat().st_size)
    elapsed_s = time.perf_counter() - t0
    return {
        "codec": resolved_codec,
        "preset": int(preset),
        "raw_bytes": int(raw_total),
        "compressed_bytes": int(comp_total),
        "archive_file_bytes": file_bytes,
        "ratio": float(file_bytes / max(1, raw_total)),
        "payload_ratio": float(comp_total / max(1, raw_total)),
        "num_tensors": len(manifest_tensors),
        "by_transform": by_transform,
        "elapsed_s": round(elapsed_s, 3),
    }


def load_compressed_state_dict(archive_path: str | Path) -> Dict[str, torch.Tensor]:
    """Load a `KIRICDC1` archive into an exact bit-identical CPU state dict with integrity checks."""
    path = Path(archive_path)
    with path.open("rb") as f:
        magic = f.read(len(MAGIC))
        if magic != MAGIC:
            raise ValueError(f"Invalid KIRI codec archive magic in {path}: {magic!r}")
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) != 8:
            raise ValueError(f"Truncated KIRI codec archive header length in {path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_raw)
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(
                f"Truncated KIRI codec archive header in {path}: expected {hdr_len} bytes, got {len(hdr_bytes)}"
            )
        header = json.loads(hdr_bytes.decode("utf-8"))
        if header.get("version") != 1:
            raise ValueError(f"Unsupported KIRI codec archive version: {header.get('version')!r}")
        blob = f.read()

    if "compressed_bytes" in header and len(blob) != int(header["compressed_bytes"]):
        raise ValueError(
            f"KIRI codec archive payload length mismatch in {path}: "
            f"expected {int(header['compressed_bytes'])} bytes, got {len(blob)} bytes"
        )
    expected_sha = header.get("payload_sha256")
    if expected_sha is not None:
        actual_sha = hashlib.sha256(blob).hexdigest()
        if actual_sha != str(expected_sha):
            raise ValueError(
                f"KIRI codec archive SHA-256 mismatch in {path}: expected {expected_sha}, got {actual_sha}"
            )

    entries = header.get("tensors")
    if not isinstance(entries, list):
        raise ValueError(f"Invalid tensor manifest in KIRI codec archive {path}")

    out: Dict[str, torch.Tensor] = {}
    seen_keys: set[str] = set()
    for entry in entries:
        key = str(entry["key"])
        if key in seen_keys:
            raise ValueError(f"Duplicate tensor key '{key}' in KIRI codec archive {path}")
        seen_keys.add(key)

        dt_str = entry["dtype"]
        if dt_str not in _STR_TO_DTYPE:
            raise ValueError(f"Unknown dtype '{dt_str}' for key '{key}' in {path}")
        dtype = _STR_TO_DTYPE[dt_str]
        shape = tuple(int(s) for s in entry["shape"])
        _exp_numel, exp_raw_bytes = _expected_tensor_bytes(dtype, shape)
        decl_raw_bytes = int(entry.get("raw_bytes", exp_raw_bytes))
        if decl_raw_bytes != exp_raw_bytes:
            raise ValueError(
                f"Declared raw_bytes mismatch for key '{key}' in {path}: "
                f"declared={decl_raw_bytes}, expected={exp_raw_bytes}"
            )

        transform = entry["transform"]
        t_meta = entry.get("transform_meta") or {}
        used_codec = entry["codec"]
        off = int(entry["offset"])
        clen = int(entry["comp_bytes"])
        if off < 0 or clen < 0 or off + clen > len(blob):
            raise ValueError(
                f"Out-of-bounds payload slice for key '{key}' in {path}: "
                f"offset={off}, comp_bytes={clen}, blob_len={len(blob)}"
            )
        comp_slice = blob[off : off + clen]
        pre_bytes = _decompress_bytes(comp_slice, used_codec)

        if transform == "e8_shell_rank":
            t = e8_shell_rank_decode(pre_bytes, shape, t_meta)
        elif transform == "int4_nibble":
            t = int4_nibble_decode(pre_bytes, shape)
        elif transform == "int8_zigzag":
            t = int8_zigzag_decode(pre_bytes, shape)
        elif transform == "byte_shuffle":
            t = byte_shuffle_decode(pre_bytes, dtype, shape, int(t_meta.get("itemsize", 2)))
        elif transform == "raw":
            t = _raw_bytes_to_tensor(pre_bytes, dtype, shape)
        else:
            raise ValueError(f"Unknown transform '{transform}' for key '{key}'")

        if tuple(int(s) for s in t.shape) != shape or t.dtype != dtype:
            raise ValueError(
                f"Decoded tensor metadata mismatch for key '{key}': "
                f"got {t.dtype}{tuple(t.shape)}, expected {dtype}{shape}"
            )
        expected_crc = entry.get("crc32")
        if expected_crc is not None:
            actual_crc = zlib.crc32(_tensor_to_raw_bytes(t)) & 0xFFFFFFFF
            if actual_crc != (int(expected_crc) & 0xFFFFFFFF):
                raise ValueError(
                    f"CRC32 checksum mismatch for key '{key}' in {path}: "
                    f"expected {int(expected_crc):#x}, got {actual_crc:#x}"
                )
        out[key] = t
    return out
