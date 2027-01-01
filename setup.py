"""Build configuration for `kiri-opt` (library `import kiri` + CLI `kiri`).

Automatically builds the C++23 Graph IR optimizer shared library
(`libkiri_optimizer.{dylib,so}` / `kiri_optimizer.dll`) into
`kiri/optimizer/_lib/` during wheel builds, producing a platform-tagged
`py3-none-<platform>` wheel covering Python 3.10+.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py
from setuptools.command.sdist import sdist as _sdist

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover - setuptools < 70.1
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:  # pragma: no cover
        _bdist_wheel = None

try:
    from setuptools.command.editable_wheel import editable_wheel as _editable_wheel
except ImportError:  # pragma: no cover - older setuptools
    _editable_wheel = None

try:
    from setuptools.command.develop import develop as _develop
except ImportError:  # pragma: no cover
    _develop = None

REPO_ROOT = Path(__file__).resolve().parent
PKG_SRC = REPO_ROOT / "kiri"
ENGINE_DIR = REPO_ROOT / "engine"

_RUNTIME_HEADERS: Tuple[str, ...] = (
    "include/kiri_runtime.h",
    "core/kiri_graph_ir.hpp",
    "core/kiri_safetensors.hpp",
    "core/kiri_wasm_compat.hpp",
)

_SDIST_ENGINE_GLOBS: Tuple[str, ...] = (
    "CMakeLists.txt",
    "include/*.h",
    "src/*.hpp",
    "src/*.cpp",
    "src/passes/*.hpp",
    "src/passes/*.cpp",
)


def _shared_lib_name() -> str:
    sysname = platform.system()
    if sysname == "Darwin":
        return "libkiri_optimizer.dylib"
    if sysname == "Windows":
        return "kiri_optimizer.dll"
    return "libkiri_optimizer.so"


def _locate_runtime_headers_root() -> Optional[Path]:
    env_dir = os.environ.get("KIRI_RUNTIME_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser().resolve())
    candidates.extend([
        REPO_ROOT / "_kiri_runtime_headers",
        REPO_ROOT.parent / "kiri-runtime",
    ])
    for cand in candidates:
        if (cand / "core" / "kiri_graph_ir.hpp").is_file():
            return cand
    return None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "on", "yes")


def _native_arch_flag() -> str:
    return "ON" if _env_bool("KIRI_OPTIMIZER_NATIVE_ARCH", False) else "OFF"


def _use_blas_flag() -> str:
    default = platform.system() == "Darwin"
    return "ON" if _env_bool("KIRI_OPTIMIZER_USE_BLAS", default) else "OFF"


def _needs_rebuild(out_lib: Path) -> bool:
    if os.environ.get("KIRI_FORCE_NATIVE_REBUILD") == "1":
        return True
    if not out_lib.is_file():
        return True
    lib_mtime = out_lib.stat().st_mtime
    for pat in _SDIST_ENGINE_GLOBS:
        for p in ENGINE_DIR.glob(pat):
            if p.is_file() and p.stat().st_mtime > lib_mtime:
                return True
    quant_cpp = PKG_SRC / "kernels" / "cpu" / "kiri_cpu_quant_kernels.cpp"
    if quant_cpp.is_file() and quant_cpp.stat().st_mtime > lib_mtime:
        return True
    return False


def _build_with_cmake(out_lib: Path) -> bool:
    cmake = shutil.which("cmake")
    if not cmake or not (ENGINE_DIR / "CMakeLists.txt").is_file():
        return False

    lib_name = out_lib.name
    native_arch = _native_arch_flag()
    use_blas = _use_blas_flag()
    rt_root = _locate_runtime_headers_root()

    with tempfile.TemporaryDirectory(prefix="kiri_opt_cmake_") as td:
        build_dir = Path(td)
        cfg_cmd: List[str] = [
            cmake,
            "-S",
            str(ENGINE_DIR),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DKIRI_OPTIMIZER_BUILD_SHARED=ON",
            "-DKIRI_OPTIMIZER_BUILD_STATIC=OFF",
            "-DKIRI_OPTIMIZER_BUILD_TESTS=OFF",
            f"-DKIRI_OPTIMIZER_NATIVE_ARCH={native_arch}",
            f"-DKIRI_OPTIMIZER_USE_BLAS={use_blas}",
        ]
        if rt_root is not None:
            cfg_cmd.append(f"-DKIRI_RUNTIME_DIR={rt_root}")
        osx_arch = os.environ.get("CMAKE_OSX_ARCHITECTURES")
        if osx_arch:
            cfg_cmd.append(f"-DCMAKE_OSX_ARCHITECTURES={osx_arch}")
        osx_dep = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
        if osx_dep:
            cfg_cmd.append(f"-DCMAKE_OSX_DEPLOYMENT_TARGET={osx_dep}")

        proc = subprocess.run(cfg_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[kiri-opt] CMake configure failed:\n{proc.stdout}\n{proc.stderr}")
            return False

        jobs = str(max(1, os.cpu_count() or 1))
        bld_cmd = [
            cmake,
            "--build",
            str(build_dir),
            "--target",
            "kiri_optimizer",
            "--config",
            "Release",
            "-j",
            jobs,
        ]
        proc2 = subprocess.run(bld_cmd, capture_output=True, text=True)
        if proc2.returncode != 0:
            print(f"[kiri-opt] CMake build failed:\n{proc2.stdout}\n{proc2.stderr}")
            return False

        candidates = [
            build_dir / lib_name,
            build_dir / "Release" / lib_name,
            build_dir / "lib" / lib_name,
            build_dir / "bin" / lib_name,
        ]
        for cand in candidates:
            if cand.is_file():
                out_lib.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cand, out_lib)
                return True
    return False


def _build_native_optimizer(
    build_lib_dir: Optional[Path] = None,
    *,
    require_lib: bool = False,
) -> None:
    if os.environ.get("KIRI_SKIP_NATIVE_BUILD") == "1":
        return
    if not _env_bool("KIRI_REQUIRE_NATIVE", True):
        require_lib = False

    out_lib = PKG_SRC / "optimizer" / "_lib" / _shared_lib_name()
    stamp = REPO_ROOT / "build" / f".{out_lib.name}.target"
    arch = os.environ.get("CMAKE_OSX_ARCHITECTURES") or platform.machine()
    deployment = os.environ.get("MACOSX_DEPLOYMENT_TARGET", "")
    target = f"{arch} native={_native_arch_flag()} blas={_use_blas_flag()} {deployment}".strip().encode()

    if (ENGINE_DIR / "CMakeLists.txt").is_file():
        if _needs_rebuild(out_lib) or not stamp.is_file() or stamp.read_bytes() != target:
            ok = _build_with_cmake(out_lib)
            if ok:
                stamp.parent.mkdir(parents=True, exist_ok=True)
                stamp.write_bytes(target)
            elif require_lib:
                raise RuntimeError(
                    f"Failed to build native optimizer library {out_lib.name} from {ENGINE_DIR}"
                )
    elif require_lib and not out_lib.is_file():
        raise RuntimeError(
            f"Could not locate C++23 optimizer sources at {ENGINE_DIR} "
            f"and prebuilt {out_lib.name} is missing."
        )

    if build_lib_dir is not None and out_lib.is_file():
        dst_lib = build_lib_dir / "kiri" / "optimizer" / "_lib" / out_lib.name
        dst_lib.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_lib, dst_lib)


class BinaryDistribution(Distribution):
    """Mark distribution as non-pure so wheels receive OS/arch platform tags."""

    def has_ext_modules(self) -> bool:
        return True


class BuildPy(_build_py):
    def run(self) -> None:
        _build_native_optimizer(None, require_lib=True)
        super().run()
        if self.build_lib:
            _build_native_optimizer(Path(self.build_lib), require_lib=True)


class SDist(_sdist):
    """Stage C++23 optimizer sources + kiri-runtime headers into self-contained sdist."""

    def make_release_tree(self, base_dir: str, files: List[str]) -> None:
        super().make_release_tree(base_dir, files)
        base = Path(base_dir)
        # Never ship host platform shared libraries inside a source distribution.
        stale_lib_dir = base / "kiri" / "optimizer" / "_lib"
        if stale_lib_dir.is_dir():
            shutil.rmtree(stale_lib_dir)

        for pat in _SDIST_ENGINE_GLOBS:
            for src in ENGINE_DIR.glob(pat):
                if src.is_file():
                    rel = src.relative_to(REPO_ROOT)
                    dst = base / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)

        for rel in ("LICENSE", "README.md"):
            src = REPO_ROOT / rel
            if src.is_file():
                shutil.copy2(src, base / rel)

        rt_root = _locate_runtime_headers_root()
        if rt_root is not None:
            dst_rt = base / "_kiri_runtime_headers"
            for rel in _RUNTIME_HEADERS:
                src = rt_root / rel
                if src.is_file():
                    dst = dst_rt / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)


cmdclass = {
    "build_py": BuildPy,
    "sdist": SDist,
}

if _bdist_wheel is not None:

    class BdistWheel(_bdist_wheel):
        def finalize_options(self) -> None:
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self) -> Tuple[str, str, str]:
            _python, _abi, plat = super().get_tag()
            if plat.endswith("_universal2"):
                lib = Path(self.bdist_dir) / "kiri" / "optimizer" / "_lib" / "libkiri_optimizer.dylib"
                if lib.is_file():
                    archs = subprocess.check_output(["lipo", "-archs", str(lib)], text=True).split()
                    if len(archs) == 1 and archs[0] in ("arm64", "x86_64"):
                        plat = plat.removesuffix("universal2") + archs[0]
            return ("py3", "none", plat)

    cmdclass["bdist_wheel"] = BdistWheel

if _editable_wheel is not None:

    class EditableWheel(_editable_wheel):
        def run(self) -> None:
            _build_native_optimizer(None, require_lib=False)
            super().run()

    cmdclass["editable_wheel"] = EditableWheel

if _develop is not None:

    class Develop(_develop):
        def run(self) -> None:
            _build_native_optimizer(None, require_lib=False)
            super().run()

    cmdclass["develop"] = Develop


setup(distclass=BinaryDistribution, cmdclass=cmdclass)
