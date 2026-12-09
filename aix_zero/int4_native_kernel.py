"""Compiled C++ / ctypes int4 dequantization kernel with pure-PyTorch fallback.

Compiles a lightweight shared library using ``/usr/bin/clang++ -O3 -shared -fPIC``
(zero dependency on Ninja or PyTorch C++ headers) and loads it via ``ctypes``.
Falls back seamlessly to PyTorch LUT dequantization if no C++ compiler is
available or compilation fails.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

import torch

_CPP_SOURCE = r"""
#include <cstdint>
#include <cstddef>

extern "C" {

void dequantize_int4_u8_f32(
    const uint8_t* __restrict__ packed,
    const float* __restrict__ scales,
    float* __restrict__ out,
    int64_t out_features,
    int64_t packed_cols,
    int64_t in_features,
    int64_t group_size,
    int64_t n_groups
) {
    // Symmetric signed int4 packed 2-per-byte:
    //   low nibble  = (b & 0x0F) - 8
    //   high nibble = ((b >> 4) & 0x0F) - 8
    //   col = pc * 2 (+0 or +1), group = col / group_size
    for (int64_t row = 0; row < out_features; ++row) {
        const uint8_t* row_packed = packed + row * packed_cols;
        const float* row_scales = scales + row * n_groups;
        float* row_out = out + row * in_features;
        for (int64_t pc = 0; pc < packed_cols; ++pc) {
            const uint8_t b = row_packed[pc];
            const int64_t c0 = pc * 2;
            const int64_t c1 = c0 + 1;
            const int32_t q0 = static_cast<int32_t>(b & 0x0F) - 8;
            const float s0 = row_scales[c0 / group_size];
            row_out[c0] = static_cast<float>(q0) * s0;
            if (c1 < in_features) {
                const int32_t q1 = static_cast<int32_t>((b >> 4) & 0x0F) - 8;
                const float s1 = row_scales[c1 / group_size];
                row_out[c1] = static_cast<float>(q1) * s1;
            }
        }
    }
}

} // extern "C"
"""

_KERNEL_LIB: Optional[ctypes.CDLL] = None
_KERNEL_TRIED: bool = False
_KERNEL_FN: Optional[Callable] = None


def _default_cache_dir() -> Path:
    base = os.environ.get("AIX_KERNEL_CACHE")
    if base:
        return Path(base)
    return Path.home() / ".cache" / "aix_zero"


def _compile_or_load_lib() -> Optional[ctypes.CDLL]:
    global _KERNEL_LIB, _KERNEL_TRIED, _KERNEL_FN
    if _KERNEL_TRIED:
        return _KERNEL_LIB
    _KERNEL_TRIED = True

    cxx = shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        return None

    ext = ".dylib" if sys.platform == "darwin" else ".so"
    src_hash = hashlib.sha256(_CPP_SOURCE.encode("utf-8")).hexdigest()[:12]
    cache_dir = _default_cache_dir()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None

    lib_path = cache_dir / f"int4_kernel_{src_hash}{ext}"
    src_path = cache_dir / f"int4_kernel_{src_hash}.cpp"

    if not lib_path.exists():
        tmp_lib = cache_dir / f".tmp_int4_kernel_{os.getpid()}_{src_hash}{ext}"
        try:
            src_path.write_text(_CPP_SOURCE, encoding="utf-8")
            cmd = [cxx, "-O3", "-shared", "-fPIC", "-std=c++17", str(src_path), "-o", str(tmp_lib)]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
            os.replace(tmp_lib, lib_path)
        except Exception:
            if tmp_lib.exists():
                try:
                    tmp_lib.unlink()
                except OSError:
                    pass
            return None

    try:
        lib = ctypes.CDLL(str(lib_path))
        fn = lib.dequantize_int4_u8_f32
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
        ]
        fn.restype = None
        _KERNEL_LIB = lib
        _KERNEL_FN = fn
        return lib
    except Exception:
        return None


def native_kernel_available() -> bool:
    """Return True if the compiled C++ int4 kernel is available and loaded."""
    return _compile_or_load_lib() is not None and _KERNEL_FN is not None


def dequantize_int4_native(
    packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    in_features: int,
    group_size: int,
    dtype: torch.dtype = torch.float32,
) -> Optional[torch.Tensor]:
    """Dequantize packed uint8 int4 weights on CPU using the compiled C++ kernel.

    Returns ``None`` if the native kernel is unavailable or inputs are not on CPU,
    so callers can fall back cleanly to pure PyTorch.
    """
    if packed.device.type != "cpu" or scales.device.type != "cpu":
        return None
    if _compile_or_load_lib() is None or _KERNEL_FN is None:
        return None

    packed_c = packed.contiguous()
    scales_f = scales.to(dtype=torch.float32).contiguous()
    out_features, packed_cols = packed_c.shape
    n_groups = scales_f.shape[1]
    out = torch.empty((out_features, in_features), dtype=torch.float32, device="cpu")

    _KERNEL_FN(
        ctypes.c_void_p(packed_c.data_ptr()),
        ctypes.c_void_p(scales_f.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int64(out_features),
        ctypes.c_int64(packed_cols),
        ctypes.c_int64(in_features),
        ctypes.c_int64(group_size),
        ctypes.c_int64(n_groups),
    )
    if dtype != torch.float32:
        return out.to(dtype=dtype)
    return out
