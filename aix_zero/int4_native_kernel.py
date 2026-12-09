"""Compiled C++ / Accelerate int4 dequantization & fused linear kernel with PyTorch fallback (#619, #629).

Compiles a lightweight shared library using ``/usr/bin/clang++ -O3 -shared -fPIC``
(with ``-framework Accelerate`` on macOS for hardware-accelerated ``cblas_sgemm``)
and loads it via ``ctypes``. Converts IEEE-754 ``fp16`` scales directly in C++
to avoid Python-side float32 scale allocations.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import torch

_CPP_SOURCE = r"""
#include <cstdint>
#include <cstddef>
#include <cstring>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

extern "C" {

void dequantize_int4_u8_f16_f32(
    const uint8_t* __restrict__ packed,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ out,
    int64_t out_features,
    int64_t packed_cols,
    int64_t in_features,
    int64_t group_size,
    int64_t n_groups
) {
    for (int64_t row = 0; row < out_features; ++row) {
        const uint8_t* row_packed = packed + row * packed_cols;
        const uint16_t* row_scales = scales_f16 + row * n_groups;
        float* row_out = out + row * in_features;
        for (int64_t g = 0; g < n_groups; ++g) {
            const float s = fp16_to_fp32(row_scales[g]);
            const int64_t c_start = g * group_size;
            const int64_t c_end = (c_start + group_size < in_features) ? (c_start + group_size) : in_features;
            for (int64_t c = c_start; c < c_end; c += 2) {
                const uint8_t b = row_packed[c >> 1];
                const int32_t q0 = static_cast<int32_t>(b & 0x0Fu) - 8;
                row_out[c] = static_cast<float>(q0) * s;
                if (c + 1 < c_end) {
                    const int32_t q1 = static_cast<int32_t>((b >> 4) & 0x0Fu) - 8;
                    row_out[c + 1] = static_cast<float>(q1) * s;
                }
            }
        }
    }
}

int int4_linear_f32(
    const float* __restrict__ x,
    int64_t batch_rows,
    const uint8_t* __restrict__ packed,
    const uint16_t* __restrict__ scales_f16,
    const float* __restrict__ bias,
    float* __restrict__ y,
    float* __restrict__ w_tile_buf,
    int64_t out_features,
    int64_t packed_cols,
    int64_t in_features,
    int64_t group_size,
    int64_t n_groups,
    int64_t tile_rows
) {
#ifdef __APPLE__
    for (int64_t r0 = 0; r0 < out_features; r0 += tile_rows) {
        const int64_t rows = (r0 + tile_rows <= out_features) ? tile_rows : (out_features - r0);
        dequantize_int4_u8_f16_f32(
            packed + r0 * packed_cols,
            scales_f16 + r0 * n_groups,
            w_tile_buf,
            rows,
            packed_cols,
            in_features,
            group_size,
            n_groups
        );
        // y[:, r0:r0+rows] = x @ W_tile^T, leading dims: x=in_features, W=in_features, y=out_features
        if (batch_rows == 1) {
            cblas_sgemv(
                CblasRowMajor,
                CblasNoTrans,
                static_cast<int>(rows),
                static_cast<int>(in_features),
                1.0f,
                w_tile_buf,
                static_cast<int>(in_features),
                x,
                1,
                0.0f,
                y + r0,
                1
            );
        } else {
            cblas_sgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasTrans,
                static_cast<int>(batch_rows),
                static_cast<int>(rows),
                static_cast<int>(in_features),
                1.0f,
                x,
                static_cast<int>(in_features),
                w_tile_buf,
                static_cast<int>(in_features),
                0.0f,
                y + r0,
                static_cast<int>(out_features)
            );
        }
        if (bias != nullptr) {
            for (int64_t br = 0; br < batch_rows; ++br) {
                float* y_row = y + br * out_features + r0;
                for (int64_t j = 0; j < rows; ++j) {
                    y_row[j] += bias[r0 + j];
                }
            }
        }
    }
    return 1;
#else
    (void)x; (void)batch_rows; (void)packed; (void)scales_f16; (void)bias;
    (void)y; (void)w_tile_buf; (void)out_features; (void)packed_cols;
    (void)in_features; (void)group_size; (void)n_groups; (void)tile_rows;
    return 0;
#endif
}

} // extern "C"
"""

_KERNEL_LIB: Optional[ctypes.CDLL] = None
_KERNEL_TRIED: bool = False
_DEQUANT_FN: Optional[Callable] = None
_LINEAR_FN: Optional[Callable] = None
_TLS = threading.local()


def _get_tile_scratch(rows: int, cols: int) -> torch.Tensor:
    """Return a thread-local reusable fp32 scratch buffer of shape `(rows, cols)` (#646)."""
    cache: Optional[Dict[Tuple[int, int], torch.Tensor]] = getattr(_TLS, "tile_bufs", None)
    if cache is None:
        cache = {}
        _TLS.tile_bufs = cache
    key = (int(rows), int(cols))
    buf = cache.get(key)
    if buf is None:
        if len(cache) >= 8:
            cache.clear()
        buf = torch.empty(key, dtype=torch.float32, device="cpu")
        cache[key] = buf
    return buf


def _default_cache_dir() -> Path:
    base = os.environ.get("AIX_KERNEL_CACHE")
    if base:
        return Path(base)
    return Path.home() / ".cache" / "aix_zero"


def _compile_or_load_lib() -> Optional[ctypes.CDLL]:
    global _KERNEL_LIB, _KERNEL_TRIED, _DEQUANT_FN, _LINEAR_FN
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
            if sys.platform == "darwin":
                cmd.extend(["-framework", "Accelerate"])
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
        dq_fn = lib.dequantize_int4_u8_f16_f32
        dq_fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ]
        dq_fn.restype = None

        lin_fn = lib.int4_linear_f32
        lin_fn.argtypes = [
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ]
        lin_fn.restype = ctypes.c_int

        _KERNEL_LIB = lib
        _DEQUANT_FN = dq_fn
        _LINEAR_FN = lin_fn
        return lib
    except Exception:
        return None


def native_kernel_available() -> bool:
    """Return True if the compiled C++ int4 kernel is available and loaded."""
    return _compile_or_load_lib() is not None and _DEQUANT_FN is not None


def dequantize_int4_native(
    packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    in_features: int,
    group_size: int,
    dtype: torch.dtype = torch.float32,
) -> Optional[torch.Tensor]:
    """Dequantize packed uint8 int4 weights with fp16 scales on CPU using C++ (#619, #629)."""
    if packed.device.type != "cpu" or scales.device.type != "cpu" or scales.dtype != torch.float16:
        return None
    if _compile_or_load_lib() is None or _DEQUANT_FN is None:
        return None

    packed_c = packed.contiguous()
    scales_c = scales.contiguous()
    out_features, packed_cols = packed_c.shape
    n_groups = scales_c.shape[1]
    out = torch.empty((out_features, in_features), dtype=torch.float32, device="cpu")

    _DEQUANT_FN(
        ctypes.c_void_p(packed_c.data_ptr()),
        ctypes.c_void_p(scales_c.data_ptr()),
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


def int4_linear_native(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    *,
    in_features: int,
    group_size: int,
    tile_rows: int = 256,
) -> Optional[torch.Tensor]:
    """Tiled C++ int4 dequantization + Accelerate cblas_sgemm on CPU (#629)."""
    if (
        x.device.type != "cpu"
        or packed.device.type != "cpu"
        or scales.device.type != "cpu"
        or scales.dtype != torch.float16
        or x.dtype != torch.float32
    ):
        return None
    if _compile_or_load_lib() is None or _LINEAR_FN is None:
        return None

    orig_shape = x.shape[:-1]
    x_2d = x.reshape(-1, in_features)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    batch_rows = x_2d.shape[0]
    if batch_rows == 0:
        return None

    packed_c = packed if packed.is_contiguous() else packed.contiguous()
    scales_c = scales if scales.is_contiguous() else scales.contiguous()
    bias_c = bias if (bias is None or bias.is_contiguous()) else bias.contiguous()
    out_features, packed_cols = packed_c.shape
    n_groups = scales_c.shape[1]
    t_rows = max(1, min(int(tile_rows), out_features))

    y_2d = torch.empty((batch_rows, out_features), dtype=torch.float32, device="cpu")
    w_tile_buf = _get_tile_scratch(t_rows, in_features)
    bias_ptr = ctypes.c_void_p(bias_c.data_ptr()) if bias_c is not None else ctypes.c_void_p(0)

    ok = _LINEAR_FN(
        ctypes.c_void_p(x_2d.data_ptr()),
        ctypes.c_int64(batch_rows),
        ctypes.c_void_p(packed_c.data_ptr()),
        ctypes.c_void_p(scales_c.data_ptr()),
        bias_ptr,
        ctypes.c_void_p(y_2d.data_ptr()),
        ctypes.c_void_p(w_tile_buf.data_ptr()),
        ctypes.c_int64(out_features),
        ctypes.c_int64(packed_cols),
        ctypes.c_int64(in_features),
        ctypes.c_int64(group_size),
        ctypes.c_int64(n_groups),
        ctypes.c_int64(t_rows),
    )
    if not ok:
        return None
    return y_2d.reshape(*orig_shape, out_features)
