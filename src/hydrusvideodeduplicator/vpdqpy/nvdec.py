"""Check stream compatibility before submitting compressed data to NVDEC."""

from __future__ import annotations

import ctypes
import sys
from functools import lru_cache


class _DecodeCaps(ctypes.Structure):
    _fields_ = [
        ("codec", ctypes.c_int),
        ("chroma", ctypes.c_int),
        ("depth_minus_8", ctypes.c_uint),
        ("reserved1", ctypes.c_uint * 3),
        ("supported", ctypes.c_ubyte),
        ("engine_count", ctypes.c_ubyte),
        ("output_mask", ctypes.c_ushort),
        ("max_width", ctypes.c_uint),
        ("max_height", ctypes.c_uint),
        ("max_macroblocks", ctypes.c_uint),
        ("min_width", ctypes.c_ushort),
        ("min_height", ctypes.c_ushort),
        ("histogram_supported", ctypes.c_ubyte),
        ("counter_depth", ctypes.c_ubyte),
        ("histogram_bins", ctypes.c_ushort),
        ("reserved", ctypes.c_uint * 10),
    ]


@lru_cache(maxsize=16)
def _capabilities(codec: int) -> tuple[int, int, int, int, int]:
    loader = ctypes.WinDLL if sys.platform == "win32" else ctypes.CDLL
    cuda = loader("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    decoder = loader("nvcuvid.dll" if sys.platform == "win32" else "libnvcuvid.so.1")
    context = ctypes.c_void_p()
    cuda.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
    cuda.cuCtxPushCurrent_v2.argtypes = [ctypes.c_void_p]
    cuda.cuCtxPopCurrent_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    cuda.cuDevicePrimaryCtxRelease_v2.argtypes = [ctypes.c_int]
    decoder.cuvidGetDecoderCaps.argtypes = [ctypes.POINTER(_DecodeCaps)]
    if cuda.cuInit(0) or cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), 0):
        raise RuntimeError("CUDA device 0 initialization failed")
    pushed = False
    try:
        if cuda.cuCtxPushCurrent_v2(context):
            raise RuntimeError("Cannot activate CUDA device 0")
        pushed = True
        caps = _DecodeCaps(codec=codec, chroma=1, depth_minus_8=0)
        if decoder.cuvidGetDecoderCaps(ctypes.byref(caps)) or not caps.supported or not caps.output_mask & 1:
            raise RuntimeError("NVDEC does not support this stream format on device 0")
        return caps.min_width, caps.min_height, caps.max_width, caps.max_height, caps.max_macroblocks
    finally:
        if pushed:
            previous = ctypes.c_void_p()
            cuda.cuCtxPopCurrent_v2(ctypes.byref(previous))
        cuda.cuDevicePrimaryCtxRelease_v2(0)


def check_stream(codec_context) -> str | None:
    # The first GPU preprocessing implementation handles 8-bit 4:2:0 only.
    codecs = {
        "mpeg1video": 0,
        "mpeg2video": 1,
        "mpeg4": 2,
        "vc1": 3,
        "h264": 4,
        "vp8": 8,
        "vp9": 9,
        "hevc": 10,
        "av1": 11,
    }
    codec = codecs.get(codec_context.name)
    if codec is None:
        return f"GPU resident decode does not support codec {codec_context.name}"
    pixel_format = codec_context.format
    if pixel_format is None or pixel_format.name not in ("yuv420p", "yuvj420p", "nv12"):
        return "GPU resident preprocessing currently requires 8-bit YUV 4:2:0"
    if codec_context.colorspace not in (1, 2, 5, 6) or codec_context.color_range not in (0, 1, 2):
        return "GPU resident preprocessing does not support this color matrix or range"
    width, height = codec_context.width, codec_context.height
    if width % 2 or height % 2:
        return "GPU resident preprocessing requires even frame dimensions"
    try:
        min_w, min_h, max_w, max_h, max_mb = _capabilities(codec)
    except (OSError, AttributeError, RuntimeError) as exc:
        return f"NVDEC capability query failed: {exc}"
    if not (min_w <= width <= max_w and min_h <= height <= max_h):
        return "Frame dimensions exceed NVDEC capabilities"
    if ((width + 15) // 16) * ((height + 15) // 16) > max_mb:
        return "Frame macroblock count exceeds NVDEC capabilities"
    return None


def software_decode_preference(codec_context) -> str | None:
    """Return a performance-policy reason to decode a supported stream on CPU."""
    codec = getattr(codec_context, "name", None)
    if codec == "mpeg4":
        return "CPU preferred by policy for MPEG-4 Part 2 until GPU-resident hash parity matches"
    if codec != "h264":
        return None

    width, height = getattr(codec_context, "width", None), getattr(codec_context, "height", None)
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        return None

    # The initial policy follows the synthetic end-to-end A/B: software decode
    # was faster for H.264 1080p. Include portrait streams with the same limits.
    if max(width, height) <= 1920 and min(width, height) <= 1080:
        return "CPU preferred by policy for H.264 at or below 1080p"
    return None
