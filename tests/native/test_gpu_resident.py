"""Compare GPU preprocessing against PyAV and the established PDQ implementation."""

import io
from pathlib import Path

import av
import numpy as np
import pytest

from hydrusvideodeduplicator import _native
from hydrusvideodeduplicator.vpdqpy.vpdqpy import Vpdq


def test_gpu_resident_requires_chroma_location_metadata(monkeypatch):
    monkeypatch.setattr(av, "__version__", "19.0.2")
    monkeypatch.setattr(av, "VideoFrame", type("FrameWithoutChromaMetadata", (), {}))
    with pytest.raises(RuntimeError, match="frame chroma_location"):
        next(Vpdq._frame_extract_nvdec(b"", None, gpu_resident=True))


@pytest.fixture(scope="module")
def cuda_kernel_path():
    if not hasattr(av.VideoFrame, "chroma_location") or not hasattr(_native, "hash_nv12_cuda"):
        pytest.skip("GPU resident tests require the rebuilt extension and PyAV chroma-location metadata")
    path = str(Path(_native.__file__).with_name("pdq_downscale.ptx"))
    if not _native.cuda_hashing_available(path):
        pytest.skip("CUDA hashing unavailable")
    return path


def make_video(matrix, full_range, location):
    output = io.BytesIO()
    rng = np.random.default_rng(83)
    with av.open(output, "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=2)
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "0"}
        stream.codec_context.colorspace = matrix
        stream.codec_context.color_range = 2 if full_range else 1
        stream.codec_context.chroma_sample_location = location
        for index in range(3):
            data = np.full((540, 640), 128, np.uint8)
            if index == 0:
                data[:360] = 16
            elif index == 1:
                data[:] = rng.integers(0, 256, size=data.shape, dtype=np.uint8)
            else:
                data[:360] = rng.integers(120, 137, size=(360, 640), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(data, format="nv12")
            frame.colorspace = matrix
            frame.color_range = stream.codec_context.color_range
            frame.chroma_location = location
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output.getvalue()


@pytest.mark.parametrize("location", [1, 2, 3, 6])
@pytest.mark.parametrize("matrix,full_range", [(1, False), (5, False), (1, True), (5, True)])
def test_gpu_resident_frame_hash_parity(cuda_kernel_path, matrix, full_range, location):
    from av.codec.hwaccel import HWAccel

    video = make_video(matrix, full_range, location)
    hwaccel = HWAccel("cuda", device="0", options={"primary_ctx": "1"}, is_hw_owned=True, allow_software_fallback=False)
    with av.open(io.BytesIO(video), hwaccel=hwaccel) as container:
        count = 0
        for frame in container.decode(video=0):
            y, uv = frame.planes
            actual = _native.hash_nv12_cuda(
                y.buffer_ptr,
                uv.buffer_ptr,
                y.line_size,
                uv.line_size,
                frame.width,
                frame.height,
                frame.colorspace,
                frame.color_range == 2,
                frame.chroma_location,
                cuda_kernel_path,
            )
            rgb = frame.reformat(width=512, height=512, format="rgb24", interpolation="POINT")
            expected = _native.hash_frames_cuda([bytes(rgb.planes[0])], cuda_kernel_path)[0]
            assert actual == expected
            count += 1
        assert count == 3


def test_gpu_resident_video_hash_parity(cuda_kernel_path):
    video = make_video(1, False, 2)
    stats = []
    actual = Vpdq.computeHash(video, use_gpu=True, use_nvdec=True, gpu_resident=True, diagnostics_callback=stats.append)
    expected = Vpdq.computeHash(video, use_gpu=False, use_nvdec=False, gpu_resident=False)
    assert actual.bytes == expected.bytes
    assert stats[0].decode_backend == "nvdec"
    assert stats[0].gpu_resident
    assert stats[0].decoded_frames == 3
    assert stats[0].sampled_frames == 2
