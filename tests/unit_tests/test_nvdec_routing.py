from __future__ import annotations

from types import SimpleNamespace

import pytest

import hydrusvideodeduplicator.vpdqpy.nvdec as nvdec
import hydrusvideodeduplicator.vpdqpy.vpdqpy as vpdqpy_module
from hydrusvideodeduplicator.vpdqpy.vpdqpy import Vpdq


class _FakeContainer:
    def __init__(self, codec_context):
        self.streams = SimpleNamespace(
            video=[SimpleNamespace(codec_context=codec_context)],
        )

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


@pytest.mark.parametrize(
    ("codec", "width", "height", "expected_route", "expected_reason"),
    [
        ("h264", 1920, 1080, "software", "CPU preferred"),
        ("h264", 1080, 1920, "software", "CPU preferred"),
        ("h264", 2560, 1440, "nvdec", None),
        ("hevc", 3840, 2160, "nvdec", None),
        ("mpeg4", 640, 480, "software", "CPU preferred by policy for MPEG-4 Part 2"),
    ],
)
def test_codec_resolution_route_policy(
    monkeypatch, codec, width, height, expected_route, expected_reason
):
    context = SimpleNamespace(
        name=codec,
        width=width,
        height=height,
        format=SimpleNamespace(name="yuv420p"),
    )
    monkeypatch.setattr(vpdqpy_module.av, "open", lambda _source: _FakeContainer(context))
    monkeypatch.setattr(nvdec, "check_stream", lambda _context: None)

    route, reason, profile = Vpdq.gpu_resident_route_decision(b"clip")

    assert route == expected_route
    assert (reason or "").startswith(expected_reason or "")
    assert profile == {
        "codec": codec,
        "width": width,
        "height": height,
        "pixel_format": "yuv420p",
        "codec_profile": None,
        "codec_level": None,
        "bits_per_raw_sample": None,
        "colorspace": None,
        "color_range": None,
    }


def test_nvdec_incompatibility_still_forces_software(monkeypatch):
    context = SimpleNamespace(
        name="hevc",
        width=3840,
        height=2160,
        format=SimpleNamespace(name="yuv420p"),
    )
    monkeypatch.setattr(vpdqpy_module.av, "open", lambda _source: _FakeContainer(context))
    monkeypatch.setattr(nvdec, "check_stream", lambda _context: "unsupported stream format")

    route, reason, profile = Vpdq.gpu_resident_route_decision(b"clip")

    assert route == "software"
    assert reason == "unsupported stream format"
    assert profile["codec"] == "hevc"


def test_local_path_is_passed_to_pyav_without_reading_whole_file(tmp_path):
    video_path = tmp_path / "local-video.mp4"
    video_path.write_bytes(b"video bytes are not read into memory here")

    source = Vpdq._validate_video_source(video_path)

    assert source == video_path
    assert Vpdq._av_open_source(source) == str(video_path)


def test_byte_input_still_uses_seekable_buffer():
    source = Vpdq._av_open_source(b"compressed video")

    assert source.read() == b"compressed video"
