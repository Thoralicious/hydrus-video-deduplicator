from __future__ import annotations

import io
import logging
import math
import os
import re
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import av
from hydrusvideodeduplicator import _native as vpdq

if TYPE_CHECKING:
    from collections.abc import Generator
    from typing import Annotated, TypeAlias

    from av.codec.hwaccel import HWAccel

    from .typing_utils import ValueRange

log = logging.getLogger(__name__)
log.setLevel(logging.CRITICAL)

# The dimensions of the image after downscaling for pdq
DOWNSCALE_DIMENSIONS = 512
CUDA_HASH_BATCH_SIZE = 16
CUDA_QUALITY_THRESHOLD = 50
CUDA_KERNEL_PATH = Path(vpdq.__file__).resolve().with_name("pdq_downscale.ptx")
NVDEC_MIN_PYAV = (18, 1, 1)

VpdqHash: TypeAlias = vpdq.VpdqHash


@dataclass
class VideoHashStats:
    input_read_completed: bool = False
    decode_completed: bool = False
    stream_average_rate: str | None = None
    stream_base_rate: str | None = None
    stream_guessed_rate: str | None = None
    stream_time_base: str | None = None
    stream_rate_mismatch: bool = False
    sampling_interval_seconds: float = 1.0
    decoded_frames: int = 0
    sampled_frames: int = 0
    decoder_invalid_data_errors: int = 0
    frames_without_timestamps: int = 0
    timestamp_regressions: int = 0
    frame_index_fallback_samples: int = 0
    sampled_frame_indices: list[int] = field(default_factory=list)
    sampled_frame_timestamps_seconds: list[float | None] = field(default_factory=list)
    sampled_frame_preview_truncated: bool = False
    native_frames_hashed: int = 0
    quality_threshold: int = 50
    quality_rejected_frames: int = 0
    quality_accepted_frames: int = 0
    unique_retained_frame_hashes: int = 0
    quality_histogram: list[tuple[int, int]] = field(default_factory=list)
    gpu_resident: bool = False
    decode_backend: str = "software"
    nvdec_fallback_reason: str | None = None


class _NvdecError(RuntimeError):
    """NVDEC could not decode the video through the existing sampling path."""


class Vpdq:
    @staticmethod
    def _validate_video_source(video_file: Path | str | bytes) -> Path | bytes:
        """Keep local inputs as paths so decoding does not duplicate whole files in RAM."""
        if isinstance(video_file, bytes):
            return video_file
        if isinstance(video_file, (Path, str)):
            path = Path(video_file)
            if not path.is_file():
                raise ValueError("Failed to get video file bytes. Video does not exist")
            return path
        raise ValueError("Failed to get video file bytes. Invalid object type.")

    @staticmethod
    def _av_open_source(video_source: Path | bytes):
        return io.BytesIO(video_source) if isinstance(video_source, bytes) else str(video_source)

    @staticmethod
    def get_video_bytes(video_file: Path | str | bytes) -> bytes:
        """Get the bytes of a video"""
        video = bytes()
        if isinstance(video_file, (Path, str)):
            if not Path(video_file).is_file():
                raise ValueError("Failed to get video file bytes. Video does not exist")

            try:
                with open(str(video_file), "rb") as file:
                    video = file.read()
            except OSError as exc:
                raise ValueError("Failed to get video file bytes. Invalid object type.") from exc
        elif isinstance(video_file, bytes):
            video = video_file
        else:
            raise ValueError("Failed to get video file bytes. Invalid object type.")

        return video

    @staticmethod
    def match_hash(
        query_features: VpdqHash,
        target_features: VpdqHash,
        distance_tolerance: float = 31.0,
    ):
        """Get the similarity of two videos by comparing their list of features"""
        return vpdq.matchHash(query_features, target_features, int(distance_tolerance))

    @staticmethod
    def frame_extract_pyav(
        video_source: Path | bytes,
        stats: VideoHashStats | None = None,
        *,
        hwaccel: HWAccel | None = None,
        device_frames: bool = False,
    ) -> Generator[av.VideoFrame, None, None]:
        """Extract frames from video"""
        hardware_options = {"hwaccel": hwaccel} if hwaccel is not None else {}
        with av.open(Vpdq._av_open_source(video_source), **hardware_options) as container:
            # Check for video in video container
            video_streams = container.streams.video
            if video_streams is None or len(video_streams) < 1:
                log.error("Video stream not found.")
                raise ValueError("Video stream not found.")

            video = container.streams.video[0]
            video.thread_type = "AUTO"

            rate_values = {
                "average_rate": video.average_rate,
                "base_rate": video.base_rate,
                "guessed_rate": video.guessed_rate,
                "time_base": video.time_base,
            }
            if stats is not None:
                stats.stream_average_rate = (
                    str(rate_values["average_rate"]) if rate_values["average_rate"] is not None else None
                )
                stats.stream_base_rate = str(rate_values["base_rate"]) if rate_values["base_rate"] is not None else None
                stats.stream_guessed_rate = (
                    str(rate_values["guessed_rate"]) if rate_values["guessed_rate"] is not None else None
                )
                stats.stream_time_base = str(rate_values["time_base"]) if rate_values["time_base"] is not None else None
                try:
                    average_rate = float(rate_values["average_rate"])
                    fallback_rate_value = float(rate_values["base_rate"] or rate_values["guessed_rate"])
                    stats.stream_rate_mismatch = (
                        average_rate > 0
                        and fallback_rate_value > 0
                        and max(average_rate, fallback_rate_value) / min(average_rate, fallback_rate_value) >= 2
                    )
                except (TypeError, ValueError, ZeroDivisionError, OverflowError):
                    pass

            fallback_rate = rate_values["base_rate"] or rate_values["guessed_rate"]
            try:
                fallback_fps = float(fallback_rate) if fallback_rate is not None else 0.0
                fallback_stride = max(1, round(fallback_fps)) if math.isfinite(fallback_fps) else 1
            except (TypeError, ValueError, OverflowError):
                fallback_stride = 1

            next_sample_timestamp: float | None = None
            last_frame_timestamp: float | None = None
            preview_limit = 64

            # The following is a very overly complex "for loop" in order to decode frames from the video.
            # Why not use a for loop? Because for some reason av>=12 will sometimes throw an
            # av.error.InvalidDataError error in container.decode(). I'm not sure why this happens.
            # Normally this loop would be written as `for frame_index, frame in container.decode(video)`,
            # but to catch the exception I need to wrap the decode call with try/catch and iterate using next().
            frame_generator = container.decode(video)
            frame_index = 0
            while True:
                try:
                    frame = next(frame_generator)
                    if hwaccel is not None and (frame.format.name != "cuda" or frame.is_corrupt):
                        raise _NvdecError("NVDEC returned a software or corrupt frame")
                    if stats is not None:
                        stats.decoded_frames += 1
                    frame_timestamp = None
                    frame_time_base = frame.time_base or video.time_base
                    if frame.pts is not None and frame_time_base is not None:
                        timestamp = float(frame.pts * frame_time_base)
                        if math.isfinite(timestamp):
                            frame_timestamp = timestamp

                    if frame_timestamp is None:
                        if stats is not None:
                            stats.frames_without_timestamps += 1
                        should_sample = frame_index % fallback_stride == 0
                        if should_sample and stats is not None:
                            stats.frame_index_fallback_samples += 1
                    else:
                        if last_frame_timestamp is not None and frame_timestamp < last_frame_timestamp:
                            if stats is not None:
                                stats.timestamp_regressions += 1
                            next_sample_timestamp = None
                        should_sample = next_sample_timestamp is None or frame_timestamp >= next_sample_timestamp
                        if should_sample:
                            next_sample_timestamp = frame_timestamp + 1.0
                        last_frame_timestamp = frame_timestamp

                    if should_sample:
                        sampled_frame = (
                            frame
                            if device_frames
                            else frame.reformat(
                                width=DOWNSCALE_DIMENSIONS,
                                height=DOWNSCALE_DIMENSIONS,
                                format="rgb24",
                                interpolation=av.video.reformatter.Interpolation.POINT,
                            )
                        )
                        if stats is not None:
                            stats.sampled_frames += 1
                            if len(stats.sampled_frame_indices) < preview_limit:
                                stats.sampled_frame_indices.append(frame_index)
                                stats.sampled_frame_timestamps_seconds.append(frame_timestamp)
                            else:
                                stats.sampled_frame_preview_truncated = True
                        yield sampled_frame
                    frame_index += 1
                except StopIteration:
                    if hwaccel is not None and frame_index == 0:
                        raise _NvdecError("NVDEC produced no frames")
                    if stats is not None:
                        stats.decode_completed = True
                        if not isinstance(video_source, bytes):
                            stats.input_read_completed = True
                    break
                except av.error.InvalidDataError as exc:
                    if hwaccel is not None:
                        raise
                    if stats is not None:
                        stats.decoder_invalid_data_errors += 1
                    log.error(f"Skipping bad frame at index {frame_index}: {exc}")
                    frame_index += 1

    @staticmethod
    def _frame_extract_nvdec(
        video: Path | bytes, stats: VideoHashStats | None, *, gpu_resident: bool = False
    ) -> Generator[av.VideoFrame, None, None]:
        # Older releases lose frame properties such as chroma location when downloading CUDA frames.
        version = re.match(r"(\d+)\.(\d+)\.(\d+)", av.__version__)
        if version is None or tuple(map(int, version.groups())) < NVDEC_MIN_PYAV:
            raise _NvdecError("NVDEC requires PyAV 18.1.1 or newer to preserve frame metadata during download")

        try:
            from av.codec.hwaccel import HWAccel

            if gpu_resident:
                if not hasattr(av.VideoFrame, "chroma_location"):
                    raise _NvdecError("GPU resident preprocessing requires PyAV with frame chroma_location (19.0.2+)")
                from .nvdec import check_stream

                with av.open(Vpdq._av_open_source(video)) as probe:
                    if not probe.streams.video:
                        raise _NvdecError("Video stream not found")
                    reason = check_stream(probe.streams.video[0].codec_context)
                    if reason:
                        raise _NvdecError(reason)
            hwaccel = HWAccel(
                "cuda",
                device="0",
                options={"primary_ctx": "1"},
                allow_software_fallback=False,
                is_hw_owned=True,
            )
        except (ImportError, TypeError) as exc:
            raise _NvdecError("This PyAV build does not support device-owned CUDA frames") from exc

        try:
            yield from Vpdq.frame_extract_pyav(video, stats, hwaccel=hwaccel, device_frames=gpu_resident)
        except _NvdecError:
            raise
        except (av.error.FFmpegError, RuntimeError) as exc:
            errno = getattr(exc, "errno", None)
            raise _NvdecError(f"NVDEC decode failed ({type(exc).__name__}, errno={errno}): {exc}") from exc

    @staticmethod
    def gpu_resident_incompatibility(video: Path | str | bytes) -> str | None:
        """Return why a stream must use software decode, without starting NVDEC."""
        from .nvdec import check_stream

        try:
            source = io.BytesIO(video) if isinstance(video, bytes) else str(video)
            with av.open(source) as probe:
                if not probe.streams.video:
                    return "Video stream not found"
                return check_stream(probe.streams.video[0].codec_context)
        except (av.error.FFmpegError, OSError, RuntimeError) as exc:
            return f"Stream compatibility probe failed: {exc}"

    @staticmethod
    def gpu_resident_route_decision(
        video: Path | str | bytes,
    ) -> tuple[str, str | None, dict[str, str | int | None]]:
        """Choose NVDEC or software decode using compatibility and performance policy."""
        from .nvdec import check_stream, software_decode_preference

        profile: dict[str, str | int | None] = {}
        try:
            source = io.BytesIO(video) if isinstance(video, bytes) else str(video)
            with av.open(source) as probe:
                if not probe.streams.video:
                    return "software", "Video stream not found", profile

                codec_context = probe.streams.video[0].codec_context
                profile = {
                    "codec": codec_context.name,
                    "width": codec_context.width,
                    "height": codec_context.height,
                    "pixel_format": (codec_context.format.name if codec_context.format is not None else None),
                    "codec_profile": getattr(codec_context, "profile", None),
                    "codec_level": getattr(codec_context, "level", None),
                    "bits_per_raw_sample": getattr(codec_context, "bits_per_raw_sample", None),
                    "colorspace": getattr(codec_context, "colorspace", None),
                    "color_range": getattr(codec_context, "color_range", None),
                }
                incompatibility = check_stream(codec_context)
                if incompatibility:
                    return "software", incompatibility, profile

                preference = software_decode_preference(codec_context)
                if preference:
                    return "software", preference, profile
                return "nvdec", None, profile
        except (av.error.FFmpegError, OSError, RuntimeError) as exc:
            return "software", f"Stream compatibility probe failed: {exc}", profile

    @staticmethod
    def _hash_sampled_frames(
        frames: Generator[av.VideoFrame, None, None], num_threads: int, stats: VideoHashStats | None, gpu_mode: bool
    ) -> VpdqHash:
        cpu_hasher = None if gpu_mode else vpdq.VideoHasher(1, DOWNSCALE_DIMENSIONS, DOWNSCALE_DIMENSIONS, num_threads)
        pending_frames: list[bytes] = []
        gpu_hashes: list[tuple[bytes, int]] = []
        with closing(frames):
            for frame in frames:
                if frame.format.name == "cuda":
                    if not gpu_mode or frame.sw_format.name != "nv12" or frame.interlaced_frame:
                        raise _NvdecError("GPU preprocessing requires progressive 8-bit NV12")
                    if not 0 <= frame.chroma_location <= 6:
                        raise _NvdecError("Unsupported chroma sample location")
                    if frame.colorspace not in (1, 2, 5, 6) or frame.color_range not in (0, 1, 2):
                        raise _NvdecError("Unsupported GPU preprocessing color metadata")
                    y, uv = frame.planes
                    try:
                        gpu_hashes.append(
                            vpdq.hash_nv12_cuda(
                                y.buffer_ptr,
                                uv.buffer_ptr,
                                y.line_size,
                                uv.line_size,
                                frame.width,
                                frame.height,
                                frame.colorspace,
                                frame.color_range == 2,
                                frame.chroma_location,
                                str(CUDA_KERNEL_PATH),
                            )
                        )
                    except (RuntimeError, ValueError) as exc:
                        raise _NvdecError(f"GPU preprocessing failed: {exc}") from exc
                    continue
                frame_bytes = bytes(frame.planes[0])
                if cpu_hasher is not None:
                    cpu_hasher.hash_frame(frame_bytes)
                else:
                    pending_frames.append(frame_bytes)
                    if len(pending_frames) == CUDA_HASH_BATCH_SIZE:
                        gpu_hashes.extend(vpdq.hash_frames_cuda(pending_frames, str(CUDA_KERNEL_PATH)))
                        pending_frames.clear()

        if cpu_hasher is None:
            if pending_frames:
                gpu_hashes.extend(vpdq.hash_frames_cuda(pending_frames, str(CUDA_KERNEL_PATH)))
            quality_counts = [0] * 101
            quality_threshold = CUDA_QUALITY_THRESHOLD
            packed_hashes = bytearray()
            seen_hashes: set[bytes] = set()
            for frame_hash, quality in gpu_hashes:
                if 0 <= quality <= 100:
                    quality_counts[quality] += 1
                if quality >= quality_threshold and frame_hash not in seen_hashes:
                    seen_hashes.add(frame_hash)
                    packed_hashes.extend(frame_hash)
            phash = vpdq.VpdqHash.from_bytes(bytes(packed_hashes))
        elif stats is None:
            return cpu_hasher.finish()
        else:
            phash, quality_counts, quality_threshold = cpu_hasher.finish_with_stats()

        if stats is not None:
            stats.native_frames_hashed = len(gpu_hashes) if gpu_mode else sum(quality_counts)
            stats.quality_threshold = quality_threshold
            stats.quality_rejected_frames = sum(quality_counts[:quality_threshold])
            stats.quality_accepted_frames = sum(quality_counts[quality_threshold:])
            stats.unique_retained_frame_hashes = len(phash.bytes) // vpdq.VpdqHash.bytesPerPdqHash
            stats.quality_histogram = [(score, count) for score, count in enumerate(quality_counts) if count]
        return phash

    @staticmethod
    def computeHash(
        video_file: Path | str | bytes,
        num_threads: int = 0,
        diagnostics_callback: Callable[[VideoHashStats], None] | None = None,
        use_gpu: bool | None = None,
        *,
        use_nvdec: bool | None = None,
        gpu_resident: bool | None = None,
    ) -> VpdqHash:
        """Hash a video, using available CUDA hardware automatically.

        Set use_gpu=False to force CPU hashing or use_gpu=True to require CUDA.
        Set use_nvdec=True to require NVDEC or use_nvdec=False to use software decode.
        HVD_NVDEC=1 enables NVDEC with software fallback when use_nvdec is unset
        and CPU hashing has not been explicitly forced.
        HVD_NVDEC_GPU_RESIDENT=1 enables experimental GPU preprocessing and PDQ completion.
        GPU preprocessing requires frame chroma-location metadata (PyAV 19.0.2+).
        """
        stats = VideoHashStats() if diagnostics_callback is not None else None
        try:
            video = Vpdq._validate_video_source(video_file)
            if stats is not None and isinstance(video, bytes):
                stats.input_read_completed = True
            if video is None:
                raise ValueError

            if use_gpu is not False:
                vpdq.cuda_hashing_warmup_async(str(CUDA_KERNEL_PATH))
            if use_gpu is True and not vpdq.cuda_hashing_available(str(CUDA_KERNEL_PATH)):
                error = vpdq.cuda_hashing_error(str(CUDA_KERNEL_PATH))
                detail = f": {error}" if error else ""
                raise RuntimeError(f"GPU perceptual hashing is unavailable{detail}")

            gpu_mode = use_gpu
            if gpu_mode is None:
                gpu_mode = vpdq.cuda_hashing_ready()

            if gpu_resident is None:
                gpu_resident = os.getenv("HVD_NVDEC_GPU_RESIDENT") == "1"
            nvdec_opt_in = use_nvdec is None and use_gpu is not False and os.getenv("HVD_NVDEC") == "1"
            if use_nvdec is True or nvdec_opt_in:
                if gpu_resident and use_gpu is False:
                    raise ValueError("GPU resident hashing requires GPU hashing")
                if gpu_resident:
                    gpu_mode = vpdq.cuda_hashing_available(str(CUDA_KERNEL_PATH))
                if stats is not None:
                    stats.decode_backend = "nvdec"
                    stats.gpu_resident = gpu_resident
                try:
                    if gpu_resident and not gpu_mode:
                        raise _NvdecError("CUDA kernels are unavailable for GPU resident hashing")
                    return Vpdq._hash_sampled_frames(
                        Vpdq._frame_extract_nvdec(video, stats, gpu_resident=gpu_resident),
                        num_threads,
                        stats,
                        gpu_mode,
                    )
                except _NvdecError as exc:
                    if use_nvdec is True:
                        raise
                    if stats is not None:
                        stats = VideoHashStats(input_read_completed=True, nvdec_fallback_reason=str(exc))

            return Vpdq._hash_sampled_frames(Vpdq.frame_extract_pyav(video, stats), num_threads, stats, gpu_mode)
        finally:
            if diagnostics_callback is not None and stats is not None:
                diagnostics_callback(stats)

    @staticmethod
    def is_similar(
        vpdq_features1: VpdqHash,
        vpdq_features2: VpdqHash,
        threshold: Annotated[float, ValueRange(0.0, 100.0)] = 75.0,
    ) -> tuple[bool, float]:
        """Check if video is similar by comparing their list of features
        Threshold is minimum similarity to be considered similar
        """
        similarity = Vpdq.match_hash(query_features=vpdq_features1, target_features=vpdq_features2)
        return similarity >= threshold, similarity
