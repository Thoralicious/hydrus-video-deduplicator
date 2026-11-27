from __future__ import annotations

import io
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import av
from hydrusvideodeduplicator import _native as vpdq

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Annotated, TypeAlias

    from .typing_utils import ValueRange

log = logging.getLogger(__name__)
log.setLevel(logging.CRITICAL)

# The dimensions of the image after downscaling for pdq
DOWNSCALE_DIMENSIONS = 512
CUDA_HASH_BATCH_SIZE = 16
CUDA_QUALITY_THRESHOLD = 50
CUDA_KERNEL_PATH = Path(vpdq.__file__).resolve().with_name("pdq_downscale.ptx")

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


class Vpdq:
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
    def frame_extract_pyav(video_bytes: bytes, stats: VideoHashStats | None = None) -> Iterator[av.VideoFrame]:
        """Extract frames from video"""
        with av.open(io.BytesIO(video_bytes)) as container:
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
                        sampled_frame = frame.reformat(
                            width=DOWNSCALE_DIMENSIONS,
                            height=DOWNSCALE_DIMENSIONS,
                            format="rgb24",
                            interpolation=av.video.reformatter.Interpolation.POINT,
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
                    if stats is not None:
                        stats.decode_completed = True
                    break
                except av.error.InvalidDataError as exc:
                    if stats is not None:
                        stats.decoder_invalid_data_errors += 1
                    log.error(f"Skipping bad frame at index {frame_index}: {exc}")
                    frame_index += 1

    @staticmethod
    def computeHash(
        video_file: Path | str | bytes,
        num_threads: int = 0,
        diagnostics_callback: Callable[[VideoHashStats], None] | None = None,
        use_gpu: bool | None = None,
    ) -> VpdqHash:
        """Hash a video, using available CUDA hardware automatically.

        Set use_gpu=False to force CPU hashing or use_gpu=True to require CUDA.
        """
        stats = VideoHashStats() if diagnostics_callback is not None else None
        try:
            video = Vpdq.get_video_bytes(video_file)
            if stats is not None:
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
            cpu_hasher = None
            if gpu_mode is False:
                cpu_hasher = vpdq.VideoHasher(1, DOWNSCALE_DIMENSIONS, DOWNSCALE_DIMENSIONS, num_threads)

            pending_frames: list[bytes] = []
            gpu_hashes: list[tuple[bytes, int]] = []
            for frame in Vpdq.frame_extract_pyav(video, stats):
                frame_bytes = bytes(frame.planes[0])
                if gpu_mode:
                    pending_frames.append(frame_bytes)
                    if len(pending_frames) == CUDA_HASH_BATCH_SIZE:
                        gpu_hashes.extend(vpdq.hash_frames_cuda(pending_frames, str(CUDA_KERNEL_PATH)))
                        pending_frames.clear()
                else:
                    assert cpu_hasher is not None
                    cpu_hasher.hash_frame(frame_bytes)

            if gpu_mode:
                if pending_frames:
                    gpu_hashes.extend(vpdq.hash_frames_cuda(pending_frames, str(CUDA_KERNEL_PATH)))
                quality_counts = [0] * 101
                packed_hashes = bytearray()
                seen_hashes: set[bytes] = set()
                for frame_hash, quality in gpu_hashes:
                    if 0 <= quality <= 100:
                        quality_counts[quality] += 1
                    if quality >= CUDA_QUALITY_THRESHOLD and frame_hash not in seen_hashes:
                        seen_hashes.add(frame_hash)
                        packed_hashes.extend(frame_hash)
                phash = vpdq.VpdqHash.from_bytes(bytes(packed_hashes))
                if stats is not None:
                    stats.native_frames_hashed = len(gpu_hashes)
                    stats.quality_threshold = CUDA_QUALITY_THRESHOLD
                    stats.quality_rejected_frames = sum(quality_counts[:CUDA_QUALITY_THRESHOLD])
                    stats.quality_accepted_frames = sum(quality_counts[CUDA_QUALITY_THRESHOLD:])
                    stats.unique_retained_frame_hashes = len(phash.bytes) // vpdq.VpdqHash.bytesPerPdqHash
                    stats.quality_histogram = [(score, count) for score, count in enumerate(quality_counts) if count]
                return phash

            assert cpu_hasher is not None
            if diagnostics_callback is None:
                return cpu_hasher.finish()
            phash, quality_counts, quality_threshold = cpu_hasher.finish_with_stats()
            assert stats is not None
            quality_counts = [int(count) for count in quality_counts]
            stats.native_frames_hashed = sum(quality_counts)
            stats.quality_threshold = quality_threshold
            stats.quality_rejected_frames = sum(quality_counts[:quality_threshold])
            stats.quality_accepted_frames = sum(quality_counts[quality_threshold:])
            stats.unique_retained_frame_hashes = len(phash.bytes) // vpdq.VpdqHash.bytesPerPdqHash
            stats.quality_histogram = [(score, count) for score, count in enumerate(quality_counts) if count]
            return phash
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
