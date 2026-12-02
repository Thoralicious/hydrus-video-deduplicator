from concurrent.futures import Future
from pathlib import Path
from threading import Event, Lock
from unittest.mock import Mock

import pytest

import hydrusvideodeduplicator.dedup as dedup
from hydrusvideodeduplicator.db import DedupeDB


MIB = 1024**2


def test_saved_input_buffer_cap_overrides_memory_detection(monkeypatch):
    monkeypatch.setenv("HVD_INPUT_BUFFER_MIB", "123")
    monkeypatch.setattr(dedup, "_input_buffer_budget_bytes", None)
    monkeypatch.setattr(dedup, "_system_memory_bytes", lambda: (16 * 1024 * MIB, 16 * 1024 * MIB))

    assert dedup.configure_input_buffer_budget() == 123 * MIB


def test_input_buffer_cap_uses_quarter_of_installed_ram(monkeypatch):
    monkeypatch.delenv("HVD_INPUT_BUFFER_MIB", raising=False)
    monkeypatch.setattr(dedup, "_input_buffer_budget_bytes", None)
    monkeypatch.setattr(dedup, "_system_memory_bytes", lambda: (16 * 1024 * MIB, 8 * 1024 * MIB))

    assert dedup.configure_input_buffer_budget() == 4 * 1024 * MIB


def test_input_buffer_cap_falls_back_when_ram_is_unreadable_or_low(monkeypatch):
    monkeypatch.delenv("HVD_INPUT_BUFFER_MIB", raising=False)
    monkeypatch.setattr(dedup, "_input_buffer_budget_bytes", None)
    monkeypatch.setattr(dedup, "_system_memory_bytes", lambda: None)
    assert dedup.configure_input_buffer_budget() == 768 * MIB

    monkeypatch.setattr(dedup, "_input_buffer_budget_bytes", None)
    monkeypatch.setattr(dedup, "_system_memory_bytes", lambda: (16 * 1024 * MIB, 3 * 1024 * MIB))
    assert dedup.configure_input_buffer_budget() == 768 * MIB


class InlineExecutor:
    def submit(self, function, *args):
        future = Future()
        future.set_result(function(*args))
        return future


class MetadataApi:
    def __init__(self, sizes):
        self.sizes = sizes

    def get_file_metadata(self, hashes, **_kwargs):
        return {"metadata": [{"hash": file_hash, "size": self.sizes[file_hash]} for file_hash in hashes]}


class FakeHasher:
    def __init__(self, sizes):
        self.api = MetadataApi(sizes)
        self.prepared = []

    def prepare_buffer(self, file_hash, size):
        self.prepared.append(file_hash)
        return b"x" * size, True


def test_sequential_prefetch_respects_byte_and_dynamic_file_count_limits():
    files = [f"file-{index}" for index in range(6)]
    sizes = {file_hash: 8 for file_hash in files}
    foreground = FakeHasher(sizes)
    background = FakeHasher(sizes)
    workers = [1]
    queue = dedup.VideoInputQueue(
        InlineExecutor(),
        foreground,
        background,
        files,
        budget=64,
        worker_count=lambda: workers[0],
    )

    first = queue.take(0)
    assert first == (b"x" * 8, True)
    assert queue.reserved_files == 2
    assert len(queue.pending) == 1

    workers[0] = 2
    second = queue.take(1)
    assert second == (b"x" * 8, True)
    assert queue.reserved_files == 4
    assert len(background.prepared) == 5

    workers[0] = 1
    queue.take(2)
    assert len(background.prepared) == 5

    queue.discard()

    byte_limited_background = FakeHasher(sizes)
    byte_limited = dedup.VideoInputQueue(
        InlineExecutor(),
        foreground,
        byte_limited_background,
        files,
        budget=15,
        worker_count=lambda: 2,
    )
    byte_limited.take(0)
    assert byte_limited.reserved == 8
    assert byte_limited.reserved_files == 1
    assert len(byte_limited_background.prepared) == 1
    byte_limited.discard()


def test_sequential_queue_releases_reservation_when_local_path_is_returned():
    files = ["local-file"]
    foreground = FakeHasher({"local-file": 8})
    background = FakeHasher({"local-file": 8})
    local_path = Path("C:/videos/local-file.mp4")
    background.prepare_buffer = lambda _file_hash, _size: local_path
    queue = dedup.VideoInputQueue(InlineExecutor(), foreground, background, files, budget=64)

    assert queue.take(0) == local_path
    assert queue.reserved == 0
    assert queue.reserved_files == 0


def test_hash_buffer_decodes_a_local_path_without_materializing_file_bytes(monkeypatch):
    hasher = dedup.FileHasher(object(), api=object())
    local_path = Path("C:/videos/local-file.mp4")
    seen = {}

    def hash_path(path, *, source, file_hash):
        seen.update(path=path, source=source, file_hash=file_hash)
        return b"h" * 32

    monkeypatch.setattr(hasher, "_phash_file", hash_path)

    result = hasher.hash_buffer("local-file", local_path)

    assert isinstance(result, dedup.PerceptuallyHashedFile)
    assert result.perceptual_hash == b"h" * 32
    assert seen == {"path": local_path, "source": "local_path", "file_hash": "local-file"}


class FakeSession:
    def close(self):
        pass


class BalancedApi(MetadataApi):
    def __init__(self, sizes):
        super().__init__(sizes)
        self.session = FakeSession()

    def new_session_client(self):
        return BalancedApi(self.sizes)


class FakeClient:
    def __init__(self, sizes):
        self.client = BalancedApi(sizes)


class FakeDatabase:
    def add_to_phashed_files_queue(self, *_args):
        pass

    def commit(self):
        pass


def test_balanced_prefetch_stays_within_worker_file_limit(monkeypatch):
    files = [f"file-{index}" for index in range(8)]
    sizes = {file_hash: 8 for file_hash in files}
    deduper = object.__new__(dedup.HydrusVideoDeduplicator)
    deduper.client = FakeClient(sizes)
    deduper.job_count = 1
    deduper.diagnostics = None
    deduper.db = FakeDatabase()
    deduper.page_logger = None
    deduper.should_skip_step_fn = None
    deduper.update_progress_callback = None

    count_lock = Lock()
    four_files_prepared = Event()
    buffered_count = 0
    peak_buffered_count = 0

    def prepare_buffer(_hasher, _file_hash, size, **_kwargs):
        nonlocal buffered_count, peak_buffered_count
        with count_lock:
            buffered_count += 1
            peak_buffered_count = max(peak_buffered_count, buffered_count)
            if buffered_count >= 4:
                four_files_prepared.set()
        return b"x" * size, True

    def hash_resolved(_hasher, file_hash, _source_file, _source, _backend):
        nonlocal buffered_count
        assert four_files_prepared.wait(timeout=5)
        with count_lock:
            buffered_count -= 1
        return dedup.PerceptuallyHashedFile(file_hash, b"h" * 32)

    monkeypatch.setattr(dedup.FileHasher, "prepare_buffer", prepare_buffer)
    monkeypatch.setattr(dedup.FileHasher, "_hash_resolved_input", hash_resolved)
    monkeypatch.setattr(dedup.Vpdq, "gpu_resident_incompatibility", lambda _input: None)
    monkeypatch.setenv("HVD_NVDEC", "1")
    monkeypatch.setenv("HVD_NVDEC_GPU_RESIDENT", "1")
    monkeypatch.setattr(dedup, "input_buffer_budget", lambda: MIB)

    result = deduper._add_perceptual_hashes_balanced(files)

    assert result.success_hash_count == len(files)
    assert peak_buffered_count == 4
    assert buffered_count == 0


def test_balanced_path_uses_local_files_directly_without_prefetch(monkeypatch):
    files = [f"local-{index}" for index in range(4)]
    sizes = {file_hash: 8 for file_hash in files}
    deduper = object.__new__(dedup.HydrusVideoDeduplicator)
    deduper.client = FakeClient(sizes)
    deduper.job_count = 1
    deduper.diagnostics = None
    deduper.db = FakeDatabase()
    deduper.page_logger = None
    deduper.should_skip_step_fn = None
    deduper.update_progress_callback = None
    looked_up = []
    prepared = []

    def local_path(_hasher, file_hash):
        looked_up.append(file_hash)
        return Path(f"C:/videos/{file_hash}.mp4")

    def prepare(_hasher, file_hash, size, **_kwargs):
        prepared.append(file_hash)
        return b"x" * size, True

    def hash_path(_hasher, file_hash, source_file, source, backend):
        assert isinstance(source_file, Path)
        assert source == "local_path"
        return dedup.PerceptuallyHashedFile(file_hash, b"h" * 32)

    monkeypatch.setattr(dedup.FileHasher, "_local_file_path", local_path)
    monkeypatch.setattr(dedup.FileHasher, "prepare_buffer", prepare)
    monkeypatch.setattr(dedup.FileHasher, "_hash_resolved_input", hash_path)
    monkeypatch.setattr(
        dedup.Vpdq,
        "gpu_resident_route_decision",
        lambda _path: ("nvdec", None, {"codec": "h264"}),
    )
    monkeypatch.setenv("HVD_NVDEC", "1")
    monkeypatch.setenv("HVD_NVDEC_GPU_RESIDENT", "1")
    monkeypatch.setattr(dedup, "input_buffer_budget", lambda: MIB)

    result = deduper._add_perceptual_hashes_balanced(files)

    assert result.success_hash_count == len(files)
    assert sorted(looked_up) == sorted(files)
    assert prepared == []


@pytest.mark.parametrize("backend", ["software", "nvdec"])
@pytest.mark.parametrize("error_type", [OSError, dedup.FailedPerceptualHashException])
def test_balanced_local_failure_downloads_and_hashes_in_software(monkeypatch, backend, error_type):
    hasher = dedup.FileHasher(object(), api=object())
    local_path = Path("C:/videos/unavailable.mp4")
    calls = []
    download = Mock(return_value=b"downloaded video")

    def hash_input(video_input, source, file_hash, *, decode_backend):
        calls.append((video_input, source, decode_backend))
        if isinstance(video_input, Path):
            raise error_type("Local input failed")
        return b"h" * 32

    monkeypatch.setattr(hasher, "_phash_file", hash_input)
    monkeypatch.setattr(hasher, "_fetch_file", download)

    result = hasher._hash_resolved_input("file", local_path, "local_path", backend)

    assert isinstance(result, dedup.PerceptuallyHashedFile)
    assert result.perceptual_hash == b"h" * 32
    download.assert_called_once_with("file")
    assert calls[-1] == (b"downloaded video", "hydrus_http", "software")
    assert len(calls) == (3 if backend == "nvdec" else 2)


def test_balanced_http_failure_returns_api_error(monkeypatch):
    hasher = dedup.FileHasher(object(), api=object())
    error = dedup.HydrusApiException(RuntimeError("API unavailable"), transport_failure=True)
    monkeypatch.setattr(hasher, "_phash_file", Mock(side_effect=OSError("Local input failed")))
    monkeypatch.setattr(hasher, "_fetch_file", Mock(side_effect=error))
    monkeypatch.setattr(dedup.time, "sleep", lambda _seconds: None)

    result = hasher._hash_resolved_input("file", Path("C:/missing.mp4"), "local_path", "software")

    assert isinstance(result, dedup.FailedPerceptuallyHashedFile)
    assert result.exc is error


def test_balanced_cancellation_preserves_current_batch_and_continues(monkeypatch, tmp_path):
    files = ["a" * 64, "b" * 64]
    database = DedupeDB.DedupeDb(tmp_path, "videohashes.sqlite")
    database.init_connection()
    database.create_tables()
    database.commit()
    deduper = object.__new__(dedup.HydrusVideoDeduplicator)
    deduper.client = FakeClient(dict.fromkeys(files, 8))
    deduper.client.get_video_hashes = lambda _tags: files
    deduper.db = database
    deduper.job_count = 1
    deduper.diagnostics = None
    deduper.page_logger = None
    deduper.update_progress_callback = None
    deduper.search_tags = []
    deduper.hydlog = Mock()
    checks = 0

    def interrupt_after_one_result():
        nonlocal checks
        checks += 1
        if checks > 1:
            raise KeyboardInterrupt
        return False

    deduper.should_skip_step_fn = interrupt_after_one_result
    monkeypatch.setenv("HVD_CPU_GPU_DECODE_BALANCE", "1")
    monkeypatch.setenv("HVD_CPU_DECODE_WORKERS", "1")
    monkeypatch.setenv("HVD_NVDEC", "1")
    monkeypatch.setenv("HVD_NVDEC_GPU_RESIDENT", "1")
    monkeypatch.setattr(dedup, "input_buffer_budget", lambda: MIB)
    monkeypatch.setattr(dedup.FileHasher, "_local_file_path", lambda *_args: Path("C:/video.mp4"))
    monkeypatch.setattr(dedup.FileHasher, "_phash_file", lambda *_args, **_kwargs: b"h" * 32)
    monkeypatch.setattr(dedup.Vpdq, "gpu_resident_route_decision", lambda _input: ("nvdec", None, {}))

    try:
        assert deduper._deduplicate(skip_hashing=False, skip_search=True) == 0
        assert database.execute("SELECT COUNT(*) FROM phashed_file_queue").fetchone()[0] == 1
        database.conn.rollback()
        assert database.execute("SELECT COUNT(*) FROM phashed_file_queue").fetchone()[0] == 1
    finally:
        database.close()
