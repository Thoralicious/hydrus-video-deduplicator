"""Replay the archived media through HTTP hashing and resumable EFI submissions."""

from contextlib import closing
from pathlib import Path
import sqlite3

import pytest
import vcr

from hydrusvideodeduplicator import dedup, entrypoint
from hydrusvideodeduplicator.db import DedupeDB
from tests.check_testdb import check_testdb_exists
from tests.acceptance_tests.vcr_fixtures import ArchivedEfiCassette, relationship_body, submitted_pairs


@pytest.mark.parametrize("prefetch_mib", [0, 32])
def test_main_replays_http_hashing_and_resumes_efi(tmp_path, monkeypatch, prefetch_mib):
    check_testdb_exists()
    archive = Path(__file__).parents[1] / "testdb/fixtures/vcr_cassettes/main.zip"
    monkeypatch.setattr(DedupeDB, "_db_dir", DedupeDB.get_db_dir())
    monkeypatch.setattr(DedupeDB, "_DB_FILE_NAME", DedupeDB.get_db_name())
    monkeypatch.setattr(dedup, "input_buffer_budget", lambda: prefetch_mib * 1024 * 1024)
    # Keep this recorded HTTP test independent of host hardware and local paths.
    monkeypatch.setenv("HVD_NVDEC", "0")
    monkeypatch.setenv("HVD_NVDEC_GPU_RESIDENT", "0")
    monkeypatch.setenv("HVD_CPU_GPU_DECODE_BALANCE", "0")
    replay = vcr.VCR(record_mode="none")
    replay.register_persister(ArchivedEfiCassette)
    replay.register_matcher("relationship_body", relationship_body)
    replay.match_on += ("relationship_body",)
    arguments = dict(
        api_key="replay-only-api-key",
        api_url="https://localhost:45869",
        dedup_database_dir=tmp_path,
        file_service_key=None,
        failed_page_name=None,
        query=None,
        threshold=50,
        job_count=1,
        frame_index_workers=1,
        verify_cert=None,
    )

    with replay.use_cassette(archive) as cassette:
        expected = submitted_pairs(cassette.requests)
        assert len(expected) == 15
        assert entrypoint.main(**arguments) == len(expected)
        played = [
            request for index, request in enumerate(cassette.requests) for _ in range(cassette.play_counts[index])
        ]
        submissions = [request for request in played if request.method == "POST"]
        assert len(submissions) == len(expected)
        assert submitted_pairs(submissions) == expected
        assert sum(request.path == "/get_files/file" for request in played) == 6
        assert sum(request.path == "/get_files/file_metadata" for request in played) == int(prefetch_mib > 0)

    with closing(sqlite3.connect(tmp_path / "videohashes.sqlite")) as connection:
        assert connection.execute("SELECT COUNT(*) FROM phashed_file_queue").fetchone()[0] == 6

    # A second run must reuse cached hashes and acknowledged submissions.
    with replay.use_cassette(archive) as cassette:
        assert entrypoint.main(**arguments, skip=entrypoint.SkipStage.HASH) == 0
        played = [request for index, request in enumerate(cassette.requests) if cassette.play_counts[index]]
        assert all(request.method != "POST" for request in played)
        assert all(request.path not in ("/get_files/file", "/get_files/file_metadata") for request in played)
