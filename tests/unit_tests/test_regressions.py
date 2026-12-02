"""Search/submission regressions using disposable databases and a mocked Hydrus API."""

from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import typer
from typer.testing import CliRunner

from hydrusvideodeduplicator import entrypoint
from hydrusvideodeduplicator.db import DedupeDB
from hydrusvideodeduplicator.db_lock import DatabaseBusyError, database_lock
from hydrusvideodeduplicator.dedup import FileHasher, HydrusVideoDeduplicator
from hydrusvideodeduplicator.frame_index_search import run_frame_index_search
from hydrusvideodeduplicator.frame_index_state import FrameSearchState, reset_frame_search_state, state_path_for
from hydrusvideodeduplicator.search_diagnostics import SearchDiagnostics


@pytest.fixture
def database(tmp_path):
    db = DedupeDB.DedupeDb(tmp_path, "videohashes.sqlite")
    db.init_connection()
    db.create_tables()
    db.commit()
    try:
        yield db
    finally:
        db.close()


def add_hashed(db, file_hash, packed):
    db.add_file(file_hash)
    db.add_perceptual_hash(packed)
    db.associate_file_with_perceptual_hash(file_hash, packed)


def make_deduper(db, threshold=50):
    client = SimpleNamespace(client=SimpleNamespace(set_file_relationships=Mock()))
    return HydrusVideoDeduplicator(db, client=client, similarity_threshold=threshold)


def exact_search(db, submit, threshold, **kwargs):
    return run_frame_index_search(
        db.db_dir / db.db_name,
        submit,
        context="test-client",
        threshold=threshold,
        workers=1,
        output_directory=db.db_dir / "logs",
        **kwargs,
    )


@pytest.mark.parametrize("queries_only", [True, False])
def test_reset_preserves_inventory_and_only_clears_requested_state(database, queries_only):
    path = database.db_dir / database.db_name
    digests = {"a" * 64: b"a", "b" * 64: b"b", "c" * 64: b"c"}
    with closing(FrameSearchState(state_path_for(path))) as state:
        state.prepare(digests)
        for context in ("client-one", "client-two"):
            state.finish_query(context, list(digests), digests, 50)
            state.acknowledge(context, "a" * 64, "b" * 64, digests)
            state.record_pending(context, "a" * 64, "c" * 64, digests, 75)
        before = {
            table: state.connection.execute(f"SELECT * FROM {table}").fetchall()
            for table in ("metadata", "inventory", "inventory_changes", "submitted", "pending")
        }
    original_hashes = path.read_bytes()

    with database_lock(path):
        reset_frame_search_state(state_path_for(path), queries_only=queries_only)

    assert path.read_bytes() == original_hashes
    with closing(FrameSearchState(state_path_for(path))) as state:
        assert state.connection.execute("SELECT COUNT(*) FROM completed").fetchone() == (0,)
        for table, rows in before.items():
            expected = [] if not queries_only and table in ("submitted", "pending") else rows
            assert state.connection.execute(f"SELECT * FROM {table}").fetchall() == expected


def test_query_reset_repeats_search_without_resubmitting_acknowledged_pairs(database):
    for key in ("a" * 64, "b" * 64):
        add_hashed(database, key, bytes(32))
    database.commit()
    submit = Mock()
    assert exact_search(database, submit, 50)["submitted_pairs"] == 1
    with database_lock(database.db_dir / database.db_name):
        reset_frame_search_state(state_path_for(database.db_dir / database.db_name), queries_only=True)
    result = exact_search(database, submit, 50)
    assert result["completed_query_collections"] > 0
    assert result["submitted_pairs"] == 0
    submit.assert_called_once()


def test_pending_pairs_respect_threshold_and_survive_for_later_submission(database):
    db = database
    db.add_to_phashed_files_queue("a" * 64, bytes(32) + bytes([255]) * 32)
    db.add_to_phashed_files_queue("b" * 64, bytes(32) + bytes([85]) * 32)
    db.commit()
    submit = Mock()
    dry = exact_search(db, submit, 50, submission_enabled=False, persist_progress=True)
    strict = exact_search(db, submit, 90)
    assert dry["complete"] and strict["complete"]
    assert strict["unique_pairs"] == strict["submitted_pairs"] == 0
    submit.assert_not_called()
    with closing(FrameSearchState(state_path_for(db.db_dir / db.db_name))) as state:
        assert len(state.pending_pairs("test-client")) == 1
    relaxed = exact_search(db, submit, 50)
    assert relaxed["complete"] and relaxed["submitted_pairs"] == 1
    submit.assert_called_once_with("a" * 64, "b" * 64)
    repeated = exact_search(db, submit, 50)
    assert repeated["complete"] and repeated["submitted_pairs"] == 0
    assert submit.call_count == 1


def test_pending_replay_reports_only_qualifying_directions(database):
    db = database
    db.add_to_phashed_files_queue("a" * 64, bytes(32))
    db.add_to_phashed_files_queue("b" * 64, bytes(32) + bytes([255]) * 32)
    db.commit()
    submit = Mock()
    assert exact_search(db, submit, 50, submission_enabled=False, persist_progress=True)["complete"]
    report_pairs = Mock()
    report = exact_search(db, submit, 90, record_pair=report_pairs)
    assert report["complete"] and report["submitted_pairs"] == 1
    report_pairs.assert_called_once_with("a" * 64, "b" * 64, 100)
    matches = (Path(report["report_directory"]) / "matches.jsonl").read_text().splitlines()
    assert [json.loads(row)["directional_score"] for row in matches] == [100]


def test_incremental_inventory_addition_preserves_old_pair_direction(database, tmp_path):
    old_file, new_file = "a" * 64, "b" * 64
    add_hashed(database, old_file, bytes(32))
    database.commit()
    submit = Mock()
    diagnostics = SearchDiagnostics(tmp_path / "diagnostics", groups={"time"}, trace_limit=1000)
    try:
        initial = exact_search(
            database, submit, 90, submission_enabled=False, persist_progress=True, diagnostics=diagnostics
        )
        assert initial["complete"] and initial["unique_pairs"] == 0

        # The old one-frame query scores 100 against the new two-frame candidate.
        # The reverse score is only 50, so a new-file-only query misses the pair at 90.
        add_hashed(database, new_file, bytes(32) + bytes([255]) * 32)
        database.commit()
        incremental_pairs = []
        incremental = exact_search(
            database,
            submit,
            90,
            submission_enabled=False,
            persist_progress=True,
            diagnostics=diagnostics,
            record_pair=lambda left, right, score: incremental_pairs.append((left, right, score)),
        )
    finally:
        diagnostics.close()
    assert incremental["complete"]
    assert incremental["inventory_expanded"] is True
    assert incremental["coverage_invalidated"] is False
    assert incremental["coverage_reset_query_files"] == 0
    assert incremental["coverage_preserved_query_files"] == 1
    assert incremental["previously_completed_query_files"] == 1
    assert incremental["pending_query_files"] == 1
    assert incremental["incremental_query_files"] == 1
    assert incremental["incremental_candidate_files"] == 1
    assert incremental["completed_query_collections"] == 2
    assert incremental["inventory_changes_pruned"] == 1
    assert incremental_pairs == [(old_file, new_file, 100)]

    # A clean full search must produce the same pair and directional score.
    fresh_dir = tmp_path / "fresh"
    fresh_dir.mkdir()
    fresh = DedupeDB.DedupeDb(fresh_dir, "videohashes.sqlite")
    fresh.init_connection()
    fresh.create_tables()
    for file_hash, packed in ((old_file, bytes(32)), (new_file, bytes(32) + bytes([255]) * 32)):
        add_hashed(fresh, file_hash, packed)
    fresh.commit()
    try:
        fresh_pairs = []
        full = exact_search(
            fresh,
            submit,
            90,
            submission_enabled=False,
            persist_progress=True,
            record_pair=lambda left, right, score: fresh_pairs.append((left, right, score)),
        )
        assert full["complete"]
        assert fresh_pairs == incremental_pairs
    finally:
        fresh.close()

    repeated = exact_search(database, submit, 90, submission_enabled=False, persist_progress=True)
    assert repeated["complete"] and repeated["completed_query_collections"] == 0


def test_frame_search_state_v2_migration_preserves_completed_coverage(tmp_path):
    state_path = tmp_path / "legacy-frame-search-state.sqlite"
    old_hash = "a" * 64
    old_digest = b"old packed-hash digest"
    new_hash = "b" * 64
    new_digest = b"new packed-hash digest"
    with closing(sqlite3.connect(state_path)) as connection:
        connection.executescript("""
            CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE inventory(file_hash TEXT PRIMARY KEY,digest BLOB NOT NULL);
            CREATE TABLE completed(context TEXT,file_hash TEXT,digest BLOB,min_score INTEGER,
                                   PRIMARY KEY(context,file_hash));
            CREATE TABLE submitted(context TEXT,hash_a TEXT,hash_b TEXT,digest_a BLOB,digest_b BLOB,
                                   PRIMARY KEY(context,hash_a,hash_b));
            CREATE TABLE pending(context TEXT,hash_a TEXT,hash_b TEXT,digest_a BLOB,digest_b BLOB,
                                 score_a_to_b REAL,score_b_to_a REAL,
                                 PRIMARY KEY(context,hash_a,hash_b));
            INSERT INTO metadata VALUES ('version','2');
            INSERT INTO metadata VALUES ('algorithm','exact_hamming_lt31_directional_score_v1');
        """)
        connection.execute("INSERT INTO inventory VALUES (?,?)", (old_hash, old_digest))
        connection.execute("INSERT INTO completed VALUES (?,?,?,?)", ("test-client", old_hash, old_digest, 50))
        connection.commit()

    with closing(FrameSearchState(state_path)) as state:
        assert state.completion_generations("test-client", 50) == {old_hash: 1}
        assert state.prepare({old_hash: old_digest, new_hash: new_digest})
        assert state.inventory_generation == 2
        assert state.completion_generations("test-client", 50) == {old_hash: 1}
        assert state.changes_after(1, {old_hash: old_digest, new_hash: new_digest}) == {new_hash: 2}


def test_pending_submission_failure_can_be_retried(database):
    db = database
    for key in ("a" * 64, "b" * 64):
        db.add_to_phashed_files_queue(key, bytes(32))
    db.commit()
    submit = Mock()
    assert exact_search(db, submit, 50, submission_enabled=False, persist_progress=True)["complete"]
    submit.side_effect = RuntimeError("Simulated submission failure")
    failed = exact_search(db, submit, 50)
    assert failed["status"] == "failed" and failed["submitted_pairs"] == 0
    submit.reset_mock(side_effect=True)
    retry = exact_search(db, submit, 50)
    assert retry["complete"] and retry["submitted_pairs"] == 1
    submit.assert_called_once()


@pytest.mark.parametrize("collect", [False, True])
def test_efi_only_collects_pairs_when_requested(database, monkeypatch, collect):
    deduper = make_deduper(database)
    deduper.submit_results = False
    deduper.collect_test_run_pairs = collect

    def search(*args, **kwargs):
        record = kwargs["record_pair"]
        if collect:
            record("a" * 64, "b" * 64, 100)
            record("b" * 64, "a" * 64, 50)
        else:
            assert record is None
        return {"complete": True, "unique_pairs": 1}

    monkeypatch.setattr("hydrusvideodeduplicator.dedup.run_frame_index_search", search)
    assert deduper.find_potential_duplicates() == 1
    assert deduper.test_run_pairs == ({("a" * 64, "b" * 64): [100, 50]} if collect else {})


@pytest.mark.parametrize("interruption", ["skip", "keyboard", "submission"])
def test_incremental_interruption_preserves_pending_files_and_acknowledged_pairs(database, interruption):
    old_files, new_file = ("a" * 64, "b" * 64), "c" * 64
    for key in old_files:
        add_hashed(database, key, bytes(32))
    database.commit()
    assert exact_search(database, Mock(), 90)["complete"]
    add_hashed(database, new_file, bytes(32) + bytes([255]) * 32)
    database.commit()
    submit = Mock()
    should_skip = None
    if interruption == "skip":

        def should_skip():
            return submit.call_count >= 1
    else:
        error = KeyboardInterrupt if interruption == "keyboard" else RuntimeError("Submission failed")
        submit.side_effect = [None, error]

    interrupted = exact_search(database, submit, 90, should_skip=should_skip)

    assert interrupted["status"] == ("failed" if interruption == "submission" else "interrupted")
    assert interrupted["submitted_pairs"] == 1
    with closing(FrameSearchState(state_path_for(database.db_dir / database.db_name))) as state:
        assert new_file not in state.completed_at("test-client", 90)
        assert all(
            generation < state.inventory_generation
            for generation in state.completion_generations("test-client", 90).values()
        )
    submitted_before_retry = [frozenset(call.args) for call in submit.call_args_list[:1]]
    submit.reset_mock(side_effect=True)

    retried = exact_search(database, submit, 90)

    assert retried["complete"] and retried["submitted_pairs"] == 1
    submitted = submitted_before_retry + [frozenset(call.args) for call in submit.call_args_list]
    assert len(submitted) == len(set(submitted)) == 2
    assert set(submitted) == {frozenset((key, new_file)) for key in old_files}


def test_efi_no_submission_run_leaves_live_search_eligible(database):
    for key in ("a" * 64, "b" * 64):
        add_hashed(database, key, bytes(32))
    database.commit()
    submit = Mock()

    dry = exact_search(database, submit, 50, submission_enabled=False)

    assert dry["complete"] and dry["unique_pairs"] == 1
    submit.assert_not_called()
    assert not state_path_for(database.db_dir / database.db_name).exists()
    live = exact_search(database, submit, 50)
    assert live["complete"] and live["submitted_pairs"] == 1
    submit.assert_called_once()
    assert exact_search(database, submit, 50)["submitted_pairs"] == 0


@pytest.mark.parametrize("option", ["--use-vptree", "--clear-search-tree"])
def test_cli_rejects_removed_tree_options(option):
    app = typer.Typer()
    app.command()(entrypoint.main)

    result = CliRunner().invoke(app, [option])

    assert result.exit_code == 2
    assert "No such option" in result.output


def test_efi_pipeline_searches_new_hashes_directly_from_pending_queue(database, monkeypatch):
    client = Mock()
    files = ["a" * 64, "b" * 64]
    client.get_video_hashes.return_value = files
    client.get_potential_duplicate_count_hydrus.return_value = 0
    client.client.api_url = "http://localhost:45869"
    client.client.get_services.return_value = {"services": {"local": {"type": 2}}}
    monkeypatch.setenv("HVD_CPU_GPU_DECODE_BALANCE", "0")
    monkeypatch.setattr("hydrusvideodeduplicator.dedup.input_buffer_budget", lambda: 0)
    monkeypatch.setattr(FileHasher, "_local_file_path", lambda *_args: None)
    monkeypatch.setattr(FileHasher, "_fetch_file", lambda *_args: b"video")
    monkeypatch.setattr(FileHasher, "_phash_file", lambda *_args, **_kwargs: bytes(32))
    deduper = HydrusVideoDeduplicator(database, client=client)
    deduper.frame_index_workers = 1

    assert deduper.deduplicate(skip_hashing=False) == 1

    client.client.set_file_relationships.assert_called_once()
    assert database.get_num_phashed_files() == len(files)
    assert database.execute("SELECT COUNT(*) FROM phashed_file_queue").fetchone()[0] == len(files)
    assert database.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 0
    tables = {row[0] for row in database.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables == {"version", "files", "shape_perceptual_hashes", "shape_perceptual_hash_map", "phashed_file_queue"}


def test_gui_starts_with_efi_database_and_efi_reset_controls(tmp_path):
    pytest.importorskip("PySide6.QtWidgets")
    script = """
from contextlib import closing
import logging
from pathlib import Path
import sqlite3
import sys
import time
from PySide6.QtWidgets import QApplication, QPushButton, QMessageBox
from unittest.mock import Mock
from hydrusvideodeduplicator.config import Config
from hydrusvideodeduplicator.dedup import HashingProgress, SearchingForDuplicatesProgress, DoneProgress
from hydrusvideodeduplicator.gui.gui import MainWindow
from hydrusvideodeduplicator.gui import gui as gui_module

app = QApplication([])
config = Config._load({'DEDUP_DATABASE_DIR': sys.argv[1], 'HYDRUS_API_KEY': 'test'})
window = MainWindow(logging.getLogger('gui-smoke'), config)
try:
    path = Path(sys.argv[1]) / 'videohashes.sqlite'
    expected_tables = {'version', 'files', 'shape_perceptual_hashes', 'shape_perceptual_hash_map', 'phashed_file_queue'}
    deadline = time.monotonic() + 5
    tables = set()
    while (tables != expected_tables or not window._database_ready) and time.monotonic() < deadline:
        app.processEvents()
        if path.exists():
            with closing(sqlite3.connect(path)) as connection:
                tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        time.sleep(.01)
    assert tables == expected_tables, tables
    assert window._database_ready
    labels = [button.text() for button in window.findChildren(QPushButton)]
    assert 'Reset search progress' in labels and 'Reset Hydrus potential duplicates' in labels, labels
    assert all('Tree' not in text and 'Clear Search' not in text for text in labels), labels
    assert window.reset_search_progress_btn.isEnabled()
    window.set_database_controls_enabled(False)
    assert not window.reset_search_progress_btn.isEnabled()
    assert not window.reset_hydrus_potential_duplicates_btn.isEnabled()
    window.set_database_controls_enabled(True)
    resets = []
    window.worker.reset_completed.connect(lambda *result: resets.append(result))
    QMessageBox.information = lambda *args, **kwargs: None
    QMessageBox.question = lambda *args, **kwargs: QMessageBox.StandardButton.No
    window.reset_search_progress_btn.click()
    assert not resets and window.reset_search_progress_btn.isEnabled()
    QMessageBox.question = lambda *args, **kwargs: QMessageBox.StandardButton.Yes
    window.reset_search_progress_btn.click()
    assert not window.reset_search_progress_btn.isEnabled()
    deadline = time.monotonic() + 5
    while (not resets or not window.reset_search_progress_btn.isEnabled()) and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert resets == [('queries', None)], resets
    assert window.reset_search_progress_btn.isEnabled()
    client = Mock()
    client.get_video_hashes.return_value = ['a' * 64]
    gui_module.create_client = lambda *args: client
    window.reset_hydrus_potential_duplicates_btn.click()
    deadline = time.monotonic() + 5
    while (len(resets) < 2 or not window.reset_search_progress_btn.isEnabled()) and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert resets[-1] == ('hydrus', None), resets
    client.reset_potential_duplicates.assert_called_once_with(['a' * 64])
    assert window.reset_hydrus_potential_duplicates_btn.isEnabled()
    for progress in [HashingProgress(1, 2), SearchingForDuplicatesProgress(1, 2), DoneProgress(None)]:
        window.progress_updated_callback(progress)
    for threshold in ('0', 'nan', '101'):
        window.similarity_threshold_textbox.setText(threshold)
        try:
            window.get_dedupe_params()
        except RuntimeError:
            pass
        else:
            raise AssertionError(threshold)
    window.similarity_threshold_textbox.setText('50')
    assert window.get_dedupe_params().similarity_threshold == 50
finally:
    window.close()
    app.processEvents()
    assert not window.worker_thread.isRunning()
"""
    environment = dict(os.environ, QT_QPA_PLATFORM="offscreen")

    result = subprocess.run(
        [os.sys.executable, "-c", script, str(tmp_path)],
        env=environment,
        text=True,
        capture_output=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_test_database_copy_accepts_relative_directory_and_copies_state(database, monkeypatch):
    root = database.db_dir
    database.execute("INSERT INTO files(file_hash) VALUES (?)", ("a" * 64,))
    database.commit()
    with closing(FrameSearchState(state_path_for(root / database.db_name))) as state:
        state.record_pending("test-client", "a" * 64, "b" * 64, {"a" * 64: b"a", "b" * 64: b"b"}, 50)
    monkeypatch.chdir(root.parent)
    monkeypatch.setattr(DedupeDB, "_DB_FILE_NAME", "videohashes.sqlite")
    target = entrypoint.prepare_test_database(Path(root.name), entrypoint.TestRunMode.TEMP)
    assert target == root / "test-videohashes.sqlite"
    with closing(sqlite3.connect(target)) as copy:
        assert copy.execute("SELECT file_hash FROM files").fetchall() == [("a" * 64,)]
    with closing(FrameSearchState(state_path_for(target))) as state:
        assert state.pending_pairs("test-client") == [("a" * 64, "b" * 64, 50, None)]


def test_missing_source_preserves_previous_test_database(tmp_path, monkeypatch):
    target = tmp_path / "test-videohashes.sqlite"
    target.write_bytes(b"Previous test database")
    monkeypatch.setattr(DedupeDB, "_DB_FILE_NAME", "videohashes.sqlite")
    with pytest.raises(typer.BadParameter, match="existing videohashes"):
        entrypoint.prepare_test_database(tmp_path, entrypoint.TestRunMode.TEMP)
    assert target.read_bytes() == b"Previous test database"


@pytest.mark.parametrize("mode", [None, *entrypoint.TestRunMode])
@pytest.mark.parametrize("submit_results", [None, "true", "false"])
def test_cli_only_collects_test_run_reports(database, monkeypatch, capsys, mode, submit_results):
    submission_enabled = mode is None if submit_results is None else submit_results == "true"
    client = Mock()
    client.get_api_version.return_value = 1
    client.get_hydrus_api_version.return_value = 1
    monkeypatch.setattr(entrypoint, "create_client", Mock(return_value=client))
    monkeypatch.setattr(DedupeDB, "_db_dir", database.db_dir)
    monkeypatch.setattr(DedupeDB, "_DB_FILE_NAME", database.db_name)

    def deduplicate(deduper, **kwargs):
        assert deduper.collect_test_run_pairs is (mode is not None)
        assert deduper.submit_results is submission_enabled
        deduper._record_test_run_pair("a" * 64, "b" * 64, 100)
        deduper._record_test_run_pair("b" * 64, "a" * 64, 50)
        return 1

    monkeypatch.setattr(HydrusVideoDeduplicator, "deduplicate", deduplicate)
    assert (
        entrypoint.main(
            api_key="review-dummy",
            api_url="http://localhost:45869",
            threshold=50,
            job_count=1,
            dedup_database_dir=database.db_dir,
            test_run=mode,
            submit_results=submit_results,
            frame_index_workers=1,
            verbose=True,
        )
        == 1
    )
    message = (
        "Duplicate results will be submitted to Hydrus."
        if submission_enabled
        else "Duplicate results will NOT be submitted to Hydrus."
    )
    assert message in capsys.readouterr().out
    report = database.db_dir / "logs" / "pairs.json"
    if mode is None:
        assert not report.exists()
    else:
        assert json.loads(report.read_text()) == {
            "file_a": "a" * 64,
            "file_b": "b" * 64,
            "score_a_to_b": 100,
            "score_b_to_a": 50,
        }


def test_busy_cli_preserves_search_state(database, monkeypatch):
    path = database.db_dir / database.db_name
    digests = {"a" * 64: b"a", "b" * 64: b"b"}
    with closing(FrameSearchState(state_path_for(path))) as state:
        state.prepare(digests)
        state.finish_query("test-client", list(digests), digests, 50)
        state.acknowledge("test-client", "a" * 64, "b" * 64, digests)
        before = list(state.connection.iterdump())
    database_before = list(database.conn.iterdump())
    connect = Mock()
    monkeypatch.setattr(entrypoint, "create_client", connect)

    with database_lock(path), pytest.raises(typer.Exit) as failure:
        entrypoint.main(
            api_key="review-dummy",
            dedup_database_dir=database.db_dir,
            frame_index_workers=1,
            clear_search_cache=True,
        )

    assert failure.value.exit_code == 1
    connect.assert_not_called()
    assert list(database.conn.iterdump()) == database_before
    with closing(FrameSearchState(state_path_for(path))) as state:
        assert list(state.connection.iterdump()) == before


@pytest.mark.parametrize("mode", [entrypoint.TestRunMode.NEW, entrypoint.TestRunMode.TEMP])
def test_busy_cli_preserves_test_database_and_report(database, monkeypatch, mode):
    root = database.db_dir
    target = root / "test-videohashes.sqlite"
    target_state = state_path_for(target)
    report = root / "logs" / "pairs.json"
    report.parent.mkdir()
    preserved = {target: b"existing test database", target_state: b"existing state", report: b"existing report"}
    for path, content in preserved.items():
        path.write_bytes(content)
    monkeypatch.setattr(entrypoint, "create_client", Mock())

    with database_lock(root / database.db_name), pytest.raises(typer.Exit) as failure:
        entrypoint.main(
            api_key="review-dummy",
            dedup_database_dir=root,
            test_run=mode,
            frame_index_workers=1,
        )

    assert failure.value.exit_code == 1
    assert {path: path.read_bytes() for path in preserved} == preserved


def test_cli_holds_lock_through_reset_and_deduplication(database, monkeypatch):
    path = database.db_dir / database.db_name
    digests = {"a" * 64: b"a"}
    with closing(FrameSearchState(state_path_for(path))) as state:
        state.prepare(digests)
        state.finish_query("test-client", list(digests), digests, 50)
    monkeypatch.setattr(entrypoint, "create_client", Mock(return_value=Mock()))

    def deduplicate(deduper, skip_hashing, skip_search):
        with pytest.raises(DatabaseBusyError), database_lock(path):
            pytest.fail("CLI released its lock before deduplication")
        with closing(FrameSearchState(state_path_for(path))) as state:
            assert state.completed_at("test-client", 50) == set()
        return 0

    monkeypatch.setattr(HydrusVideoDeduplicator, "_deduplicate", deduplicate)
    assert (
        entrypoint.main(
            api_key="review-dummy",
            dedup_database_dir=database.db_dir,
            clear_search_cache=True,
            frame_index_workers=1,
        )
        == 0
    )
    with database_lock(path):
        pass


def test_cli_releases_lock_after_setup_failure(database, monkeypatch):
    monkeypatch.setattr(entrypoint, "create_client", Mock(side_effect=RuntimeError("Setup failed")))
    with pytest.raises(RuntimeError, match="Setup failed"):
        entrypoint.main(api_key="review-dummy", dedup_database_dir=database.db_dir, frame_index_workers=1)
    with database_lock(database.db_dir / database.db_name):
        pass


def test_library_deduplication_still_acquires_operation_lock(database):
    deduper = make_deduper(database)
    with database_lock(database.db_dir / database.db_name), pytest.raises(DatabaseBusyError):
        deduper.deduplicate(skip_hashing=True)


def test_cli_rejects_invalid_submission_option():
    with pytest.raises(typer.BadParameter, match="either true or false"):
        entrypoint.main(api_key="review-dummy", submit_results="invalid")


@pytest.mark.parametrize("skip_hashing", [False, True])
def test_docker_entrypoint_uses_supported_cli_arguments(tmp_path, skip_hashing):
    bash = shutil.which("bash")
    if bash is None and Path("C:/Program Files/Git/bin/bash.exe").is_file():
        bash = "C:/Program Files/Git/bin/bash.exe"
    if bash is None:
        pytest.skip("Bash is required to execute the Docker entrypoint")
    wrapper = tmp_path / "python"
    wrapper.write_text('#!/usr/bin/env bash\nprintf "%s\\0" "$@" > "$HVD_CAPTURE"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    capture = tmp_path / "arguments"
    env = {key: value for key, value in os.environ.items() if not key.startswith(("HYDRUS_", "HVD_"))}
    env.update(
        PATH=str(tmp_path) + os.pathsep + env["PATH"],
        HYDRUS_API_KEY="review key with 'quotes'",
        SKIP_HASHING=str(skip_hashing).lower(),
        HVD_CAPTURE=capture.as_posix(),
    )
    script = Path(__file__).parents[2] / "docker-entrypoint.sh"
    subprocess.run([bash, script.as_posix()], env=env, check=True, capture_output=True, timeout=10)
    arguments = capture.read_bytes().decode().rstrip("\0").split("\0")
    assert arguments[:2] == ["-m", "hydrusvideodeduplicator"]
    assert arguments[arguments.index("--api-key") + 1] == env["HYDRUS_API_KEY"]
    assert "--skip-hashing" not in arguments and "--no-skip-hashing" not in arguments
    if skip_hashing:
        assert arguments[arguments.index("--skip") + 1] == "hash"
    else:
        assert "--skip" not in arguments
    app = typer.Typer()
    app.command()(entrypoint.main)
    result = CliRunner().invoke(app, arguments[2:] + ["--help"])
    assert result.exit_code == 0, result.output
