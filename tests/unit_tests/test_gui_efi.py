"""GUI database controls use EFI state and the shared operation lock."""

from contextlib import closing
import importlib
import logging
from unittest.mock import Mock

import pytest

from hydrusvideodeduplicator.db import DedupeDB
from hydrusvideodeduplicator.db_lock import DatabaseBusyError, database_lock
from hydrusvideodeduplicator.frame_index_state import FrameSearchState, state_path_for
from tests.unit_tests.test_legacy_efi_compatibility import create_legacy_database

pytest.importorskip("PySide6.QtWidgets")
gui = importlib.import_module("hydrusvideodeduplicator.gui.gui")


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setattr(DedupeDB, "_db_dir", DedupeDB.get_db_dir())
    monkeypatch.setattr(DedupeDB, "_DB_FILE_NAME", DedupeDB.get_db_name())
    instance = gui.Worker()
    instance.init(logging.getLogger("test-gui"), gui.QSemaphore(1))
    instance.db = DedupeDB.DedupeDb(tmp_path, "videohashes.sqlite")
    instance.db.init_connection()
    with instance.db.conn:
        instance.db.create_tables()
    yield instance
    if instance.db is not None:
        instance.db.close()


def seed_state(worker):
    digests = {"a" * 64: b"a", "b" * 64: b"b", "c" * 64: b"c"}
    with closing(FrameSearchState(state_path_for(worker.database_path()))) as state:
        state.prepare(digests)
        state.finish_query("client", list(digests), digests, 50)
        state.acknowledge("client", "a" * 64, "b" * 64, digests)
        state.record_pending("client", "a" * 64, "c" * 64, digests, 75)
    return snapshot(worker)


def snapshot(worker):
    with closing(FrameSearchState(state_path_for(worker.database_path()))) as state:
        return {
            table: state.connection.execute(f"SELECT * FROM {table}").fetchall()
            for table in ("metadata", "inventory", "completed", "submitted", "pending")
        }


def parameters():
    return gui.HydrusRequestParameters("http://localhost:45869", "test", [], None)


def test_reset_search_progress_keeps_pending_and_submitted_pairs(worker, monkeypatch):
    before = seed_state(worker)
    connect = Mock()
    monkeypatch.setattr(gui, "create_client", connect)
    results = []
    worker.reset_completed.connect(lambda *result: results.append(result))

    worker.reset_search_progress()

    assert results == [("queries", None)]
    assert snapshot(worker) == dict(before, completed=[])
    connect.assert_not_called()


@pytest.mark.parametrize("failure", [None, "connect", "permissions", "selection", "reset"])
def test_hydrus_reset_clears_local_state_only_after_remote_success(worker, monkeypatch, failure):
    before = seed_state(worker)
    client = Mock()
    selected = ["a" * 64, "b" * 64]
    client.get_video_hashes.return_value = selected

    def assert_locked():
        with pytest.raises(DatabaseBusyError), database_lock(worker.database_path()):
            pass

    def connect(*_args):
        assert_locked()
        if failure == "connect":
            raise RuntimeError("Connection failed")
        return client

    def reset(hashes):
        assert hashes == selected
        assert_locked()
        assert snapshot(worker) == before
        if failure == "reset":
            raise RuntimeError("Hydrus reset failed")

    client.reset_potential_duplicates.side_effect = reset
    if failure == "permissions":
        client.verify_permissions.side_effect = RuntimeError("Permission failure")
    if failure == "selection":
        client.get_video_hashes.side_effect = RuntimeError("Selection failed")
    monkeypatch.setattr(gui, "create_client", connect)
    results = []
    worker.reset_completed.connect(lambda *result: results.append(result))

    worker.reset_hydrus_potential_duplicates(parameters())

    assert results[0][0] == "hydrus"
    if failure is None:
        assert results[0][1] is None
        assert snapshot(worker) == dict(before, completed=[], submitted=[], pending=[])
    else:
        assert isinstance(results[0][1], RuntimeError)
        assert snapshot(worker) == before
    with database_lock(worker.database_path()):
        pass


@pytest.mark.parametrize("operation", ["queries", "hydrus", "dedupe", "maintenance"])
def test_busy_gui_operations_preserve_state_and_do_not_contact_hydrus(worker, monkeypatch, operation):
    before = seed_state(worker)
    connect = Mock()
    monkeypatch.setattr(gui, "create_client", connect)
    results = []
    worker.reset_completed.connect(lambda *result: results.append(result[-1]))
    worker.dedupe_completed.connect(lambda _count, error: results.append(error))
    worker.run_db_maintenance_completed.connect(lambda error, *_stats: results.append(error))
    with database_lock(worker.database_path()):
        if operation == "queries":
            worker.reset_search_progress()
        elif operation == "hydrus":
            worker.reset_hydrus_potential_duplicates(parameters())
        elif operation == "dedupe":
            worker.dedupe_connection(parameters(), gui.DedupeParameters(1, None, None, False, 50, True))
        else:
            worker.run_db_maintenance()

    assert len(results) == 1 and isinstance(results[0], DatabaseBusyError)
    assert snapshot(worker) == before
    connect.assert_not_called()


@pytest.mark.parametrize("version", ["unversioned", "0.9.0", "0.12.1"])
def test_gui_rejects_legacy_without_mutating_or_contacting_hydrus(worker, monkeypatch, version):
    path = worker.database_path()
    worker.db.close()
    worker.db = None
    path.unlink()
    create_legacy_database(path, version)
    original = path.read_bytes()
    results = []
    worker.db_initialized.connect(results.append)
    connect = Mock()
    monkeypatch.setattr(gui, "create_client", connect)

    worker.init_db_connection(path.parent)

    assert worker.db is None
    assert len(results) == 1 and "--db-convert" in str(results[0])
    worker.dedupe_connection(parameters(), gui.DedupeParameters(1, None, None, False, 50, True))
    connect.assert_not_called()
    assert path.read_bytes() == original


def test_gui_dedupe_holds_lock_without_nested_acquisition(worker, monkeypatch):
    client = Mock()
    monkeypatch.setattr(gui, "create_client", Mock(return_value=client))
    deduper = Mock()

    def deduplicate(**kwargs):
        assert kwargs == {"skip_hashing": True, "acquire_lock": False}
        with pytest.raises(DatabaseBusyError), database_lock(worker.database_path()):
            pass
        return 2

    deduper.deduplicate.side_effect = deduplicate
    monkeypatch.setattr(gui, "HydrusVideoDeduplicator", Mock(return_value=deduper))
    results = []
    worker.dedupe_completed.connect(lambda *result: results.append(result))

    worker.dedupe_connection(parameters(), gui.DedupeParameters(1, None, None, False, 50, True))

    assert results == [("2", None)]


def test_gui_blocks_interrupted_conversion_before_creating_database(worker):
    path = worker.database_path()
    worker.db.close()
    worker.db = None
    path.unlink()
    (path.parent / DedupeDB.CONVERSION_RECEIPT_FILENAME).write_text("{}", encoding="utf-8")
    results = []
    worker.db_initialized.connect(results.append)

    worker.init_db_connection(path.parent)

    assert worker.db is None
    assert "--db-convert" in str(results[0])
    assert not path.exists()
