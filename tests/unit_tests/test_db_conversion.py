from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import Mock

import pytest
import typer
from typer.testing import CliRunner

from hydrusvideodeduplicator import __about__, db_conversion, entrypoint
from hydrusvideodeduplicator.db import DedupeDB
from hydrusvideodeduplicator.db_lock import DatabaseBusyError, database_lock
from hydrusvideodeduplicator.frame_index_state import FrameSearchState, state_path_for
from tests.unit_tests.test_legacy_efi_compatibility import (
    BASE,
    EXPECTED_HASHES,
    create_legacy_database,
    mock_client,
    run_cli,
)


def effective_hashes(path):
    with closing(sqlite3.connect(path)) as connection:
        hashes = dict(
            connection.execute("""
            SELECT f.file_hash,p.phash FROM files f JOIN shape_perceptual_hash_map m USING(hash_id)
            JOIN shape_perceptual_hashes p USING(phash_id)
        """)
        )
        hashes.update(connection.execute("SELECT file_hash,phash FROM phashed_file_queue"))
    return hashes


@pytest.mark.parametrize("version", ["unversioned", "0.6.0", "0.7.0", "0.9.0", "0.10.0", __about__.__version__])
@pytest.mark.parametrize("mode", [None, entrypoint.TestRunMode.SAVE, entrypoint.TestRunMode.TEMP])
def test_startup_rejects_legacy_before_api_prompt_or_test_copy(tmp_path, monkeypatch, capsys, version, mode):
    database = tmp_path / "videohashes.sqlite"
    create_legacy_database(database, version)
    original = database.read_bytes()
    existing_test = tmp_path / "test-videohashes.sqlite"
    existing_test.write_bytes(b"keep existing test database")
    connect = Mock(side_effect=AssertionError("Hydrus connection attempted"))
    prompt = Mock(side_effect=AssertionError("API key prompt attempted"))
    monkeypatch.setattr(entrypoint, "create_client", connect)
    monkeypatch.setattr(entrypoint.typer, "prompt", prompt)
    monkeypatch.setattr(entrypoint.config, "hydrus_api_key", None)

    with pytest.raises(typer.Exit) as error:
        entrypoint.main(api_key=None, dedup_database_dir=tmp_path, test_run=mode, frame_index_workers=1)

    assert error.value.exit_code == 1
    assert "--db-convert" in capsys.readouterr().out
    connect.assert_not_called()
    prompt.assert_not_called()
    assert database.read_bytes() == original
    assert existing_test.read_bytes() == b"keep existing test database"
    assert not (tmp_path / "db_backup").exists()
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize("marker", ["future_app", "foreign_app", "future_schema", "missing_table", "invalid_version"])
def test_startup_rejects_invalid_efi_markers_before_api(tmp_path, monkeypatch, marker):
    db = DedupeDB.DedupeDb(tmp_path, "videohashes.sqlite")
    db.init_connection()
    try:
        with db.conn:
            db.create_tables()
            if marker == "future_app":
                db.execute("UPDATE version SET version='999.0.0'")
            elif marker == "foreign_app":
                db.execute("PRAGMA application_id=123")
            elif marker == "future_schema":
                db.execute("PRAGMA user_version=999")
            elif marker == "invalid_version":
                db.execute("UPDATE version SET version='invalid'")
            else:
                db.execute("DROP TABLE files")
    finally:
        db.close()
    original = (tmp_path / "videohashes.sqlite").read_bytes()
    connect = Mock()
    monkeypatch.setattr(entrypoint, "create_client", connect)

    with pytest.raises(typer.Exit):
        entrypoint.main(api_key="test", dedup_database_dir=tmp_path, frame_index_workers=1)

    connect.assert_not_called()
    assert (tmp_path / "videohashes.sqlite").read_bytes() == original


@pytest.mark.parametrize("version", ["unversioned", "0.6.0", "0.7.0", "0.9.0", "0.10.0", __about__.__version__])
def test_conversion_preserves_hashes_and_original_backup(tmp_path, monkeypatch, version):
    database = tmp_path / "videohashes.sqlite"
    create_legacy_database(database, version)
    original = database.read_bytes()
    with closing(FrameSearchState(state_path_for(database))) as state:
        state.prepare({"a" * 64: b"old"})
    original_state = state_path_for(database).read_bytes()

    result = db_conversion.convert_database(database)

    assert result.files == len(EXPECTED_HASHES)
    assert result.backup.parent.parent == tmp_path / "db_backup"
    assert result.backup.name == database.name
    assert result.backup.read_bytes() == original
    assert state_path_for(result.backup).read_bytes() == original_state
    assert not state_path_for(database).exists()
    assert effective_hashes(database) == EXPECTED_HASHES
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("PRAGMA application_id").fetchone()[0] == DedupeDB.EFI_APPLICATION_ID
        assert connection.execute("PRAGMA user_version").fetchone()[0] == DedupeDB.EFI_SCHEMA_VERSION
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert tables == {
            "version",
            "files",
            "shape_perceptual_hashes",
            "shape_perceptual_hash_map",
            "phashed_file_queue",
        }
    mock_client(monkeypatch)
    assert run_cli(tmp_path) == 6

    current = database.read_bytes()
    repeated = db_conversion.convert_database(database)
    assert repeated.backup is None
    assert database.read_bytes() == current
    assert len(list((tmp_path / "db_backup").iterdir())) == 1


def test_conversion_cli_runs_without_hydrus_or_worker_validation(tmp_path, monkeypatch):
    create_legacy_database(tmp_path / "videohashes.sqlite", "0.9.0")
    connect = Mock(side_effect=AssertionError("Hydrus connection attempted"))
    validate_workers = Mock(side_effect=AssertionError("EFI workers were validated"))
    monkeypatch.setattr(entrypoint, "create_client", connect)
    monkeypatch.setattr(entrypoint, "validate_frame_index_workers", validate_workers)
    app = typer.Typer()
    app.command()(entrypoint.main)

    result = CliRunner().invoke(app, ["--db-convert", "--dedup-database-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert "cached files preserved" in result.output
    assert "db_backup" in result.output
    connect.assert_not_called()
    validate_workers.assert_not_called()


def test_fresh_efi_database_is_already_current(tmp_path):
    database = DedupeDB.DedupeDb(tmp_path, "videohashes.sqlite")
    database.init_connection()
    try:
        with database.conn:
            database.create_tables()
    finally:
        database.close()

    result = db_conversion.convert_database(tmp_path / "videohashes.sqlite")

    assert result.backup is None
    assert result.files == 0
    assert not (tmp_path / "db_backup").exists()


def test_failed_upgrade_restores_legacy_database_and_state(tmp_path):
    database = tmp_path / "videohashes.sqlite"
    create_legacy_database(database, "0.9.0")
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("UPDATE phashed_file_queue SET phash='invalid JSON'")
        connection.commit()
    state = state_path_for(database)
    state.write_bytes(b"original state")
    original = database.read_bytes()

    with pytest.raises(json.JSONDecodeError):
        db_conversion.convert_database(database)

    assert database.read_bytes() == original
    assert state.read_bytes() == b"original state"
    assert not (tmp_path / ".db-convert.json").exists()


@pytest.mark.parametrize("failure", ["state_move", "publication"])
def test_move_failure_restores_source(tmp_path, monkeypatch, failure):
    database = tmp_path / "videohashes.sqlite"
    create_legacy_database(database, __about__.__version__)
    original = database.read_bytes()
    state = state_path_for(database)
    state.write_bytes(b"original state")
    rename = Path.rename

    def fail_once(path, target):
        if (failure == "state_move" and path == state) or (
            failure == "publication" and path.parent.name.startswith(".db-convert-")
        ):
            raise OSError("Simulated move failure")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_once)
    with pytest.raises(OSError, match="Simulated move failure"):
        db_conversion.convert_database(database)
    assert database.read_bytes() == original
    assert state.read_bytes() == b"original state"
    assert not (tmp_path / ".db-convert.json").exists()


def test_conversion_recovers_an_interrupted_move(tmp_path):
    database = tmp_path / "videohashes.sqlite"
    create_legacy_database(database, "0.9.0")
    saved = tmp_path / "db_backup" / "interrupted"
    saved.mkdir(parents=True)
    database.rename(saved / database.name)
    (tmp_path / ".db-convert.json").write_text(
        json.dumps(
            {
                "backup_directory": "db_backup/interrupted",
                "files": [database.name],
            }
        )
    )

    result = db_conversion.convert_database(database)

    assert result.files == len(EXPECTED_HASHES)
    assert effective_hashes(database) == EXPECTED_HASHES
    assert not (tmp_path / ".db-convert.json").exists()


def test_conversion_preserves_committed_wal_data(tmp_path):
    database = tmp_path / "videohashes.sqlite"
    create_legacy_database(database, __about__.__version__)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os, sqlite3, sys
connection = sqlite3.connect(sys.argv[1])
connection.execute('PRAGMA journal_mode=WAL')
connection.execute('INSERT INTO phashed_file_queue VALUES (?,?)', ('7'*64, bytes(range(32))))
connection.commit()
os._exit(0)
""",
            str(database),
        ],
        check=True,
    )
    assert Path(str(database) + "-wal").exists()

    result = db_conversion.convert_database(database)

    assert result.files == len(EXPECTED_HASHES) + 1
    assert effective_hashes(database) == {**EXPECTED_HASHES, "7" * 64: BASE}
    with closing(sqlite3.connect(result.backup)) as connection:
        assert connection.execute("SELECT phash FROM phashed_file_queue WHERE file_hash=?", ("7" * 64,)).fetchone() == (
            BASE,
        )


@pytest.mark.parametrize("kind", ["missing", "unknown", "newer", "newer_efi"])
def test_unsupported_database_is_preserved(tmp_path, kind):
    database = tmp_path / "videohashes.sqlite"
    if kind == "unknown":
        with closing(sqlite3.connect(database)) as connection:
            connection.execute("CREATE TABLE unrelated(value TEXT)")
    elif kind != "missing":
        create_legacy_database(database, __about__.__version__)
        with closing(sqlite3.connect(database)) as connection:
            if kind == "newer":
                connection.execute("UPDATE version SET version='999.0.0'")
            else:
                connection.execute(f"PRAGMA application_id={DedupeDB.EFI_APPLICATION_ID}")
                connection.execute("PRAGMA user_version=999")
            connection.commit()
    original = database.read_bytes() if database.exists() else None

    with pytest.raises(db_conversion.DatabaseConversionError):
        db_conversion.convert_database(database)

    assert (database.read_bytes() if database.exists() else None) == original
    assert not (tmp_path / "db_backup").exists()


def test_busy_conversion_preserves_database(tmp_path):
    database = tmp_path / "videohashes.sqlite"
    create_legacy_database(database, "0.9.0")
    original = database.read_bytes()
    with database_lock(database), pytest.raises(DatabaseBusyError):
        db_conversion.convert_database(database)
    assert database.read_bytes() == original
    assert not (tmp_path / "db_backup").exists()


def test_recovery_recognizes_a_published_database(tmp_path):
    database = tmp_path / "videohashes.sqlite"
    create_legacy_database(database, "0.9.0")
    converted = db_conversion.convert_database(database)
    original = database.read_bytes()
    receipt = tmp_path / ".db-convert.json"
    receipt.write_text(
        json.dumps(
            {
                "backup_directory": str(converted.backup.parent.relative_to(tmp_path)),
                "files": [database.name],
            }
        )
    )

    repeated = db_conversion.convert_database(database)

    assert repeated.backup is None
    assert database.read_bytes() == original
    assert not receipt.exists()


def test_normal_startup_preserves_an_interrupted_conversion(tmp_path, monkeypatch):
    receipt = tmp_path / ".db-convert.json"
    receipt.write_text('{"pending":true}')
    connect = Mock()
    monkeypatch.setattr(entrypoint, "create_client", connect)

    with pytest.raises(typer.Exit):
        entrypoint.main(api_key="test", dedup_database_dir=tmp_path, frame_index_workers=1)
    with pytest.raises(DedupeDB.DedupeDbException, match="--db-convert"):
        DedupeDB.DedupeDb(tmp_path, "videohashes.sqlite").init_connection()

    connect.assert_not_called()
    assert receipt.read_text() == '{"pending":true}'
    assert not (tmp_path / "videohashes.sqlite").exists()


@pytest.mark.parametrize("version", ["unversioned", "0.6.0", "0.7.0", "0.9.0", "0.10.0", __about__.__version__])
def test_offline_conversion_runs_with_vptree_imports_blocked(tmp_path, version):
    database = tmp_path / "videohashes.sqlite"
    create_legacy_database(database, version)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from pathlib import Path
import sys

class BlockVpTree:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'hydrusvideodeduplicator.db.vptree':
            raise AssertionError('Conversion imported the VP-tree implementation')

sys.meta_path.insert(0, BlockVpTree())
from hydrusvideodeduplicator.entrypoint import main
assert main(db_convert=True, dedup_database_dir=Path(sys.argv[1])) == 0
assert 'hydrusvideodeduplicator.db.vptree' not in sys.modules
""",
            str(tmp_path),
        ],
        text=True,
        capture_output=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert effective_hashes(database) == EXPECTED_HASHES


def test_conversion_uses_sql_without_tree_reset_or_association_methods(tmp_path, monkeypatch):
    database = tmp_path / "videohashes.sqlite"
    create_legacy_database(database, "0.9.0")
    for method in ("add_file", "add_perceptual_hash", "associate_file_with_perceptual_hash"):
        monkeypatch.setattr(DedupeDB.DedupeDb, method, Mock(side_effect=AssertionError("Tree operation called")))

    result = db_conversion.convert_database(database)

    assert result.files == len(EXPECTED_HASHES)
    assert effective_hashes(database) == EXPECTED_HASHES


def test_legacy_conversion_accepts_missing_tree_metadata(tmp_path):
    database = tmp_path / "videohashes.sqlite"
    create_legacy_database(database, "0.9.0")
    with closing(sqlite3.connect(database)) as connection:
        connection.executescript("""
            DROP TABLE shape_vptree;
            DROP TABLE shape_search_cache;
            DROP TABLE shape_maintenance_branch_regen;
        """)

    db_conversion.convert_database(database)

    assert effective_hashes(database) == EXPECTED_HASHES


def test_legacy_conversion_preserves_historical_quality_boundary(tmp_path):
    database = tmp_path / "videohashes.sqlite"
    create_legacy_database(database, "0.9.0")
    old_hash = json.dumps([f"{BASE[::-1].hex()},31,0", f"{bytes([255] * 32).hex()},30,1"])
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("INSERT INTO phashed_file_queue VALUES (?,?)", ("8" * 64, old_hash))
        connection.commit()

    db_conversion.convert_database(database)

    assert effective_hashes(database) == {**EXPECTED_HASHES, "8" * 64: BASE}
