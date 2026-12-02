"""Back up historical hash databases and publish a validated EFI database."""

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from uuid import uuid4

from .__about__ import __version__
from .db import DedupeDB
from .db.legacy_migrations import upgrade_legacy_database
from .db_lock import database_lock
from .frame_index_search import inventory, packed_hashes
from .frame_index_state import state_path_for


class DatabaseConversionError(RuntimeError):
    pass


@dataclass
class ConversionResult:
    source_version: str
    files: int
    backup: Path | None = None


def _inspect(connection, *, check_integrity=True):
    if check_integrity and connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
        raise DatabaseConversionError("Database integrity check failed.")
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "version" in tables:
        versions = connection.execute("SELECT version FROM version").fetchall()
        if len(versions) != 1:
            raise DatabaseConversionError("Expected exactly one database version indicator.")
        version = versions[0][0]
    elif "videos" in tables:
        version = "0.6.0"
    else:
        raise DatabaseConversionError("No supported database version indicators were found.")
    if DedupeDB.SemanticVersion(__version__) < DedupeDB.SemanticVersion(version):
        raise DatabaseConversionError(f"Database version {version} requires a newer HVD installation.")
    application_id = connection.execute("PRAGMA application_id").fetchone()[0]
    schema_version = connection.execute("PRAGMA user_version").fetchone()[0]
    if application_id not in (0, DedupeDB.EFI_APPLICATION_ID):
        raise DatabaseConversionError("Database has an unrecognized application identifier.")
    if application_id == DedupeDB.EFI_APPLICATION_ID and schema_version != DedupeDB.EFI_SCHEMA_VERSION:
        raise DatabaseConversionError(f"Unsupported EFI schema version {schema_version}.")
    current = application_id == DedupeDB.EFI_APPLICATION_ID and version == __version__
    return version, current


def require_current_efi_database(database: Path):
    """Check startup markers without modifying a database or scanning its hashes.

    The caller holds the database operation lock. Missing databases can be created
    normally, but interrupted conversions must be recovered first.
    """
    database = database.resolve()
    command = f'--db-convert --dedup-database-dir "{database.parent}"'
    if (database.parent / DedupeDB.CONVERSION_RECEIPT_FILENAME).exists():
        raise DatabaseConversionError(f"Database conversion is incomplete. Run {command} to recover it.")
    if not database.exists():
        return
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        version, current = _inspect(connection, check_integrity=False)
        if not current:
            raise DatabaseConversionError(f"Database version {version} requires conversion. Run {command} first.")
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        expected = {"version", "files", "shape_perceptual_hashes", "shape_perceptual_hash_map", "phashed_file_queue"}
        if not expected <= tables:
            raise DatabaseConversionError("EFI database tables are missing. Retain the database for inspection.")


def _validate_hashes(connection):
    _, files, lengths, queue_keys, _ = inventory(connection)
    for group in lengths:
        packed_hashes(connection, group, queue_keys)
    dangling = connection.execute("""
        SELECT 1 FROM shape_perceptual_hash_map m
        LEFT JOIN files f USING(hash_id) LEFT JOIN shape_perceptual_hashes p USING(phash_id)
        WHERE f.hash_id IS NULL OR p.phash_id IS NULL LIMIT 1
    """).fetchone()
    if dangling is not None:
        raise DatabaseConversionError("Database contains a broken file-to-hash association.")
    return len(files)


def _database_files(database):
    return [
        Path(str(path) + suffix)
        for path in (database, state_path_for(database))
        for suffix in ("", "-wal", "-shm", "-journal")
    ]


def _recover(database, receipt):
    """Restore an interrupted move, or recognize a completed publication."""
    record = json.loads(receipt.read_text(encoding="utf-8"))
    backup_directory = (database.parent / record["backup_directory"]).resolve()
    backup_root = (database.parent / "db_backup").resolve()
    if not backup_directory.is_relative_to(backup_root) or backup_directory == backup_root:
        raise DatabaseConversionError("Invalid conversion recovery backup path.")
    allowed_names = {path.name for path in _database_files(database)}
    if not set(record["files"]) <= allowed_names:
        raise DatabaseConversionError("Invalid conversion recovery file list.")
    if database.exists() and (backup_directory / database.name).exists():
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
            _, current = _inspect(connection)
            if not current:
                raise DatabaseConversionError("Recovery found conflicting databases. Retain both for inspection.")
            _validate_hashes(connection)
        receipt.unlink()
        return
    for name in record["files"]:
        saved = backup_directory / name
        if saved.exists():
            target = database.parent / name
            if target.exists():
                raise DatabaseConversionError(f"Recovery cannot replace existing file {name}.")
            saved.rename(target)
    receipt.unlink()


def _build_efi_database(backup, working, output):
    with closing(sqlite3.connect(backup.as_uri() + "?mode=ro", uri=True)) as source:
        with closing(sqlite3.connect(working)) as destination:
            source.backup(destination)
    legacy = DedupeDB.DedupeDb(working.parent, working.name)
    legacy.init_connection()
    try:
        with legacy.conn:
            upgrade_legacy_database(legacy)
        _validate_hashes(legacy.conn)
    finally:
        legacy.close()

    converted = DedupeDB.DedupeDb(output.parent, output.name)
    converted.init_connection()
    try:
        with converted.conn:
            converted.create_tables()
            converted.execute("ATTACH DATABASE ? AS legacy", (str(working),))
            for table, columns in (
                ("files", "hash_id,file_hash"),
                ("shape_perceptual_hashes", "phash_id,phash"),
                ("shape_perceptual_hash_map", "phash_id,hash_id"),
                ("phashed_file_queue", "file_hash,phash"),
            ):
                converted.execute(f"INSERT INTO main.{table}({columns}) SELECT {columns} FROM legacy.{table}")
        _inspect(converted.conn)
        return _validate_hashes(converted.conn)
    finally:
        converted.close()


def convert_database(database: Path) -> ConversionResult:
    database = database.resolve()
    with database_lock(database):
        receipt = database.parent / DedupeDB.CONVERSION_RECEIPT_FILENAME
        if receipt.exists():
            _recover(database, receipt)
        if not database.is_file():
            raise DatabaseConversionError(f"Database does not exist at {database}.")
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
            version, current = _inspect(connection)
            if current:
                return ConversionResult(version, _validate_hashes(connection))

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup_directory = database.parent / "db_backup" / f"{stamp}-{uuid4().hex[:8]}"
        backup_directory.mkdir(parents=True)
        paths = [path for path in _database_files(database) if path.exists()]
        record = {
            "backup_directory": str(backup_directory.relative_to(database.parent)),
            "files": [path.name for path in paths],
        }
        temporary_receipt = receipt.with_suffix(f".{uuid4().hex}.tmp")
        try:
            with temporary_receipt.open("x", encoding="utf-8") as stream:
                json.dump(record, stream)
                stream.flush()
                os.fsync(stream.fileno())
            temporary_receipt.rename(receipt)
        finally:
            temporary_receipt.unlink(missing_ok=True)
        backup = backup_directory / database.name
        try:
            for path in paths:
                path.rename(backup_directory / path.name)
            with TemporaryDirectory(prefix=".db-convert-", dir=database.parent) as temporary:
                directory = Path(temporary)
                output = directory / database.name
                files = _build_efi_database(backup, directory / "legacy.sqlite", output)
                output.rename(database)
            receipt.unlink()
        except BaseException:
            _recover(database, receipt)
            raise
        return ConversionResult(version, files, backup)
