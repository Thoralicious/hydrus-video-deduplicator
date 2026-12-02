"""Exercise historical database formats through the current EFI CLI."""

from contextlib import closing
import json
import pickle
import sqlite3
from unittest.mock import Mock

import pytest

from hydrusvideodeduplicator import __about__, _native, entrypoint
from hydrusvideodeduplicator.db import DedupeDB


BASE = bytes(range(32))
OTHER = bytes(value ^ 255 for value in BASE)
EXPECTED_HASHES = {
    "a" * 64: BASE,
    "b" * 64: BASE + OTHER,
    "c" * 64: BASE,
    "d" * 64: b"",
    "e" * 64: BASE,
    "f" * 64: bytes([85]) * 32,
}


def old_hash(packed, frame_number=0):
    return json.dumps(
        [
            f"{packed[offset : offset + 32][::-1].hex()},80,{frame_number + offset // 32}"
            for offset in range(0, len(packed), 32)
        ]
    )


def create_legacy_database(path, version):
    with closing(sqlite3.connect(path)) as connection:
        if version != "unversioned":
            connection.execute("CREATE TABLE version(version TEXT)")
            connection.execute("INSERT INTO version VALUES (?)", (version,))
        if version in {"unversioned", "0.6.0"}:
            connection.execute("CREATE TABLE videos(key TEXT PRIMARY KEY,value BLOB)")
            for file_hash, packed in EXPECTED_HASHES.items():
                row = {"perceptual_hash": old_hash(packed)}
                connection.execute("INSERT INTO videos VALUES (?,?)", (file_hash, pickle.dumps(row)))
        else:
            connection.executescript("""
                CREATE TABLE files(hash_id INTEGER PRIMARY KEY,file_hash BLOB_BYTES UNIQUE);
                CREATE TABLE shape_perceptual_hashes(phash_id INTEGER PRIMARY KEY,phash BLOB_BYTES UNIQUE);
                CREATE TABLE shape_perceptual_hash_map(phash_id INTEGER,hash_id INTEGER,
                    PRIMARY KEY(phash_id,hash_id));
                CREATE TABLE shape_vptree(phash_id INTEGER PRIMARY KEY,parent_id INTEGER,radius INTEGER,
                    inner_id INTEGER,inner_population INTEGER,outer_id INTEGER,outer_population INTEGER);
                CREATE TABLE shape_search_cache(hash_id INTEGER PRIMARY KEY,searched_distance INTEGER);
                CREATE TABLE shape_maintenance_branch_regen(phash_id INTEGER PRIMARY KEY);
                CREATE TABLE phashed_file_queue(file_hash BLOB_BYTES NOT NULL UNIQUE,phash BLOB_BYTES NOT NULL,
                    PRIMARY KEY(file_hash,phash));
            """)
            uses_json = version in {"0.7.0", "0.9.0"}
            connection.execute(
                "INSERT INTO shape_perceptual_hashes VALUES (1,?)", (old_hash(BASE) if uses_json else BASE,)
            )
            if uses_json:
                # Different frame metadata collapses to collection 1 on conversion.
                connection.execute("INSERT INTO shape_perceptual_hashes VALUES (2,?)", (old_hash(BASE, 10),))
            empty_hash = json.dumps([f"{BASE[::-1].hex()},30,0"]) if uses_json else b""
            connection.execute("INSERT INTO shape_perceptual_hashes VALUES (3,?)", (empty_hash,))
            for hash_id, file_hash in enumerate(list(EXPECTED_HASHES)[:4], 1):
                phash_id = {1: 1, 2: 2 if uses_json else 1, 3: 1, 4: 3}[hash_id]
                connection.execute("INSERT INTO files VALUES (?,?)", (hash_id, file_hash))
                connection.execute("INSERT INTO shape_perceptual_hash_map VALUES (?,?)", (phash_id, hash_id))
                connection.execute("INSERT INTO shape_search_cache VALUES (?,101)", (hash_id,))
            for (phash_id,) in connection.execute("SELECT phash_id FROM shape_perceptual_hashes").fetchall():
                connection.execute("INSERT INTO shape_vptree VALUES (?,NULL,0,NULL,0,NULL,0)", (phash_id,))
            for file_hash in ("b" * 64, "e" * 64, "f" * 64):
                packed = EXPECTED_HASHES[file_hash]
                connection.execute(
                    "INSERT INTO phashed_file_queue VALUES (?,?)",
                    (file_hash, old_hash(packed) if uses_json else packed),
                )
        connection.commit()


def mock_client(monkeypatch):
    client = Mock()
    client.client.api_url = "http://localhost:45869"
    client.client.get_services.return_value = {"services": {"local": {"type": 2}}}
    client.get_potential_duplicate_count_hydrus.return_value = 0
    monkeypatch.setattr(entrypoint, "create_client", Mock(return_value=client))
    monkeypatch.setattr(DedupeDB, "_db_dir", DedupeDB.get_db_dir())
    monkeypatch.setattr(DedupeDB, "_DB_FILE_NAME", DedupeDB.get_db_name())
    return client


def run_cli(directory):
    return entrypoint.main(
        api_key="compatibility-test",
        dedup_database_dir=directory,
        test_run=entrypoint.TestRunMode.SAVE,
        submit_results="false",
        skip=entrypoint.SkipStage.HASH,
        threshold=50,
        frame_index_workers=1,
        verbose=True,
    )


@pytest.mark.parametrize("version", ["unversioned", "0.6.0", "0.7.0", "0.9.0", "0.10.0", __about__.__version__])
def test_converted_legacy_database_searches_without_rehashing(tmp_path, monkeypatch, version):
    from hydrusvideodeduplicator.db_conversion import convert_database

    path = tmp_path / "videohashes.sqlite"
    create_legacy_database(path, version)
    client = mock_client(monkeypatch)
    expected = {}
    for file_a, packed_a in EXPECTED_HASHES.items():
        for file_b, packed_b in EXPECTED_HASHES.items():
            score = _native.matchHashBytes(packed_a, packed_b, 31)
            if file_a != file_b and score >= 50:
                expected[(file_a, file_b)] = score
    pair_count = len({tuple(sorted(pair)) for pair in expected})

    convert_database(path)
    assert run_cli(tmp_path) == pair_count

    observed = {}
    for row in map(json.loads, (tmp_path / "logs" / "pairs.json").read_text().splitlines()):
        if row["score_a_to_b"] is not None:
            observed[(row["file_a"], row["file_b"])] = row["score_a_to_b"]
        if row["score_b_to_a"] is not None:
            observed[(row["file_b"], row["file_a"])] = row["score_b_to_a"]
    assert observed == expected
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT version FROM version").fetchall() == [(__about__.__version__,)]
        effective_hashes = dict(
            connection.execute("""
            SELECT f.file_hash,p.phash FROM files f JOIN shape_perceptual_hash_map m USING(hash_id)
            JOIN shape_perceptual_hashes p USING(phash_id)
        """)
        )
        effective_hashes.update(connection.execute("SELECT file_hash,phash FROM phashed_file_queue"))
        assert effective_hashes == EXPECTED_HASHES
        assert (
            connection.execute("""
            SELECT COUNT(*) FROM shape_perceptual_hash_map m
            LEFT JOIN shape_perceptual_hashes p USING(phash_id) WHERE p.phash_id IS NULL
        """).fetchone()[0]
            == 0
        )
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    assert run_cli(tmp_path) == pair_count
    summaries = [json.loads(path.read_text()) for path in (tmp_path / "logs").glob("efi-search-*/summary.json")]
    assert sorted(report["completed_query_collections"] for report in summaries)[0] == 0
    client.get_video_hashes.assert_not_called()
    client.client.get_file.assert_not_called()
    client.client.set_file_relationships.assert_not_called()


def test_failed_legacy_conversion_rolls_back_all_hash_changes(tmp_path):
    path = tmp_path / "videohashes.sqlite"
    create_legacy_database(path, "0.9.0")
    database = DedupeDB.DedupeDb(tmp_path, path.name)
    database.init_connection()
    try:
        database.execute("UPDATE phashed_file_queue SET phash='invalid JSON' WHERE file_hash=?", ("f" * 64,))
        database.commit()
        before = list(database.conn.iterdump())
        with pytest.raises(json.JSONDecodeError), database.conn:
            database.upgrade_db()
        assert list(database.conn.iterdump()) == before
    finally:
        database.close()


def test_efi_search_uses_hash_data_after_legacy_tree_tables_are_removed(tmp_path, monkeypatch):
    from hydrusvideodeduplicator.db_conversion import convert_database

    path = tmp_path / "videohashes.sqlite"
    create_legacy_database(path, __about__.__version__)
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript("""
            DROP TABLE shape_vptree;
            DROP TABLE shape_search_cache;
            DROP TABLE shape_maintenance_branch_regen;
        """)
    mock_client(monkeypatch)

    convert_database(path)
    assert run_cli(tmp_path) == 6
