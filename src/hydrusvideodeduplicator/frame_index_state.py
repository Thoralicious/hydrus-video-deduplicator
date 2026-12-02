"""Disposable exact-search completion and acknowledged-submission cache."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

STATE_FILENAME = "-frame-search-state.sqlite"
STATE_VERSION = "3"
ALGORITHM = "exact_hamming_lt31_directional_score_v1"


class FrameStateError(RuntimeError):
    pass


def state_path_for(database: Path) -> Path:
    database = Path(database)
    return database.with_name(database.stem + STATE_FILENAME)


class FrameSearchState:
    def __init__(self, path: Path):
        self.connection = sqlite3.connect(path)
        try:
            tables = {row[0] for row in self.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not tables:
                self.connection.executescript("""
                    BEGIN IMMEDIATE;
                    CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                    CREATE TABLE inventory(file_hash TEXT PRIMARY KEY,digest BLOB NOT NULL);
                    CREATE TABLE completed(context TEXT,file_hash TEXT,digest BLOB,min_score INTEGER,
                                           coverage_generation INTEGER NOT NULL DEFAULT 0,
                                           PRIMARY KEY(context,file_hash));
                    CREATE TABLE submitted(context TEXT,hash_a TEXT,hash_b TEXT,digest_a BLOB,digest_b BLOB,
                                           PRIMARY KEY(context,hash_a,hash_b));
                    CREATE TABLE pending(context TEXT,hash_a TEXT,hash_b TEXT,digest_a BLOB,digest_b BLOB,
                                         score_a_to_b REAL,score_b_to_a REAL,
                                         PRIMARY KEY(context,hash_a,hash_b));
                    CREATE TABLE inventory_changes(generation INTEGER,file_hash TEXT,digest BLOB,
                                                   PRIMARY KEY(generation,file_hash));
                """)
                self.connection.executemany(
                    "INSERT INTO metadata VALUES (?,?)",
                    [("version", STATE_VERSION), ("algorithm", ALGORITHM), ("inventory_generation", "0")],
                )
                self.connection.commit()
            if tables == {"metadata", "inventory", "completed", "submitted"}:
                old_meta = dict(self.connection.execute("SELECT key,value FROM metadata"))
                if old_meta == {"version": "1", "algorithm": ALGORITHM}:
                    with self.connection:
                        self.connection.execute("""CREATE TABLE pending(
                            context TEXT,hash_a TEXT,hash_b TEXT,digest_a BLOB,digest_b BLOB,
                            score_a_to_b REAL,score_b_to_a REAL,
                            PRIMARY KEY(context,hash_a,hash_b))""")
                        self.connection.execute("UPDATE metadata SET value='2' WHERE key='version'")
                    tables.add("pending")
            meta = dict(self.connection.execute("SELECT key,value FROM metadata"))
            if meta.get("version") == "2" and tables == {"metadata", "inventory", "completed", "submitted", "pending"}:
                with self.connection:
                    columns = {row[1] for row in self.connection.execute("PRAGMA table_info(completed)")}
                    if "coverage_generation" not in columns:
                        self.connection.execute(
                            "ALTER TABLE completed ADD COLUMN coverage_generation INTEGER NOT NULL DEFAULT 1"
                        )
                    self.connection.execute("INSERT OR REPLACE INTO metadata VALUES ('inventory_generation','1')")
                    self.connection.execute("UPDATE metadata SET value=? WHERE key='version'", (STATE_VERSION,))
                    self.connection.execute("""CREATE TABLE IF NOT EXISTS inventory_changes(
                        generation INTEGER,file_hash TEXT,digest BLOB,PRIMARY KEY(generation,file_hash))""")
                tables.add("inventory_changes")
            if tables and tables != {"metadata", "inventory", "completed", "submitted", "pending", "inventory_changes"}:
                raise FrameStateError("Unexpected exact-search state tables; retain the file for inspection.")
            meta = dict(self.connection.execute("SELECT key,value FROM metadata"))
            if meta.get("version") != STATE_VERSION or meta.get("algorithm") != ALGORITHM:
                raise FrameStateError("Exact-search state version differs; retain the file for inspection.")
            try:
                self.inventory_generation = int(meta["inventory_generation"])
            except (KeyError, ValueError) as error:
                raise FrameStateError("Exact-search inventory generation is invalid.") from error
        except BaseException:
            self.connection.close()
            raise

    def close(self):
        self.connection.close()

    def prepare(self, current):
        """Record inventory revisions while retaining completion coverage for unchanged files."""
        previous = dict(self.connection.execute("SELECT file_hash,digest FROM inventory"))
        changed = {key: value for key, value in current.items() if previous.get(key) != value}
        self.last_added_files = set(changed) - set(previous)
        self.last_replaced_files = set(changed) & set(previous)
        self.last_deleted_files = set(previous) - set(current)
        expanded = bool(changed)
        if expanded:
            self.inventory_generation += 1
        with self.connection:
            if expanded:
                self.connection.executemany(
                    "INSERT OR REPLACE INTO inventory_changes VALUES (?,?,?)",
                    ((self.inventory_generation, key, value) for key, value in changed.items()),
                )
                self.connection.execute(
                    "UPDATE metadata SET value=? WHERE key='inventory_generation'", (str(self.inventory_generation),)
                )
            self.connection.execute("DELETE FROM inventory")
            self.connection.executemany("INSERT INTO inventory VALUES (?,?)", current.items())
            self.connection.execute("""DELETE FROM completed WHERE NOT EXISTS (
                SELECT 1 FROM inventory i WHERE i.file_hash=completed.file_hash AND i.digest=completed.digest)""")
            self.connection.execute("""DELETE FROM submitted WHERE NOT EXISTS (
                SELECT 1 FROM inventory i WHERE i.file_hash=submitted.hash_a AND i.digest=submitted.digest_a)
                OR NOT EXISTS (
                    SELECT 1 FROM inventory i WHERE i.file_hash=submitted.hash_b AND i.digest=submitted.digest_b)""")
            self.connection.execute("""DELETE FROM pending WHERE NOT EXISTS (
                SELECT 1 FROM inventory i WHERE i.file_hash=pending.hash_a AND i.digest=pending.digest_a)
                OR NOT EXISTS (
                    SELECT 1 FROM inventory i WHERE i.file_hash=pending.hash_b AND i.digest=pending.digest_b)""")
        return expanded

    def prune_inventory_changes(self):
        """Discard deltas already covered by every persisted query in every client context."""
        row = self.connection.execute("SELECT MIN(coverage_generation) FROM completed").fetchone()
        minimum_coverage = row[0]
        with self.connection:
            if minimum_coverage is None:
                cursor = self.connection.execute("DELETE FROM inventory_changes")
            else:
                cursor = self.connection.execute(
                    "DELETE FROM inventory_changes WHERE generation<=?", (minimum_coverage,)
                )
        return cursor.rowcount

    def completion_generations(self, context, cutoff):
        return dict(
            self.connection.execute(
                """SELECT file_hash,coverage_generation FROM completed
            WHERE context=? AND min_score<=?""",
                (context, cutoff),
            )
        )

    def completion_coverage(self, context, cutoff):
        """Return each completed file's generation and the threshold it covers."""
        return {
            file_hash: (generation, min_score)
            for file_hash, generation, min_score in self.connection.execute(
                """SELECT file_hash,coverage_generation,min_score FROM completed
                    WHERE context=? AND min_score<=?""",
                (context, cutoff),
            )
        }

    def changes_after(self, generation, current):
        """Return current files whose latest hash data was added after a query's coverage generation."""
        rows = self.connection.execute(
            """SELECT c.file_hash,MAX(c.generation),c.digest
            FROM inventory_changes c JOIN inventory i ON i.file_hash=c.file_hash AND i.digest=c.digest
            WHERE c.generation>? GROUP BY c.file_hash,c.digest""",
            (generation,),
        ).fetchall()
        return {
            file_hash: changed_generation
            for file_hash, changed_generation, digest in rows
            if current.get(file_hash) == digest
        }

    def completed_at(self, context, cutoff):
        return {
            key
            for (key,) in self.connection.execute(
                "SELECT file_hash FROM completed WHERE context=? AND min_score<=?", (context, cutoff)
            )
        }

    def finish_query(self, context, file_hashes, digests, cutoff):
        self.finish_queries(context, [file_hashes], digests, cutoff)

    def finish_queries(self, context, query_file_hashes, digests, cutoff, generation=None):
        """Checkpoint several completed collections in one transaction."""
        generation = self.inventory_generation if generation is None else generation
        rows = (
            (context, file_hash, digests[file_hash], cutoff, generation)
            for file_hashes in query_file_hashes
            for file_hash in file_hashes
        )
        with self.connection:
            self.connection.executemany(
                """INSERT INTO completed
                (context,file_hash,digest,min_score,coverage_generation) VALUES (?,?,?,?,?)
                ON CONFLICT(context,file_hash) DO UPDATE SET digest=excluded.digest,
                min_score=MIN(completed.min_score,excluded.min_score),
                coverage_generation=excluded.coverage_generation""",
                rows,
            )

    def finish_incremental_queries(self, context, query_file_hashes, digests, cutoff, generation):
        rows = (
            (generation, context, file_hash, digests[file_hash], cutoff)
            for file_hashes in query_file_hashes
            for file_hash in file_hashes
        )
        with self.connection:
            self.connection.executemany(
                """UPDATE completed SET coverage_generation=?
                WHERE context=? AND file_hash=? AND digest=? AND min_score<=?""",
                rows,
            )

    def already_submitted(self, context, hash_a, hash_b, digests):
        left, right = sorted((hash_a, hash_b))
        return (
            self.connection.execute(
                """SELECT 1 FROM submitted WHERE context=? AND hash_a=? AND hash_b=?
            AND digest_a=? AND digest_b=?""",
                (context, left, right, digests[left], digests[right]),
            ).fetchone()
            is not None
        )

    def acknowledge(self, context, hash_a, hash_b, digests):
        left, right = sorted((hash_a, hash_b))
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO submitted VALUES (?,?,?,?,?)",
                (context, left, right, digests[left], digests[right]),
            )
            self.connection.execute(
                "DELETE FROM pending WHERE context=? AND hash_a=? AND hash_b=?", (context, left, right)
            )

    def record_pending(self, context, hash_a, hash_b, digests, score):
        left, right = sorted((hash_a, hash_b))
        column = "score_a_to_b" if hash_a == left else "score_b_to_a"
        with self.connection:
            self.connection.execute(
                """INSERT OR IGNORE INTO pending
                (context,hash_a,hash_b,digest_a,digest_b) VALUES (?,?,?,?,?)""",
                (context, left, right, digests[left], digests[right]),
            )
            self.connection.execute(
                f"UPDATE pending SET {column}=? WHERE context=? AND hash_a=? AND hash_b=?",
                (float(score), context, left, right),
            )

    def pending_pairs(self, context, cutoff=0):
        # Preserve lower-scoring pending directions for a later, less strict run.
        return self.connection.execute(
            """SELECT hash_a,hash_b,
            CASE WHEN score_a_to_b>=:cutoff THEN score_a_to_b END,
            CASE WHEN score_b_to_a>=:cutoff THEN score_b_to_a END
            FROM pending WHERE context=:context
            AND (score_a_to_b>=:cutoff OR score_b_to_a>=:cutoff)
            ORDER BY hash_a,hash_b""",
            {"context": context, "cutoff": cutoff},
        ).fetchall()


def reset_frame_search_state(path: Path, *, queries_only=False):
    """Clear query coverage, optionally retaining pending and acknowledged pairs.

    The caller holds the database operation lock. A full reset retains the cached
    hashes and inventory while allowing duplicate relationships to be sent again.
    """
    if not path.exists():
        return
    with closing(FrameSearchState(path)) as state, state.connection:
        state.connection.execute("DELETE FROM completed")
        if not queries_only:
            state.connection.execute("DELETE FROM submitted")
            state.connection.execute("DELETE FROM pending")
