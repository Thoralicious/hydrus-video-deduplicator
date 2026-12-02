"""Historical hash-format upgrades using SQL and serialized hash data."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich import print

from ..__about__ import __version__
from .DedupeDB import DedupeDbException, SemanticVersion

if TYPE_CHECKING:
    from .DedupeDB import DedupeDb


def upgrade_legacy_database(database: DedupeDb) -> bool:
    """Upgrade historical hash storage within the caller's transaction.

    Return whether the database needed an upgrade.
    """

    def print_upgrade(version: str, new_version: str):
        print(f"Upgrading db from {version} to version {new_version}")

    version = database.get_version()
    if SemanticVersion(__version__) < SemanticVersion(version):
        raise DedupeDbException(
            f"""
Database version {version} is newer than the installed hydrusvideodeduplicator version {__version__}.\
\nPlease upgrade and try again. \
\nSee documentation for how to upgrade: https://github.com/hydrusvideodeduplicator/hydrus-video-deduplicator/blob/main/docs/faq.md#how-to-update
            """
        )

    if not database.does_need_upgrade():
        return False

    if SemanticVersion(version) < SemanticVersion("0.7.0"):
        print_upgrade(version, "0.7.0")

        # Create version table
        database.execute("CREATE TABLE IF NOT EXISTS version (version TEXT)")
        database.execute(
            "INSERT INTO version (version) SELECT :version WHERE NOT EXISTS (SELECT 1 FROM version)",
            {"version": "0.6.0"},
        )

        # Reproduce the historical schema before converting its serialized data.
        database.execute(
            "CREATE TABLE IF NOT EXISTS files ( hash_id INTEGER PRIMARY KEY, file_hash BLOB_BYTES UNIQUE )"
        )
        database.execute(
            "CREATE TABLE IF NOT EXISTS shape_perceptual_hashes ( phash_id INTEGER PRIMARY KEY, phash BLOB_BYTES UNIQUE )"  # noqa: E501
        )
        database.execute(
            "CREATE TABLE IF NOT EXISTS shape_perceptual_hash_map ( phash_id INTEGER, hash_id INTEGER, PRIMARY KEY ( phash_id, hash_id ) )"  # noqa: E501
        )
        database.execute(
            "CREATE TABLE IF NOT EXISTS shape_vptree ( phash_id INTEGER PRIMARY KEY, parent_id INTEGER, radius INTEGER, inner_id INTEGER, inner_population INTEGER, outer_id INTEGER, outer_population INTEGER )"  # noqa: E501
        )
        # fmt: off
        database.execute(
            "CREATE TABLE IF NOT EXISTS shape_maintenance_branch_regen ( phash_id INTEGER PRIMARY KEY )"
        )  # noqa: E501
        # fmt: on
        database.execute(
            "CREATE TABLE IF NOT EXISTS shape_search_cache ( hash_id INTEGER PRIMARY KEY, searched_distance INTEGER )"  # noqa: E501
        )

        database.execute(
            "CREATE TABLE IF NOT EXISTS phashed_file_queue ( file_hash BLOB_BYTES NOT NULL UNIQUE, phash BLOB_BYTES NOT NULL, PRIMARY KEY ( file_hash, phash ) )"  # noqa: E501
        )

        # Insert the files from the SqliteDict videos table into the hash queue.
        old_videos_data = []
        print(
            "Migrating perceptually hashed videos from the old table.\n"
            "This may take a bit, depending your db length."
        )

        from pickle import loads

        for key, value in database.execute("SELECT key, value FROM videos"):
            # I don't see why value could be None, but if it happens for whatever reason
            # we just want to continue.
            if value is None:
                continue
            row = loads(bytes(value))  # this is decode function in SqliteDict
            if "perceptual_hash" in row:
                video_hash = key
                old_videos_data.append((video_hash, row["perceptual_hash"]))
                # The farthest search index will not be moved.

        for video_hash, perceptual_hash in old_videos_data:
            # Add to phashed file queue
            database.execute(
                "REPLACE INTO phashed_file_queue ( file_hash, phash ) VALUES ( :file_hash, :phash )",
                {"file_hash": video_hash, "phash": str(perceptual_hash)},
            )

        database.execute("UPDATE version SET version = :version", {"version": "0.7.0"})
        # Note: We need to keep re-running get_version so that we can progressively upgrade.
        version = database.get_version()

    if SemanticVersion(version) < SemanticVersion("0.10.0"):
        print_upgrade(version, "0.10.0")

        print(
            "Migrating perceptually hashed videos from the old format.\n"
            "This may take a bit, depending your db length."
        )

        import json

        def convert_old_vpdq_to_new(old_vpdq_phash_json: str) -> bytes:
            """Convert <0.9.0 full vpdq hash (json) to 0.10.0 hash"""

            # The old vpdq converted the hashes in reverse order. This has no effect on the similarity
            # or anything, but it complicates code in the vpdq implementation, so I changed the order
            # to the native byte order of the PDQ hash.
            def reverse_byte_order(s: str):
                bytes_obj = bytes.fromhex(s)
                reversed_bytes = bytes_obj[::-1]
                return reversed_bytes.hex()

            j = json.loads(old_vpdq_phash_json)
            new_vpdq_hash_str = ""
            for vpdq_feature in j:
                phash, feature_quality, frame_num = vpdq_feature.split(",")
                # Filtering hash quality is done during hashing starting in 0.10.0 instead of during similarity
                # comparison because there's no reason to store hashes which will never be used.
                if int(feature_quality) >= 31:
                    new_vpdq_hash_str += reverse_byte_order(phash)

            # In the uncommon scenario that all hashes have all been filtered out due to bad quality, then videos
            # will compare as not similar to any other video (including itself, naturally). This matches the same
            # behavior as the old algorithm where low quality hashes were filtered before similarity was calculated.

            return bytes.fromhex(new_vpdq_hash_str)

        # Metadata removal can make formerly distinct collections identical.
        # Redirect their file mappings before removing a duplicate collection.
        collections_merged = False
        for phash_id, phash in database.execute("SELECT phash_id, phash FROM shape_perceptual_hashes").fetchall():
            packed = convert_old_vpdq_to_new(phash)
            existing_id = database.get_phash_id(packed)
            if existing_id is None:
                database.execute("UPDATE shape_perceptual_hashes SET phash=? WHERE phash_id=?", (packed, phash_id))
            else:
                database.execute(
                    "UPDATE OR IGNORE shape_perceptual_hash_map SET phash_id=? WHERE phash_id=?",
                    (existing_id, phash_id),
                )
                database.execute("DELETE FROM shape_perceptual_hash_map WHERE phash_id=?", (phash_id,))
                database.execute("DELETE FROM shape_perceptual_hashes WHERE phash_id=?", (phash_id,))
                collections_merged = True

        # Convert pending inputs before filling gaps from stored associations.
        for file_hash, phash in database.execute("SELECT file_hash, phash FROM phashed_file_queue").fetchall():
            database.execute(
                "REPLACE INTO phashed_file_queue ( file_hash, phash ) VALUES ( :file_hash, :phash )",
                {"file_hash": file_hash, "phash": convert_old_vpdq_to_new(phash)},
            )

        if collections_merged:
            # Keep pending replacements authoritative when scheduling stored files
            # for any remaining legacy callers. Tree metadata uses the old IDs.
            database.execute("""
                INSERT OR IGNORE INTO phashed_file_queue(file_hash,phash)
                SELECT f.file_hash,p.phash FROM files f
                JOIN shape_perceptual_hash_map m USING(hash_id)
                JOIN shape_perceptual_hashes p USING(phash_id)
            """)
            for table in ("shape_vptree", "shape_search_cache", "shape_maintenance_branch_regen"):
                if database.does_table_exist(table):
                    database.execute(f"DELETE FROM {table}")

        database.execute("UPDATE version SET version = :version", {"version": "0.10.0"})
        # Note: We need to keep re-running get_version so that we can progressively upgrade.
        version = database.get_version()

    # No db changes in this case, just print a nice message that your DB is upgraded.
    if SemanticVersion(version) < SemanticVersion(__version__):
        print_upgrade(version, __version__)

    database.set_version(__version__)
    return True
