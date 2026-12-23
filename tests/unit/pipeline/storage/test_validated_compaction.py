"""``ArrayStore.compact(live_ids=...)`` never removes the arrays of a row that is still in use."""

from __future__ import annotations

from nirs4all.pipeline.storage.array_store import ArrayStore
from tests.unit.pipeline.storage.test_array_store import _make_record


class TestArrayStoreValidatedCompact:
    def test_live_id_kept_and_stale_tombstone_dropped_dead_id_removed(self, tmp_path):
        store = ArrayStore(tmp_path)
        store.save_batch([_make_record("live_1"), _make_record("dead_1")])
        store.delete_batch({"live_1", "dead_1"})  # live_1's tombstone is stale

        stats = store.compact(live_ids={"live_1"})

        assert stats["wheat"]["rows_removed"] == 1
        loaded = store.load_batch(["live_1", "dead_1"])
        assert "live_1" in loaded and "dead_1" not in loaded
        # Both tombstones are cleared: dead_1 applied, live_1 dropped as stale.
        assert store._read_tombstones() == {}

    def test_blind_compact_unchanged_without_live_ids(self, tmp_path):
        store = ArrayStore(tmp_path)
        store.save_batch([_make_record("p1")])
        store.delete_batch({"p1"})

        stats = store.compact()  # legacy blind behaviour

        assert stats["wheat"]["rows_removed"] == 1
        assert store.load_batch(["p1"]) == {}
