from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading

from hydrusvideodeduplicator import search_diagnostics
from hydrusvideodeduplicator.search_diagnostics import SearchDiagnostics


def _bare_diagnostics():
    diagnostics = object.__new__(SearchDiagnostics)
    diagnostics.lock = threading.RLock()
    diagnostics.operations = []
    diagnostics.last_progress_at = 0.0
    diagnostics.totals = {}
    diagnostics.trace_enabled = False
    diagnostics.closed = False
    diagnostics._phase_for = lambda _event, _fields: "hash"
    diagnostics._publish = lambda force=False: None
    return diagnostics


def test_overlapping_equal_operation_contexts_are_removed_by_identity(monkeypatch):
    diagnostics = _bare_diagnostics()
    second_finished = threading.Event()

    # Force otherwise-identical operation records to expose value-based
    # removal collisions deterministically.
    monkeypatch.setattr(search_diagnostics.time, "monotonic", lambda: 1.0)

    def first_worker():
        with diagnostics.operation("same-operation"):
            second_finished.wait()
            diagnostics.progress(completed=1)

    def second_worker():
        with diagnostics.operation("same-operation"):
            pass
        second_finished.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(first_worker)
        second = pool.submit(second_worker)
        first.result()
        second.result()

    assert diagnostics.operations == []
    assert diagnostics.totals["same-operation"]["calls"] == 2
