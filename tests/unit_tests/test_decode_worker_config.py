from __future__ import annotations

import pytest

from hydrusvideodeduplicator.dedup import _software_decode_worker_count


def test_software_decode_worker_count_defaults_to_one(monkeypatch):
    monkeypatch.delenv("HVD_CPU_DECODE_WORKERS", raising=False)

    assert _software_decode_worker_count() == 1


@pytest.mark.parametrize("count", ["1", "2", "3", "4"])
def test_software_decode_worker_count_accepts_supported_values(monkeypatch, count):
    monkeypatch.setenv("HVD_CPU_DECODE_WORKERS", count)

    assert _software_decode_worker_count() == int(count)


@pytest.mark.parametrize("count", ["0", "5", "-1", "two", ""])
def test_software_decode_worker_count_rejects_invalid_values(monkeypatch, count):
    monkeypatch.setenv("HVD_CPU_DECODE_WORKERS", count)

    with pytest.raises(RuntimeError, match="must be an integer from 1 to 4"):
        _software_decode_worker_count()
