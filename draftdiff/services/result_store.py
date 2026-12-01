"""Thread-safe ephemeral in-memory store with fixed monotonic TTL, sweepers, and tombstones."""

from __future__ import annotations

import copy
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


@dataclass
class _StoredEntry:
    session_id: str
    expires_at_mono: float
    expires_at_epoch: float
    payload: dict[str, Any]


class ResultStore:
    """Ephemeral in-memory report store bound to user sessions with fixed TTL."""

    def __init__(
        self,
        *,
        ttl_seconds: int = 1800,
        max_items: int = 64,
        sweeper_interval_seconds: int = 60,
        max_tombstones: int = 4096,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_items = max_items
        self._sweeper_interval = sweeper_interval_seconds
        self._max_tombstones = max_tombstones
        self._items: OrderedDict[str, _StoredEntry] = OrderedDict()
        self._tombstones: OrderedDict[str, float] = OrderedDict()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._sweeper_thread: threading.Thread | None = None

    def _record_tombstone(self, report_id: str, now_mono: float) -> None:
        self._tombstones[report_id] = now_mono
        self._tombstones.move_to_end(report_id)
        while len(self._tombstones) > self._max_tombstones:
            self._tombstones.popitem(last=False)

    def _scrub_entry(self, entry: _StoredEntry) -> None:
        entry.payload.clear()

    def _evict_expired(self, now_mono: float) -> int:
        expired_ids = [
            rid for rid, entry in self._items.items() if now_mono >= entry.expires_at_mono
        ]
        for rid in expired_ids:
            entry = self._items.pop(rid)
            self._scrub_entry(entry)
            self._record_tombstone(rid, now_mono)
        return len(expired_ids)

    def sweep_expired(self) -> int:
        """Remove and scrub all expired reports (safe for background sweeper)."""
        now_mono = time.monotonic()
        with self._lock:
            return self._evict_expired(now_mono)

    def start_sweeper(self) -> None:
        """Start the daemon background thread that sweeps expired reports periodically."""
        if self._sweeper_thread is not None and self._sweeper_thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(self._sweeper_interval):
                self.sweep_expired()

        self._sweeper_thread = threading.Thread(
            target=_loop,
            name="draftdiff-ttl-sweeper",
            daemon=True,
        )
        self._sweeper_thread.start()

    def stop_sweeper(self) -> None:
        """Signal the background sweeper thread to stop."""
        self._stop_event.set()

    def save(
        self,
        payload: dict[str, Any],
        *,
        session_id: str,
    ) -> tuple[str, float, int]:
        """Store a report snapshot under a CSPRNG token with fixed monotonic TTL."""
        report_id = secrets.token_urlsafe(32)
        now_mono = time.monotonic()
        expires_at_mono = now_mono + self._ttl_seconds
        expires_at_epoch = time.time() + self._ttl_seconds

        stored_copy = copy.deepcopy(payload)
        stored_copy["report_id"] = report_id
        stored_copy["analysis_id"] = report_id  # deprecated alias
        stored_copy["expires_at_epoch"] = expires_at_epoch
        stored_copy["expires_in_seconds"] = self._ttl_seconds

        with self._lock:
            self._evict_expired(now_mono)
            while len(self._items) >= self._max_items:
                oldest_id, oldest_entry = self._items.popitem(last=False)
                self._scrub_entry(oldest_entry)
                self._record_tombstone(oldest_id, now_mono)

            self._items[report_id] = _StoredEntry(
                session_id=session_id,
                expires_at_mono=expires_at_mono,
                expires_at_epoch=expires_at_epoch,
                payload=stored_copy,
            )

        return report_id, expires_at_epoch, self._ttl_seconds

    def get_with_status(
        self,
        report_id: str,
        *,
        session_id: str,
    ) -> tuple[str, dict[str, Any] | None, int]:
        """Look up a report without extending its TTL. Returns (status, payload, remaining_s)."""
        now_mono = time.monotonic()
        with self._lock:
            self._evict_expired(now_mono)
            if report_id in self._tombstones:
                return "gone", None, 0

            entry = self._items.get(report_id)
            if entry is None:
                return "not_found", None, 0

            if entry.session_id != session_id:
                return "forbidden", None, 0

            remaining = max(0, int(entry.expires_at_mono - now_mono))
            payload = copy.deepcopy(entry.payload)
            payload["expires_in_seconds"] = remaining
            return "ok", payload, remaining

    def latest_for_session(self, *, session_id: str) -> dict[str, Any] | None:
        """Return the newest unexpired report belonging to this session, if any."""
        now_mono = time.monotonic()
        with self._lock:
            self._evict_expired(now_mono)
            for entry in reversed(self._items.values()):
                if entry.session_id == session_id:
                    return copy.deepcopy(entry.payload)
            return None

    def delete(self, report_id: str, *, session_id: str) -> str:
        """Idempotently scrub a report and record a tombstone so future GETs return 410."""
        now_mono = time.monotonic()
        with self._lock:
            self._evict_expired(now_mono)
            entry = self._items.get(report_id)
            if entry is not None:
                if entry.session_id != session_id:
                    return "forbidden"
                self._items.pop(report_id)
                self._scrub_entry(entry)
                self._record_tombstone(report_id, now_mono)
                return "deleted"

            if report_id in self._tombstones:
                return "deleted"

            self._record_tombstone(report_id, now_mono)
            return "deleted"

    def active_count(self) -> int:
        """Return the current count of unexpired reports."""
        now_mono = time.monotonic()
        with self._lock:
            self._evict_expired(now_mono)
            return len(self._items)
