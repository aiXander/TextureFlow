"""The local job server's queue (`tflab/server.py`): one SQLite table, compare-and-set state transitions,
startup recovery and retention. The API process is the only writer; the worker never touches it.

States: queued → running → done | error | cancelled, or queued → cancelled. Terminal states never change:
every transition is `UPDATE … WHERE id=? AND state=?`, so a late worker event can't resurrect a cancelled job.

Dispatch order: `priority` DESC, then `rank` (NULL = `created_at`), then insertion. `reorder` rewrites the queued
jobs' ranks by reusing their own sort keys in the new order, so a job submitted later still lands at the end.
`client` / `label`: who submitted it and what it is (the optional `meta` part of `POST /v1/render`), for `/v1/queue`.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

TERMINAL = ("done", "error", "cancelled")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  state TEXT NOT NULL,
  priority INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL, started_at REAL, finished_at REAL,
  args_json TEXT NOT NULL,
  files_json TEXT NOT NULL,
  stage TEXT, step INTEGER, total INTEGER,
  cancel_requested INTEGER NOT NULL DEFAULT 0,
  request_id TEXT, error TEXT, commit_sha TEXT, worker_pid INTEGER,
  purged INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(state, priority DESC, created_at);
"""
COLUMNS_V2 = {"rank": "REAL", "client": "TEXT", "label": "TEXT"}  # added 2026-10-24 (queue view + reorder)
ORDER = "ORDER BY priority DESC, COALESCE(rank, created_at), rowid"


class JobStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), isolation_level=None)  # autocommit; one writer
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        have = {r[1] for r in self.db.execute("PRAGMA table_info(jobs)")}
        for col, typ in COLUMNS_V2.items():
            if col not in have:
                self.db.execute(f"ALTER TABLE jobs ADD COLUMN {col} {typ}")
        self.db.execute("PRAGMA user_version=2")

    def create(self, args: dict, files: dict[str, str], commit: str = "", priority: int = 0,
               job_id: str | None = None, client: str | None = None, label: str | None = None) -> str:
        job_id = job_id or uuid.uuid4().hex
        self.db.execute("INSERT INTO jobs (id, state, priority, created_at, args_json, files_json, commit_sha, "
                        "client, label) VALUES (?, 'queued', ?, ?, ?, ?, ?, ?, ?)",
                        (job_id, priority, time.time(), json.dumps(args), json.dumps(files), commit, client, label))
        return job_id

    def get(self, job_id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return dict(row) if row else None

    def cas(self, job_id: str, frm: str | tuple[str, ...], to: str, **fields) -> bool:
        """Move `job_id` from `frm` (a state or several) to `to`, setting `fields`; False if it wasn't in `frm`."""
        frm = (frm,) if isinstance(frm, str) else tuple(frm)
        if to in TERMINAL:
            fields.setdefault("finished_at", time.time())
        if to == "running":
            fields.setdefault("started_at", time.time())
        sets = ", ".join(["state=?"] + [f"{k}=?" for k in fields])
        marks = ",".join("?" * len(frm))
        cur = self.db.execute(f"UPDATE jobs SET {sets} WHERE id=? AND state IN ({marks})",
                              (to, *fields.values(), job_id, *frm))
        return cur.rowcount == 1

    def update(self, job_id: str, **fields) -> None:
        """Non-state fields (stage, request_id, cancel_requested, ...)."""
        sets = ", ".join(f"{k}=?" for k in fields)
        self.db.execute(f"UPDATE jobs SET {sets} WHERE id=?", (*fields.values(), job_id))

    def queued(self) -> list[str]:
        """Queued job ids in dispatch order (priority first, then FIFO)."""
        return [r[0] for r in self.db.execute(f"SELECT id FROM jobs WHERE state='queued' {ORDER}")]

    def reorder(self, order: list[str]) -> list[str]:
        """Rewrite the dispatch order of the queued jobs: the ids in `order` first (ids not queued are ignored), the
        rest after them in their current relative order. Every queued job gets priority 0. Returns the new order."""
        rows = self.db.execute(f"SELECT id, COALESCE(rank, created_at) FROM jobs WHERE state='queued' {ORDER}")
        rows = rows.fetchall()
        queued = [r[0] for r in rows]
        first = [j for j in dict.fromkeys(order) if j in set(queued)]
        new = first + [j for j in queued if j not in set(first)]
        keys, last = [], float("-inf")
        for k in sorted(r[1] for r in rows):  # the same keys, strictly increasing
            last = max(k, last + 1e-6)
            keys.append(last)
        self.db.execute("BEGIN")
        for job_id, k in zip(new, keys, strict=True):
            self.db.execute("UPDATE jobs SET rank=?, priority=0 WHERE id=? AND state='queued'", (k, job_id))
        self.db.execute("COMMIT")
        return new

    def running(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT id FROM jobs WHERE state='running'")]

    def recover(self) -> list[str]:
        """API start: a `running` row belongs to a dead worker → error, never retried (an OOM would repeat)."""
        ids = self.running()
        for job_id in ids:
            self.cas(job_id, "running", "error", error="worker restarted")
        return ids

    def finished_before(self, t: float) -> list[str]:
        return [r[0] for r in self.db.execute(
            "SELECT id FROM jobs WHERE state IN ('done','error','cancelled') AND purged=0 AND finished_at < ? "
            "ORDER BY finished_at", (t,))]

    def unpurged_terminal(self) -> list[str]:
        """Oldest first: what the size cap deletes from."""
        return [r[0] for r in self.db.execute(
            "SELECT id FROM jobs WHERE state IN ('done','error','cancelled') AND purged=0 ORDER BY finished_at")]

    def drop_older_than(self, t: float) -> int:
        return self.db.execute("DELETE FROM jobs WHERE state IN ('done','error','cancelled') AND finished_at < ?",
                               (t,)).rowcount
