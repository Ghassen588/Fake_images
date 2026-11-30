"""SQLite storage: one connection per unit of work, explicit transactions, migrations."""
from __future__ import annotations

import hmac
import sqlite3
from contextlib import contextmanager
from typing import Iterator

from app.core import config, keys

# One list of statements per schema version. Append only: never edit a released version.
MIGRATIONS: list[list[str]] = [
    [   # 1: accounts and audit
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
        """CREATE TABLE users (
            id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password TEXT NOT NULL, role TEXT NOT NULL CHECK (role IN ('admin','analyst','auditor','submitter')),
            active INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL)""",
        """CREATE TABLE sessions (
            token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created_at REAL NOT NULL, last_seen REAL NOT NULL)""",
        "CREATE TABLE login_failures (at REAL NOT NULL, account TEXT NOT NULL, ip TEXT NOT NULL)",
        "CREATE INDEX login_failures_at ON login_failures(at)",
        """CREATE TABLE audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL,
            target TEXT NOT NULL, ip TEXT NOT NULL, detail TEXT NOT NULL, mac TEXT NOT NULL)""",
        "CREATE TRIGGER audit_no_update BEFORE UPDATE ON audit BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END",
        "CREATE TRIGGER audit_no_delete BEFORE DELETE ON audit BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END",
    ],
    [   # 2: cases
        """CREATE TABLE cases (
            id TEXT PRIMARY KEY, created_at REAL NOT NULL, created_by TEXT NOT NULL,
            mode TEXT NOT NULL, report BLOB NOT NULL, image INTEGER NOT NULL)""",
        "CREATE INDEX cases_created ON cases(created_at)",
    ],
    [   # 3: risk
        "ALTER TABLE cases ADD COLUMN score REAL",
        "ALTER TABLE cases ADD COLUMN recommendation TEXT",
    ],
    [   # 4: review queue
        "ALTER TABLE cases ADD COLUMN status TEXT NOT NULL DEFAULT 'open'",
        "ALTER TABLE cases ADD COLUMN due_at REAL",
        "ALTER TABLE cases ADD COLUMN assignee TEXT",
        "ALTER TABLE cases ADD COLUMN decision TEXT",
        "ALTER TABLE cases ADD COLUMN label TEXT",
        "ALTER TABLE cases ADD COLUMN decided_by TEXT",
        "ALTER TABLE cases ADD COLUMN second_by TEXT",
        "ALTER TABLE cases ADD COLUMN closed_at REAL",
        "CREATE INDEX cases_queue ON cases(status, score)",
        """CREATE TABLE notes (
            id INTEGER PRIMARY KEY, case_id TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
            at REAL NOT NULL, author TEXT NOT NULL, body BLOB NOT NULL)""",
        "CREATE INDEX notes_case ON notes(case_id)",
    ],
    [   # 5: duplicate search
        "ALTER TABLE cases ADD COLUMN file_idx TEXT",
        "ALTER TABLE cases ADD COLUMN number_idx TEXT",
        "ALTER TABLE cases ADD COLUMN features BLOB",
        "ALTER TABLE cases ADD COLUMN face BLOB",
        """CREATE TABLE links (
            case_id TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
            other_id TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
            kind TEXT NOT NULL, other_person INTEGER NOT NULL, value REAL)""",
        "CREATE INDEX links_case ON links(case_id)",
        "CREATE INDEX links_other ON links(other_id)",
    ],
]


@contextmanager
def connect(write: bool = False) -> Iterator[sqlite3.Connection]:
    """`write=True` runs the block in one transaction: all of it commits, or none."""
    folder = config.settings.data_dir
    folder.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(folder / "forgescan.db", timeout=15, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA secure_delete = ON")
        if write:
            conn.execute("BEGIN IMMEDIATE")
        yield conn
        if write:
            conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def init() -> None:
    """Apply pending migrations and refuse to start with a key that is not this database's."""
    check = keys.blind_index("key-check", "forgescan")
    with connect(write=True) as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version > len(MIGRATIONS):
            raise RuntimeError("The database was created by a newer FORGESCAN version.")
        for number in range(version, len(MIGRATIONS)):
            for statement in MIGRATIONS[number]:
                conn.execute(statement)
        conn.execute(f"PRAGMA user_version = {len(MIGRATIONS)}")
        row = conn.execute("SELECT value FROM meta WHERE key = 'key_check'").fetchone()
        if row is None:
            conn.execute("INSERT INTO meta VALUES ('key_check', ?)", (check,))
        elif not hmac.compare_digest(row["value"], check):
            raise RuntimeError("The data key does not match this database: restore the original key.")
