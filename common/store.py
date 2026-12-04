"""The sample store database (data/inventory.sqlite) that tool-use and agent lessons query.

    from common.store import connect

    with closing(connect()) as db:
        row = db.execute("SELECT status FROM orders WHERE order_id = ?", ("HP-207604",)).fetchone()
        print(row["status"])

Connections are read-only by default: the SQLite URI `file:...?mode=ro` makes every write fail
with `sqlite3.OperationalError`, so a tool built on `connect()` cannot change data even if a
model asks it to. Always pass values as `?` parameters, never by formatting them into the SQL.
"""

import sqlite3
from pathlib import Path

from common.errors import SetupError

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "inventory.sqlite"
BUILD_COMMAND = "uv run python scripts/build_sample_db.py"


def connect(read_only: bool = True, *, path: Path | None = None) -> sqlite3.Connection:
    """Open the store database. Rows behave like dicts: row["status"].

    read_only=True (the default) opens with mode=ro; read_only=False opens with mode=rw, which
    can write but still never creates a missing file. `path` is for tests.
    """
    db_path = (path or DB_PATH).resolve()
    if not db_path.is_file():
        raise SetupError(
            problem=f"The sample database {db_path} does not exist.",
            fix=BUILD_COMMAND,
        )
    mode = "ro" if read_only else "rw"
    # as_uri() percent-encodes spaces and other special characters in the path.
    conn = sqlite3.connect(f"{db_path.as_uri()}?mode={mode}", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn
