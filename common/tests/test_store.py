import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from common.errors import SetupError
from common.store import BUILD_COMMAND, DB_PATH, connect
from scripts import build_sample_db


def test_read_only_connection_returns_rows_by_name() -> None:
    with closing(connect()) as db:
        row = db.execute(
            "SELECT order_id, status, carrier FROM orders WHERE order_id = ?", ("HP-207604",)
        ).fetchone()
        assert isinstance(row, sqlite3.Row)
        assert row["order_id"] == "HP-207604"
        assert row["status"] in build_sample_db.STATUSES
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("UPDATE products SET stock = 0")


def test_sample_data_is_consistent() -> None:
    with closing(connect()) as db:
        counts = {
            t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("products", "customers", "orders", "order_items")
        }
        assert counts["products"] == 10 and counts["customers"] == 60
        assert counts["orders"] == 200 and counts["order_items"] >= 200
        # Every order's total is the sum of its line items.
        mismatched = db.execute(
            """SELECT COUNT(*) FROM orders o
               WHERE total_cents != (SELECT SUM(qty * unit_price_cents)
                                     FROM order_items i WHERE i.order_id = o.order_id)"""
        ).fetchone()[0]
        assert mismatched == 0
        # Only orders that left the warehouse have tracking numbers.
        untracked = db.execute(
            "SELECT COUNT(*) FROM orders WHERE status IN ('shipped', 'delivered', 'returned') "
            "AND tracking IS NULL"
        ).fetchone()[0]
        assert untracked == 0
        dates = db.execute("SELECT MIN(created_at), MAX(created_at) FROM orders").fetchone()
        assert dates[0] >= "2026-10-01" and dates[1] < "2026-12-01"
        sold_out = db.execute("SELECT sku FROM products WHERE stock = 0").fetchall()
        assert [r["sku"] for r in sold_out] == ["HP-SHELL-HRB"]


def test_missing_database_raises_setup_error(tmp_path: Path) -> None:
    with pytest.raises(SetupError) as info:
        connect(path=tmp_path / "missing.sqlite")
    assert info.value.fix == BUILD_COMMAND
    assert not (tmp_path / "missing.sqlite").exists()  # mode=ro/rw never creates the file


def test_writable_connection_and_paths_with_spaces(tmp_path: Path) -> None:
    path = tmp_path / "my store" / "inventory.sqlite"
    customers, orders = build_sample_db.build()
    build_sample_db.write_database(path, customers, orders)
    with closing(connect(read_only=False, path=path)) as db:
        db.execute("UPDATE products SET stock = stock + 1 WHERE sku = 'HP-TENT-2P'")
        db.commit()
    with closing(connect(path=path)) as db:
        stock = db.execute("SELECT stock FROM products WHERE sku = 'HP-TENT-2P'").fetchone()[0]
    assert stock == 15


def test_build_is_deterministic_and_matches_committed_file(tmp_path: Path) -> None:
    path = tmp_path / "inventory.sqlite"
    build_sample_db.write_database(path, *build_sample_db.build())

    def dump(p: Path) -> list[str]:
        with closing(sqlite3.connect(f"{p.as_uri()}?mode=ro", uri=True)) as conn:
            return list(conn.iterdump())

    assert dump(path) == dump(DB_PATH)
