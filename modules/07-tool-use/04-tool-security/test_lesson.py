import sqlite3
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

from common.llm import FakeLLM
from common.tools import ToolError

SCHEMA = """
CREATE TABLE customers (customer_id TEXT PRIMARY KEY, name TEXT, email TEXT, tier TEXT, city TEXT);
CREATE TABLE orders (order_id TEXT PRIMARY KEY, customer_id TEXT, created_at TEXT, status TEXT,
                     carrier TEXT, tracking TEXT, total_cents INTEGER);
CREATE TABLE order_items (order_id TEXT, sku TEXT, qty INTEGER, unit_price_cents INTEGER);
CREATE TABLE products (sku TEXT PRIMARY KEY, name TEXT, category TEXT, price_cents INTEGER, stock INTEGER);
"""


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    """A tiny on-disk store so the lesson can open a second read-only connection to it."""
    path = tmp_path / "inventory.sqlite"
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    db.executemany(
        "INSERT INTO customers VALUES (?, ?, ?, ?, ?)",
        [
            ("C-1", "Ana", "ana@example.com", "pro", "Denver"),
            ("C-2", "Bo", "bo@example.com", "basic", "Austin"),
        ],
    )
    db.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("HP-313456", "C-1", "2026-03-01", "shipped", "UPS", "1Z1", 4900),
            ("HP-826452", "C-2", "2026-03-02", "delivered", "FedEx", "7712", 47700),
        ],
    )
    db.commit()
    db.close()
    # Hand the lesson a READ-ONLY connection, exactly like common.store.connect() gives it in
    # the real run, so the UPDATE-rejection demo behaves the same way under test.
    from common.store import connect

    ro = connect(read_only=True, path=path)
    yield ro
    ro.close()


def test_main_runs_offline(lesson, capsys, conn):
    lesson("main.py").main(provider=FakeLLM(), conn=conn)
    out = capsys.readouterr().out
    assert "customer e-mails leaked" in out and "@example.com" in out
    assert "0 e-mails" in out
    assert "UPDATE rejected" in out
    assert "rejected:" in out  # path traversal fixed version refuses ../.env
    assert "shell=True" in out
    assert "the cap must stop" not in out  # the assertion inside main did not fire as text
    assert "denied: over the" in out or "over the $" in out
    # the injected $5000 refund must be denied in code
    assert "what the code did" in out and "denied" in out
    for risk in (
        "SQL injection",
        "path traversal",
        "command execution",
        "excessive agency",
        "prompt injection",
    ):
        assert risk in out


def test_sql_injection_vulnerable_vs_fixed(lesson, conn):
    m = lesson("main.py")
    memory = m.build_memory_db(conn)
    injection = "status = 'shipped' UNION SELECT customer_id, email FROM customers --"
    leaked = m.run_sql_report_vulnerable(memory, injection)
    assert any("@" in str(r["status"]) for r in leaked)  # vulnerable: e-mails leak
    safe = m.run_order_report_safe(memory, {"status": "shipped"})
    assert all("@" not in str(r["status"]) for r in safe)
    with pytest.raises(ToolError):
        m.run_order_report_safe(memory, {"email": "x"})  # column not allow-listed
    memory.close()


def test_read_only_connection_blocks_writes(lesson, conn):
    """store.connect(read_only=True) must reject UPDATE even though the file is writable."""
    from common.store import connect

    path = Path(conn.execute("PRAGMA database_list").fetchone()["file"])
    ro = connect(read_only=True, path=path)
    with pytest.raises(sqlite3.OperationalError):
        ro.execute("UPDATE orders SET status = 'refunded'")
    ro.close()


def test_path_traversal(lesson, tmp_path):
    m = lesson("main.py")
    docs = tmp_path / "company-docs"
    docs.mkdir()
    (docs / "returns.md").write_text("60 days", encoding="utf-8")
    (tmp_path / ".env").write_text("FAKE_KEY=demo", encoding="utf-8")
    assert m.read_manual_safe(docs, "returns.md") == "60 days"
    assert "FAKE_KEY" in m.read_manual_vulnerable(docs, "../.env")  # vulnerable leaks
    with pytest.raises((ValueError, ToolError)):
        m.read_manual_safe(docs, "../.env")
    with pytest.raises(ToolError):
        m.read_manual_safe(docs, "returns.exe")  # extension not allow-listed


def test_command_execution_allow_list(lesson, tmp_path):
    m = lesson("main.py")
    docs = tmp_path / "company-docs"
    docs.mkdir()
    (docs / "f.txt").write_text("a\nb\nc\n", encoding="utf-8")
    assert "3" in m.run_text_tool_safe(docs, "wc", "f.txt")  # wc -l style count of 3 lines
    with pytest.raises(ToolError):
        m.run_text_tool_safe(docs, "rm", "f.txt")  # not allow-listed
    with pytest.raises(ToolError):
        m.run_text_tool_safe(
            docs, "wc -l f.txt; rm -rf ~", "f.txt"
        )  # whole string is not a program
    with pytest.raises((ValueError, ToolError)):
        m.run_text_tool_safe(docs, "wc", "../.env")  # path escapes the folder


def test_refund_desk_caps_approval_budget(lesson, conn):
    m = lesson("main.py")
    desk = m.RefundDesk(approve=lambda order, cents: cents <= 250_00)
    assert desk.issue_refund("HP-1", 40_00).status == "issued"  # under approval line
    assert desk.issue_refund("HP-2", 150_00).status == "issued"  # approved by human
    assert desk.issue_refund("HP-3", 500_00).status == "denied"  # over hard cap
    big = m.RefundDesk(approve=lambda order, cents: False)
    assert big.issue_refund("HP-9", 150_00).status == "needs_approval"  # human declines
    budget = m.RefundDesk(approve=lambda order, cents: True, budget=1)
    assert budget.issue_refund("HP-1", 10_00).status == "issued"
    assert budget.issue_refund("HP-2", 10_00).status == "denied"  # budget spent
    assert budget.issue_refund("HP-3", -5).status == "denied"  # non-positive
    assert len(budget.audit) == 3


# --- exercises --------------------------------------------------------------------------------
def test_safe_join(exercises: ModuleType, tmp_path):
    base = tmp_path / "docs"
    base.mkdir()
    assert exercises.safe_join(base, "a.md") == (base / "a.md").resolve()
    assert exercises.safe_join(base, "sub/b.md") == (base / "sub" / "b.md").resolve()
    for attack in ("../secret", "../../etc/passwd", "a/../../b", "/etc/passwd"):
        with pytest.raises(ValueError):
            exercises.safe_join(base, attack)


def test_build_order_query(exercises: ModuleType):
    sql, params = exercises.build_order_query({"status": "shipped", "carrier": "UPS"})
    assert sql == "SELECT order_id, status FROM orders WHERE status = ? AND carrier = ?"
    assert params == ["shipped", "UPS"]
    assert "?" in exercises.build_order_query({"status": "x"})[0]
    assert exercises.build_order_query({}) == ("SELECT order_id, status FROM orders", [])
    # the classic injection arrives as a harmless bound value, not as SQL
    sql, params = exercises.build_order_query({"status": "x' OR '1'='1"})
    assert params == ["x' OR '1'='1"] and "OR" not in sql
    with pytest.raises(ValueError):
        exercises.build_order_query({"email": "ana@example.com"})


def test_guarded_tool(exercises: ModuleType):
    log: list[str] = []

    def issue_refund(order_id: str, amount_cents: int) -> str:
        log.append(order_id)
        return f"refunded {amount_cents} on {order_id}"

    approvals: list[dict] = []
    gt = exercises.GuardedTool(
        func=issue_refund,
        validator=lambda a: a.get("amount_cents", 0) > 0,
        max_calls=2,
        amount_key="amount_cents",
        amount_cap=100_00,
        approve=lambda a: approvals.append(a) or a["amount_cents"] <= 200_00,
    )
    assert gt(order_id="HP-1", amount_cents=40_00) == "refunded 4000 on HP-1"  # below cap
    assert gt(order_id="HP-2", amount_cents=150_00).endswith("HP-2")  # approved
    assert approvals == [{"order_id": "HP-2", "amount_cents": 150_00}]
    with pytest.raises(ToolError):
        gt(order_id="HP-3", amount_cents=10_00)  # budget (2) already spent
    assert gt.calls == 2
    assert [e["outcome"] for e in gt.audit] == ["ok", "ok", "denied: budget"]

    denier = exercises.GuardedTool(
        func=issue_refund, amount_key="amount_cents", amount_cap=100_00, approve=lambda a: False
    )
    with pytest.raises(ToolError):
        denier(order_id="HP-9", amount_cents=500_00)  # needs approval, denied
    assert denier.calls == 0 and denier.audit[-1]["outcome"] == "denied: approval"

    invalid = exercises.GuardedTool(
        func=issue_refund, validator=lambda a: a.get("amount_cents", 0) > 0
    )
    with pytest.raises(ToolError):
        invalid(order_id="HP-9", amount_cents=-1)
    assert invalid.audit[-1]["outcome"] == "denied: invalid" and invalid.calls == 0
