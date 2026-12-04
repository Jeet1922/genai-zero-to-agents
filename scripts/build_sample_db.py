"""Generate data/inventory.sqlite: products, customers, and orders for the fictional outdoor-gear
retailer "Harbor & Pine Outfitters". Deterministic (random.Random(1922)), standard library only.

Run it with:
    uv run python scripts/build_sample_db.py

The tool-use and agent lessons (Module 07 on) give the model tools that look things up here:
"Where is order HP-207604?", "Is the Harbor Rain Shell in stock?". The data lines up with the
rest of the course: the 10 products and SKUs come from the spec sheets and the warranty table in
data/company-docs/, and most order ids are the ones customers mention in
data/support_tickets.csv, with the product, carrier, city, customer tier, and order status
implied by the ticket ("Refund not received" -> returned, "Wrong address" -> pending).

Tables:
    products(sku PK, name, category, price_cents, stock)
    customers(customer_id PK "C-1001", name, email, tier standard/plus/pro, city)
    orders(order_id PK "HP-207604", customer_id FK, created_at, status, carrier, tracking,
           total_cents)
    order_items(order_id FK, sku FK, qty, unit_price_cents)

Design notes (read-only friendly):
    - Lessons open the file with `common.store.connect()`, which uses the SQLite URI
      `file:...?mode=ro`. A tool backed by a read-only connection cannot change data even if
      the model asks it to, which is the cheapest guardrail there is.
    - The journal mode stays DELETE (not WAL), so a reader never needs to create -wal/-shm
      side files and the database opens read-only from a read-only checkout.
    - No triggers, views, or generated data at read time: every query is a plain SELECT.
    - Money is integer cents (no float rounding); dates are ISO-8601 TEXT, which sorts and
      compares correctly as text. CHECK constraints keep the enumerations honest.
    - The file is rebuilt from scratch (written to a temporary file, then renamed), so
      re-running the script always gives the same rows.

The data is original and released under CC BY 4.0 with the rest of the course content.
Email addresses use the reserved example.com domain.
"""

import csv
import os
import random
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT = DATA_DIR / "inventory.sqlite"
TICKETS = DATA_DIR / "support_tickets.csv"
SEED = 1922
CUSTOMER_COUNT = 60
TICKET_ORDERS = 170  # orders whose id appears in a support ticket
EXTRA_ORDERS = 30  # orders nobody has complained about
FIRST_DAY = date(2026, 10, 1)
LAST_DAY = date(2026, 11, 30)

# (sku, name, category, price_cents, stock). SKUs come from warranty-policy.md; prices from the
# spec sheets where they state one (tent $389, pack $219, poles $119, stove $64, bag $299).
# Stock is fixed by hand so lessons have a sold-out item and a nearly sold-out one.
PRODUCTS: list[tuple[str, str, str, int, int]] = [
    ("HP-TENT-2P", "Ridgeline 2P Tent", "shelter", 38900, 14),
    ("HP-PACK-45", "Summit 45L Pack", "packs", 21900, 27),
    ("HP-SHOE-TRGTX", "TrailRunner GTX Shoes", "footwear", 15900, 42),
    ("HP-JKT-BCD", "Basecamp Down Jacket", "apparel", 27900, 9),
    ("HP-POLE-ALP", "Alpine Trekking Poles", "accessories", 11900, 31),
    ("HP-FILT-CAS", "Cascade Water Filter", "hydration", 4900, 58),
    ("HP-STOVE-EMB", "Ember Camp Stove", "cooking", 6400, 3),
    ("HP-BAG-20F", "Drift 20F Sleeping Bag", "sleep", 29900, 11),
    ("HP-SHELL-HRB", "Harbor Rain Shell", "apparel", 18900, 0),
    ("HP-BASE-PMR", "Pine Merino Base Layer", "apparel", 7900, 64),
]
PRICE = {sku: price for sku, _, _, price, _ in PRODUCTS}
SKU_BY_NAME = {name: sku for sku, name, _, _, _ in PRODUCTS}

FIRST_NAMES = [
    "Maya", "Owen", "Priya", "Lucas", "Hana", "Diego", "Grace", "Samir", "Elena", "Noah",
    "Aisha", "Ben", "Chloe", "Mateo", "Ingrid", "Kofi", "Lena", "Ravi", "Sofia", "Tomas",
    "Yara", "Jonah", "Mei", "Felix", "Nadia", "Caleb", "Rosa", "Arjun", "Zoe", "Marcus",
]  # fmt: skip
LAST_NAMES = [
    "Okafor", "Lindqvist", "Ramirez", "Chen", "Patel", "Novak", "Brennan", "Haddad", "Sato",
    "Mueller", "Kowalski", "Osei", "Fischer", "Nguyen", "Alvarez", "Dubois", "Kim", "Larsen",
    "Moreau", "Ivanova", "Reyes", "Abara", "Holm", "Tanaka", "Walsh", "Ortega", "Byrne",
    "Shah", "Petrov", "Quinn",
]  # fmt: skip
CITIES = [
    "Portland", "Denver", "Austin", "Boise", "Asheville", "Duluth", "Reno", "Burlington",
    "Seattle", "Bend", "Missoula", "Flagstaff",
]  # fmt: skip
TIERS = {"standard": 0.6, "plus": 0.3, "pro": 0.1}
CARRIERS = ["UPS", "FedEx", "USPS"]
STATUSES = ("pending", "shipped", "delivered", "cancelled", "returned")
# Status for orders with no ticket: most orders arrive fine.
EXTRA_STATUS = {
    "delivered": 0.45,
    "shipped": 0.2,
    "pending": 0.1,
    "cancelled": 0.25,
    "returned": 0.1,
}

# Ticket subject -> the order status the ticket implies.
SUBJECT_STATUS = [
    ("Refund not received", "returned"),
    ("Where is my order", "pending"),  # "tracking still says label created"
    ("Wrong address", "pending"),  # "can you change it before it ships?"
    ("Tracking hasn't updated", "shipped"),
    ("Need it before my trip", "shipped"),
]
# How many days before the ticket the order was probably placed, by status.
DAYS_BEFORE_TICKET = {
    "pending": (0, 3),
    "shipped": (3, 12),
    "delivered": (5, 25),
    "returned": (20, 45),
    "cancelled": (0, 5),
}

SCHEMA = """
CREATE TABLE products (
    sku          TEXT PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE,
    category     TEXT NOT NULL,
    price_cents  INTEGER NOT NULL CHECK (price_cents > 0),
    stock        INTEGER NOT NULL CHECK (stock >= 0)
);
CREATE TABLE customers (
    customer_id  TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    email        TEXT NOT NULL UNIQUE,
    tier         TEXT NOT NULL CHECK (tier IN ('standard', 'plus', 'pro')),
    city         TEXT NOT NULL
);
CREATE TABLE orders (
    order_id     TEXT PRIMARY KEY,
    customer_id  TEXT NOT NULL REFERENCES customers (customer_id),
    created_at   TEXT NOT NULL,
    status       TEXT NOT NULL
                 CHECK (status IN ('pending', 'shipped', 'delivered', 'cancelled', 'returned')),
    carrier      TEXT,
    tracking     TEXT,
    total_cents  INTEGER NOT NULL CHECK (total_cents >= 0)
);
CREATE TABLE order_items (
    order_id          TEXT NOT NULL REFERENCES orders (order_id),
    sku               TEXT NOT NULL REFERENCES products (sku),
    qty               INTEGER NOT NULL CHECK (qty > 0),
    unit_price_cents  INTEGER NOT NULL CHECK (unit_price_cents > 0),
    PRIMARY KEY (order_id, sku)
);
CREATE INDEX orders_by_customer ON orders (customer_id, created_at);
"""


@dataclass
class Customer:
    customer_id: str
    name: str
    email: str
    tier: str
    city: str


@dataclass
class Order:
    order_id: str
    customer_id: str
    created_at: str
    status: str
    carrier: str | None
    tracking: str | None
    items: list[tuple[str, int, int]] = field(default_factory=list)  # (sku, qty, unit price)

    @property
    def total_cents(self) -> int:
        return sum(qty * price for _, qty, price in self.items)


@dataclass
class TicketHint:
    """What one support ticket tells us about the order it mentions."""

    order_id: str
    created: datetime
    tier: str
    status: str
    sku: str | None
    carrier: str | None
    city: str | None


def pick(rng: random.Random, weights: dict[str, float]) -> str:
    return rng.choices(list(weights), weights=list(weights.values()), k=1)[0]


def read_ticket_hints(path: Path = TICKETS) -> list[TicketHint]:
    """One hint per distinct order id, in ticket order (oldest first)."""
    hints: list[TicketHint] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            text = f"{row['subject']} {row['body']}"
            match = re.search(r"HP-\d{6}", text)
            if not match or match.group() in seen:
                continue
            seen.add(match.group())
            status = next(
                (s for prefix, s in SUBJECT_STATUS if row["subject"].startswith(prefix)),
                "delivered",
            )
            sku = next((s for name, s in SKU_BY_NAME.items() if name in text), None)
            carrier = next((c for c in CARRIERS if c in text), None)
            city = next((c for c in CITIES if f"in {c}" in text), None)
            created = datetime.fromisoformat(row["created_at"])
            hints.append(
                TicketHint(match.group(), created, row["customer_tier"], status, sku, carrier, city)
            )
    return hints


def all_ticket_order_ids(path: Path = TICKETS) -> set[str]:
    return set(re.findall(r"HP-\d{6}", path.read_text(encoding="utf-8")))


def make_customers(rng: random.Random) -> list[Customer]:
    pairs = [(f, last) for f in FIRST_NAMES for last in LAST_NAMES]
    customers = []
    for number, (first, last) in enumerate(rng.sample(pairs, CUSTOMER_COUNT), start=1001):
        customers.append(
            Customer(
                customer_id=f"C-{number}",
                name=f"{first} {last}",
                email=f"{first}.{last}@example.com".lower(),
                tier=pick(rng, TIERS),
                city=rng.choice(CITIES),
            )
        )
    return customers


def tracking_number(rng: random.Random, carrier: str) -> str:
    """Realistic-looking (but fake) tracking numbers in each carrier's usual shape."""
    if carrier == "UPS":
        return "1Z" + "".join(rng.choices("0123456789ABCDEFGHJKLMNPRSTVWXYZ", k=16))
    if carrier == "FedEx":
        return "".join(rng.choices("0123456789", k=12))
    return "9400" + "".join(rng.choices("0123456789", k=18))


def order_items(rng: random.Random, main_sku: str | None) -> list[tuple[str, int, int]]:
    """The product from the ticket (if any) plus, sometimes, one or two add-ons."""
    skus = [main_sku] if main_sku else []
    extra = rng.choices([0, 1, 2], weights=[0.6, 0.3, 0.1])[0] if main_sku else rng.randint(1, 3)
    others = [sku for sku in PRICE if sku not in skus]
    skus += rng.sample(others, extra)
    # Base layers and filters are often bought in pairs; everything else one at a time.
    return [
        (sku, 2 if sku in {"HP-BASE-PMR", "HP-FILT-CAS"} and rng.random() < 0.3 else 1, PRICE[sku])
        for sku in skus
    ]


def order_day(rng: random.Random, status: str, before: date | None) -> date:
    if before is None:
        day = FIRST_DAY + timedelta(days=rng.randint(0, (LAST_DAY - FIRST_DAY).days))
    else:
        low, high = DAYS_BEFORE_TICKET[status]
        day = before - timedelta(days=rng.randint(low, high))
    return min(max(day, FIRST_DAY), LAST_DAY)


def make_order(
    rng: random.Random,
    order_id: str,
    customer: Customer,
    status: str,
    day: date,
    sku: str | None,
    carrier: str | None,
    not_after: datetime | None = None,
) -> Order:
    created = datetime.combine(day, datetime.min.time()) + timedelta(
        minutes=rng.randint(6 * 60, 23 * 60)
    )
    if not_after is not None and created > not_after:
        # An order is always placed before the ticket that mentions it.
        earliest = datetime.combine(FIRST_DAY, datetime.min.time())
        created = max(not_after - timedelta(minutes=rng.randint(20, 600)), earliest)
    shipped = status in {"shipped", "delivered", "returned"}
    carrier = (carrier or rng.choice(CARRIERS)) if shipped else None
    return Order(
        order_id=order_id,
        customer_id=customer.customer_id,
        created_at=created.isoformat(timespec="minutes"),
        status=status,
        carrier=carrier,
        tracking=tracking_number(rng, carrier) if carrier else None,
        items=order_items(rng, sku),
    )


def build(seed: int = SEED, tickets: Path = TICKETS) -> tuple[list[Customer], list[Order]]:
    rng = random.Random(seed)
    customers = make_customers(rng)
    orders: list[Order] = []

    for hint in read_ticket_hints(tickets)[:TICKET_ORDERS]:
        # Prefer a customer with the ticket's tier and city, then the tier, then anyone.
        candidates = (
            [c for c in customers if c.tier == hint.tier and c.city == hint.city]
            or [c for c in customers if c.tier == hint.tier]
            or customers
        )
        customer = rng.choice(candidates)
        day = order_day(rng, hint.status, hint.created.date())
        orders.append(
            make_order(
                rng, hint.order_id, customer, hint.status, day, hint.sku, hint.carrier, hint.created
            )
        )

    taken = all_ticket_order_ids(tickets)
    while len(orders) < TICKET_ORDERS + EXTRA_ORDERS:
        order_id = f"HP-{rng.randint(100000, 999999)}"
        if order_id in taken:
            continue
        taken.add(order_id)
        status = pick(rng, EXTRA_STATUS)
        orders.append(
            make_order(
                rng,
                order_id,
                rng.choice(customers),
                status,
                order_day(rng, status, None),
                None,
                None,
            )
        )

    orders.sort(key=lambda o: (o.created_at, o.order_id))
    return customers, orders


def write_database(path: Path, customers: list[Customer], orders: list[Order]) -> None:
    """Write everything to a temporary file, then rename it over `path` in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".sqlite.tmp")
    temp.unlink(missing_ok=True)
    conn = sqlite3.connect(temp)
    try:
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA)
        with conn:
            conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?)", PRODUCTS)
            conn.executemany(
                "INSERT INTO customers VALUES (?, ?, ?, ?, ?)",
                [(c.customer_id, c.name, c.email, c.tier, c.city) for c in customers],
            )
            conn.executemany(
                "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        o.order_id,
                        o.customer_id,
                        o.created_at,
                        o.status,
                        o.carrier,
                        o.tracking,
                        o.total_cents,
                    )
                    for o in orders
                ],
            )
            conn.executemany(
                "INSERT INTO order_items VALUES (?, ?, ?, ?)",
                [(o.order_id, sku, qty, price) for o in orders for sku, qty, price in o.items],
            )
        conn.execute("PRAGMA user_version = 1")  # schema version, for future migrations
        conn.execute("VACUUM")
    finally:
        conn.close()
    os.replace(temp, path)


def row_counts(path: Path) -> dict[str, int]:
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        tables = ["products", "customers", "orders", "order_items"]
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
    finally:
        conn.close()


def main() -> None:
    customers, orders = build()
    write_database(OUTPUT, customers, orders)
    counts = ", ".join(f"{n} {table}" for table, n in row_counts(OUTPUT).items())
    print(f"Wrote {OUTPUT} ({counts})")


if __name__ == "__main__":
    main()
