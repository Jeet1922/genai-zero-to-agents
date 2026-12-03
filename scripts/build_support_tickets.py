"""Generate data/support_tickets.csv: 500 synthetic support tickets for a fictional outdoor-gear
retailer, "Harbor & Pine Outfitters". Deterministic (fixed seed), standard library only.

Run it with:
    uv run python scripts/build_support_tickets.py

The data is original and released under CC BY 4.0 with the rest of the course content.
It is built to be realistic enough for later lessons: categories are learnable from the text
(02.03, 04.05) but overlap (a damaged item can read like a return), priorities depend on the
category, keywords, and customer tier with noise, and response times have a long tail.
"""

import csv
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent.parent / "data" / "support_tickets.csv"
SEED = 1922
COUNT = 500

PRODUCTS = [
    "Ridgeline 2P Tent",
    "Summit 45L Pack",
    "TrailRunner GTX Shoes",
    "Basecamp Down Jacket",
    "Alpine Trekking Poles",
    "Cascade Water Filter",
    "Ember Camp Stove",
    "Drift 20F Sleeping Bag",
    "Harbor Rain Shell",
    "Pine Merino Base Layer",
]
CARRIERS = ["UPS", "FedEx", "USPS"]
CITIES = ["Portland", "Denver", "Austin", "Boise", "Asheville", "Duluth", "Reno", "Burlington"]

# category -> list of (subject, body) templates. {p}=product, {o}=order id, {d}=days, etc.
TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "shipping": [
        (
            "Where is my order {o}?",
            "I ordered the {p} {d} days ago and tracking still says label created. "
            "Can you tell me when it will ship?",
        ),
        (
            "Package marked delivered but not here",
            "{c} says order {o} was delivered yesterday in {city} but there is nothing at my "
            "door. I checked with neighbors.",
        ),
        (
            "Need it before my trip",
            "My {p} (order {o}) is still in transit and I leave for a backpacking trip in "
            "{d} days. Can you expedite or send a replacement?",
        ),
        (
            "Tracking hasn't updated",
            "Tracking for {o} has not moved in {d} days. It is stuck at the {c} facility.",
        ),
        (
            "Wrong address on order",
            "I just noticed order {o} is going to my old address in {city}. "
            "Can you change it before it ships?",
        ),
    ],
    "returns": [
        (
            "Return request for {p}",
            "The {p} from order {o} doesn't fit my needs. I'd like to return it for a refund. "
            "It's unused with tags.",
        ),
        (
            "How do I exchange for a different size",
            "I need to exchange the {p} for one size up. Order {o}. Do I need a return label?",
        ),
        (
            "Return window question",
            "I bought the {p} {d} days ago. Is it still within the return window?",
        ),
        (
            "Refund not received",
            "I returned order {o} {d} days ago and {c} shows it was delivered to you, but I "
            "haven't seen the refund yet.",
        ),
    ],
    "billing": [
        (
            "Charged twice for order {o}",
            "My card statement shows two charges of ${amt} for order {o}. "
            "Please refund the duplicate.",
        ),
        (
            "Promo code didn't apply",
            "I used code TRAIL20 at checkout but I was charged full price, ${amt}, for the {p}.",
        ),
        (
            "Invoice needed for my company",
            "Can you send an invoice with our company name for order {o}? "
            "Our finance team needs it for reimbursement.",
        ),
        (
            "Price dropped after I bought",
            "The {p} went on sale {d} days after I bought it. Do you offer price adjustments?",
        ),
    ],
    "product_defect": [
        (
            "{p} broke on first use",
            "The zipper on my {p} split the first time I used it. Order {o}. "
            "This is really disappointing.",
        ),
        (
            "Seam leaking",
            "My {p} leaked through the seams in light rain on day {d} of my trip. "
            "Is this covered by warranty?",
        ),
        (
            "Safety issue with {p}",
            "The {p} has a fuel leak near the valve and a flame flared up. "
            "I stopped using it immediately. This seems dangerous.",
        ),
        (
            "Warranty claim",
            "One of my {p} snapped at the lower section after {d} months. "
            "I'd like to file a warranty claim.",
        ),
        (
            "Arrived damaged",
            "The {p} from order {o} arrived with a torn panel. The box was crushed too.",
        ),
    ],
    "account": [
        (
            "Can't log in",
            "I keep getting 'invalid password' even after resetting it twice. "
            "I need to see my order history.",
        ),
        (
            "Change email on my account",
            "I want to change the email on my account. I no longer have access to the old one.",
        ),
        (
            "Delete my account and data",
            "Please delete my account and all personal data you hold about me.",
        ),
        (
            "Rewards points missing",
            "My rewards points from order {o} never showed up. I should have about {pts} points.",
        ),
    ],
    "sizing": [
        (
            "Sizing advice for {p}",
            "I'm usually a medium but between sizes. How does the {p} run? "
            "I want room for a base layer.",
        ),
        (
            "Will the {p} fit wide feet?",
            "I have wide feet and most shoes are tight. Does the {p} come in wide?",
        ),
        (
            "Torso length for {p}",
            "My torso is 19 inches. Which size of the {p} should I get?",
        ),
    ],
}
CATEGORY_WEIGHTS = {
    "shipping": 0.27,
    "returns": 0.2,
    "billing": 0.14,
    "product_defect": 0.17,
    "account": 0.12,
    "sizing": 0.1,
}
BASE_PRIORITY = {
    "shipping": "medium",
    "returns": "low",
    "billing": "medium",
    "product_defect": "high",
    "account": "low",
    "sizing": "low",
}
URGENT_WORDS = ("dangerous", "safety", "flame", "charged twice", "leave for", "delete my account")
PRIORITIES = ["low", "medium", "high", "urgent"]
CHANNELS = {"email": 0.45, "chat": 0.3, "web_form": 0.15, "phone": 0.1}
TIERS = {"standard": 0.7, "plus": 0.25, "pro": 0.05}
RESPONSE_MEDIAN_MIN = {"urgent": 25, "high": 90, "medium": 240, "low": 480}
CHANNEL_SPEEDUP = {"chat": 0.25, "phone": 0.15, "email": 1.0, "web_form": 1.2}


def pick(rng: random.Random, weights: dict[str, float]) -> str:
    return rng.choices(list(weights), weights=list(weights.values()), k=1)[0]


def fill(template: str, rng: random.Random) -> str:
    return template.format(
        p=rng.choice(PRODUCTS),
        o=f"HP-{rng.randint(100000, 999999)}",
        d=rng.randint(2, 21),
        c=rng.choice(CARRIERS),
        city=rng.choice(CITIES),
        amt=f"{rng.randint(25, 480)}.{rng.choice(['00', '95', '99'])}",
        pts=rng.choice([150, 240, 480, 900]),
    )


def priority_for(category: str, text: str, tier: str, rng: random.Random) -> str:
    level = PRIORITIES.index(BASE_PRIORITY[category])
    if any(word in text.lower() for word in URGENT_WORDS):
        level += 1 + (category == "product_defect")
    if tier == "pro":
        level += 1
    level += rng.choices([-1, 0, 1], weights=[0.1, 0.8, 0.1])[0]  # human inconsistency
    return PRIORITIES[max(0, min(level, 3))]


def build(count: int = COUNT, seed: int = SEED) -> list[dict[str, object]]:
    rng = random.Random(seed)
    start = datetime(2026, 10, 1, 8, 0)
    rows: list[dict[str, object]] = []
    for _ in range(count):
        category = pick(rng, CATEGORY_WEIGHTS)
        subject_t, body_t = rng.choice(TEMPLATES[category])
        # Fill subject and body from one seeded stream so product names usually match.
        state = rng.getstate()
        subject = fill(subject_t, rng)
        rng.setstate(state)
        body = fill(body_t, rng)
        tier, channel = pick(rng, TIERS), pick(rng, CHANNELS)
        priority = priority_for(category, f"{subject} {body}", tier, rng)
        created = start + timedelta(minutes=rng.randint(0, 61 * 24 * 60))
        median = RESPONSE_MEDIAN_MIN[priority] * CHANNEL_SPEEDUP[channel]
        response = max(1, round(rng.lognormvariate(math.log(median), 0.7)))
        resolved = rng.random() < 0.88
        satisfaction: int | str = ""
        if resolved and rng.random() < 0.6:
            mood = 4.6 - 0.35 * math.log10(response) - (0.6 if category == "product_defect" else 0)
            satisfaction = max(1, min(5, round(rng.gauss(mood, 0.8))))
        rows.append(
            {
                "ticket_id": "",  # assigned after sorting by time
                "created_at": created.isoformat(timespec="minutes"),
                "channel": channel,
                "customer_tier": tier,
                "category": category,
                "priority": priority,
                "subject": subject,
                "body": body,
                "first_response_minutes": response,
                "resolved": str(resolved).lower(),
                "satisfaction": satisfaction,
            }
        )
    rows.sort(key=lambda r: str(r["created_at"]))
    for number, row in enumerate(rows, start=10001):
        row["ticket_id"] = f"T-{number}"
    return rows


def main() -> None:
    rows = build()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} tickets to {OUTPUT}")


if __name__ == "__main__":
    main()
