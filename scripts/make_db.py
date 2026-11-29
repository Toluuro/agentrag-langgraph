"""Generate data/store.db: a deterministic sample sales database for the fictional
online retailer "Brightcart" (customers, products, orders, order_items).

    python scripts/make_db.py            # creates data/store.db (seeded, reproducible)

The app also calls build_database() automatically if the file is missing.
"""

from __future__ import annotations

import random
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "data" / "store.db"

SCHEMA = """
CREATE TABLE customers (
    customer_id   INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    city          TEXT NOT NULL,
    country       TEXT NOT NULL,
    signup_date   DATE NOT NULL,
    loyalty_tier  TEXT NOT NULL CHECK (loyalty_tier IN ('none', 'silver', 'gold'))
);
CREATE TABLE products (
    product_id    INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    category      TEXT NOT NULL,
    unit_price    REAL NOT NULL,          -- USD
    warranty_months INTEGER NOT NULL
);
CREATE TABLE orders (
    order_id      INTEGER PRIMARY KEY,
    customer_id   INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date    DATE NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('delivered', 'shipped', 'returned', 'cancelled')),
    shipping_method TEXT NOT NULL CHECK (shipping_method IN ('standard', 'express')),
    shipping_fee  REAL NOT NULL           -- USD
);
CREATE TABLE order_items (
    order_id      INTEGER NOT NULL REFERENCES orders(order_id),
    product_id    INTEGER NOT NULL REFERENCES products(product_id),
    quantity      INTEGER NOT NULL,
    unit_price    REAL NOT NULL,          -- USD, price at time of order
    PRIMARY KEY (order_id, product_id)
);
"""

CITIES = [("Lagos", "Nigeria", 0.24), ("Abuja", "Nigeria", 0.14), ("Port Harcourt", "Nigeria", 0.06),
          ("Accra", "Ghana", 0.14), ("Nairobi", "Kenya", 0.16), ("Kigali", "Rwanda", 0.06),
          ("Johannesburg", "South Africa", 0.12), ("Cairo", "Egypt", 0.08)]

PRODUCTS = [
    ("Aurora Wireless Earbuds", "Audio", 79.0, 12), ("Pulse Over-Ear Headphones", "Audio", 149.0, 24),
    ("Bass Mini Speaker", "Audio", 45.0, 12), ("Studio Soundbar", "Audio", 229.0, 24),
    ("Nova 6 Smartphone", "Phones", 399.0, 24), ("Nova 6 Pro Smartphone", "Phones", 649.0, 24),
    ("Lite A2 Smartphone", "Phones", 189.0, 12), ("Rugged X Phone Case", "Accessories", 25.0, 6),
    ("65W USB-C Charger", "Accessories", 35.0, 12), ("Braided USB-C Cable 2m", "Accessories", 12.0, 6),
    ("20,000mAh Power Bank", "Accessories", 49.0, 12), ("Wireless Charging Pad", "Accessories", 29.0, 12),
    ("Swift 14 Laptop", "Computers", 899.0, 24), ("Swift 16 Pro Laptop", "Computers", 1499.0, 24),
    ("Tab S10 Tablet", "Computers", 459.0, 24), ("Ergo Wireless Mouse", "Computers", 39.0, 12),
    ("Compact Mechanical Keyboard", "Computers", 89.0, 12), ("27\" 4K Monitor", "Computers", 349.0, 36),
    ("Fit Band 3", "Wearables", 59.0, 12), ("Pulse Smartwatch", "Wearables", 249.0, 24),
    ("Home Cam 2K", "Smart Home", 69.0, 12), ("Smart Plug (2-pack)", "Smart Home", 29.0, 12),
    ("Mesh Wi-Fi System", "Smart Home", 279.0, 24), ("Smart LED Bulb (4-pack)", "Smart Home", 39.0, 12),
]


def build_database(path: Path = DEFAULT_PATH, seed: int = 7) -> Path:
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)

    first = ["Ada", "Chidi", "Kemi", "Tunde", "Ngozi", "Kwame", "Ama", "Wanjiru", "Otieno", "Aline", "Thabo",
             "Lerato", "Omar", "Nour", "Ifeoma", "Musa", "Zainab", "Kofi", "Amina", "Sipho"]
    last = ["Okafor", "Adeyemi", "Mensah", "Kamau", "Uwase", "Ndlovu", "Hassan", "Bello", "Owusu", "Mutua",
            "Nkosi", "Eze", "Abdullahi", "Boateng", "Achieng", "Farouk"]
    customers = []
    for cid in range(1, 401):
        city, country, _ = rng.choices(CITIES, weights=[c[2] for c in CITIES])[0]
        signup = date(2024, 1, 1) + timedelta(days=rng.randint(0, 900))
        tier = rng.choices(["none", "silver", "gold"], weights=[0.65, 0.25, 0.10])[0]
        customers.append((cid, f"{rng.choice(first)} {rng.choice(last)}", city, country, signup.isoformat(), tier))
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?)", customers)
    con.executemany("INSERT INTO products VALUES (?,?,?,?,?)",
                    [(i, *p) for i, p in enumerate(PRODUCTS, start=1)])

    popularity = [rng.uniform(0.3, 3.0) for _ in PRODUCTS]
    order_id = 0
    start, end = date(2025, 1, 1), date(2026, 10, 31)
    span = (end - start).days
    for _ in range(3000):
        order_id += 1
        cust = rng.choice(customers)
        od = start + timedelta(days=int(span * rng.random() ** 0.8))  # growth: more recent orders
        if date.fromisoformat(od.isoformat()) < date.fromisoformat(cust[4]):
            od = date.fromisoformat(cust[4]) + timedelta(days=rng.randint(0, 30))
            od = min(od, end)
        status = rng.choices(["delivered", "returned", "cancelled", "shipped"], weights=[0.84, 0.07, 0.05, 0.04])[0]
        if od < date(2026, 10, 15) and status == "shipped":
            status = "delivered"
        method = rng.choices(["standard", "express"], weights=[0.75, 0.25])[0]
        n_items = rng.choices([1, 2, 3], weights=[0.6, 0.3, 0.1])[0]
        pids = rng.choices(range(1, len(PRODUCTS) + 1), weights=popularity, k=n_items)
        items, subtotal = {}, 0.0
        for pid in pids:
            items[pid] = items.get(pid, 0) + rng.choices([1, 2], weights=[0.85, 0.15])[0]
        for pid, qty in items.items():
            price = PRODUCTS[pid - 1][2]
            if od >= date(2026, 1, 1) and PRODUCTS[pid - 1][1] in {"Phones", "Computers"}:
                price = round(price * 1.05, 2)  # 2026 price rise on phones and computers
            subtotal += price * qty
            con.execute("INSERT INTO order_items VALUES (?,?,?,?)", (order_id, pid, qty, price))
        fee = 0.0 if (method == "standard" and subtotal >= 50) else (4.99 if method == "standard" else 14.99)
        con.execute("INSERT INTO orders VALUES (?,?,?,?,?,?)",
                    (order_id, cust[0], od.isoformat(), status, method, fee))
    con.commit()
    con.close()
    return path


if __name__ == "__main__":
    out = build_database(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH)
    print(f"Wrote {out}")
