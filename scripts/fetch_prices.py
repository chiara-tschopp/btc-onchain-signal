"""
Fetch real BTC-USD daily closes from the Coinbase Exchange public API
(no API key required, max 300 candles per request) into
data/btc_usd_coinbase_close.csv.
"""

import csv
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
START = date(2022, 12, 1)
CHUNK_DAYS = 300

data_dir = Path(__file__).resolve().parents[1] / "data"   # repo root, where src/ reads from
data_dir.mkdir(exist_ok=True)

rows: dict[int, float] = {}
start = START
today = datetime.now(timezone.utc).date()
while start <= today:
    end = min(start + timedelta(days=CHUNK_DAYS - 1), today)
    url = (f"{BASE}?granularity=86400&start={start}T00:00:00Z&end={end}T00:00:00Z")
    req = Request(url, headers={"User-Agent": "btc-onchain-signal/1.0"})
    candles = json.loads(urlopen(req, timeout=30).read())
    for t, low, high, open_, close, vol in candles:  # Coinbase order
        rows[int(t)] = float(close)
    print(f"{start} -> {end}: {len(candles)} candles")
    start = end + timedelta(days=1)

out = data_dir / "btc_usd_coinbase_close.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["timestamp", "close"])
    for t in sorted(rows):
        w.writerow([datetime.fromtimestamp(t, tz=timezone.utc).isoformat(), rows[t]])
print(f"saved {len(rows)} rows -> {out}")
