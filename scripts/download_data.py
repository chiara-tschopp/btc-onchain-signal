"""Download the required datasets from ErcinDedeoglu/crypto-market-data into ./data."""

from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://raw.githubusercontent.com/ErcinDedeoglu/crypto-market-data/main/data/daily"
FILES = [
    "btc_exchange_netflow",
    "stablecoin_exchange_netflow",
    "btc_funding_rates",
    "btc_open_interest",
    "btc_taker_buy_sell_ratio",
    "btc_coinbase_premium_index",
    "btc_mvrv_ratio",
    "btc_exchange_reserve",       # implied price numerator/denominator
    "btc_exchange_reserve_usd",
]

data_dir = Path(__file__).resolve().parents[1] / "data"   # repo root, where src/ reads from
data_dir.mkdir(exist_ok=True)

for name in FILES:
    dest = data_dir / f"{name}.json"
    print(f"downloading {name}.json")
    urlretrieve(f"{BASE}/{name}.json", dest)

print(f"done -> {data_dir}")
