"""Download Binance USDT-M futures OHLCV and open interest history.

Example:
    python binance_data_downloader.py --symbols BTCUSDT,ETHUSDT --interval 1h --days 30 --output data/binance_1h_oi_bars.csv
"""

import argparse
import csv
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from proxy_utils import ensure_local_proxy_env

BASE_URL = "https://fapi.binance.com"
KLINES_ENDPOINT = "/fapi/v1/klines"
OPEN_INTEREST_ENDPOINT = "/futures/data/openInterestHist"

INTERVAL_MS = {
    "1m": 60_000,
    "3m": 3 * 60_000,
    "5m": 5 * 60_000,
    "15m": 15 * 60_000,
    "30m": 30 * 60_000,
    "1h": 60 * 60_000,
    "2h": 2 * 60 * 60_000,
    "4h": 4 * 60 * 60_000,
    "6h": 6 * 60 * 60_000,
    "12h": 12 * 60 * 60_000,
    "1d": 24 * 60 * 60_000,
}


def normalize_symbol(symbol: str) -> str:
    """Convert BTC/USDT:USDT or BTCUSDT into Binance REST symbol BTCUSDT."""
    cleaned = symbol.strip().upper()
    if "/" in cleaned:
        cleaned = cleaned.split(":", 1)[0].replace("/", "")
    return cleaned


def display_symbol(symbol: str) -> str:
    """Convert BTCUSDT to the project symbol style BTC/USDT:USDT."""
    rest_symbol = normalize_symbol(symbol)
    if rest_symbol.endswith("USDT"):
        base = rest_symbol[:-4]
        return f"{base}/USDT:USDT"
    return rest_symbol


def request_json(endpoint: str, params: Dict[str, Any], timeout: float = 20.0) -> Any:
    """GET JSON from Binance."""
    ensure_local_proxy_env(enable_auto=True)
    query = urlencode(params)
    url = f"{BASE_URL}{endpoint}?{query}"
    request = Request(url, headers={"User-Agent": "quant-crypto-strategy-lab/1.0"})
    with urlopen(request, timeout=timeout) as response:
        payload = response.read().decode("utf-8")
    return json.loads(payload)


def parse_datetime(value: Optional[str]) -> Optional[int]:
    """Parse an ISO-like datetime into milliseconds since epoch."""
    if not value:
        return None
    text = value.strip()
    if text.isdigit():
        return int(text)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def default_start_ms(days: int) -> int:
    dt = datetime.now(timezone.utc) - timedelta(days=days)
    return int(dt.timestamp() * 1000)


def fetch_klines(
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    sleep_seconds: float = 0.15,
) -> List[Dict[str, Any]]:
    """Fetch paginated futures klines."""
    if interval not in INTERVAL_MS:
        raise ValueError(f"Unsupported interval: {interval}. Supported: {sorted(INTERVAL_MS)}")

    rest_symbol = normalize_symbol(symbol)
    rows: List[Dict[str, Any]] = []
    cursor = start_ms
    step_ms = INTERVAL_MS[interval]

    while cursor < end_ms:
        data = request_json(
            KLINES_ENDPOINT,
            {
                "symbol": rest_symbol,
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 1500,
            },
        )
        if not data:
            break

        for item in data:
            open_time = int(item[0])
            if open_time >= end_ms:
                continue
            rows.append({
                "symbol": display_symbol(rest_symbol),
                "timestamp": open_time,
                "datetime": datetime.fromtimestamp(open_time / 1000, tz=timezone.utc).isoformat(),
                "open": float(item[1]),
                "high": float(item[2]),
                "low": float(item[3]),
                "close": float(item[4]),
                "volume": float(item[5]),
            })

        last_open = int(data[-1][0])
        next_cursor = last_open + step_ms
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        time.sleep(sleep_seconds)

    return rows


def fetch_open_interest_history(
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    sleep_seconds: float = 0.15,
) -> List[Dict[str, Any]]:
    """Fetch paginated open interest history."""
    if interval not in INTERVAL_MS:
        raise ValueError(f"Unsupported interval: {interval}. Supported: {sorted(INTERVAL_MS)}")

    rest_symbol = normalize_symbol(symbol)
    rows: List[Dict[str, Any]] = []
    cursor = start_ms
    step_ms = INTERVAL_MS[interval]

    while cursor < end_ms:
        data = request_json(
            OPEN_INTEREST_ENDPOINT,
            {
                "symbol": rest_symbol,
                "period": interval,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 500,
            },
        )
        if not data:
            break

        for item in data:
            timestamp = int(item["timestamp"])
            if timestamp >= end_ms:
                continue
            rows.append({
                "timestamp": timestamp,
                "open_interest": float(item.get("sumOpenInterest", 0.0)),
                "open_interest_value": float(item.get("sumOpenInterestValue", 0.0)),
            })

        last_timestamp = int(data[-1]["timestamp"])
        next_cursor = last_timestamp + step_ms
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        time.sleep(sleep_seconds)

    return rows


def merge_klines_and_open_interest(
    klines: List[Dict[str, Any]],
    oi_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge OI columns into klines by timestamp."""
    oi_by_timestamp = {row["timestamp"]: row for row in oi_rows}
    merged = []
    last_oi: Optional[Dict[str, Any]] = None

    for row in sorted(klines, key=lambda item: item["timestamp"]):
        oi = oi_by_timestamp.get(row["timestamp"])
        if oi is not None:
            last_oi = oi

        output = dict(row)
        if last_oi is not None:
            output["open_interest"] = last_oi["open_interest"]
            output["open_interest_value"] = last_oi["open_interest_value"]
        else:
            output["open_interest"] = ""
            output["open_interest_value"] = ""
        merged.append(output)

    return merged


def write_csv(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    """Write merged bars to CSV."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "symbol",
        "datetime",
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "open_interest",
        "open_interest_value",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def download_symbols(
    symbols: List[str],
    interval: str,
    start_ms: int,
    end_ms: int,
    output: str,
) -> List[Dict[str, Any]]:
    """Download and merge all requested symbols."""
    all_rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    for raw_symbol in symbols:
        symbol = normalize_symbol(raw_symbol)
        try:
            print(f"\n[{symbol}] Downloading {interval} klines...")
            klines = fetch_klines(symbol, interval, start_ms, end_ms)
            print(f"[{symbol}] Klines: {len(klines)}")

            print(f"[{symbol}] Downloading open interest history...")
            oi_rows = fetch_open_interest_history(symbol, interval, start_ms, end_ms)
            print(f"[{symbol}] OI rows: {len(oi_rows)}")

            merged = merge_klines_and_open_interest(klines, oi_rows)
            all_rows.extend(merged)
            print(f"[{symbol}] Merged rows: {len(merged)}")
        except Exception as exc:
            failures.append({"symbol": symbol, "error": str(exc)})
            print(f"[{symbol}] FAILED: {exc}")

    all_rows.sort(key=lambda row: (row["symbol"], row["timestamp"]))
    write_csv(output, all_rows)
    print(f"\nSaved: {output}")
    print(f"Total rows: {len(all_rows)}")
    if failures:
        print("Failed symbols:")
        for item in failures:
            print(f"  {item['symbol']}: {item['error']}")
    return all_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Binance futures OHLCV + open interest CSV")
    parser.add_argument("--symbols", required=True, help="Comma-separated symbols, e.g. BTCUSDT,ETHUSDT")
    parser.add_argument("--interval", choices=sorted(INTERVAL_MS.keys()), default="1h", help="Kline/OI interval")
    parser.add_argument("--days", type=int, default=30, help="Lookback days when --start is omitted")
    parser.add_argument("--start", type=str, default=None, help="UTC ISO datetime or millisecond timestamp")
    parser.add_argument("--end", type=str, default=None, help="UTC ISO datetime or millisecond timestamp")
    parser.add_argument("--output", default="data/binance_oi_bars.csv", help="Output CSV path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    symbols = [item.strip() for item in args.symbols.split(",") if item.strip()]
    if not symbols:
        raise ValueError("At least one symbol is required.")

    end_ms = parse_datetime(args.end) or int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = parse_datetime(args.start) or default_start_ms(args.days)
    if start_ms >= end_ms:
        raise ValueError("--start must be earlier than --end")

    print("Binance USDT-M futures downloader")
    print(f"Symbols:  {', '.join(normalize_symbol(s) for s in symbols)}")
    print(f"Interval: {args.interval}")
    print(f"Start:    {datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc).isoformat()}")
    print(f"End:      {datetime.fromtimestamp(end_ms / 1000, tz=timezone.utc).isoformat()}")
    print(f"Output:   {args.output}")

    download_symbols(symbols, args.interval, start_ms, end_ms, args.output)


if __name__ == "__main__":
    main()
