"""Local append-only repository for Binance futures OI bars.

Binance's public open-interest history is limited, so the practical way to
build a longer research dataset is to repeatedly download recent 1h OI bars
and merge them into a local deduplicated CSV.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import polars as pl

from binance_data_downloader import default_start_ms, download_symbols, parse_datetime


DEFAULT_WATCHLIST_SYMBOLS = (
    "INJUSDT,OPUSDT,SOLUSDT,LINKUSDT,ETHUSDT,DOTUSDT,APTUSDT,HYPEUSDT,WIFUSDT,IPUSDT"
)


def _read_csv(path: str) -> Optional[pl.DataFrame]:
    source = Path(path)
    if not source.exists():
        return None
    df = pl.read_csv(source, try_parse_dates=True, infer_schema_length=10000)
    if "datetime" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"datetime": "timestamp"})
    return df


def _normalize_df(df: pl.DataFrame) -> pl.DataFrame:
    if "symbol" not in df.columns:
        df = df.with_columns(pl.lit("DEFAULT").alias("symbol"))
    required = [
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
    for col in required:
        if col not in df.columns:
            df = df.with_columns(pl.lit("").alias(col))
    return df.select(required)


def merge_oi_csvs(existing_path: str, incoming_path: str, output_path: str) -> Dict[str, object]:
    """Merge existing and incoming OI CSVs by symbol+timestamp."""
    frames = []
    existing = _read_csv(existing_path)
    incoming = _read_csv(incoming_path)
    if existing is not None:
        frames.append(_normalize_df(existing))
    if incoming is not None:
        frames.append(_normalize_df(incoming))
    if not frames:
        raise FileNotFoundError("No existing or incoming CSV was found.")

    merged = (
        pl.concat(frames, how="vertical_relaxed")
        .unique(subset=["symbol", "timestamp"], keep="last")
        .sort(["symbol", "timestamp"])
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.write_csv(output)

    summary = (
        merged.group_by("symbol")
        .agg([
            pl.col("timestamp").min().alias("min_ts"),
            pl.col("timestamp").max().alias("max_ts"),
            pl.len().alias("rows"),
        ])
        .sort("symbol")
    )
    return {
        "output": str(output),
        "rows": merged.height,
        "symbols": merged["symbol"].n_unique(),
        "summary": summary.to_dicts(),
    }


def download_recent_to_repository(
    symbols: List[str],
    interval: str,
    days: int,
    history_path: str,
    latest_path: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> Dict[str, object]:
    """Download recent bars and merge them into the local history repository."""
    end_ms = parse_datetime(end) or int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = parse_datetime(start) or default_start_ms(days)
    rows = download_symbols(
        symbols=symbols,
        interval=interval,
        start_ms=start_ms,
        end_ms=end_ms,
        output=latest_path,
    )
    merge = merge_oi_csvs(
        existing_path=history_path,
        incoming_path=latest_path,
        output_path=history_path,
    )
    merge["downloaded_rows"] = len(rows)
    merge["latest_path"] = latest_path
    merge["interval"] = interval
    merge["days"] = days
    return merge


def parse_symbols(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Maintain a local OI CSV repository")
    parser.add_argument("--history", default="data/binance_1h_oi_repository.csv", help="Long-term merged CSV path")
    parser.add_argument("--latest", default="data/binance_1h_oi_latest.csv", help="Temporary latest download CSV path")
    parser.add_argument("--incoming", default=None, help="Merge this CSV instead of downloading")
    parser.add_argument("--symbols", default=DEFAULT_WATCHLIST_SYMBOLS, help="Comma-separated Binance symbols")
    parser.add_argument("--interval", default="1h", help="Download interval")
    parser.add_argument("--days", type=int, default=2, help="Recent lookback days to download each run")
    parser.add_argument("--start", default=None, help="Optional UTC ISO or millisecond start")
    parser.add_argument("--end", default=None, help="Optional UTC ISO or millisecond end")
    args = parser.parse_args()

    if args.incoming:
        result = merge_oi_csvs(args.history, args.incoming, args.history)
    else:
        result = download_recent_to_repository(
            symbols=parse_symbols(args.symbols),
            interval=args.interval,
            days=args.days,
            history_path=args.history,
            latest_path=args.latest,
            start=args.start,
            end=args.end,
        )

    print("\nOI DATA REPOSITORY")
    print("=" * 70)
    print(f"History:         {result['output']}")
    print(f"Rows:            {result['rows']}")
    print(f"Symbols:         {result['symbols']}")
    if "downloaded_rows" in result:
        print(f"Downloaded rows: {result['downloaded_rows']}")
        print(f"Latest file:     {result['latest_path']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
