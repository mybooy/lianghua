"""Filter a live Binance top-liquidity universe into a steadier research pool."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import polars as pl


ASCII_USDT_PATTERN = re.compile(r"^[A-Z0-9]+USDT$")


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value in ("", None):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _repo_row_counts(csv_path: Optional[str]) -> Dict[str, int]:
    if not csv_path:
        return {}
    path = Path(csv_path)
    if not path.exists():
        return {}
    df = pl.read_csv(path, infer_schema_length=10000)
    if "symbol" not in df.columns:
        return {}
    rows = df.group_by("symbol").agg(pl.len().alias("rows")).to_dicts()
    return {str(row["symbol"]).replace("/USDT:USDT", "USDT").replace("/", ""): int(row["rows"]) for row in rows}


def filter_universe(
    universe_report_path: str,
    output_path: Optional[str] = None,
    repository_csv: Optional[str] = None,
    min_quote_volume: float = 75_000_000.0,
    min_trade_count: int = 200_000,
    min_repo_rows: int = 500,
    min_listing_days: float = 0.0,
    top_n: int = 30,
    ascii_only: bool = True,
) -> Dict[str, Any]:
    payload = json.loads(Path(universe_report_path).read_text(encoding="utf-8"))
    repo_counts = _repo_row_counts(repository_csv)
    selected: List[Dict[str, Any]] = []

    for row in payload.get("rows", []):
        symbol = str(row.get("symbol") or "")
        if ascii_only and not ASCII_USDT_PATTERN.match(symbol):
            continue
        quote_volume = _safe_float(row.get("quote_volume"))
        trade_count = _safe_int(row.get("trade_count"))
        listing_days = _safe_float(row.get("listing_days"), -1.0)
        repo_rows = int(repo_counts.get(symbol, 0))
        if quote_volume < min_quote_volume:
            continue
        if trade_count < min_trade_count:
            continue
        if min_listing_days > 0:
            if listing_days < 0 or listing_days < min_listing_days:
                continue
        if repository_csv and repo_rows < min_repo_rows:
            continue
        enriched = dict(row)
        enriched["repository_rows"] = repo_rows
        selected.append(enriched)

    selected = selected[:top_n]
    for idx, row in enumerate(selected, start=1):
        row["filtered_rank"] = idx

    result = {
        "generated_at": datetime.now().isoformat(),
        "source_report": universe_report_path,
        "repository_csv": repository_csv,
        "filters": {
            "min_quote_volume": min_quote_volume,
            "min_trade_count": min_trade_count,
            "min_repo_rows": min_repo_rows,
            "min_listing_days": min_listing_days,
            "top_n": top_n,
            "ascii_only": ascii_only,
        },
        "symbols": [row["symbol"] for row in selected],
        "display_symbols": [row["display_symbol"] for row in selected],
        "rows": selected,
    }

    if output_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = str(Path("reports") / f"binance_filtered_universe_{stamp}.json")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    result["output_path"] = str(output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter a live Binance top universe into a research pool")
    parser.add_argument("--universe-report", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--repository-csv", default=None)
    parser.add_argument("--min-quote-volume", type=float, default=75_000_000.0)
    parser.add_argument("--min-trade-count", type=int, default=200_000)
    parser.add_argument("--min-repo-rows", type=int, default=500)
    parser.add_argument("--min-listing-days", type=float, default=0.0)
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--allow-nonascii", action="store_true")
    args = parser.parse_args()

    result = filter_universe(
        universe_report_path=args.universe_report,
        output_path=args.output,
        repository_csv=args.repository_csv,
        min_quote_volume=args.min_quote_volume,
        min_trade_count=args.min_trade_count,
        min_repo_rows=args.min_repo_rows,
        min_listing_days=args.min_listing_days,
        top_n=args.top,
        ascii_only=not args.allow_nonascii,
    )
    print("\nFILTERED UNIVERSE")
    print("=" * 70)
    print(f"Report:  {result['output_path']}")
    print(f"Symbols: {len(result['symbols'])}")
    for row in result["rows"][: min(10, len(result["rows"]))]:
        print(
            f"{row['filtered_rank']:02d}. {row['symbol']:<16} "
            f"quoteVolume={row['quote_volume']:.2f} "
            f"listing_days={row.get('listing_days')} "
            f"trades={row['trade_count']} repo_rows={row['repository_rows']}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
