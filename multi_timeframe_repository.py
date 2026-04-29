"""Build and maintain a multi-timeframe Binance futures repository."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from binance_universe import fetch_top_usdt_perpetuals
from oi_data_repository import download_recent_to_repository, parse_symbols


DEFAULT_INTERVAL_DAYS = {
    "1h": 30,
    "15m": 10,
    "5m": 5,
}


def _parse_days_map(value: Optional[str]) -> Dict[str, int]:
    result = dict(DEFAULT_INTERVAL_DAYS)
    if not value:
        return result
    for chunk in value.split(","):
        text = chunk.strip()
        if not text or ":" not in text:
            continue
        key, raw = text.split(":", 1)
        result[key.strip()] = int(raw.strip())
    return result


def _default_history_path(output_dir: str, interval: str, top_n: int) -> str:
    return str(Path(output_dir) / f"binance_{interval}_top{top_n}_repository.csv")


def _default_latest_path(output_dir: str, interval: str, top_n: int) -> str:
    return str(Path(output_dir) / f"binance_{interval}_top{top_n}_latest.csv")


def build_multi_timeframe_repository(
    intervals: List[str],
    top_n: int = 50,
    symbols: Optional[List[str]] = None,
    output_dir: str = "data/repository",
    days_map: Optional[Dict[str, int]] = None,
    universe_output: Optional[str] = None,
) -> Dict[str, object]:
    """Build multiple timeframe repositories for the live Binance top universe."""
    target_symbols = symbols
    universe_report = None
    if not target_symbols:
        universe_report = fetch_top_usdt_perpetuals(limit=top_n, output_path=universe_output)
        target_symbols = universe_report["symbols"]

    resolved_days = dict(DEFAULT_INTERVAL_DAYS)
    resolved_days.update(days_map or {})

    repositories: Dict[str, Dict[str, object]] = {}
    for interval in intervals:
        history_path = _default_history_path(output_dir, interval, top_n)
        latest_path = _default_latest_path(output_dir, interval, top_n)
        repositories[interval] = download_recent_to_repository(
            symbols=target_symbols,
            interval=interval,
            days=int(resolved_days.get(interval, DEFAULT_INTERVAL_DAYS.get(interval, 5))),
            history_path=history_path,
            latest_path=latest_path,
        )
        repositories[interval]["history_path"] = history_path

    manifest = {
        "generated_at": datetime.now().isoformat(),
        "top_n": top_n,
        "symbols": target_symbols,
        "intervals": intervals,
        "days_map": resolved_days,
        "universe_report": universe_report,
        "repositories": repositories,
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest_path = Path(output_dir) / f"multi_timeframe_manifest_{stamp}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a Binance multi-timeframe repository")
    parser.add_argument("--intervals", default="1h,15m,5m")
    parser.add_argument("--top", type=int, default=50)
    parser.add_argument("--symbols", default=None, help="Optional comma-separated explicit symbol list")
    parser.add_argument("--output-dir", default="data/repository")
    parser.add_argument("--days-map", default=None, help="Override days per interval, e.g. 1h:30,15m:10,5m:5")
    parser.add_argument("--universe-output", default=None)
    args = parser.parse_args()

    manifest = build_multi_timeframe_repository(
        intervals=[item.strip() for item in args.intervals.split(",") if item.strip()],
        top_n=args.top,
        symbols=parse_symbols(args.symbols) if args.symbols else None,
        output_dir=args.output_dir,
        days_map=_parse_days_map(args.days_map),
        universe_output=args.universe_output,
    )
    print("\nMULTI-TIMEFRAME REPOSITORY")
    print("=" * 70)
    print(f"Manifest:  {manifest['manifest_path']}")
    print(f"Symbols:   {len(manifest['symbols'])}")
    for interval, summary in manifest["repositories"].items():
        print(
            f"{interval:<4} rows={summary['rows']:<8} "
            f"symbols={summary['symbols']:<4} "
            f"history={summary['history_path']}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
