"""Assess whether optimized symbol strategies need re-optimization.

This module is intentionally deterministic. It does not place orders and it
does not ask an LLM to make trading decisions. It reads watchlist history and
signal tracking history, then flags symbols whose recent evidence is weak.
"""

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


def _read_csv(path: str) -> List[Dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    with source.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _latest_watchlist_symbols(watchlist_path: Optional[str]) -> List[str]:
    if not watchlist_path:
        paths = sorted(Path("reports").glob("watchlist_*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
        if not paths:
            return []
        watchlist_path = str(paths[0])
    payload = json.loads(Path(watchlist_path).read_text(encoding="utf-8"))
    return [str(row.get("symbol")) for row in payload.get("candidates", [])]


def assess_strategy_health(
    watchlist_path: Optional[str] = None,
    watchlist_history_path: str = "reports/watchlist_history.csv",
    tracking_history_path: str = "reports/signal_tracking_history.csv",
    min_recent_signal_return: float = 0.0,
    min_watchlist_appearances: int = 1,
) -> Dict[str, Any]:
    """Return a health report and symbols that should be re-optimized."""
    current_symbols = _latest_watchlist_symbols(watchlist_path)
    watchlist_rows = _read_csv(watchlist_history_path)
    tracking_rows = _read_csv(tracking_history_path)

    watch_counts: Dict[str, int] = defaultdict(int)
    latest_score: Dict[str, float] = {}
    for row in watchlist_rows:
        symbol = str(row.get("symbol", ""))
        if not symbol:
            continue
        watch_counts[symbol] += 1
        latest_score[symbol] = _safe_float(row.get("stability_score"))

    tracking_by_symbol: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in tracking_rows:
        symbol = str(row.get("symbol", ""))
        if symbol:
            tracking_by_symbol[symbol].append(row)

    rows = []
    reoptimize_symbols = []
    for symbol in current_symbols:
        recent = tracking_by_symbol.get(symbol, [])[-10:]
        returns = []
        for row in recent:
            value = row.get("return_6b") or row.get("return_3b") or row.get("return_1b")
            if value not in ("", None):
                returns.append(_safe_float(value))
        avg_recent_return = sum(returns) / len(returns) if returns else None

        reasons = []
        if watch_counts.get(symbol, 0) < min_watchlist_appearances:
            reasons.append("low_watchlist_persistence")
        if avg_recent_return is not None and avg_recent_return < min_recent_signal_return:
            reasons.append("weak_recent_signal_return")
        if not recent:
            reasons.append("no_tracked_live_signals_yet")

        action = "REOPTIMIZE" if reasons and reasons != ["no_tracked_live_signals_yet"] else "MONITOR"
        if action == "REOPTIMIZE":
            reoptimize_symbols.append(symbol)

        rows.append({
            "symbol": symbol,
            "action": action,
            "reasons": ",".join(reasons),
            "watchlist_appearances": watch_counts.get(symbol, 0),
            "latest_score": latest_score.get(symbol, 0.0),
            "tracked_signals": len(recent),
            "avg_recent_return": "" if avg_recent_return is None else avg_recent_return,
        })

    return {
        "generated_at": datetime.now().isoformat(),
        "watchlist_path": watchlist_path,
        "symbols_checked": len(rows),
        "reoptimize_symbols": reoptimize_symbols,
        "rows": rows,
    }


def export_health_report(report: Dict[str, Any], output_dir: str = "reports") -> Dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output / f"strategy_health_{stamp}.json"
    csv_path = output / f"strategy_health_{stamp}.csv"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    fieldnames = sorted({key for row in report.get("rows", []) for key in row.keys()})
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        if fieldnames:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(report.get("rows", []))
    return {"json": str(json_path), "csv": str(csv_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Assess optimized strategy health and re-optimization needs")
    parser.add_argument("--watchlist", default=None, help="Watchlist JSON path. Defaults to latest reports/watchlist_*.json")
    parser.add_argument("--min-recent-signal-return", type=float, default=0.0, help="Minimum recent tracked signal return")
    parser.add_argument("--min-watchlist-appearances", type=int, default=1, help="Minimum history appearances before trusting a symbol")
    parser.add_argument("--output-dir", default="reports", help="Directory for health reports")
    args = parser.parse_args()

    report = assess_strategy_health(
        watchlist_path=args.watchlist,
        min_recent_signal_return=args.min_recent_signal_return,
        min_watchlist_appearances=args.min_watchlist_appearances,
    )
    paths = export_health_report(report, output_dir=args.output_dir)

    print("\nSTRATEGY HEALTH")
    print("=" * 70)
    print(f"Symbols checked:     {report['symbols_checked']}")
    print(f"Re-optimize symbols: {', '.join(report['reoptimize_symbols']) or 'None'}")
    print(f"CSV:                 {paths['csv']}")
    print(f"JSON:                {paths['json']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
