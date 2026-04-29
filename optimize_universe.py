"""Batch walk-forward optimization for a larger OI symbol universe."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import polars as pl

from optimizer import (
    _directionalize_participation_params,
    export_walk_forward_report,
    generate_watchlist_from_report,
    recommended_oi_participation_params,
    run_walk_forward_for_symbol,
)


DEFAULT_EXIT_GRID = [
    (tp, partial_r, partial_frac, be, be_offset, hold, fade)
    for tp in [1.0, 1.5, 2.0, 2.5]
    for partial_r in [0.8, 1.0, 1.2]
    for partial_frac in [0.4, 0.5]
    for be in [0.8, 1.0]
    for be_offset in [0.0, 0.1]
    for hold in [8, 12, 18, 24]
    for fade in [False, True]
]

QUICK_EXIT_GRID = [
    (tp, partial_r, partial_frac, be, be_offset, hold, fade)
    for tp in [1.5, 2.0]
    for partial_r in [0.8, 1.0]
    for partial_frac in [0.5]
    for be in [0.8, 1.0]
    for be_offset in [0.0]
    for hold in [12, 24]
    for fade in [False, True]
]


def _available_symbols(csv_path: str) -> List[str]:
    df = pl.read_csv(csv_path, infer_schema_length=10000)
    if "symbol" not in df.columns:
        return ["DEFAULT"]
    return sorted(str(symbol) for symbol in df["symbol"].unique().to_list())


def _load_base_params(watchlist_path: Optional[str]) -> Dict[str, Dict[str, object]]:
    if not watchlist_path:
        return {}
    payload = json.loads(Path(watchlist_path).read_text(encoding="utf-8"))
    return {
        row["symbol"]: row.get("recommended_params", {})
        for row in payload.get("candidates", [])
    }


def _build_exit_combos(
    symbol: str,
    base_params: Dict[str, object],
    grid_mode: str = "standard",
    direction: str = "long",
) -> List[Dict[str, object]]:
    base = dict(base_params or recommended_oi_participation_params(symbol))
    base = _directionalize_participation_params(base, direction.upper())
    combos = []
    grid = QUICK_EXIT_GRID if grid_mode == "quick" else DEFAULT_EXIT_GRID
    for take_profit_r, partial_take_profit_r, partial_take_profit_fraction, break_even_r, break_even_offset_r, max_holding_bars, enable_oi_fade_exit in grid:
        params = dict(base)
        params.update({
            "enable_take_profit": True,
            "take_profit_r": take_profit_r,
            "enable_break_even_stop": True,
            "break_even_r": break_even_r,
            "break_even_offset_r": break_even_offset_r,
            "partial_take_profit_r": partial_take_profit_r,
            "partial_take_profit_fraction": partial_take_profit_fraction,
            "max_holding_bars": max_holding_bars,
            "enable_oi_fade_exit": enable_oi_fade_exit,
            "oi_fade_lookback": 3,
        })
        combos.append(params)
    return combos


def optimize_universe(
    csv_path: str,
    symbols: Optional[List[str]],
    watchlist_path: Optional[str],
    train_size: int,
    test_size: int,
    step_size: int,
    min_trades: int,
    report_dir: str,
    capital: float = 10000.0,
    grid_mode: str = "standard",
    direction: str = "long",
) -> Dict[str, object]:
    available = _available_symbols(csv_path)
    selected = symbols or available
    base_by_symbol = _load_base_params(watchlist_path)

    summaries = []
    for symbol in selected:
        if symbol not in available:
            print(f"skip missing symbol: {symbol}")
            continue
        combos = _build_exit_combos(
            symbol,
            base_by_symbol.get(symbol, {}),
            grid_mode=grid_mode,
            direction=direction,
        )
        print(f"\nOptimizing {symbol}: {len(combos)} combos")
        summary = run_walk_forward_for_symbol(
            csv_path=csv_path,
            symbol=symbol,
            initial_capital=capital,
            param_combinations=combos,
            train_size=train_size,
            test_size=test_size,
            step_size=step_size,
            min_train_trades=min_trades,
        )
        if summary is not None:
            summaries.append(summary)

    summaries.sort(key=lambda row: row.stability_score, reverse=True)
    paths = export_walk_forward_report(summaries, report_dir=report_dir) if summaries else {}
    return {"summaries": summaries, "report_paths": paths}


def parse_symbols(value: Optional[str]) -> Optional[List[str]]:
    if not value or value.upper() == "ALL":
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize a larger OI symbol universe")
    parser.add_argument("--csv", default="data/binance_1h_oi_repository.csv", help="OI repository CSV")
    parser.add_argument("--symbols", default="ALL", help="Comma-separated project symbols or ALL")
    parser.add_argument("--base-watchlist", default=None, help="Optional watchlist to seed per-symbol entry params")
    parser.add_argument("--train-size", type=int, default=300)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--step-size", type=int, default=200)
    parser.add_argument("--min-trades", type=int, default=1)
    parser.add_argument("--capital", type=float, default=10000.0)
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--grid-mode", choices=["quick", "standard"], default="standard")
    parser.add_argument("--direction", choices=["long", "short"], default="long")
    parser.add_argument("--make-watchlist", action="store_true", help="Create strict watchlist after optimization")
    parser.add_argument("--ai-batch-report", default=None, help="Optional AI batch JSON to blend into watchlist ranking")
    parser.add_argument("--ai-weight", type=float, default=0.35, help="Blend weight for AI score in watchlist ranking")
    parser.add_argument("--min-ai-prob", type=float, default=0.0, help="Minimum AI p_up required for watchlist admission")
    parser.add_argument("--max-ai-risk", type=float, default=1.0, help="Maximum AI risk score allowed for watchlist admission")
    parser.add_argument("--ai-side-mode", choices=["long", "short", "auto"], default="long", help="Use AI to build long, short, or auto-direction watchlist")
    args = parser.parse_args()

    result = optimize_universe(
        csv_path=args.csv,
        symbols=parse_symbols(args.symbols),
        watchlist_path=args.base_watchlist,
        train_size=args.train_size,
        test_size=args.test_size,
        step_size=args.step_size,
        min_trades=args.min_trades,
        report_dir=args.report_dir,
        capital=args.capital,
        grid_mode=args.grid_mode,
        direction=args.direction,
    )

    print("\nUNIVERSE OPTIMIZATION")
    print("=" * 70)
    for summary in result["summaries"]:
        print(
            f"{summary.symbol:<18} score={summary.stability_score:>7.4f} "
            f"oos={summary.compounded_oos_return*100:>7.2f}% "
            f"pos={summary.positive_window_rate*100:>5.1f}% "
            f"dd={summary.worst_oos_drawdown*100:>7.2f}% "
            f"trades={summary.total_oos_trades}"
        )
    print(f"Reports: {result['report_paths']}")

    if args.make_watchlist and result["report_paths"].get("json"):
        watchlist = generate_watchlist_from_report(
            result["report_paths"]["json"],
            min_positive_rate=1.0,
            min_compounded_return=0.05,
            min_trades=8,
            max_worst_drawdown=0.05,
            ai_batch_report_path=args.ai_batch_report,
            ai_weight=args.ai_weight,
            min_ai_prob=args.min_ai_prob,
            max_ai_risk=args.max_ai_risk,
            ai_side_mode=args.ai_side_mode,
        )
        print(f"Watchlist candidates: {len(watchlist['candidates'])}")
    print("=" * 70)


if __name__ == "__main__":
    main()
