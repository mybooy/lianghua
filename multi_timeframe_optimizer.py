"""Walk-forward optimizer for the 15m main signal + 5m execution strategy."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import polars as pl

from multi_timeframe_features import build_unified_multitimeframe_features
from multi_timeframe_strategy import MultiTimeframeStrategyConfig, score_multitimeframe_frame
from optimizer import WalkForwardSymbolSummary, WalkForwardWindowResult


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _symbol_aliases(symbol: str) -> List[str]:
    value = str(symbol).strip().upper()
    if not value:
        return []
    aliases = {value}
    if "/" in value:
        base, rest = value.split("/", 1)
        quote = rest.split(":", 1)[0]
        if base and quote:
            aliases.add(f"{base}{quote}")
    elif value.endswith("USDT") and len(value) > 4:
        aliases.add(f"{value[:-4]}/USDT:USDT")
    return sorted(aliases)


def _resolve_requested_symbols(frame: pl.DataFrame, symbols: Optional[Sequence[str]]) -> List[str]:
    available = {str(item).strip().upper(): str(item) for item in frame["symbol"].unique().to_list()}
    if not symbols:
        return sorted(available.values())

    resolved: List[str] = []
    seen = set()
    for symbol in symbols:
        match = None
        for alias in _symbol_aliases(str(symbol)):
            if alias in available:
                match = available[alias]
                break
        if match and match not in seen:
            resolved.append(match)
            seen.add(match)
    return resolved


def generate_multitimeframe_config_grid(mode: str = "quick") -> List[MultiTimeframeStrategyConfig]:
    if mode == "quick":
        grids = {
            "h1_trend_threshold": [0.0015, 0.0025],
            "m15_volume_ratio_threshold": [1.1, 1.2],
            "m15_breakout_ret_threshold": [0.001, 0.0015],
            "m5_execution_volume_threshold": [1.0, 1.05],
            "m5_execution_ret_threshold": [0.0003, 0.0005],
            "long_score_threshold": [3.0, 3.5],
            "short_score_threshold": [3.0, 3.5],
            "require_oi_confirmation": [False, True],
        }
    else:
        grids = {
            "h1_trend_threshold": [0.001, 0.0015, 0.0025],
            "m15_volume_ratio_threshold": [1.05, 1.1, 1.2, 1.4],
            "m15_breakout_ret_threshold": [0.0008, 0.001, 0.0015, 0.002],
            "m5_execution_volume_threshold": [1.0, 1.05, 1.1],
            "m5_execution_ret_threshold": [0.0002, 0.0003, 0.0005, 0.0008],
            "long_score_threshold": [2.5, 3.0, 3.5],
            "short_score_threshold": [2.5, 3.0, 3.5],
            "require_oi_confirmation": [False, True],
        }

    keys = list(grids.keys())
    combos = []
    for values in itertools.product(*(grids[key] for key in keys)):
        params = dict(zip(keys, values))
        params["h1_short_threshold"] = -float(params["h1_trend_threshold"])
        params["m15_oi_ratio_threshold"] = 1.0
        combos.append(MultiTimeframeStrategyConfig(**params))
    return combos


def _evaluate_rows(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    trades = [row for row in rows if row.get("signal") in {"LONG", "SHORT"}]
    if not trades:
        return {
            "trade_count": 0,
            "total_return": 0.0,
            "max_drawdown": 0.0,
            "sharpe": 0.0,
            "win_rate": 0.0,
            "robust_score": -1.0,
        }

    returns: List[float] = []
    equity = 1.0
    peak = 1.0
    max_drawdown = 0.0
    wins = 0
    for row in trades:
        future_return = _safe_float(row.get("future_return_15m_4"))
        if row.get("signal") == "SHORT":
            future_return = -future_return
        returns.append(future_return)
        if future_return > 0:
            wins += 1
        equity *= (1.0 + future_return)
        peak = max(peak, equity)
        dd = (equity / peak) - 1.0
        max_drawdown = min(max_drawdown, dd)

    total_return = equity - 1.0
    avg = sum(returns) / len(returns)
    std = (sum((value - avg) ** 2 for value in returns) / max(1, len(returns) - 1)) ** 0.5
    sharpe = (avg / std) * (len(returns) ** 0.5) if std > 1e-9 else 0.0
    win_rate = wins / len(returns)
    sample_factor = min(1.0, len(returns) / 12.0)
    robust_score = sample_factor * (total_return * 3.0 + sharpe * 0.2 + win_rate - abs(max_drawdown) * 2.0)
    return {
        "trade_count": len(returns),
        "total_return": total_return,
        "max_drawdown": max_drawdown,
        "sharpe": sharpe,
        "win_rate": win_rate,
        "robust_score": robust_score,
    }


def _frame_slice(rows: List[Dict[str, Any]], start: int, end: int) -> pl.DataFrame:
    return pl.DataFrame(rows[start:end]) if end > start else pl.DataFrame()


def run_multitimeframe_walk_forward_for_symbol(
    frame: pl.DataFrame,
    symbol: str,
    config_grid: Sequence[MultiTimeframeStrategyConfig],
    train_size: int,
    test_size: int,
    step_size: int,
    min_trades: int = 2,
) -> Optional[WalkForwardSymbolSummary]:
    symbol_frame = frame.filter(pl.col("symbol") == symbol).sort("timestamp")
    rows = symbol_frame.to_dicts()
    if len(rows) < train_size + test_size:
        return None

    windows: List[WalkForwardWindowResult] = []
    start = 0
    window_index = 0
    while start + train_size + test_size <= len(rows):
        train_rows = rows[start:start + train_size]
        test_rows = rows[start + train_size:start + train_size + test_size]

        best_config = None
        best_train = None
        for cfg in config_grid:
            scored = score_multitimeframe_frame(pl.DataFrame(train_rows), cfg)
            metrics = _evaluate_rows(scored)
            if metrics["trade_count"] < min_trades:
                continue
            if best_train is None or metrics["robust_score"] > best_train["robust_score"]:
                best_train = metrics
                best_config = cfg

        if best_config is not None and best_train is not None:
            scored_test = score_multitimeframe_frame(pl.DataFrame(test_rows), best_config)
            test_metrics = _evaluate_rows(scored_test)
            if test_metrics["trade_count"] > 0:
                windows.append(WalkForwardWindowResult(
                    symbol=symbol,
                    window_index=window_index,
                    train_start=start,
                    train_end=start + train_size - 1,
                    test_start=start + train_size,
                    test_end=start + train_size + test_size - 1,
                    selected_params=asdict(best_config),
                    train_return=best_train["total_return"],
                    train_sharpe=best_train["sharpe"],
                    train_max_drawdown=best_train["max_drawdown"],
                    train_trades=best_train["trade_count"],
                    train_robust_score=best_train["robust_score"],
                    test_return=test_metrics["total_return"],
                    test_sharpe=test_metrics["sharpe"],
                    test_max_drawdown=test_metrics["max_drawdown"],
                    test_trades=test_metrics["trade_count"],
                    test_robust_score=test_metrics["robust_score"],
                ))

        start += step_size
        window_index += 1

    if not windows:
        return None

    compounded = 1.0
    positive = 0
    total_trades = 0
    sharpe_sum = 0.0
    worst_dd = 0.0
    for window in windows:
        compounded *= (1.0 + window.test_return)
        if window.test_return > 0:
            positive += 1
        total_trades += window.test_trades
        sharpe_sum += window.test_sharpe
        worst_dd = min(worst_dd, window.test_max_drawdown)

    compounded_return = compounded - 1.0
    positive_window_rate = positive / len(windows)
    average_oos_return = sum(window.test_return for window in windows) / len(windows)
    average_oos_sharpe = sharpe_sum / len(windows)
    trade_factor = min(1.0, total_trades / max(1, len(windows) * 3))
    stability_score = trade_factor * (
        compounded_return * 3.0
        + positive_window_rate
        + average_oos_sharpe * 0.2
        - abs(worst_dd) * 2.0
    )
    return WalkForwardSymbolSummary(
        symbol=symbol,
        window_count=len(windows),
        positive_window_rate=positive_window_rate,
        compounded_oos_return=compounded_return,
        average_oos_return=average_oos_return,
        average_oos_sharpe=average_oos_sharpe,
        worst_oos_drawdown=worst_dd,
        total_oos_trades=total_trades,
        stability_score=stability_score,
        windows=windows,
    )


def export_multitimeframe_report(
    summaries: Sequence[WalkForwardSymbolSummary],
    report_dir: str = "reports/multi_tf",
) -> Dict[str, str]:
    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"multitimeframe_walk_forward_{stamp}.json"
    summary_csv = out_dir / f"multitimeframe_walk_forward_summary_{stamp}.csv"
    windows_csv = out_dir / f"multitimeframe_walk_forward_windows_{stamp}.csv"

    payload = [asdict(summary) for summary in summaries]
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "symbol",
                "window_count",
                "positive_window_rate",
                "compounded_oos_return",
                "average_oos_return",
                "average_oos_sharpe",
                "worst_oos_drawdown",
                "total_oos_trades",
                "stability_score",
            ],
        )
        writer.writeheader()
        for summary in summaries:
            writer.writerow({
                "symbol": summary.symbol,
                "window_count": summary.window_count,
                "positive_window_rate": summary.positive_window_rate,
                "compounded_oos_return": summary.compounded_oos_return,
                "average_oos_return": summary.average_oos_return,
                "average_oos_sharpe": summary.average_oos_sharpe,
                "worst_oos_drawdown": summary.worst_oos_drawdown,
                "total_oos_trades": summary.total_oos_trades,
                "stability_score": summary.stability_score,
            })

    with windows_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "symbol",
                "window_index",
                "train_start",
                "train_end",
                "test_start",
                "test_end",
                "selected_params",
                "train_return",
                "train_sharpe",
                "train_max_drawdown",
                "train_trades",
                "train_robust_score",
                "test_return",
                "test_sharpe",
                "test_max_drawdown",
                "test_trades",
                "test_robust_score",
            ],
        )
        writer.writeheader()
        for summary in summaries:
            for window in summary.windows:
                row = asdict(window)
                row["selected_params"] = json.dumps(row["selected_params"], ensure_ascii=False)
                writer.writerow(row)

    return {"json": str(json_path), "summary_csv": str(summary_csv), "windows_csv": str(windows_csv)}


def run_multitimeframe_walk_forward(
    csv_15m: str,
    csv_5m: str,
    csv_1h: str,
    symbols: Optional[Sequence[str]] = None,
    output_dir: str = "reports/multi_tf",
    grid_mode: str = "quick",
    train_size: int = 400,
    test_size: int = 160,
    step_size: int = 160,
    min_trades: int = 2,
    config_grid: Optional[Sequence[MultiTimeframeStrategyConfig]] = None,
) -> Dict[str, Any]:
    built = build_unified_multitimeframe_features(
        csv_15m=csv_15m,
        csv_5m=csv_5m,
        csv_1h=csv_1h,
        symbols=symbols,
        output_dir=output_dir,
    )
    frame = pl.read_parquet(built["feature_path"])
    selected_symbols = _resolve_requested_symbols(frame, symbols)
    effective_grid = list(config_grid) if config_grid is not None else generate_multitimeframe_config_grid(mode=grid_mode)
    summaries: List[WalkForwardSymbolSummary] = []
    for symbol in selected_symbols:
        summary = run_multitimeframe_walk_forward_for_symbol(
            frame=frame,
            symbol=str(symbol),
            config_grid=effective_grid,
            train_size=train_size,
            test_size=test_size,
            step_size=step_size,
            min_trades=min_trades,
        )
        if summary is not None:
            summaries.append(summary)
    summaries.sort(key=lambda item: item.stability_score, reverse=True)
    report_paths = export_multitimeframe_report(summaries, report_dir=output_dir) if summaries else {}
    return {
        "feature_path": built["feature_path"],
        "summaries": summaries,
        "report_paths": report_paths,
        "grid_size": len(effective_grid),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward optimize the multi-timeframe 15m/5m strategy")
    parser.add_argument("--csv-15m", required=True)
    parser.add_argument("--csv-5m", required=True)
    parser.add_argument("--csv-1h", required=True)
    parser.add_argument("--symbols", default="ALL")
    parser.add_argument("--output-dir", default="reports/multi_tf")
    parser.add_argument("--grid-mode", choices=["quick", "standard"], default="quick")
    parser.add_argument("--train-size", type=int, default=400)
    parser.add_argument("--test-size", type=int, default=160)
    parser.add_argument("--step-size", type=int, default=160)
    parser.add_argument("--min-trades", type=int, default=2)
    args = parser.parse_args()

    symbols = None if args.symbols.upper() == "ALL" else [item.strip() for item in args.symbols.split(",") if item.strip()]
    result = run_multitimeframe_walk_forward(
        csv_15m=args.csv_15m,
        csv_5m=args.csv_5m,
        csv_1h=args.csv_1h,
        symbols=symbols,
        output_dir=args.output_dir,
        grid_mode=args.grid_mode,
        train_size=args.train_size,
        test_size=args.test_size,
        step_size=args.step_size,
        min_trades=args.min_trades,
    )
    print("\nMULTI-TIMEFRAME WALK-FORWARD")
    print("=" * 70)
    print(f"Grid size: {result['grid_size']}")
    print(f"Feature:   {result['feature_path']}")
    print(f"Reports:   {result['report_paths']}")
    for summary in result["summaries"][:10]:
        print(
            f"{summary.symbol:<18} score={summary.stability_score:>7.4f} "
            f"oos={summary.compounded_oos_return*100:>7.2f}% trades={summary.total_oos_trades}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
