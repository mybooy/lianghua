"""Candidate strategy laboratory with champion/challenger ranking."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import polars as pl

from multi_timeframe_features import build_unified_multitimeframe_features
from multi_timeframe_strategy import MultiTimeframeStrategyConfig, score_multitimeframe_frame


@dataclass
class CandidateStrategy:
    name: str
    family: str
    description: str
    config: MultiTimeframeStrategyConfig


@dataclass
class CandidateSymbolSummary:
    symbol: str
    window_count: int
    positive_window_rate: float
    compounded_oos_return: float
    average_oos_return: float
    average_oos_sharpe: float
    worst_oos_drawdown: float
    total_oos_trades: int
    stability_score: float


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _read_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _extract_symbols(universe_report_path: Optional[str], explicit_symbols: Optional[Sequence[str]]) -> Optional[List[str]]:
    if explicit_symbols:
        return [str(item).strip() for item in explicit_symbols if str(item).strip()]
    if not universe_report_path:
        return None
    payload = _read_json(universe_report_path)
    display_symbols = [str(item).strip() for item in payload.get("display_symbols", []) if str(item).strip()]
    if display_symbols:
        return display_symbols
    rows = payload.get("rows", [])
    return [str(row.get("display_symbol")).strip() for row in rows if str(row.get("display_symbol")).strip()]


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
        max_drawdown = min(max_drawdown, (equity / peak) - 1.0)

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


def build_candidate_strategies() -> List[CandidateStrategy]:
    return [
        CandidateStrategy(
            name="breakout_balanced",
            family="breakout_confirm",
            description="1h trend filter plus 15m breakout and 5m execution confirmation.",
            config=MultiTimeframeStrategyConfig(
                family="breakout_confirm",
                h1_trend_threshold=0.0020,
                h1_short_threshold=-0.0020,
                m15_volume_ratio_threshold=1.2,
                m15_oi_ratio_threshold=1.0,
                m15_breakout_ret_threshold=0.0015,
                m5_execution_volume_threshold=1.05,
                m5_execution_ret_threshold=0.0005,
                long_score_threshold=3.0,
                short_score_threshold=3.0,
                require_oi_confirmation=False,
            ),
        ),
        CandidateStrategy(
            name="breakout_oi_confirmed",
            family="breakout_confirm",
            description="Breakout with stricter OI confirmation to avoid thin continuation moves.",
            config=MultiTimeframeStrategyConfig(
                family="breakout_confirm",
                h1_trend_threshold=0.0020,
                h1_short_threshold=-0.0020,
                m15_volume_ratio_threshold=1.2,
                m15_oi_ratio_threshold=1.02,
                m15_breakout_ret_threshold=0.0015,
                m5_execution_volume_threshold=1.05,
                m5_execution_ret_threshold=0.0005,
                long_score_threshold=3.5,
                short_score_threshold=3.5,
                require_oi_confirmation=True,
            ),
        ),
        CandidateStrategy(
            name="breakout_aggressive",
            family="breakout_confirm",
            description="Faster breakout capture with looser thresholds and more trades.",
            config=MultiTimeframeStrategyConfig(
                family="breakout_confirm",
                h1_trend_threshold=0.0015,
                h1_short_threshold=-0.0015,
                m15_volume_ratio_threshold=1.1,
                m15_oi_ratio_threshold=1.0,
                m15_breakout_ret_threshold=0.0010,
                m5_execution_volume_threshold=1.0,
                m5_execution_ret_threshold=0.0003,
                long_score_threshold=2.5,
                short_score_threshold=2.5,
                require_oi_confirmation=False,
            ),
        ),
        CandidateStrategy(
            name="trend_follow_balanced",
            family="trend_follow",
            description="Ride established 1h and 15m trend alignment, then let 5m confirm continuation.",
            config=MultiTimeframeStrategyConfig(
                family="trend_follow",
                h1_trend_threshold=0.0015,
                h1_short_threshold=-0.0015,
                m15_volume_ratio_threshold=1.05,
                m15_oi_ratio_threshold=1.0,
                m15_breakout_ret_threshold=0.0010,
                m5_execution_volume_threshold=1.0,
                m5_execution_ret_threshold=0.0003,
                long_score_threshold=3.0,
                short_score_threshold=3.0,
                require_oi_confirmation=False,
            ),
        ),
        CandidateStrategy(
            name="trend_follow_conservative",
            family="trend_follow",
            description="Only take cleaner multi-timeframe trend continuation with stronger bias and follow-through.",
            config=MultiTimeframeStrategyConfig(
                family="trend_follow",
                h1_trend_threshold=0.0025,
                h1_short_threshold=-0.0025,
                m15_volume_ratio_threshold=1.1,
                m15_oi_ratio_threshold=1.02,
                m15_breakout_ret_threshold=0.0015,
                m5_execution_volume_threshold=1.05,
                m5_execution_ret_threshold=0.0005,
                long_score_threshold=3.5,
                short_score_threshold=3.5,
                require_oi_confirmation=True,
            ),
        ),
        CandidateStrategy(
            name="pullback_reclaim",
            family="pullback_reclaim",
            description="Use 1h trend as anchor, buy pullback reclaim or short failed bounce reclaim.",
            config=MultiTimeframeStrategyConfig(
                family="pullback_reclaim",
                h1_trend_threshold=0.0015,
                h1_short_threshold=-0.0015,
                m15_volume_ratio_threshold=1.0,
                m15_oi_ratio_threshold=1.0,
                m15_breakout_ret_threshold=0.0010,
                m5_execution_volume_threshold=1.0,
                m5_execution_ret_threshold=0.0003,
                long_score_threshold=3.0,
                short_score_threshold=3.0,
                require_oi_confirmation=False,
            ),
        ),
        CandidateStrategy(
            name="volatility_expansion",
            family="volatility_expansion",
            description="Exploit 15m expansion bars with 5m range and volume confirmation.",
            config=MultiTimeframeStrategyConfig(
                family="volatility_expansion",
                h1_trend_threshold=0.0015,
                h1_short_threshold=-0.0015,
                m15_volume_ratio_threshold=1.2,
                m15_oi_ratio_threshold=1.0,
                m15_breakout_ret_threshold=0.0012,
                m5_execution_volume_threshold=1.05,
                m5_execution_ret_threshold=0.0003,
                long_score_threshold=3.0,
                short_score_threshold=3.0,
                require_oi_confirmation=False,
            ),
        ),
    ]


def _evaluate_candidate_for_symbol(
    frame: pl.DataFrame,
    symbol: str,
    candidate: CandidateStrategy,
    train_size: int,
    test_size: int,
    step_size: int,
    min_trades: int,
) -> Optional[CandidateSymbolSummary]:
    symbol_frame = frame.filter(pl.col("symbol") == symbol).sort("timestamp")
    rows = symbol_frame.to_dicts()
    if len(rows) < train_size + test_size:
        return None

    train_metrics: List[Dict[str, float]] = []
    test_metrics: List[Dict[str, float]] = []
    start = 0
    while start + train_size + test_size <= len(rows):
        train_rows = rows[start:start + train_size]
        test_rows = rows[start + train_size:start + train_size + test_size]
        scored_train = score_multitimeframe_frame(pl.DataFrame(train_rows), candidate.config)
        scored_test = score_multitimeframe_frame(pl.DataFrame(test_rows), candidate.config)
        train_metric = _evaluate_rows(scored_train)
        test_metric = _evaluate_rows(scored_test)
        if train_metric["trade_count"] >= min_trades and test_metric["trade_count"] > 0:
            train_metrics.append(train_metric)
            test_metrics.append(test_metric)
        start += step_size

    if not test_metrics:
        return None

    compounded = 1.0
    positive = 0
    total_trades = 0
    sharpe_sum = 0.0
    worst_dd = 0.0
    stability_sum = 0.0
    returns: List[float] = []
    for metric in test_metrics:
        compounded *= (1.0 + metric["total_return"])
        returns.append(metric["total_return"])
        if metric["total_return"] > 0:
            positive += 1
        total_trades += int(metric["trade_count"])
        sharpe_sum += metric["sharpe"]
        stability_sum += metric["robust_score"]
        worst_dd = min(worst_dd, metric["max_drawdown"])

    compounded_return = compounded - 1.0
    positive_window_rate = positive / len(test_metrics)
    average_oos_return = sum(returns) / len(returns)
    average_oos_sharpe = sharpe_sum / len(test_metrics)
    average_stability = stability_sum / len(test_metrics)
    return CandidateSymbolSummary(
        symbol=symbol,
        window_count=len(test_metrics),
        positive_window_rate=positive_window_rate,
        compounded_oos_return=compounded_return,
        average_oos_return=average_oos_return,
        average_oos_sharpe=average_oos_sharpe,
        worst_oos_drawdown=worst_dd,
        total_oos_trades=total_trades,
        stability_score=average_stability,
    )


def _aggregate_candidate(candidate: CandidateStrategy, symbol_summaries: Sequence[CandidateSymbolSummary]) -> Dict[str, Any]:
    if not symbol_summaries:
        return {
            "name": candidate.name,
            "family": candidate.family,
            "description": candidate.description,
            "config": asdict(candidate.config),
            "aggregate_score": -999.0,
            "symbol_count": 0,
            "profitable_symbol_rate": 0.0,
            "average_compounded_return": 0.0,
            "median_compounded_return": 0.0,
            "average_stability_score": -1.0,
            "worst_symbol_drawdown": 0.0,
            "total_oos_trades": 0,
            "top_symbols": [],
            "symbol_summaries": [],
        }

    returns = [row.compounded_oos_return for row in symbol_summaries]
    stability_scores = [row.stability_score for row in symbol_summaries]
    profitable_symbol_rate = sum(1 for row in symbol_summaries if row.compounded_oos_return > 0) / len(symbol_summaries)
    average_compounded_return = sum(returns) / len(returns)
    median_compounded_return = statistics.median(returns)
    average_stability_score = sum(stability_scores) / len(stability_scores)
    worst_symbol_drawdown = min(row.worst_oos_drawdown for row in symbol_summaries)
    total_oos_trades = sum(row.total_oos_trades for row in symbol_summaries)
    coverage_factor = min(1.0, len(symbol_summaries) / 5.0)
    trade_factor = min(1.0, total_oos_trades / max(1.0, len(symbol_summaries) * 20.0))
    aggregate_score = coverage_factor * (
        average_stability_score * 0.8
        + profitable_symbol_rate
        + average_compounded_return * 3.0
        + median_compounded_return * 2.0
        - abs(worst_symbol_drawdown) * 1.5
    ) * (0.6 + 0.4 * trade_factor)

    ranked_symbols = sorted(
        symbol_summaries,
        key=lambda item: (item.stability_score, item.compounded_oos_return, item.positive_window_rate),
        reverse=True,
    )
    return {
        "name": candidate.name,
        "family": candidate.family,
        "description": candidate.description,
        "config": asdict(candidate.config),
        "aggregate_score": aggregate_score,
        "symbol_count": len(symbol_summaries),
        "profitable_symbol_rate": profitable_symbol_rate,
        "average_compounded_return": average_compounded_return,
        "median_compounded_return": median_compounded_return,
        "average_stability_score": average_stability_score,
        "worst_symbol_drawdown": worst_symbol_drawdown,
        "total_oos_trades": total_oos_trades,
        "top_symbols": [asdict(item) for item in ranked_symbols[:5]],
        "symbol_summaries": [asdict(item) for item in ranked_symbols],
    }


def export_strategy_lab(
    payload: Dict[str, Any],
    output_dir: str,
) -> Dict[str, str]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"strategy_lab_{stamp}.json"
    csv_path = out_dir / f"strategy_lab_summary_{stamp}.csv"
    registry_path = out_dir / "strategy_registry.json"

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "name",
                "family",
                "aggregate_score",
                "symbol_count",
                "profitable_symbol_rate",
                "average_compounded_return",
                "median_compounded_return",
                "average_stability_score",
                "worst_symbol_drawdown",
                "total_oos_trades",
            ],
        )
        writer.writeheader()
        for row in payload.get("rankings", []):
            writer.writerow({
                "name": row.get("name"),
                "family": row.get("family"),
                "aggregate_score": row.get("aggregate_score"),
                "symbol_count": row.get("symbol_count"),
                "profitable_symbol_rate": row.get("profitable_symbol_rate"),
                "average_compounded_return": row.get("average_compounded_return"),
                "median_compounded_return": row.get("median_compounded_return"),
                "average_stability_score": row.get("average_stability_score"),
                "worst_symbol_drawdown": row.get("worst_symbol_drawdown"),
                "total_oos_trades": row.get("total_oos_trades"),
            })

    registry_payload = {
        "generated_at": payload.get("generated_at"),
        "champion": payload.get("champion"),
        "challengers": payload.get("challengers", []),
        "source_report": str(json_path),
    }
    registry_path.write_text(json.dumps(registry_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "json": str(json_path),
        "summary_csv": str(csv_path),
        "registry_json": str(registry_path),
    }


def load_strategy_registry(path: str = "reports/strategy_lab/strategy_registry.json") -> Dict[str, Any]:
    registry_path = Path(path)
    if not registry_path.exists():
        return {
            "generated_at": None,
            "champion": None,
            "challengers": [],
            "source_report": None,
        }
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    if payload.get("champion") is None and payload.get("active_champion") is not None:
        payload["champion"] = payload.get("active_champion")
    if payload.get("challengers") is None and payload.get("latest_lab_challengers") is not None:
        payload["challengers"] = payload.get("latest_lab_challengers")
    return payload


def load_champion_config(path: str = "reports/strategy_lab/strategy_registry.json") -> Optional[MultiTimeframeStrategyConfig]:
    registry = load_strategy_registry(path)
    champion = registry.get("champion") or {}
    config = champion.get("config")
    if not isinstance(config, dict) or not config:
        return None
    return MultiTimeframeStrategyConfig(**config)


def run_strategy_lab(
    csv_1h: str,
    csv_15m: str,
    csv_5m: str,
    universe_report_path: Optional[str] = None,
    symbols: Optional[Sequence[str]] = None,
    output_dir: str = "reports/strategy_lab",
    train_size: int = 320,
    test_size: int = 120,
    step_size: int = 120,
    min_trades: int = 2,
) -> Dict[str, Any]:
    selected_symbols = _extract_symbols(universe_report_path, symbols)
    built = build_unified_multitimeframe_features(
        csv_15m=csv_15m,
        csv_5m=csv_5m,
        csv_1h=csv_1h,
        symbols=selected_symbols,
        output_dir=output_dir,
    )
    frame = pl.read_parquet(built["feature_path"])
    candidates = build_candidate_strategies()
    rankings: List[Dict[str, Any]] = []
    for candidate in candidates:
        symbol_summaries: List[CandidateSymbolSummary] = []
        for symbol in sorted(frame["symbol"].unique().to_list()):
            summary = _evaluate_candidate_for_symbol(
                frame=frame,
                symbol=str(symbol),
                candidate=candidate,
                train_size=train_size,
                test_size=test_size,
                step_size=step_size,
                min_trades=min_trades,
            )
            if summary is not None:
                symbol_summaries.append(summary)
        rankings.append(_aggregate_candidate(candidate, symbol_summaries))

    rankings.sort(key=lambda item: item.get("aggregate_score", -999.0), reverse=True)
    payload = {
        "generated_at": datetime.now().isoformat(),
        "feature_path": built["feature_path"],
        "metadata_path": built["metadata_path"],
        "candidate_count": len(rankings),
        "symbol_count": len(frame["symbol"].unique().to_list()),
        "rankings": rankings,
        "champion": rankings[0] if rankings else None,
        "challengers": rankings[1:4],
        "evaluation": {
            "train_size": train_size,
            "test_size": test_size,
            "step_size": step_size,
            "min_trades": min_trades,
            "universe_report_path": universe_report_path,
            "symbols": sorted(frame["symbol"].unique().to_list()),
        },
    }
    payload["report_paths"] = export_strategy_lab(payload, output_dir=output_dir)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run candidate strategy laboratory and rank champion/challengers")
    parser.add_argument("--csv-1h", default="data/repository/binance_1h_top50_repository.csv")
    parser.add_argument("--csv-15m", default="data/repository/binance_15m_top50_repository.csv")
    parser.add_argument("--csv-5m", default="data/repository/binance_5m_top50_repository.csv")
    parser.add_argument("--universe-report", default="reports/binance_filtered_universe_top30_stable.json")
    parser.add_argument("--symbols", default="ALL")
    parser.add_argument("--output-dir", default="reports/strategy_lab")
    parser.add_argument("--train-size", type=int, default=320)
    parser.add_argument("--test-size", type=int, default=120)
    parser.add_argument("--step-size", type=int, default=120)
    parser.add_argument("--min-trades", type=int, default=2)
    args = parser.parse_args()

    symbols = None if args.symbols.upper() == "ALL" else [item.strip() for item in args.symbols.split(",") if item.strip()]
    result = run_strategy_lab(
        csv_1h=args.csv_1h,
        csv_15m=args.csv_15m,
        csv_5m=args.csv_5m,
        universe_report_path=args.universe_report,
        symbols=symbols,
        output_dir=args.output_dir,
        train_size=args.train_size,
        test_size=args.test_size,
        step_size=args.step_size,
        min_trades=args.min_trades,
    )
    print("\nSTRATEGY LAB")
    print("=" * 70)
    print(f"Feature:    {result['feature_path']}")
    print(f"Champion:   {(result.get('champion') or {}).get('name', 'None')}")
    print(f"Reports:    {result['report_paths']}")
    for row in result.get("rankings", [])[:5]:
        print(
            f"{row['name']:<24} score={row['aggregate_score']:>7.4f} "
            f"symbols={row['symbol_count']:<2} avg_oos={row['average_compounded_return']*100:>7.2f}% "
            f"trades={row['total_oos_trades']}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
