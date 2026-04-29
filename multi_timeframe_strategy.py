"""15m main signal + 5m execution confirmation strategy skeleton."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import polars as pl

from multi_timeframe_features import build_unified_multitimeframe_features


@dataclass
class MultiTimeframeStrategyConfig:
    family: str = "breakout_confirm"
    h1_trend_threshold: float = 0.002
    h1_short_threshold: float = -0.002
    m15_volume_ratio_threshold: float = 1.2
    m15_oi_ratio_threshold: float = 1.0
    m15_breakout_ret_threshold: float = 0.0015
    m5_execution_volume_threshold: float = 1.05
    m5_execution_ret_threshold: float = 0.0005
    long_score_threshold: float = 3.0
    short_score_threshold: float = 3.0
    require_oi_confirmation: bool = False


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _score_breakout_confirm(row: Dict[str, Any], config: MultiTimeframeStrategyConfig) -> Dict[str, float]:
    h1_bias = _safe_float(row.get("h1_close_vs_sma24"))
    m15_ret = _safe_float(row.get("m15_ret_1"))
    m15_vol = _safe_float(row.get("m15_volume_ratio_6"))
    m15_oi = _safe_float(row.get("m15_oi_ratio_6"), 1.0)
    m5_ret = _safe_float(row.get("m5_ret_1"))
    m5_vol = _safe_float(row.get("m5_volume_ratio_6"))
    m5_close_location = _safe_float(row.get("m5_close_location"))

    long_score = 0.0
    short_score = 0.0

    if h1_bias >= config.h1_trend_threshold:
        long_score += 1.0
    if h1_bias <= config.h1_short_threshold:
        short_score += 1.0

    if m15_ret >= config.m15_breakout_ret_threshold:
        long_score += 1.0
    if m15_ret <= -config.m15_breakout_ret_threshold:
        short_score += 1.0

    if m15_vol >= config.m15_volume_ratio_threshold:
        long_score += 1.0
        short_score += 1.0

    if not config.require_oi_confirmation or m15_oi >= config.m15_oi_ratio_threshold:
        long_score += 0.5
        short_score += 0.5

    if m5_ret >= config.m5_execution_ret_threshold:
        long_score += 1.0
    if m5_ret <= -config.m5_execution_ret_threshold:
        short_score += 1.0

    if m5_vol >= config.m5_execution_volume_threshold:
        long_score += 0.5
        short_score += 0.5

    if m5_close_location >= 0.65:
        long_score += 0.5
    if m5_close_location <= 0.35:
        short_score += 0.5

    return {
        "long_score": long_score,
        "short_score": short_score,
    }


def _score_trend_follow(row: Dict[str, Any], config: MultiTimeframeStrategyConfig) -> Dict[str, float]:
    h1_bias = _safe_float(row.get("h1_close_vs_sma24"))
    h1_ret_3 = _safe_float(row.get("h1_ret_3"))
    m15_bias = _safe_float(row.get("m15_close_vs_sma6"))
    m15_ret_3 = _safe_float(row.get("m15_ret_3"))
    m15_vol = _safe_float(row.get("m15_volume_ratio_6"))
    m15_oi = _safe_float(row.get("m15_oi_ratio_6"), 1.0)
    m5_bias = _safe_float(row.get("m5_close_vs_sma6"))
    m5_ret = _safe_float(row.get("m5_ret_1"))
    m5_vol = _safe_float(row.get("m5_volume_ratio_6"))

    long_score = 0.0
    short_score = 0.0

    if h1_bias >= config.h1_trend_threshold:
        long_score += 1.0
    if h1_ret_3 >= config.h1_trend_threshold * 2.0:
        long_score += 1.0
    if m15_bias >= config.m15_breakout_ret_threshold:
        long_score += 1.0
    if m15_ret_3 >= config.m15_breakout_ret_threshold * 1.5:
        long_score += 1.0
    if m15_vol >= config.m15_volume_ratio_threshold:
        long_score += 0.5
    if not config.require_oi_confirmation or m15_oi >= config.m15_oi_ratio_threshold:
        long_score += 0.5
    if m5_bias >= config.m5_execution_ret_threshold:
        long_score += 0.5
    if m5_ret >= config.m5_execution_ret_threshold:
        long_score += 1.0
    if m5_vol >= config.m5_execution_volume_threshold:
        long_score += 0.5

    if h1_bias <= config.h1_short_threshold:
        short_score += 1.0
    if h1_ret_3 <= config.h1_short_threshold * 2.0:
        short_score += 1.0
    if m15_bias <= -config.m15_breakout_ret_threshold:
        short_score += 1.0
    if m15_ret_3 <= -config.m15_breakout_ret_threshold * 1.5:
        short_score += 1.0
    if m15_vol >= config.m15_volume_ratio_threshold:
        short_score += 0.5
    if not config.require_oi_confirmation or m15_oi >= config.m15_oi_ratio_threshold:
        short_score += 0.5
    if m5_bias <= -config.m5_execution_ret_threshold:
        short_score += 0.5
    if m5_ret <= -config.m5_execution_ret_threshold:
        short_score += 1.0
    if m5_vol >= config.m5_execution_volume_threshold:
        short_score += 0.5

    return {
        "long_score": long_score,
        "short_score": short_score,
    }


def _score_pullback_reclaim(row: Dict[str, Any], config: MultiTimeframeStrategyConfig) -> Dict[str, float]:
    h1_bias = _safe_float(row.get("h1_close_vs_sma24"))
    m15_bias = _safe_float(row.get("m15_close_vs_sma24"))
    m15_ret_3 = _safe_float(row.get("m15_ret_3"))
    m15_vol = _safe_float(row.get("m15_volume_ratio_6"))
    m15_oi = _safe_float(row.get("m15_oi_ratio_6"), 1.0)
    m5_ret = _safe_float(row.get("m5_ret_1"))
    m5_ret_3 = _safe_float(row.get("m5_ret_3"))
    m5_close_location = _safe_float(row.get("m5_close_location"))
    m5_vol = _safe_float(row.get("m5_volume_ratio_6"))

    long_score = 0.0
    short_score = 0.0
    pullback_floor = config.m15_breakout_ret_threshold * 3.0

    if h1_bias >= config.h1_trend_threshold:
        long_score += 1.0
    if m15_bias >= config.h1_trend_threshold:
        long_score += 1.0
    if -pullback_floor <= m15_ret_3 <= config.m15_breakout_ret_threshold:
        long_score += 1.0
    if m15_vol >= config.m15_volume_ratio_threshold:
        long_score += 0.5
    if not config.require_oi_confirmation or m15_oi >= config.m15_oi_ratio_threshold:
        long_score += 0.5
    if m5_ret >= config.m5_execution_ret_threshold:
        long_score += 1.0
    if m5_ret_3 >= 0.0:
        long_score += 0.5
    if m5_close_location >= 0.60:
        long_score += 0.5
    if m5_vol >= config.m5_execution_volume_threshold:
        long_score += 0.5

    if h1_bias <= config.h1_short_threshold:
        short_score += 1.0
    if m15_bias <= config.h1_short_threshold:
        short_score += 1.0
    if -config.m15_breakout_ret_threshold <= m15_ret_3 <= pullback_floor:
        short_score += 1.0
    if m15_vol >= config.m15_volume_ratio_threshold:
        short_score += 0.5
    if not config.require_oi_confirmation or m15_oi >= config.m15_oi_ratio_threshold:
        short_score += 0.5
    if m5_ret <= -config.m5_execution_ret_threshold:
        short_score += 1.0
    if m5_ret_3 <= 0.0:
        short_score += 0.5
    if m5_close_location <= 0.40:
        short_score += 0.5
    if m5_vol >= config.m5_execution_volume_threshold:
        short_score += 0.5

    return {
        "long_score": long_score,
        "short_score": short_score,
    }


def _score_volatility_expansion(row: Dict[str, Any], config: MultiTimeframeStrategyConfig) -> Dict[str, float]:
    h1_bias = _safe_float(row.get("h1_close_vs_sma24"))
    m15_ret = _safe_float(row.get("m15_ret_1"))
    m15_range = _safe_float(row.get("m15_range_pct"))
    m15_atr = _safe_float(row.get("m15_atr_pct_14"))
    m15_vol = _safe_float(row.get("m15_volume_ratio_6"))
    m15_oi = _safe_float(row.get("m15_oi_ratio_6"), 1.0)
    m5_ret = _safe_float(row.get("m5_ret_1"))
    m5_range = _safe_float(row.get("m5_range_pct"))
    m5_vol = _safe_float(row.get("m5_volume_ratio_6"))
    m5_close_location = _safe_float(row.get("m5_close_location"))

    long_score = 0.0
    short_score = 0.0
    range_threshold = max(config.m15_breakout_ret_threshold * 4.0, config.m15_breakout_ret_threshold + m15_atr * 0.6)
    m5_range_threshold = max(config.m5_execution_ret_threshold * 4.0, config.m5_execution_ret_threshold + _safe_float(row.get("m5_atr_pct_14")) * 0.4)

    if h1_bias >= config.h1_trend_threshold:
        long_score += 1.0
    if m15_ret >= config.m15_breakout_ret_threshold:
        long_score += 1.0
    if m15_range >= range_threshold:
        long_score += 1.0
    if m15_vol >= config.m15_volume_ratio_threshold:
        long_score += 0.5
    if not config.require_oi_confirmation or m15_oi >= config.m15_oi_ratio_threshold:
        long_score += 0.5
    if m5_ret >= config.m5_execution_ret_threshold:
        long_score += 0.5
    if m5_range >= m5_range_threshold:
        long_score += 0.5
    if m5_vol >= config.m5_execution_volume_threshold:
        long_score += 0.5
    if m5_close_location >= 0.65:
        long_score += 0.5

    if h1_bias <= config.h1_short_threshold:
        short_score += 1.0
    if m15_ret <= -config.m15_breakout_ret_threshold:
        short_score += 1.0
    if m15_range >= range_threshold:
        short_score += 1.0
    if m15_vol >= config.m15_volume_ratio_threshold:
        short_score += 0.5
    if not config.require_oi_confirmation or m15_oi >= config.m15_oi_ratio_threshold:
        short_score += 0.5
    if m5_ret <= -config.m5_execution_ret_threshold:
        short_score += 0.5
    if m5_range >= m5_range_threshold:
        short_score += 0.5
    if m5_vol >= config.m5_execution_volume_threshold:
        short_score += 0.5
    if m5_close_location <= 0.35:
        short_score += 0.5

    return {
        "long_score": long_score,
        "short_score": short_score,
    }


def _build_signal_row(row: Dict[str, Any], config: MultiTimeframeStrategyConfig) -> Dict[str, Any]:
    family = (config.family or "breakout_confirm").strip().lower()
    h1_bias = _safe_float(row.get("h1_close_vs_sma24"))
    m15_ret = _safe_float(row.get("m15_ret_1"))
    m15_vol = _safe_float(row.get("m15_volume_ratio_6"))
    m15_oi = _safe_float(row.get("m15_oi_ratio_6"), 1.0)
    m5_ret = _safe_float(row.get("m5_ret_1"))
    m5_vol = _safe_float(row.get("m5_volume_ratio_6"))
    m5_close_location = _safe_float(row.get("m5_close_location"))

    scorers = {
        "breakout_confirm": _score_breakout_confirm,
        "trend_follow": _score_trend_follow,
        "pullback_reclaim": _score_pullback_reclaim,
        "volatility_expansion": _score_volatility_expansion,
    }
    score_row = scorers.get(family, _score_breakout_confirm)(row, config)
    long_score = _safe_float(score_row.get("long_score"))
    short_score = _safe_float(score_row.get("short_score"))

    signal = "NONE"
    if long_score >= config.long_score_threshold and long_score > short_score:
        signal = "LONG"
    elif short_score >= config.short_score_threshold and short_score > long_score:
        signal = "SHORT"

    return {
        "symbol": row.get("symbol"),
        "timestamp": str(row.get("timestamp")),
        "family": family,
        "signal": signal,
        "long_score": long_score,
        "short_score": short_score,
        "h1_bias": h1_bias,
        "m15_ret_1": m15_ret,
        "m15_volume_ratio_6": m15_vol,
        "m15_oi_ratio_6": m15_oi,
        "m5_ret_1": m5_ret,
        "m5_volume_ratio_6": m5_vol,
        "m5_close_location": m5_close_location,
        "future_return_15m_1": _safe_float(row.get("future_return_15m_1")),
        "future_return_15m_2": _safe_float(row.get("future_return_15m_2")),
        "future_return_15m_4": _safe_float(row.get("future_return_15m_4")),
    }


def score_multitimeframe_frame(
    frame: pl.DataFrame,
    config: Optional[MultiTimeframeStrategyConfig] = None,
) -> List[Dict[str, Any]]:
    """Convert a unified feature frame into scored signal rows."""
    cfg = config or MultiTimeframeStrategyConfig()
    return [_build_signal_row(row, cfg) for row in frame.to_dicts()]


def scan_multitimeframe_signals(
    csv_15m: str,
    csv_5m: str,
    csv_1h: str,
    symbols: Optional[Sequence[str]] = None,
    output_dir: str = "reports/multi_tf",
    config: Optional[MultiTimeframeStrategyConfig] = None,
) -> Dict[str, Any]:
    cfg = config or MultiTimeframeStrategyConfig()
    built = build_unified_multitimeframe_features(
        csv_15m=csv_15m,
        csv_5m=csv_5m,
        csv_1h=csv_1h,
        symbols=symbols,
        output_dir=output_dir,
    )
    frame = pl.read_parquet(built["feature_path"])
    latest = (
        frame.sort(["symbol", "timestamp"])
        .group_by("symbol")
        .tail(1)
        .sort("symbol")
    )

    rows = [_build_signal_row(row, cfg) for row in latest.to_dicts()]
    signals = [row for row in rows if row["signal"] != "NONE"]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"multitimeframe_scan_{stamp}.csv"
    json_path = out_dir / f"multitimeframe_scan_{stamp}.json"

    fieldnames = list(rows[0].keys()) if rows else ["symbol", "timestamp", "signal"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "generated_at": datetime.now().isoformat(),
        "config": asdict(cfg),
        "feature_path": built["feature_path"],
        "signals": signals,
        "rows": rows,
        "csv_path": str(csv_path),
        "json_path": str(json_path),
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan 15m main signals with 5m execution confirmation")
    parser.add_argument("--csv-15m", required=True)
    parser.add_argument("--csv-5m", required=True)
    parser.add_argument("--csv-1h", required=True)
    parser.add_argument("--symbols", default="ALL")
    parser.add_argument("--output-dir", default="reports/multi_tf")
    parser.add_argument("--require-oi-confirmation", action="store_true")
    args = parser.parse_args()

    symbols = None if args.symbols.upper() == "ALL" else [item.strip() for item in args.symbols.split(",") if item.strip()]
    result = scan_multitimeframe_signals(
        csv_15m=args.csv_15m,
        csv_5m=args.csv_5m,
        csv_1h=args.csv_1h,
        symbols=symbols,
        output_dir=args.output_dir,
        config=MultiTimeframeStrategyConfig(require_oi_confirmation=args.require_oi_confirmation),
    )
    print("\nMULTI-TIMEFRAME STRATEGY")
    print("=" * 70)
    print(f"Signals:  {len(result['signals'])}")
    print(f"CSV:      {result['csv_path']}")
    print(f"JSON:     {result['json_path']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
