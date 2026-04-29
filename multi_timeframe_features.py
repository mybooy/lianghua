"""Unified 1h + 15m + 5m feature builder."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import polars as pl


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


def _normalize_market_frame(csv_path: str, symbols: Optional[Sequence[str]] = None) -> pl.DataFrame:
    df = pl.read_csv(csv_path, try_parse_dates=True, infer_schema_length=10000)
    if "symbol" not in df.columns:
        df = df.with_columns(pl.lit("DEFAULT").alias("symbol"))
    if "datetime" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"datetime": "timestamp"})
    if "timestamp" not in df.columns:
        raise ValueError(f"CSV missing timestamp column: {csv_path}")
    if symbols:
        selected = sorted({
            alias
            for item in symbols
            for alias in _symbol_aliases(str(item))
        })
        if selected:
            df = df.filter(pl.col("symbol").is_in(selected))
    return df.sort(["symbol", "timestamp"])


def _safe_float_expr(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.Float64, strict=False)


def _resolve_oi_expr(df: pl.DataFrame) -> pl.Expr:
    for candidate in ("open_interest", "openInterest", "oi", "OI", "sumOpenInterest", "sum_open_interest"):
        if candidate in df.columns:
            return _safe_float_expr(candidate)
    return pl.lit(0.0)


def _build_prefixed_features(df: pl.DataFrame, prefix: str) -> pl.DataFrame:
    oi_expr = _resolve_oi_expr(df)
    prev_close = pl.col("close").shift(1).over("symbol")
    base = (
        df.with_columns([
            _safe_float_expr("open").alias("open"),
            _safe_float_expr("high").alias("high"),
            _safe_float_expr("low").alias("low"),
            _safe_float_expr("close").alias("close"),
            _safe_float_expr("volume").alias("volume"),
            oi_expr.alias("open_interest_ai"),
        ])
        .with_columns([
            pl.col("close").pct_change().over("symbol").alias(f"{prefix}_ret_1"),
            pl.col("close").pct_change(3).over("symbol").alias(f"{prefix}_ret_3"),
            pl.col("close").pct_change(6).over("symbol").alias(f"{prefix}_ret_6"),
            pl.col("close").pct_change(12).over("symbol").alias(f"{prefix}_ret_12"),
            (pl.col("high") - pl.col("low")).truediv(pl.col("close")).alias(f"{prefix}_range_pct"),
            (pl.col("volume") / pl.col("volume").rolling_mean(6).over("symbol")).alias(f"{prefix}_volume_ratio_6"),
            (pl.col("volume") / pl.col("volume").rolling_mean(12).over("symbol")).alias(f"{prefix}_volume_ratio_12"),
            pl.col("volume").pct_change().over("symbol").alias(f"{prefix}_volume_change_1"),
            pl.col("open_interest_ai").pct_change().over("symbol").fill_null(0.0).alias(f"{prefix}_oi_change_1"),
            (
                pl.col("open_interest_ai")
                / pl.col("open_interest_ai").rolling_mean(6).over("symbol")
            ).fill_nan(0.0).fill_null(0.0).alias(f"{prefix}_oi_ratio_6"),
            pl.max_horizontal(
                (pl.col("high") - pl.col("low")).abs(),
                (pl.col("high") - prev_close).abs(),
                (pl.col("low") - prev_close).abs(),
            ).alias(f"{prefix}_tr"),
        ])
        .with_columns([
            (pl.col(f"{prefix}_tr").rolling_mean(14).over("symbol") / pl.col("close")).alias(f"{prefix}_atr_pct_14"),
            pl.col(f"{prefix}_ret_1").rolling_std(12).over("symbol").alias(f"{prefix}_volatility_12"),
            pl.col("close").rolling_mean(6).over("symbol").alias(f"{prefix}_sma_6"),
            pl.col("close").rolling_mean(24).over("symbol").alias(f"{prefix}_sma_24"),
        ])
        .with_columns([
            (pl.col("close") / pl.col(f"{prefix}_sma_6") - 1.0).alias(f"{prefix}_close_vs_sma6"),
            (pl.col("close") / pl.col(f"{prefix}_sma_24") - 1.0).alias(f"{prefix}_close_vs_sma24"),
            (
                (pl.col("close") - pl.col("low"))
                / (pl.col("high") - pl.col("low") + 1e-9)
            ).alias(f"{prefix}_close_location"),
        ])
        .select([
            "symbol",
            "timestamp",
            pl.col("close").alias(f"{prefix}_close"),
            f"{prefix}_ret_1",
            f"{prefix}_ret_3",
            f"{prefix}_ret_6",
            f"{prefix}_ret_12",
            f"{prefix}_range_pct",
            f"{prefix}_volume_ratio_6",
            f"{prefix}_volume_ratio_12",
            f"{prefix}_volume_change_1",
            f"{prefix}_oi_change_1",
            f"{prefix}_oi_ratio_6",
            f"{prefix}_atr_pct_14",
            f"{prefix}_volatility_12",
            f"{prefix}_close_vs_sma6",
            f"{prefix}_close_vs_sma24",
            f"{prefix}_close_location",
        ])
    )
    return base


def build_unified_multitimeframe_features(
    csv_15m: str,
    csv_5m: str,
    csv_1h: str,
    symbols: Optional[Sequence[str]] = None,
    output_dir: str = "reports/multi_tf",
) -> Dict[str, object]:
    """Build a 15m-based frame joined with the latest 1h and 5m features."""
    frame_15m = _build_prefixed_features(_normalize_market_frame(csv_15m, symbols), "m15")
    frame_5m = _build_prefixed_features(_normalize_market_frame(csv_5m, symbols), "m5")
    frame_1h = _build_prefixed_features(_normalize_market_frame(csv_1h, symbols), "h1")

    base = frame_15m.sort(["symbol", "timestamp"])
    joined = (
        base.join_asof(
            frame_1h.sort(["symbol", "timestamp"]),
            on="timestamp",
            by="symbol",
            strategy="backward",
        )
        .join_asof(
            frame_5m.sort(["symbol", "timestamp"]),
            on="timestamp",
            by="symbol",
            strategy="backward",
        )
        .with_columns([
            (pl.col("m15_close").shift(-1).over("symbol") / pl.col("m15_close") - 1.0).alias("future_return_15m_1"),
            (pl.col("m15_close").shift(-2).over("symbol") / pl.col("m15_close") - 1.0).alias("future_return_15m_2"),
            (pl.col("m15_close").shift(-4).over("symbol") / pl.col("m15_close") - 1.0).alias("future_return_15m_4"),
        ])
        .drop_nulls()
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parquet_path = out_dir / f"multitimeframe_features_{stamp}.parquet"
    meta_path = out_dir / f"multitimeframe_features_{stamp}.json"
    joined.write_parquet(parquet_path)

    metadata = {
        "generated_at": datetime.now().isoformat(),
        "feature_path": str(parquet_path),
        "rows": joined.height,
        "symbols": sorted(joined["symbol"].unique().to_list()),
        "columns": joined.columns,
        "inputs": {
            "csv_1h": csv_1h,
            "csv_15m": csv_15m,
            "csv_5m": csv_5m,
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "feature_path": str(parquet_path),
        "metadata_path": str(meta_path),
        "metadata": metadata,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified multi-timeframe features")
    parser.add_argument("--csv-15m", required=True)
    parser.add_argument("--csv-5m", required=True)
    parser.add_argument("--csv-1h", required=True)
    parser.add_argument("--symbols", default="ALL")
    parser.add_argument("--output-dir", default="reports/multi_tf")
    args = parser.parse_args()

    symbols = None if args.symbols.upper() == "ALL" else [item.strip() for item in args.symbols.split(",") if item.strip()]
    result = build_unified_multitimeframe_features(
        csv_15m=args.csv_15m,
        csv_5m=args.csv_5m,
        csv_1h=args.csv_1h,
        symbols=symbols,
        output_dir=args.output_dir,
    )
    print("\nMULTI-TIMEFRAME FEATURES")
    print("=" * 70)
    print(f"Feature file: {result['feature_path']}")
    print(f"Meta:         {result['metadata_path']}")
    print(f"Rows:         {result['metadata']['rows']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
