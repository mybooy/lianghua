"""Feature store builder for AI sequence models."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import polars as pl
import torch


@dataclass
class FeatureStoreConfig:
    sequence_length: int = 24
    prediction_horizon: int = 6
    return_threshold: float = 0.004
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    min_rows_per_symbol: int = 240


def _safe_symbols(value: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not value:
        return None
    result = [str(item).strip() for item in value if str(item).strip()]
    return result or None


def load_market_frame(csv_path: str, symbols: Optional[Sequence[str]] = None) -> pl.DataFrame:
    df = pl.read_csv(csv_path, try_parse_dates=True, infer_schema_length=10000)
    if "symbol" not in df.columns:
        df = df.with_columns(pl.lit("DEFAULT").alias("symbol"))
    if "datetime" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"datetime": "timestamp"})
    if "timestamp" not in df.columns:
        raise ValueError("CSV must contain timestamp or datetime column")
    selected = _safe_symbols(symbols)
    if selected:
        df = df.filter(pl.col("symbol").is_in(selected))
    return df.sort(["symbol", "timestamp"])


def build_feature_frame(csv_path: str, symbols: Optional[Sequence[str]] = None) -> pl.DataFrame:
    df = load_market_frame(csv_path, symbols=symbols)
    oi_expr = None
    for candidate in ("open_interest", "openInterest", "oi", "OI", "sumOpenInterest", "sum_open_interest"):
        if candidate in df.columns:
            oi_expr = pl.col(candidate).cast(pl.Float64)
            break
    if oi_expr is None:
        oi_expr = pl.lit(0.0)

    prev_close = pl.col("close").shift(1).over("symbol")
    tr_expr = pl.max_horizontal(
        (pl.col("high") - pl.col("low")).abs(),
        (pl.col("high") - prev_close).abs(),
        (pl.col("low") - prev_close).abs(),
    )

    feature_df = (
        df.with_columns([
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("volume").cast(pl.Float64),
            oi_expr.alias("open_interest_ai"),
        ])
        .with_columns([
            pl.col("close").pct_change().over("symbol").alias("ret_1"),
            pl.col("close").pct_change(3).over("symbol").alias("ret_3"),
            pl.col("close").pct_change(6).over("symbol").alias("ret_6"),
            pl.col("close").pct_change(12).over("symbol").alias("ret_12"),
            pl.col("close").pct_change(24).over("symbol").alias("ret_24"),
            (pl.col("high") - pl.col("low")).truediv(pl.col("close")).alias("range_pct"),
            (pl.col("volume") / pl.col("volume").rolling_mean(6).over("symbol")).alias("volume_ratio_6"),
            (pl.col("volume") / pl.col("volume").rolling_mean(24).over("symbol")).alias("volume_ratio_24"),
            pl.col("volume").pct_change().over("symbol").alias("volume_change_1"),
            pl.col("open_interest_ai").pct_change().over("symbol").fill_null(0.0).alias("oi_change_1"),
            (
                pl.col("open_interest_ai")
                / pl.col("open_interest_ai").rolling_mean(6).over("symbol")
            ).fill_nan(0.0).fill_null(0.0).alias("oi_ratio_6"),
            tr_expr.alias("tr"),
        ])
        .with_columns([
            (pl.col("tr").rolling_mean(14).over("symbol") / pl.col("close")).alias("atr_pct_14"),
            pl.col("ret_1").rolling_std(12).over("symbol").alias("volatility_12"),
            pl.col("ret_1").rolling_std(24).over("symbol").alias("volatility_24"),
            pl.col("close").rolling_mean(6).over("symbol").alias("sma_6"),
            pl.col("close").rolling_mean(24).over("symbol").alias("sma_24"),
        ])
        .with_columns([
            (pl.col("close") / pl.col("sma_6") - 1.0).alias("close_vs_sma6"),
            (pl.col("close") / pl.col("sma_24") - 1.0).alias("close_vs_sma24"),
            (pl.col("close").shift(-3).over("symbol") / pl.col("close") - 1.0).alias("future_return_3"),
            (pl.col("close").shift(-6).over("symbol") / pl.col("close") - 1.0).alias("future_return_6"),
            (pl.col("close").shift(-12).over("symbol") / pl.col("close") - 1.0).alias("future_return_12"),
        ])
    )
    return feature_df


def _split_bounds(total: int, train_ratio: float, val_ratio: float) -> tuple[int, int]:
    train_end = max(1, int(total * train_ratio))
    val_end = max(train_end + 1, int(total * (train_ratio + val_ratio)))
    val_end = min(val_end, total)
    return train_end, val_end


def build_sequence_dataset(
    csv_path: str,
    symbols: Optional[Sequence[str]] = None,
    output_dir: str = "reports/ai",
    config: Optional[FeatureStoreConfig] = None,
) -> Dict[str, object]:
    cfg = config or FeatureStoreConfig()
    frame = build_feature_frame(csv_path, symbols=symbols)

    target_col = f"future_return_{cfg.prediction_horizon}"
    if target_col not in frame.columns:
        frame = frame.with_columns(
            (pl.col("close").shift(-cfg.prediction_horizon).over("symbol") / pl.col("close") - 1.0).alias(target_col)
        )

    frame = frame.with_columns([
        (pl.col(target_col) > cfg.return_threshold).cast(pl.Int64).alias("target_up"),
        (pl.col(target_col) < -cfg.return_threshold).cast(pl.Int64).alias("target_down"),
    ])

    feature_cols = [
        "ret_1",
        "ret_3",
        "ret_6",
        "ret_12",
        "ret_24",
        "range_pct",
        "volume_ratio_6",
        "volume_ratio_24",
        "volume_change_1",
        "oi_change_1",
        "oi_ratio_6",
        "atr_pct_14",
        "volatility_12",
        "volatility_24",
        "close_vs_sma6",
        "close_vs_sma24",
    ]
    keep_cols = ["symbol", "timestamp", "close", target_col, "target_up"] + feature_cols
    frame = frame.select(keep_cols).drop_nulls()

    x_parts: Dict[str, List[np.ndarray]] = {"train": [], "val": [], "test": []}
    y_parts: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    meta_parts: Dict[str, List[Dict[str, object]]] = {"train": [], "val": [], "test": []}
    symbol_counts: Dict[str, Dict[str, int]] = {}

    for symbol in sorted(frame["symbol"].unique().to_list()):
        rows = frame.filter(pl.col("symbol") == symbol).sort("timestamp")
        if len(rows) < max(cfg.min_rows_per_symbol, cfg.sequence_length + cfg.prediction_horizon + 10):
            continue
        feature_matrix = rows.select(feature_cols).to_numpy()
        labels = rows["target_up"].to_list()
        future_returns = rows[target_col].to_list()
        closes = rows["close"].to_list()
        timestamps = rows["timestamp"].to_list()

        sequences: List[np.ndarray] = []
        seq_labels: List[int] = []
        seq_meta: List[Dict[str, object]] = []
        for idx in range(cfg.sequence_length - 1, len(rows)):
            start = idx - cfg.sequence_length + 1
            seq = feature_matrix[start:idx + 1]
            if seq.shape[0] != cfg.sequence_length:
                continue
            if np.isnan(seq).any():
                continue
            sequences.append(seq.astype(np.float32))
            seq_labels.append(int(labels[idx]))
            seq_meta.append({
                "symbol": symbol,
                "timestamp": str(timestamps[idx]),
                "close": float(closes[idx]),
                "future_return": float(future_returns[idx]),
            })

        total = len(sequences)
        if total < 30:
            continue
        train_end, val_end = _split_bounds(total, cfg.train_ratio, cfg.val_ratio)
        symbol_counts[symbol] = {
            "train": train_end,
            "val": max(0, val_end - train_end),
            "test": max(0, total - val_end),
        }
        for split, start, end in (
            ("train", 0, train_end),
            ("val", train_end, val_end),
            ("test", val_end, total),
        ):
            x_parts[split].extend(sequences[start:end])
            y_parts[split].extend(seq_labels[start:end])
            meta_parts[split].extend(seq_meta[start:end])

    if not x_parts["train"] or not x_parts["val"] or not x_parts["test"]:
        raise ValueError("Not enough sequences to build train/val/test splits")

    train_array = np.stack(x_parts["train"])
    mean = train_array.mean(axis=(0, 1), keepdims=True)
    std = train_array.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)

    payload = {
        "config": asdict(cfg),
        "feature_cols": feature_cols,
        "target_col": target_col,
        "symbols": sorted(symbol_counts.keys()),
        "symbol_counts": symbol_counts,
        "scaler": {
            "mean": mean.astype(np.float32),
            "std": std.astype(np.float32),
        },
        "splits": {},
    }

    for split in ("train", "val", "test"):
        x_array = np.stack(x_parts[split]).astype(np.float32)
        x_array = (x_array - mean) / std
        payload["splits"][split] = {
            "x": torch.tensor(x_array, dtype=torch.float32),
            "y": torch.tensor(np.array(y_parts[split]), dtype=torch.float32),
            "meta": meta_parts[split],
        }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_path = out_dir / f"ai_dataset_{stamp}.pt"
    metadata_path = out_dir / f"ai_dataset_{stamp}.json"
    torch.save(payload, dataset_path)
    metadata = {
        "generated_at": datetime.now().isoformat(),
        "dataset_path": str(dataset_path),
        "config": asdict(cfg),
        "feature_cols": feature_cols,
        "target_col": target_col,
        "symbols": payload["symbols"],
        "symbol_counts": symbol_counts,
        "split_sizes": {
            split: int(payload["splits"][split]["x"].shape[0])
            for split in ("train", "val", "test")
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "dataset_path": str(dataset_path),
        "metadata_path": str(metadata_path),
        "metadata": metadata,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build AI feature store dataset")
    parser.add_argument("--csv", default="data/binance_1h_oi_repository.csv")
    parser.add_argument("--symbols", default="ALL")
    parser.add_argument("--output-dir", default="reports/ai")
    parser.add_argument("--sequence-length", type=int, default=24)
    parser.add_argument("--prediction-horizon", type=int, default=6)
    parser.add_argument("--return-threshold", type=float, default=0.004)
    parser.add_argument("--min-rows-per-symbol", type=int, default=240)
    args = parser.parse_args()

    symbols = None if args.symbols.upper() == "ALL" else [item.strip() for item in args.symbols.split(",") if item.strip()]
    result = build_sequence_dataset(
        csv_path=args.csv,
        symbols=symbols,
        output_dir=args.output_dir,
        config=FeatureStoreConfig(
            sequence_length=args.sequence_length,
            prediction_horizon=args.prediction_horizon,
            return_threshold=args.return_threshold,
            min_rows_per_symbol=args.min_rows_per_symbol,
        ),
    )
    print("\nAI FEATURE STORE")
    print("=" * 70)
    print(f"Dataset:  {result['dataset_path']}")
    print(f"Meta:     {result['metadata_path']}")
    for split, size in result["metadata"]["split_sizes"].items():
        print(f"{split:<8} {size}")
    print("=" * 70)


if __name__ == "__main__":
    main()
