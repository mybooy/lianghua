"""Batch AI training/search runner across multiple symbols."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import polars as pl

from ai_inference import predict_with_champion
from ai_workflow import run_baseline_workflow, run_search_workflow


def _available_symbols(csv_path: str) -> List[str]:
    df = pl.read_csv(csv_path, infer_schema_length=10000)
    if "symbol" not in df.columns:
        return ["DEFAULT"]
    return sorted(str(item) for item in df["symbol"].unique().to_list())


def _parse_symbols(value: str, csv_path: str) -> List[str]:
    if value.upper() == "ALL":
        return _available_symbols(csv_path)
    return [item.strip() for item in value.split(",") if item.strip()]


def _safe_dirname(symbol: str) -> str:
    return symbol.replace("/", "_").replace(":", "_")


def run_batch(
    mode: str,
    csv_path: str,
    symbols: List[str],
    output_dir: str,
    limit: Optional[int] = None,
    baseline_kwargs: Optional[Dict[str, Any]] = None,
    search_kwargs: Optional[Dict[str, Any]] = None,
    include_inference: bool = True,
) -> Dict[str, Any]:
    selected = symbols[:limit] if limit else symbols
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    for symbol in selected:
        symbol_dir = base / _safe_dirname(symbol)
        registry_path = symbol_dir / "registry.json"
        if mode == "baseline":
            result = run_baseline_workflow(
                csv_path=csv_path,
                symbols=[symbol],
                output_dir=str(symbol_dir),
                registry_path=str(registry_path),
                **(baseline_kwargs or {}),
            )
            champion = result.get("champion") or {}
            row = {
                "symbol": symbol,
                "mode": mode,
                "score": champion.get("score", 0.0),
                "run_id": champion.get("run_id", ""),
                "report_path": result["train_report"]["report_path"],
                "registry_path": result["registry_path"],
            }
        else:
            result = run_search_workflow(
                csv_path=csv_path,
                symbols=[symbol],
                output_dir=str(symbol_dir),
                registry_path=str(registry_path),
                **(search_kwargs or {}),
            )
            champion = result.get("champion") or {}
            row = {
                "symbol": symbol,
                "mode": mode,
                "score": champion.get("score", 0.0),
                "run_id": champion.get("run_id", ""),
                "report_path": result["search_report"]["report_path"],
                "registry_path": result["registry_path"],
            }

        if include_inference:
            inference = predict_with_champion(
                csv_path=csv_path,
                symbols=[symbol],
                registry_path=str(registry_path),
                output_dir=str(symbol_dir),
            )
            prediction = next(iter(inference.get("predictions", [])), {})
            row.update({
                "prediction_report_path": inference.get("report_path", ""),
                "p_up": prediction.get("p_up", 0.0),
                "p_down": prediction.get("p_down", 0.0),
                "edge_score": prediction.get("edge_score", 0.0),
                "confidence": prediction.get("confidence", 0.0),
                "risk_score": prediction.get("risk_score", 1.0),
            })

        rows.append(row)

    rows.sort(key=lambda row: float(row["score"]), reverse=True)
    summary = {
        "generated_at": datetime.now().isoformat(),
        "mode": mode,
        "csv_path": csv_path,
        "symbols": selected,
        "results": rows,
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = base / f"ai_batch_{mode}_{stamp}.json"
    csv_path_out = base / f"ai_batch_{mode}_{stamp}.csv"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with csv_path_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "symbol",
                "mode",
                "score",
                "run_id",
                "report_path",
                "registry_path",
                "prediction_report_path",
                "p_up",
                "p_down",
                "edge_score",
                "confidence",
                "risk_score",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    summary["report_paths"] = {"json": str(json_path), "csv": str(csv_path_out)}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch AI runner across multiple symbols")
    parser.add_argument("--mode", choices=["baseline", "search"], default="baseline")
    parser.add_argument("--csv", default="data/binance_1h_oi_repository.csv")
    parser.add_argument("--symbols", default="ALL")
    parser.add_argument("--output-dir", default="reports/ai_batch")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sequence-length", type=int, default=24)
    parser.add_argument("--prediction-horizon", type=int, default=6)
    parser.add_argument("--return-threshold", type=float, default=0.004)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--decision-threshold", type=float, default=0.5)
    parser.add_argument("--population-size", type=int, default=4)
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--elite-count", type=int, default=2)
    parser.add_argument("--mutation-rate", type=float, default=0.25)
    parser.add_argument("--skip-inference", action="store_true")
    args = parser.parse_args()

    symbols = _parse_symbols(args.symbols, args.csv)
    summary = run_batch(
        mode=args.mode,
        csv_path=args.csv,
        symbols=symbols,
        output_dir=args.output_dir,
        limit=args.limit,
        baseline_kwargs={
            "sequence_length": args.sequence_length,
            "prediction_horizon": args.prediction_horizon,
            "return_threshold": args.return_threshold,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "decision_threshold": args.decision_threshold,
        },
        search_kwargs={
            "population_size": args.population_size,
            "generations": args.generations,
            "elite_count": args.elite_count,
            "mutation_rate": args.mutation_rate,
        },
        include_inference=not args.skip_inference,
    )
    print("\nAI BATCH RUNNER")
    print("=" * 70)
    print(f"Mode:      {args.mode}")
    print(f"Symbols:   {len(summary['results'])}")
    print(f"Top:       {summary['results'][0]['symbol'] if summary['results'] else 'None'}")
    print(f"Report:    {summary['report_paths']['json']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
