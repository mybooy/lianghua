"""Orchestrate AI feature, training, GA search, and registry updates."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from ai_features import FeatureStoreConfig, build_sequence_dataset
from ga_search import run_ga_search
from lstm_model import LSTMTrainConfig, train_lstm_from_dataset
from meta_controller import update_registry


def _parse_symbols(value: str) -> Optional[List[str]]:
    if not value or value.upper() == "ALL":
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def run_baseline_workflow(
    csv_path: str,
    symbols: Optional[List[str]],
    output_dir: str,
    sequence_length: int,
    prediction_horizon: int,
    return_threshold: float,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    learning_rate: float,
    batch_size: int,
    epochs: int,
    decision_threshold: float,
    registry_path: str = "reports/ai/registry.json",
) -> Dict[str, object]:
    dataset_result = build_sequence_dataset(
        csv_path=csv_path,
        symbols=symbols,
        output_dir=output_dir,
        config=FeatureStoreConfig(
            sequence_length=sequence_length,
            prediction_horizon=prediction_horizon,
            return_threshold=return_threshold,
        ),
    )
    train_report = train_lstm_from_dataset(
        dataset_path=str(dataset_result["dataset_path"]),
        output_dir=output_dir,
        config=LSTMTrainConfig(
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            learning_rate=learning_rate,
            batch_size=batch_size,
            epochs=epochs,
            decision_threshold=decision_threshold,
        ),
    )
    registry = update_registry(train_report["report_path"], registry_path=registry_path)
    result = {
        "generated_at": datetime.now().isoformat(),
        "mode": "baseline",
        "dataset": dataset_result,
        "train_report": train_report,
        "registry_path": registry["registry_path"],
        "champion": registry.get("champion"),
    }
    return result


def run_search_workflow(
    csv_path: str,
    symbols: Optional[List[str]],
    output_dir: str,
    population_size: int,
    generations: int,
    elite_count: int,
    mutation_rate: float,
    registry_path: str = "reports/ai/registry.json",
) -> Dict[str, object]:
    search_report = run_ga_search(
        csv_path=csv_path,
        symbols=symbols,
        output_dir=output_dir,
        population_size=population_size,
        generations=generations,
        elite_count=elite_count,
        mutation_rate=mutation_rate,
    )
    registry = update_registry(search_report["best_model_report"], registry_path=registry_path)
    result = {
        "generated_at": datetime.now().isoformat(),
        "mode": "search",
        "search_report": search_report,
        "registry_path": registry["registry_path"],
        "champion": registry.get("champion"),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="AI workflow for adaptive crypto research")
    parser.add_argument("--mode", choices=["baseline", "search"], default="baseline")
    parser.add_argument("--csv", default="data/binance_1h_oi_repository.csv")
    parser.add_argument("--symbols", default="ALL")
    parser.add_argument("--output-dir", default="reports/ai")
    parser.add_argument("--sequence-length", type=int, default=24)
    parser.add_argument("--prediction-horizon", type=int, default=6)
    parser.add_argument("--return-threshold", type=float, default=0.004)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--decision-threshold", type=float, default=0.5)
    parser.add_argument("--population-size", type=int, default=4)
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--elite-count", type=int, default=2)
    parser.add_argument("--mutation-rate", type=float, default=0.25)
    parser.add_argument("--registry", default="reports/ai/registry.json")
    args = parser.parse_args()

    symbols = _parse_symbols(args.symbols)
    if args.mode == "baseline":
        result = run_baseline_workflow(
            csv_path=args.csv,
            symbols=symbols,
            output_dir=args.output_dir,
            sequence_length=args.sequence_length,
            prediction_horizon=args.prediction_horizon,
            return_threshold=args.return_threshold,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            epochs=args.epochs,
            decision_threshold=args.decision_threshold,
            registry_path=args.registry,
        )
    else:
        result = run_search_workflow(
            csv_path=args.csv,
            symbols=symbols,
            output_dir=args.output_dir,
            population_size=args.population_size,
            generations=args.generations,
            elite_count=args.elite_count,
            mutation_rate=args.mutation_rate,
            registry_path=args.registry,
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"ai_workflow_{args.mode}_{datetime.now():%Y%m%d_%H%M%S}.json"
    summary_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nAI WORKFLOW")
    print("=" * 70)
    print(f"Mode:        {args.mode}")
    print(f"Summary:     {summary_path}")
    champion = result.get("champion") or {}
    print(f"Champion:    {champion.get('run_id', 'None')}")
    print(f"Score:       {champion.get('score', 0.0):.4f}" if champion else "Score:       N/A")
    print("=" * 70)


if __name__ == "__main__":
    main()
