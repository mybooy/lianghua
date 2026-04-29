"""Genetic search over LSTM and dataset hyperparameters."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ai_features import FeatureStoreConfig, build_sequence_dataset
from lstm_model import LSTMTrainConfig, train_lstm_from_dataset


SEARCH_SPACE: Dict[str, List[Any]] = {
    "sequence_length": [24, 36, 48],
    "prediction_horizon": [3, 6, 12],
    "return_threshold": [0.003, 0.004, 0.006],
    "hidden_size": [16, 32, 64],
    "num_layers": [1, 2],
    "dropout": [0.0, 0.1, 0.2],
    "learning_rate": [1e-3, 5e-4],
    "batch_size": [32, 64],
    "epochs": [4, 6],
    "decision_threshold": [0.5, 0.55, 0.6],
}


def _candidate_id(candidate: Dict[str, Any]) -> str:
    keys = sorted(candidate.keys())
    return "_".join(f"{key}-{candidate[key]}" for key in keys)


def _random_candidate() -> Dict[str, Any]:
    return {key: random.choice(values) for key, values in SEARCH_SPACE.items()}


def _mutate(candidate: Dict[str, Any], mutation_rate: float) -> Dict[str, Any]:
    updated = dict(candidate)
    for key, values in SEARCH_SPACE.items():
        if random.random() < mutation_rate:
            updated[key] = random.choice(values)
    return updated


def _crossover(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {key: random.choice([a[key], b[key]]) for key in SEARCH_SPACE}


def run_ga_search(
    csv_path: str,
    symbols: Optional[List[str]],
    output_dir: str = "reports/ai",
    population_size: int = 6,
    generations: int = 3,
    elite_count: int = 2,
    mutation_rate: float = 0.25,
    seed: int = 42,
) -> Dict[str, Any]:
    random.seed(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_cache: Dict[Tuple[int, int, float], str] = {}
    evaluations: Dict[str, Dict[str, Any]] = {}
    population = [_random_candidate() for _ in range(population_size)]
    history: List[Dict[str, Any]] = []

    def evaluate(candidate: Dict[str, Any]) -> Dict[str, Any]:
        key = (
            int(candidate["sequence_length"]),
            int(candidate["prediction_horizon"]),
            float(candidate["return_threshold"]),
        )
        candidate_key = _candidate_id(candidate)
        if candidate_key in evaluations:
            return evaluations[candidate_key]
        if key not in dataset_cache:
            dataset_result = build_sequence_dataset(
                csv_path=csv_path,
                symbols=symbols,
                output_dir=str(out_dir),
                config=FeatureStoreConfig(
                    sequence_length=key[0],
                    prediction_horizon=key[1],
                    return_threshold=key[2],
                ),
            )
            dataset_cache[key] = str(dataset_result["dataset_path"])
        report = train_lstm_from_dataset(
            dataset_path=dataset_cache[key],
            output_dir=str(out_dir),
            config=LSTMTrainConfig(
                hidden_size=int(candidate["hidden_size"]),
                num_layers=int(candidate["num_layers"]),
                dropout=float(candidate["dropout"]),
                learning_rate=float(candidate["learning_rate"]),
                batch_size=int(candidate["batch_size"]),
                epochs=int(candidate["epochs"]),
                decision_threshold=float(candidate["decision_threshold"]),
                seed=seed,
            ),
            run_name=f"ga_{candidate_key}_{datetime.now():%Y%m%d_%H%M%S}",
        )
        report["candidate"] = dict(candidate)
        evaluations[candidate_key] = report
        return report

    for generation in range(generations):
        generation_reports = [evaluate(candidate) for candidate in population]
        generation_reports.sort(key=lambda row: row["score"], reverse=True)
        history.append({
            "generation": generation,
            "best_score": generation_reports[0]["score"],
            "best_candidate": generation_reports[0]["candidate"],
            "population_scores": [row["score"] for row in generation_reports],
        })
        elites = [dict(item["candidate"]) for item in generation_reports[:elite_count]]
        next_population = list(elites)
        while len(next_population) < population_size:
            parent_a, parent_b = random.sample(elites if len(elites) >= 2 else population, 2)
            child = _crossover(parent_a, parent_b)
            child = _mutate(child, mutation_rate=mutation_rate)
            next_population.append(child)
        population = next_population

    best_report = max(evaluations.values(), key=lambda row: row["score"])
    final_report = {
        "generated_at": datetime.now().isoformat(),
        "csv_path": csv_path,
        "symbols": symbols or ["ALL"],
        "population_size": population_size,
        "generations": generations,
        "elite_count": elite_count,
        "mutation_rate": mutation_rate,
        "seed": seed,
        "best_candidate": best_report["candidate"],
        "best_score": best_report["score"],
        "best_model_report": best_report["report_path"],
        "history": history,
        "evaluations": [
            {
                "candidate": report["candidate"],
                "score": report["score"],
                "report_path": report["report_path"],
                "validation_f1": report["metrics"]["validation"]["f1"],
                "test_auc": report["metrics"]["test"]["auc"],
            }
            for report in sorted(evaluations.values(), key=lambda row: row["score"], reverse=True)
        ],
    }
    report_path = out_dir / f"ga_search_{datetime.now():%Y%m%d_%H%M%S}.json"
    report_path.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    final_report["report_path"] = str(report_path)
    return final_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GA search for LSTM model and dataset parameters")
    parser.add_argument("--csv", default="data/binance_1h_oi_repository.csv")
    parser.add_argument("--symbols", default="ALL")
    parser.add_argument("--output-dir", default="reports/ai")
    parser.add_argument("--population-size", type=int, default=4)
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--elite-count", type=int, default=2)
    parser.add_argument("--mutation-rate", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    symbols = None if args.symbols.upper() == "ALL" else [item.strip() for item in args.symbols.split(",") if item.strip()]
    report = run_ga_search(
        csv_path=args.csv,
        symbols=symbols,
        output_dir=args.output_dir,
        population_size=args.population_size,
        generations=args.generations,
        elite_count=args.elite_count,
        mutation_rate=args.mutation_rate,
        seed=args.seed,
    )
    print("\nGA SEARCH")
    print("=" * 70)
    print(f"Best score:   {report['best_score']:.4f}")
    print(f"Candidate:    {report['best_candidate']}")
    print(f"Report:       {report['report_path']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
