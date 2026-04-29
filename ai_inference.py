"""Run champion model inference on the latest market sequences."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ai_features import build_feature_frame
from lstm_model import LSTMClassifier, load_dataset


def _parse_symbols(value: Optional[str]) -> Optional[List[str]]:
    if not value or value.upper() == "ALL":
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def _load_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _resolve_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate
    resolved = candidate.resolve()
    if resolved.exists():
        return resolved
    project_relative = Path(__file__).resolve().parent / candidate
    if project_relative.exists():
        return project_relative
    return candidate


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def load_champion_bundle(registry_path: str = "reports/ai/registry.json") -> Dict[str, Any]:
    registry_real = _resolve_path(registry_path)
    registry = _load_json(str(registry_real))
    champion = registry.get("champion")
    if not champion:
        raise ValueError("No champion model found in registry")
    report_path = _resolve_path(champion["report_path"])
    report = _load_json(str(report_path))
    dataset_path = _resolve_path(report["dataset_path"])
    model_path = _resolve_path(report["model_path"])
    dataset_payload = load_dataset(str(dataset_path))
    model_payload = torch.load(str(model_path), map_location="cpu", weights_only=False)
    train_config = report["train_config"]
    model = LSTMClassifier(
        input_size=len(report["feature_cols"]),
        hidden_size=int(train_config["hidden_size"]),
        num_layers=int(train_config["num_layers"]),
        dropout=float(train_config["dropout"]),
    )
    model.load_state_dict(model_payload["model_state_dict"])
    model.eval()
    return {
        "registry": registry,
        "registry_path": str(registry_real),
        "champion": champion,
        "report": report,
        "dataset": dataset_payload,
        "model": model,
    }


def predict_with_champion(
    csv_path: str,
    symbols: Optional[Sequence[str]] = None,
    registry_path: str = "reports/ai/registry.json",
    output_dir: str = "reports/ai",
) -> Dict[str, Any]:
    bundle = load_champion_bundle(registry_path=registry_path)
    report = bundle["report"]
    dataset = bundle["dataset"]
    model = bundle["model"]
    config = dataset["config"]
    feature_cols = report["feature_cols"]
    sequence_length = int(config["sequence_length"])
    scaler_mean = np.array(dataset["scaler"]["mean"], dtype=np.float32)
    scaler_std = np.array(dataset["scaler"]["std"], dtype=np.float32)

    frame = build_feature_frame(csv_path, symbols=symbols)
    keep_cols = ["symbol", "timestamp", "close"] + feature_cols
    frame = frame.select(keep_cols).drop_nulls()
    target_symbols = symbols or sorted(frame["symbol"].unique().to_list())

    predictions: List[Dict[str, Any]] = []
    with torch.no_grad():
        for symbol in target_symbols:
            rows = frame.filter(frame["symbol"] == symbol).sort("timestamp")
            if len(rows) < sequence_length:
                continue
            tail = rows.tail(sequence_length)
            matrix = tail.select(feature_cols).to_numpy().astype(np.float32)
            if matrix.shape[0] != sequence_length or np.isnan(matrix).any():
                continue
            normalized = (matrix - scaler_mean[0]) / scaler_std[0]
            tensor = torch.tensor(normalized[None, :, :], dtype=torch.float32)
            logits = model(tensor)
            prob_up = float(torch.sigmoid(logits).item())
            last = tail.to_dicts()[-1]
            risk_score = min(
                1.0,
                max(
                    0.0,
                    _safe_float(last.get("atr_pct_14")) * 12.0
                    + abs(_safe_float(last.get("volatility_24"))) * 18.0,
                ),
            )
            predictions.append({
                "symbol": symbol,
                "timestamp": str(last.get("timestamp")),
                "close": _safe_float(last.get("close")),
                "p_up": prob_up,
                "p_down": 1.0 - prob_up,
                "edge_score": (prob_up - 0.5) * 2.0,
                "confidence": abs(prob_up - 0.5) * 2.0,
                "risk_score": risk_score,
                "latest_features": {
                    "ret_1": _safe_float(last.get("ret_1")),
                    "volume_ratio_24": _safe_float(last.get("volume_ratio_24")),
                    "oi_ratio_6": _safe_float(last.get("oi_ratio_6")),
                    "atr_pct_14": _safe_float(last.get("atr_pct_14")),
                    "volatility_24": _safe_float(last.get("volatility_24")),
                },
            })

    result = {
        "generated_at": datetime.now().isoformat(),
        "registry_path": bundle["registry_path"],
        "champion_run_id": bundle["champion"]["run_id"],
        "champion_score": bundle["champion"]["score"],
        "dataset_path": report["dataset_path"],
        "symbols": [item["symbol"] for item in predictions],
        "predictions": predictions,
    }
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / f"ai_predictions_{datetime.now():%Y%m%d_%H%M%S}.json"
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    result["report_path"] = str(output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run champion AI inference on latest bars")
    parser.add_argument("--csv", default="data/binance_1h_oi_repository.csv")
    parser.add_argument("--symbols", default="ALL")
    parser.add_argument("--registry", default="reports/ai/registry.json")
    parser.add_argument("--output-dir", default="reports/ai")
    args = parser.parse_args()

    result = predict_with_champion(
        csv_path=args.csv,
        symbols=_parse_symbols(args.symbols),
        registry_path=args.registry,
        output_dir=args.output_dir,
    )
    print("\nAI INFERENCE")
    print("=" * 70)
    print(f"Champion:  {result['champion_run_id']}")
    print(f"Score:     {result['champion_score']:.4f}")
    print(f"Symbols:   {len(result['predictions'])}")
    print(f"Report:    {result['report_path']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
