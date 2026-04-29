"""PyTorch LSTM baseline for directional crypto classification."""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class LSTMTrainConfig:
    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.1
    learning_rate: float = 1e-3
    batch_size: int = 64
    epochs: int = 8
    decision_threshold: float = 0.5
    seed: int = 42


class LSTMClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        last_hidden = output[:, -1, :]
        return self.head(last_hidden).squeeze(-1)


def load_dataset(dataset_path: str) -> Dict[str, Any]:
    return torch.load(dataset_path, map_location="cpu", weights_only=False)


def _make_loader(x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


def _eval_split(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    threshold: float,
    criterion: nn.Module,
) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = float(criterion(logits, y).item())
        probs = torch.sigmoid(logits).cpu().numpy()
        labels = y.cpu().numpy()
    preds = (probs >= threshold).astype(np.int64)
    metrics = {
        "loss": loss,
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
    }
    try:
        metrics["auc"] = float(roc_auc_score(labels, probs))
    except ValueError:
        metrics["auc"] = 0.5
    return metrics


def train_lstm_from_dataset(
    dataset_path: str,
    output_dir: str = "reports/ai",
    config: Optional[LSTMTrainConfig] = None,
    run_name: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = config or LSTMTrainConfig()
    set_seed(cfg.seed)
    payload = load_dataset(dataset_path)
    x_train = payload["splits"]["train"]["x"]
    y_train = payload["splits"]["train"]["y"]
    x_val = payload["splits"]["val"]["x"]
    y_val = payload["splits"]["val"]["y"]
    x_test = payload["splits"]["test"]["x"]
    y_test = payload["splits"]["test"]["y"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMClassifier(
        input_size=int(x_train.shape[-1]),
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    train_loader = _make_loader(x_train, y_train, cfg.batch_size, shuffle=True)

    x_val_device = x_val.to(device)
    y_val_device = y_val.to(device)
    x_test_device = x_test.to(device)
    y_test_device = y_test.to(device)

    best_state = None
    best_val_f1 = -1.0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        train_metrics = _eval_split(model, x_train.to(device), y_train.to(device), cfg.decision_threshold, criterion)
        val_metrics = _eval_split(model, x_val_device, y_val_device, cfg.decision_threshold, criterion)
        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else 0.0,
            "train_f1": train_metrics["f1"],
            "val_f1": val_metrics["f1"],
            "val_auc": val_metrics["auc"],
        })
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    train_metrics = _eval_split(model, x_train.to(device), y_train.to(device), cfg.decision_threshold, criterion)
    val_metrics = _eval_split(model, x_val_device, y_val_device, cfg.decision_threshold, criterion)
    test_metrics = _eval_split(model, x_test_device, y_test_device, cfg.decision_threshold, criterion)
    score = val_metrics["f1"] * 0.45 + test_metrics["f1"] * 0.35 + test_metrics["auc"] * 0.20

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = run_name or f"lstm_run_{stamp}"
    model_path = out_dir / f"{run_id}.pt"
    report_path = out_dir / f"{run_id}.json"
    history_path = out_dir / f"{run_id}_history.csv"
    torch.save({
        "model_state_dict": model.state_dict(),
        "train_config": asdict(cfg),
        "feature_cols": payload["feature_cols"],
        "dataset_path": dataset_path,
    }, model_path)
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "train_f1", "val_f1", "val_auc"])
        writer.writeheader()
        writer.writerows(history)

    report = {
        "generated_at": datetime.now().isoformat(),
        "run_id": run_id,
        "dataset_path": dataset_path,
        "model_path": str(model_path),
        "history_path": str(history_path),
        "train_config": asdict(cfg),
        "feature_cols": payload["feature_cols"],
        "metrics": {
            "train": train_metrics,
            "validation": val_metrics,
            "test": test_metrics,
        },
        "score": score,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LSTM baseline from prepared dataset")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", default="reports/ai")
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--decision-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = train_lstm_from_dataset(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        config=LSTMTrainConfig(
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            epochs=args.epochs,
            decision_threshold=args.decision_threshold,
            seed=args.seed,
        ),
    )
    print("\nLSTM BASELINE")
    print("=" * 70)
    print(f"Score:      {report['score']:.4f}")
    print(f"Model:      {report['model_path']}")
    print(f"Report:     {report['report_path']}")
    print(f"Val F1:     {report['metrics']['validation']['f1']:.4f}")
    print(f"Test AUC:   {report['metrics']['test']['auc']:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
