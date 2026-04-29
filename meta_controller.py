"""Champion-challenger registry for AI model evolution."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


def _load_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def update_registry(
    candidate_report_path: str,
    registry_path: str = "reports/ai/registry.json",
    min_improvement: float = 0.02,
) -> Dict[str, Any]:
    candidate_report_abs = str(Path(candidate_report_path).resolve())
    candidate = _load_json(candidate_report_abs)
    registry_file = Path(registry_path)
    registry_file.parent.mkdir(parents=True, exist_ok=True)
    if registry_file.exists():
        registry = _load_json(str(registry_file))
    else:
        registry = {
            "created_at": datetime.now().isoformat(),
            "champion": None,
            "challengers": [],
            "history": [],
        }

    champion = registry.get("champion")
    champion_score = float(champion.get("score", 0.0)) if champion else None
    candidate_score = float(candidate.get("score", 0.0))
    promoted = False
    reason = "first_model"
    if champion is None:
        promoted = True
    else:
        threshold = champion_score * (1.0 + min_improvement)
        if candidate_score > threshold:
            promoted = True
            reason = "score_improved"
        else:
            reason = "kept_as_challenger"

    entry = {
        "timestamp": datetime.now().isoformat(),
        "candidate_report_path": candidate_report_abs,
        "candidate_score": candidate_score,
        "previous_champion_score": champion_score,
        "promoted": promoted,
        "reason": reason,
    }
    registry.setdefault("history", []).append(entry)
    candidate_entry = {
        "run_id": candidate.get("run_id") or Path(candidate_report_path).stem,
        "score": candidate_score,
        "report_path": candidate_report_abs,
        "model_path": str(Path(candidate.get("model_path")).resolve()) if candidate.get("model_path") else None,
        "metrics": candidate.get("metrics", {}),
        "train_config": candidate.get("train_config", {}),
        "updated_at": datetime.now().isoformat(),
    }
    if promoted:
        if champion is not None:
            registry.setdefault("challengers", []).append(champion)
        registry["champion"] = candidate_entry
    else:
        registry.setdefault("challengers", []).append(candidate_entry)

    registry_file.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    registry["registry_path"] = str(registry_file)
    registry["last_update"] = entry
    return registry


def main() -> None:
    parser = argparse.ArgumentParser(description="Update AI champion-challenger registry")
    parser.add_argument("--candidate-report", required=True)
    parser.add_argument("--registry", default="reports/ai/registry.json")
    parser.add_argument("--min-improvement", type=float, default=0.02)
    args = parser.parse_args()

    registry = update_registry(
        candidate_report_path=args.candidate_report,
        registry_path=args.registry,
        min_improvement=args.min_improvement,
    )
    print("\nMETA CONTROLLER")
    print("=" * 70)
    print(f"Champion:    {(registry.get('champion') or {}).get('run_id', 'None')}")
    print(f"Promoted:    {registry['last_update']['promoted']}")
    print(f"Reason:      {registry['last_update']['reason']}")
    print(f"Registry:    {registry['registry_path']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
