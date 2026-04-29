"""Generate evolution guidance from trade memory and current strategy registry."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Set

from strategy_lab import load_strategy_registry
from trade_memory import summarize_trade_memory


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def build_evolution_report(
    memory_dir: str = "reports/trade_memory",
    strategy_registry_path: str = "reports/strategy_lab/strategy_registry.json",
    min_closed_trades: int = 3,
    negative_pnl_threshold: float = -5.0,
    cooldown_negative_pnl_threshold: float = -0.5,
    cooldown_reversal_threshold: float = 0.40,
    execution_pause_negative_pnl_threshold: float = -1.0,
    execution_pause_reversal_threshold: float = 0.30,
) -> Dict[str, Any]:
    memory = summarize_trade_memory(memory_dir=memory_dir)
    registry = load_strategy_registry(strategy_registry_path)

    retrain_symbols: List[Dict[str, Any]] = []
    disable_symbols: List[Dict[str, Any]] = []
    cooldown_symbols: List[Dict[str, Any]] = []
    execution_pause_symbols: List[Dict[str, Any]] = []
    keep_symbols: List[Dict[str, Any]] = []
    for row in memory.get("symbols", []):
        closes = int(row.get("closes") or 0)
        realized_pnl = _safe_float(row.get("realized_pnl"))
        signal_reversal_rate = _safe_float(row.get("signal_reversal_rate"))
        symbol_report = {
            "symbol": row.get("symbol"),
            "closes": closes,
            "realized_pnl": realized_pnl,
            "win_rate": row.get("win_rate"),
            "signal_reversal_rate": signal_reversal_rate,
            "avg_hold_bars": row.get("avg_hold_bars"),
            "close_reasons": row.get("close_reasons", {}),
        }
        if closes >= min_closed_trades and realized_pnl <= negative_pnl_threshold:
            disable_symbols.append(symbol_report)
        elif closes >= min_closed_trades and realized_pnl < 0:
            retrain_symbols.append(symbol_report)
            if realized_pnl <= cooldown_negative_pnl_threshold or signal_reversal_rate >= cooldown_reversal_threshold:
                cooldown_symbols.append(symbol_report)
        elif closes >= min_closed_trades and signal_reversal_rate >= cooldown_reversal_threshold:
            cooldown_symbols.append(symbol_report)
        else:
            keep_symbols.append(symbol_report)

        if closes >= min_closed_trades and (
            realized_pnl <= execution_pause_negative_pnl_threshold
            or (realized_pnl < 0 and signal_reversal_rate >= execution_pause_reversal_threshold)
        ):
            execution_pause_symbols.append(symbol_report)

    summary = {
        "generated_at": datetime.now().isoformat(),
        "memory_dir": memory_dir,
        "strategy_registry_path": strategy_registry_path,
        "champion": (registry or {}).get("champion"),
        "memory_summary": {
            "processed_report_count": memory.get("processed_report_count"),
            "realized_pnl": memory.get("realized_pnl"),
            "close_reasons": memory.get("close_reasons", {}),
        },
        "recommendations": {
            "retrain_symbols": retrain_symbols,
            "disable_symbols": disable_symbols,
            "cooldown_symbols": cooldown_symbols,
            "execution_pause_symbols": execution_pause_symbols,
            "keep_symbols": keep_symbols,
        },
        "policy": {
            "min_closed_trades": min_closed_trades,
            "negative_pnl_threshold": negative_pnl_threshold,
            "cooldown_negative_pnl_threshold": cooldown_negative_pnl_threshold,
            "cooldown_reversal_threshold": cooldown_reversal_threshold,
            "execution_pause_negative_pnl_threshold": execution_pause_negative_pnl_threshold,
            "execution_pause_reversal_threshold": execution_pause_reversal_threshold,
        },
    }
    return summary


def extract_recommendation_symbols(
    report: Dict[str, Any],
    key: str,
) -> Set[str]:
    rows = ((report or {}).get("recommendations", {}) or {}).get(key, []) or []
    return {
        str(row.get("symbol")).strip()
        for row in rows
        if str(row.get("symbol", "")).strip()
    }


def export_evolution_report(
    report: Dict[str, Any],
    output_dir: str = "reports/evolution",
) -> str:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"evolution_report_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build evolution guidance from live trade memory")
    parser.add_argument("--memory-dir", default="reports/trade_memory")
    parser.add_argument("--strategy-registry", default="reports/strategy_lab/strategy_registry.json")
    parser.add_argument("--output-dir", default="reports/evolution")
    parser.add_argument("--min-closed-trades", type=int, default=3)
    parser.add_argument("--negative-pnl-threshold", type=float, default=-5.0)
    args = parser.parse_args()

    report = build_evolution_report(
        memory_dir=args.memory_dir,
        strategy_registry_path=args.strategy_registry,
        min_closed_trades=args.min_closed_trades,
        negative_pnl_threshold=args.negative_pnl_threshold,
    )
    path = export_evolution_report(report, output_dir=args.output_dir)

    print("\nEVOLUTION CONTROLLER")
    print("=" * 70)
    print(f"Champion:      {((report.get('champion') or {}).get('name') or 'None')}")
    print(f"Realized PnL:  {report['memory_summary']['realized_pnl']}")
    print(f"Retrain:       {[row['symbol'] for row in report['recommendations']['retrain_symbols']]}")
    print(f"Disable:       {[row['symbol'] for row in report['recommendations']['disable_symbols']]}")
    print(f"Cooldown:      {[row['symbol'] for row in report['recommendations']['cooldown_symbols']]}")
    print(f"Report:        {path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
