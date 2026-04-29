"""Governance state for the retained mainline trading workflow.

This module keeps a lightweight control layer above the execution engine.
The current goal is not to forecast returns, but to decide whether the
system should be in:

1. active mode: new entries are allowed
2. managed_only mode: only position management / closes are allowed

The gate is intentionally conservative. It blocks new entries when:
- exchange orphan positions were detected
- recent research produced an empty watchlist
- recent cycles are failing repeatedly
- the latest network health check was unhealthy
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_GOVERNANCE_PATH = "reports/mainline_governance_state.json"
MAX_HISTORY = 40


def load_governance_state(path: str = DEFAULT_GOVERNANCE_PATH) -> Dict[str, Any]:
    source = Path(path)
    if not source.exists():
        return {
            "updated_at": None,
            "mode": "active",
            "allow_new_entries": True,
            "reasons": [],
            "metrics": {
                "consecutive_error_cycles": 0,
                "last_cycle": 0,
                "last_network_healthy": None,
                "last_orphan_count": 0,
                "unresolved_orphans": False,
                "latest_research_watchlist_candidates": None,
            },
            "history": [],
        }
    return json.loads(source.read_text(encoding="utf-8"))


def save_governance_state(state: Dict[str, Any], path: str = DEFAULT_GOVERNANCE_PATH) -> str:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now().isoformat()
    output.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(output)


def current_entry_policy(state: Dict[str, Any]) -> Dict[str, Any]:
    reasons = list(state.get("reasons", []))
    allow_new_entries = not reasons
    return {
        "mode": "active" if allow_new_entries else "managed_only",
        "allow_new_entries": allow_new_entries,
        "reasons": reasons,
        "max_new_positions_per_cycle": 1 if allow_new_entries else 0,
    }


def summarize_cycle_for_governance(payload: Dict[str, Any]) -> Dict[str, Any]:
    result = payload.get("result") or {}
    mode = str(payload.get("mode") or "")
    status = str(payload.get("status") or "")

    network = result.get("network_diagnostics")
    if network is None and isinstance(result.get("steps"), dict):
        network = result["steps"].get("network_diagnostics")

    execution = result.get("execution")
    if execution is None and isinstance(result.get("steps"), dict):
        execution = result["steps"].get("execution")

    trade_result = result.get("trade_result")
    if trade_result is None and execution:
        trade_report_path = execution.get("report_path")
        if trade_report_path and Path(trade_report_path).exists():
            trade_result = json.loads(Path(trade_report_path).read_text(encoding="utf-8"))

    watchlist_candidates = None
    if isinstance(result.get("steps"), dict) and isinstance(result["steps"].get("watchlist"), dict):
        watchlist_candidates = result["steps"]["watchlist"].get("candidate_count")

    orphan_count = 0
    if trade_result:
        orphan_count = sum(
            1
            for action in trade_result.get("actions", [])
            if str(action.get("action")) == "SYNC_ORPHAN_EXCHANGE"
        )

    summary = {
        "generated_at": payload.get("generated_at"),
        "cycle": payload.get("cycle"),
        "status": status,
        "mode": mode,
        "watchlist_candidate_count": watchlist_candidates,
        "network_healthy": None,
        "orphan_count": orphan_count,
        "action_count": execution.get("action_count", 0) if execution else 0,
        "open_position_count": execution.get("open_position_count", 0) if execution else 0,
    }
    if network:
        net_summary = network.get("summary", {})
        summary["network_healthy"] = bool(net_summary.get("private_ok_with_proxy")) and bool(net_summary.get("ccxt_ok_with_proxy"))
    return summary


def update_governance_state(
    state: Dict[str, Any],
    cycle_summary: Dict[str, Any],
) -> Dict[str, Any]:
    metrics = dict(state.get("metrics", {}))
    history: List[Dict[str, Any]] = list(state.get("history", []))

    if cycle_summary.get("status") == "ok":
        metrics["consecutive_error_cycles"] = 0
    else:
        metrics["consecutive_error_cycles"] = int(metrics.get("consecutive_error_cycles", 0)) + 1

    metrics["last_cycle"] = int(cycle_summary.get("cycle") or 0)
    if cycle_summary.get("network_healthy") is not None:
        metrics["last_network_healthy"] = bool(cycle_summary.get("network_healthy"))

    orphan_count = int(cycle_summary.get("orphan_count") or 0)
    metrics["last_orphan_count"] = orphan_count
    if orphan_count > 0:
        metrics["unresolved_orphans"] = True
    elif cycle_summary.get("status") == "ok":
        metrics["unresolved_orphans"] = False

    if cycle_summary.get("mode") == "research_and_execute" and cycle_summary.get("watchlist_candidate_count") is not None:
        metrics["latest_research_watchlist_candidates"] = int(cycle_summary.get("watchlist_candidate_count") or 0)

    reasons: List[str] = []
    if int(metrics.get("consecutive_error_cycles", 0)) >= 2:
        reasons.append("consecutive_errors")
    if bool(metrics.get("unresolved_orphans")):
        reasons.append("exchange_orphans_detected")
    latest_candidates = metrics.get("latest_research_watchlist_candidates")
    if latest_candidates == 0:
        reasons.append("empty_research_watchlist")
    last_network_healthy = metrics.get("last_network_healthy")
    if last_network_healthy is False:
        reasons.append("network_unhealthy")

    state["metrics"] = metrics
    state["reasons"] = reasons
    state["allow_new_entries"] = len(reasons) == 0
    state["mode"] = "active" if state["allow_new_entries"] else "managed_only"

    history.append(cycle_summary)
    state["history"] = history[-MAX_HISTORY:]
    return state
