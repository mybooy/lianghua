"""Champion/challenger governance for the mainline strategy registry."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

REVERSAL_REASONS = {
    "signal_reversal_or_none",
    "signal_reversal_confirmed",
    "signal_lost_after_min_hold",
    "signal_reversal_after_min_hold",
}


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value in ("", None):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _candidate_signature(candidate: Optional[Dict[str, Any]]) -> str:
    row = candidate or {}
    payload = {
        "name": row.get("name"),
        "family": row.get("family"),
        "config": row.get("config") or {},
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _governance_metrics(memory_summary: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    summary = memory_summary or {}
    close_event_count = _safe_int(summary.get("close_event_count"))
    close_reasons = summary.get("close_reasons", {}) or {}
    signal_reversal_count = sum(_safe_int(close_reasons.get(reason)) for reason in REVERSAL_REASONS)
    signal_reversal_rate = (
        signal_reversal_count / close_event_count if close_event_count > 0 else 0.0
    )
    strategies = summary.get("strategies", []) or []
    top_strategy = strategies[0] if strategies else {}
    return {
        "realized_pnl": _safe_float(summary.get("realized_pnl")),
        "close_event_count": close_event_count,
        "signal_reversal_count": signal_reversal_count,
        "signal_reversal_rate": signal_reversal_rate,
        "partial_take_profit_count": _safe_int(summary.get("partial_take_profit_count")),
        "break_even_armed_count": _safe_int(summary.get("break_even_armed_count")),
        "avg_hold_bars": _safe_float(top_strategy.get("avg_hold_bars")),
        "processed_report_count": _safe_int(summary.get("processed_report_count")),
    }


def _default_registry() -> Dict[str, Any]:
    return {
        "generated_at": None,
        "active_champion": None,
        "latest_lab_champion": None,
        "latest_lab_challengers": [],
        "shadow_runs": [],
        "shadow_history": [],
        "shadow_evaluation": {},
        "promotion_evaluation": {},
        "strategies": [],
        "last_decision": None,
        "history": [],
        "governance_metrics": {},
        "auto_retrain": {},
    }


def load_champion_registry(
    path: str = "reports/strategy_lab/champion_registry.json",
) -> Dict[str, Any]:
    registry_path = Path(path)
    if not registry_path.exists():
        return _default_registry()
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    default = _default_registry()
    default.update(payload)
    return default


def _shadow_run_metrics(row: Dict[str, Any]) -> Dict[str, Any]:
    actions = row.get("actions", []) or []
    closed_this_cycle = sum(1 for item in actions if str(item.get("reason")) == "closed_this_cycle")
    signal_reversal = sum(1 for item in actions if str(item.get("reason")) in REVERSAL_REASONS)
    stop_loss = sum(1 for item in actions if str(item.get("reason")) == "STOP_LOSS")
    top_candidates = row.get("top_candidates", []) or []
    memory_summary = row.get("shadow_memory_summary", {}) or {}
    avg_top_score = (
        sum(_safe_float(item.get("score")) for item in top_candidates) / len(top_candidates)
        if top_candidates else 0.0
    )
    actionable = _safe_int(row.get("candidate_count")) > 0 and _safe_int(row.get("open_position_count")) > 0
    realized_pnl = _safe_float(memory_summary.get("realized_pnl"))
    close_event_count = _safe_int(memory_summary.get("close_event_count"))
    reversal_rate = _safe_float(memory_summary.get("close_reasons", {}).get("signal_reversal_or_none"))
    if close_event_count > 0:
        reversal_count = sum(_safe_int((memory_summary.get("close_reasons") or {}).get(reason)) for reason in REVERSAL_REASONS)
        reversal_rate = reversal_count / close_event_count
    avg_hold_bars = 0.0
    strategy_rows = memory_summary.get("strategies", []) or []
    if strategy_rows:
        avg_hold_bars = _safe_float(strategy_rows[0].get("avg_hold_bars"))
    healthy = actionable and closed_this_cycle == 0 and reversal_rate <= 0.35 and stop_loss <= 1
    return {
        "candidate_count": _safe_int(row.get("candidate_count")),
        "open_position_count": _safe_int(row.get("open_position_count")),
        "action_count": _safe_int(row.get("action_count")),
        "closed_this_cycle_count": closed_this_cycle,
        "signal_reversal_count": signal_reversal,
        "signal_reversal_rate": reversal_rate,
        "stop_loss_count": stop_loss,
        "avg_top_candidate_score": avg_top_score,
        "realized_pnl": realized_pnl,
        "close_event_count": close_event_count,
        "avg_hold_bars": avg_hold_bars,
        "actionable": actionable,
        "healthy": healthy,
    }


def _evaluate_shadow_history(
    history: List[Dict[str, Any]],
    *,
    min_runs_for_probation: int = 2,
    min_avg_score_for_probation: float = 0.45,
    min_shadow_realized_pnl: float = 0.0,
    max_shadow_reversal_rate: float = 0.35,
    min_shadow_avg_hold_bars: float = 3.0,
) -> Dict[str, Any]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in history:
        name = str(row.get("name", "")).strip()
        if not name:
            continue
        grouped.setdefault(name, []).append(row)

    evaluations: Dict[str, Any] = {}
    for name, rows in grouped.items():
        recent = rows[-max(1, min_runs_for_probation):]
        healthy_runs = sum(1 for row in recent if bool((row.get("metrics") or {}).get("healthy")))
        actionable_runs = sum(1 for row in recent if bool((row.get("metrics") or {}).get("actionable")))
        avg_score = (
            sum(_safe_float((row.get("metrics") or {}).get("avg_top_candidate_score")) for row in recent) / len(recent)
            if recent else 0.0
        )
        avg_realized_pnl = (
            sum(_safe_float((row.get("metrics") or {}).get("realized_pnl")) for row in recent) / len(recent)
            if recent else 0.0
        )
        avg_reversal_rate = (
            sum(_safe_float((row.get("metrics") or {}).get("signal_reversal_rate")) for row in recent) / len(recent)
            if recent else 0.0
        )
        avg_hold_bars = (
            sum(_safe_float((row.get("metrics") or {}).get("avg_hold_bars")) for row in recent) / len(recent)
            if recent else 0.0
        )
        probation_eligible = (
            len(recent) >= min_runs_for_probation
            and healthy_runs >= min_runs_for_probation
            and actionable_runs >= min_runs_for_probation
            and avg_score >= min_avg_score_for_probation
            and avg_realized_pnl >= min_shadow_realized_pnl
            and avg_reversal_rate <= max_shadow_reversal_rate
            and avg_hold_bars >= min_shadow_avg_hold_bars
        )
        evaluations[name] = {
            "recent_runs": len(recent),
            "healthy_runs": healthy_runs,
            "actionable_runs": actionable_runs,
            "avg_top_candidate_score": avg_score,
            "avg_realized_pnl": avg_realized_pnl,
            "avg_signal_reversal_rate": avg_reversal_rate,
            "avg_hold_bars": avg_hold_bars,
            "probation_eligible": probation_eligible,
        }
    return {
        "policy": {
            "min_runs_for_probation": min_runs_for_probation,
            "min_avg_score_for_probation": min_avg_score_for_probation,
            "min_shadow_realized_pnl": min_shadow_realized_pnl,
            "max_shadow_reversal_rate": max_shadow_reversal_rate,
            "min_shadow_avg_hold_bars": min_shadow_avg_hold_bars,
        },
        "by_strategy": evaluations,
    }


def _upsert_strategy_rows(
    strategies: List[Dict[str, Any]],
    *,
    active_name: Optional[str],
    retired_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    refreshed: List[Dict[str, Any]] = []
    for row in strategies or []:
        updated = deepcopy(row)
        name = str(updated.get("name") or "")
        if active_name and name == active_name:
            updated["status"] = "ACTIVE"
            updated["updated_at"] = datetime.now().isoformat()
        elif retired_name and name == retired_name:
            updated["status"] = "RETIRED"
            updated["updated_at"] = datetime.now().isoformat()
        refreshed.append(updated)
    return refreshed


def _build_decision(
    action: str,
    reason: str,
    incumbent: Optional[Dict[str, Any]],
    challenger: Optional[Dict[str, Any]],
    thresholds: Dict[str, Any],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "timestamp": datetime.now().isoformat(),
        "action": action,
        "reason": reason,
        "incumbent_name": (incumbent or {}).get("name"),
        "challenger_name": (challenger or {}).get("name"),
        "incumbent_score": _safe_float((incumbent or {}).get("aggregate_score")),
        "challenger_score": _safe_float((challenger or {}).get("aggregate_score")),
        "thresholds": thresholds,
        "metrics": metrics,
    }


def _strategy_state(
    strategy: Dict[str, Any],
    *,
    status: str,
    source: str,
    latest_decision: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    row = deepcopy(strategy)
    row["status"] = status
    row["source"] = source
    row["updated_at"] = datetime.now().isoformat()
    if latest_decision is not None:
        row["latest_decision"] = latest_decision
    return row


def _build_strategy_states(
    *,
    active: Optional[Dict[str, Any]],
    latest_lab_champion: Optional[Dict[str, Any]],
    latest_lab_challengers: List[Dict[str, Any]],
    previous_registry: Dict[str, Any],
    stressed: bool,
    last_decision: Dict[str, Any],
) -> List[Dict[str, Any]]:
    states: List[Dict[str, Any]] = []
    seen: set[str] = set()

    def add(strategy: Optional[Dict[str, Any]], status: str, source: str) -> None:
        if not strategy:
            return
        signature = _candidate_signature(strategy)
        if signature in seen:
            return
        seen.add(signature)
        states.append(
            _strategy_state(
                strategy,
                status=status,
                source=source,
                latest_decision=last_decision,
            )
        )

    active_status = "PROBATION" if stressed else "ACTIVE"
    add(active, active_status, "governed_active")

    latest_signature = _candidate_signature(latest_lab_champion)
    active_signature = _candidate_signature(active)
    if latest_signature and latest_signature != active_signature:
        add(latest_lab_champion, "CHALLENGER", "latest_lab_champion")

    for row in latest_lab_challengers or []:
        add(row, "CHALLENGER", "latest_lab_challenger")

    for row in (previous_registry.get("strategies") or []):
        signature = _candidate_signature(row)
        if signature in seen:
            continue
        prior_status = str(row.get("status") or "RETIRED").upper()
        if prior_status in {"DISABLED", "RETIRED"}:
            add(row, prior_status, "registry_history")
        else:
            add(row, "RETIRED", "registry_history")

    return states


def reconcile_champion_registry(
    latest_strategy_lab: Dict[str, Any],
    memory_summary: Optional[Dict[str, Any]] = None,
    registry_path: str = "reports/strategy_lab/champion_registry.json",
    auto_retrain_summary: Optional[Dict[str, Any]] = None,
    promote_min_score_delta: float = 0.08,
    stress_score_delta: float = 0.03,
    max_drawdown_slack: float = 0.10,
    profitable_rate_slack: float = 0.05,
) -> Dict[str, Any]:
    registry = load_champion_registry(registry_path)
    incumbent = deepcopy(registry.get("active_champion"))
    challenger = deepcopy((latest_strategy_lab or {}).get("champion"))
    challengers = deepcopy((latest_strategy_lab or {}).get("challengers", []))
    metrics = _governance_metrics(memory_summary)
    thresholds = {
        "promote_min_score_delta": promote_min_score_delta,
        "stress_score_delta": stress_score_delta,
        "max_drawdown_slack": max_drawdown_slack,
        "profitable_rate_slack": profitable_rate_slack,
    }

    if not challenger:
        stressed = (
            _safe_float(metrics.get("realized_pnl")) < 0.0
            or _safe_float(metrics.get("signal_reversal_rate")) >= 0.25
        )
        decision = _build_decision(
            action="keep",
            reason="no_latest_challenger",
            incumbent=incumbent,
            challenger=challenger,
            thresholds=thresholds,
            metrics=metrics,
        )
        registry.update({
            "generated_at": datetime.now().isoformat(),
            "latest_lab_champion": challenger,
            "latest_lab_challengers": challengers,
            "strategies": _build_strategy_states(
                active=incumbent,
                latest_lab_champion=challenger,
                latest_lab_challengers=challengers,
                previous_registry=registry,
                stressed=stressed,
                last_decision=decision,
            ),
            "last_decision": decision,
            "governance_metrics": metrics,
            "auto_retrain": auto_retrain_summary or {},
        })
        registry["history"] = (registry.get("history") or []) + [decision]
        Path(registry_path).parent.mkdir(parents=True, exist_ok=True)
        Path(registry_path).write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
        return registry

    if not incumbent:
        stressed = (
            _safe_float(metrics.get("realized_pnl")) < 0.0
            or _safe_float(metrics.get("signal_reversal_rate")) >= 0.25
        )
        decision = _build_decision(
            action="promote",
            reason="seed_initial_champion",
            incumbent=incumbent,
            challenger=challenger,
            thresholds=thresholds,
            metrics=metrics,
        )
        registry.update({
            "generated_at": datetime.now().isoformat(),
            "active_champion": challenger,
            "latest_lab_champion": challenger,
            "latest_lab_challengers": challengers,
            "strategies": _build_strategy_states(
                active=challenger,
                latest_lab_champion=challenger,
                latest_lab_challengers=challengers,
                previous_registry=registry,
                stressed=stressed,
                last_decision=decision,
            ),
            "last_decision": decision,
            "governance_metrics": metrics,
            "auto_retrain": auto_retrain_summary or {},
        })
        registry["history"] = (registry.get("history") or []) + [decision]
        Path(registry_path).parent.mkdir(parents=True, exist_ok=True)
        Path(registry_path).write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
        return registry

    if _candidate_signature(incumbent) == _candidate_signature(challenger):
        stressed = (
            _safe_float(metrics.get("realized_pnl")) < 0.0
            or _safe_float(metrics.get("signal_reversal_rate")) >= 0.25
        )
        refreshed_incumbent = deepcopy(challenger)
        decision = _build_decision(
            action="keep",
            reason="latest_matches_active",
            incumbent=refreshed_incumbent,
            challenger=challenger,
            thresholds=thresholds,
            metrics=metrics,
        )
        registry.update({
            "generated_at": datetime.now().isoformat(),
            "active_champion": refreshed_incumbent,
            "latest_lab_champion": challenger,
            "latest_lab_challengers": challengers,
            "strategies": _build_strategy_states(
                active=refreshed_incumbent,
                latest_lab_champion=challenger,
                latest_lab_challengers=challengers,
                previous_registry=registry,
                stressed=stressed,
                last_decision=decision,
            ),
            "last_decision": decision,
            "governance_metrics": metrics,
            "auto_retrain": auto_retrain_summary or {},
        })
        registry["history"] = (registry.get("history") or []) + [decision]
        Path(registry_path).parent.mkdir(parents=True, exist_ok=True)
        Path(registry_path).write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
        return registry

    incumbent_score = _safe_float(incumbent.get("aggregate_score"))
    challenger_score = _safe_float(challenger.get("aggregate_score"))
    incumbent_drawdown = abs(_safe_float(incumbent.get("worst_symbol_drawdown")))
    challenger_drawdown = abs(_safe_float(challenger.get("worst_symbol_drawdown")))
    incumbent_profitable_rate = _safe_float(incumbent.get("profitable_symbol_rate"))
    challenger_profitable_rate = _safe_float(challenger.get("profitable_symbol_rate"))

    stressed = (
        _safe_float(metrics.get("realized_pnl")) < 0.0
        or _safe_float(metrics.get("signal_reversal_rate")) >= 0.25
    )
    required_delta = stress_score_delta if stressed else promote_min_score_delta
    score_gate = challenger_score >= (incumbent_score + required_delta)
    drawdown_gate = challenger_drawdown <= (incumbent_drawdown + max_drawdown_slack)
    profitable_gate = challenger_profitable_rate >= (incumbent_profitable_rate - profitable_rate_slack)

    if score_gate and drawdown_gate and profitable_gate:
        active = deepcopy(challenger)
        action = "promote"
        if stressed:
            reason = "challenger_outperformed_under_live_stress"
        else:
            reason = "challenger_outperformed_incumbent"
    else:
        active = deepcopy(incumbent)
        action = "keep"
        failed = []
        if not score_gate:
            failed.append("score_gate")
        if not drawdown_gate:
            failed.append("drawdown_gate")
        if not profitable_gate:
            failed.append("profitable_gate")
        reason = "retain_incumbent:" + ",".join(failed)

    decision = _build_decision(
        action=action,
        reason=reason,
        incumbent=incumbent,
        challenger=challenger,
        thresholds={
            **thresholds,
            "required_score_delta": required_delta,
            "stressed": stressed,
        },
        metrics=metrics,
    )
    registry.update({
        "generated_at": datetime.now().isoformat(),
        "active_champion": active,
        "latest_lab_champion": challenger,
        "latest_lab_challengers": challengers,
        "strategies": _build_strategy_states(
            active=active,
            latest_lab_champion=challenger,
            latest_lab_challengers=challengers,
            previous_registry=registry,
            stressed=stressed,
            last_decision=decision,
        ),
        "last_decision": decision,
        "governance_metrics": metrics,
        "auto_retrain": auto_retrain_summary or {},
    })
    registry["history"] = (registry.get("history") or []) + [decision]
    Path(registry_path).parent.mkdir(parents=True, exist_ok=True)
    Path(registry_path).write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    return registry


def update_shadow_runs(
    shadow_runs: List[Dict[str, Any]],
    registry_path: str = "reports/strategy_lab/champion_registry.json",
) -> Dict[str, Any]:
    registry = load_champion_registry(registry_path)
    registry["generated_at"] = datetime.now().isoformat()
    registry["shadow_runs"] = shadow_runs or []
    shadow_history = list(registry.get("shadow_history") or [])
    stamped_runs: List[Dict[str, Any]] = []
    for row in shadow_runs or []:
        stamped_runs.append({
            "timestamp": datetime.now().isoformat(),
            "name": row.get("name"),
            "family": row.get("family"),
            "metrics": _shadow_run_metrics(row),
            "watchlist_path": row.get("watchlist_path"),
            "cycle_report_path": row.get("cycle_report_path"),
        })
    shadow_history.extend(stamped_runs)
    shadow_history = shadow_history[-50:]
    registry["shadow_history"] = shadow_history
    shadow_evaluation = _evaluate_shadow_history(shadow_history)
    registry["shadow_evaluation"] = shadow_evaluation

    shadow_by_name = {
        str(row.get("name")): row
        for row in shadow_runs or []
        if str(row.get("name", "")).strip()
    }
    refreshed_strategies: List[Dict[str, Any]] = []
    for row in registry.get("strategies", []) or []:
        updated = deepcopy(row)
        shadow = shadow_by_name.get(str(row.get("name")))
        shadow_eval = (shadow_evaluation.get("by_strategy") or {}).get(str(row.get("name")))
        if shadow:
            updated["latest_shadow_run"] = shadow
            if str(updated.get("status")).upper() == "CHALLENGER":
                updated["status"] = "SHADOW"
        if shadow_eval:
            updated["shadow_evaluation"] = shadow_eval
            if (
                str(updated.get("status")).upper() in {"CHALLENGER", "SHADOW"}
                and bool(shadow_eval.get("probation_eligible"))
            ):
                updated["status"] = "PROBATION"
        refreshed_strategies.append(updated)
    registry["strategies"] = refreshed_strategies

    Path(registry_path).parent.mkdir(parents=True, exist_ok=True)
    Path(registry_path).write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    return registry


def advance_probationary_champion(
    memory_summary: Optional[Dict[str, Any]] = None,
    registry_path: str = "reports/strategy_lab/champion_registry.json",
    *,
    min_live_close_events: int = 12,
    live_loss_threshold: float = 0.0,
    live_reversal_threshold: float = 0.25,
    min_shadow_avg_score: float = 0.45,
    min_candidate_score_ratio: float = 0.90,
    max_candidate_drawdown_slack: float = 0.08,
    min_shadow_realized_pnl: float = 0.0,
    max_shadow_reversal_rate: float = 0.35,
    min_shadow_hold_bars: float = 3.0,
) -> Dict[str, Any]:
    registry = load_champion_registry(registry_path)
    active = deepcopy(registry.get("active_champion"))
    metrics = _governance_metrics(memory_summary)
    shadow_evaluation = registry.get("shadow_evaluation", {}) or {}
    strategies = deepcopy(registry.get("strategies") or [])
    probation_rows = [
        row
        for row in strategies
        if str(row.get("status") or "").upper() == "PROBATION"
    ]

    active_score = _safe_float((active or {}).get("aggregate_score"))
    active_drawdown = abs(_safe_float((active or {}).get("worst_symbol_drawdown")))
    close_event_count = _safe_int(metrics.get("close_event_count"))
    realized_pnl = _safe_float(metrics.get("realized_pnl"))
    signal_reversal_rate = _safe_float(metrics.get("signal_reversal_rate"))
    live_stressed = (
        realized_pnl <= live_loss_threshold
        or (close_event_count >= min_live_close_events and signal_reversal_rate >= live_reversal_threshold)
    )

    candidates: List[Dict[str, Any]] = []
    for row in probation_rows:
        name = str(row.get("name") or "")
        shadow_metrics = (shadow_evaluation.get("by_strategy") or {}).get(name, {}) or {}
        avg_shadow_score = _safe_float(shadow_metrics.get("avg_top_candidate_score"))
        avg_shadow_realized_pnl = _safe_float(shadow_metrics.get("avg_realized_pnl"))
        avg_shadow_reversal_rate = _safe_float(shadow_metrics.get("avg_signal_reversal_rate"))
        avg_shadow_hold_bars = _safe_float(shadow_metrics.get("avg_hold_bars"))
        score_ratio = (
            _safe_float(row.get("aggregate_score")) / active_score
            if active_score > 0.0 else 0.0
        )
        drawdown_ok = abs(_safe_float(row.get("worst_symbol_drawdown"))) <= (active_drawdown + max_candidate_drawdown_slack)
        shadow_ok = bool(shadow_metrics.get("probation_eligible")) and avg_shadow_score >= min_shadow_avg_score
        score_ok = score_ratio >= min_candidate_score_ratio
        pnl_ok = avg_shadow_realized_pnl >= min_shadow_realized_pnl
        reversal_ok = avg_shadow_reversal_rate <= max_shadow_reversal_rate
        hold_ok = avg_shadow_hold_bars >= min_shadow_hold_bars
        candidates.append({
            "name": name,
            "family": row.get("family"),
            "aggregate_score": _safe_float(row.get("aggregate_score")),
            "avg_shadow_score": avg_shadow_score,
            "avg_shadow_realized_pnl": avg_shadow_realized_pnl,
            "avg_shadow_reversal_rate": avg_shadow_reversal_rate,
            "avg_shadow_hold_bars": avg_shadow_hold_bars,
            "score_ratio_vs_active": score_ratio,
            "drawdown_ok": drawdown_ok,
            "shadow_ok": shadow_ok,
            "score_ok": score_ok,
            "pnl_ok": pnl_ok,
            "reversal_ok": reversal_ok,
            "hold_ok": hold_ok,
            "shadow_metrics": shadow_metrics,
            "row": row,
        })

    ranked_candidates = sorted(
        candidates,
        key=lambda item: (
            bool(item.get("shadow_ok")) and bool(item.get("drawdown_ok")) and bool(item.get("score_ok")) and bool(item.get("pnl_ok")) and bool(item.get("reversal_ok")) and bool(item.get("hold_ok")),
            float(item.get("avg_shadow_score") or 0.0),
            float(item.get("avg_shadow_realized_pnl") or 0.0),
            float(item.get("aggregate_score") or 0.0),
        ),
        reverse=True,
    )
    best = ranked_candidates[0] if ranked_candidates else None
    promote = bool(
        live_stressed
        and best
        and best.get("shadow_ok")
        and best.get("drawdown_ok")
        and best.get("score_ok")
        and best.get("pnl_ok")
        and best.get("reversal_ok")
        and best.get("hold_ok")
    )

    evaluation = {
        "timestamp": datetime.now().isoformat(),
        "live_metrics": metrics,
        "policy": {
            "min_live_close_events": min_live_close_events,
            "live_loss_threshold": live_loss_threshold,
            "live_reversal_threshold": live_reversal_threshold,
            "min_shadow_avg_score": min_shadow_avg_score,
            "min_candidate_score_ratio": min_candidate_score_ratio,
            "max_candidate_drawdown_slack": max_candidate_drawdown_slack,
            "min_shadow_realized_pnl": min_shadow_realized_pnl,
            "max_shadow_reversal_rate": max_shadow_reversal_rate,
            "min_shadow_hold_bars": min_shadow_hold_bars,
        },
        "live_stressed": live_stressed,
        "candidate_count": len(ranked_candidates),
        "best_candidate": {
            "name": best.get("name"),
            "family": best.get("family"),
            "aggregate_score": best.get("aggregate_score"),
            "avg_shadow_score": best.get("avg_shadow_score"),
            "avg_shadow_realized_pnl": best.get("avg_shadow_realized_pnl"),
            "avg_shadow_reversal_rate": best.get("avg_shadow_reversal_rate"),
            "avg_shadow_hold_bars": best.get("avg_shadow_hold_bars"),
            "score_ratio_vs_active": best.get("score_ratio_vs_active"),
            "drawdown_ok": best.get("drawdown_ok"),
            "shadow_ok": best.get("shadow_ok"),
            "score_ok": best.get("score_ok"),
            "pnl_ok": best.get("pnl_ok"),
            "reversal_ok": best.get("reversal_ok"),
            "hold_ok": best.get("hold_ok"),
            "shadow_metrics": best.get("shadow_metrics"),
        } if best else None,
        "decision": "promote" if promote else "keep",
        "reason": (
            "probation_candidate_promoted_after_live_stress"
            if promote else
            ("no_probation_candidate" if not best else "promotion_gates_not_met")
        ),
    }

    registry["generated_at"] = datetime.now().isoformat()
    registry["promotion_evaluation"] = evaluation
    registry["governance_metrics"] = metrics

    if promote and active and best:
        promoted_row = deepcopy(best["row"])
        previous_active = deepcopy(active)
        registry["active_champion"] = promoted_row
        registry["strategies"] = _upsert_strategy_rows(
            strategies,
            active_name=str(promoted_row.get("name") or ""),
            retired_name=str(previous_active.get("name") or ""),
        )
        decision = _build_decision(
            action="promote",
            reason="probation_candidate_promoted_after_live_stress",
            incumbent=previous_active,
            challenger=promoted_row,
            thresholds=evaluation["policy"],
            metrics=metrics,
        )
        registry["last_decision"] = decision
        registry["history"] = (registry.get("history") or []) + [decision]

    Path(registry_path).parent.mkdir(parents=True, exist_ok=True)
    Path(registry_path).write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    return registry
