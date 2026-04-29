"""Single-entry mainline pipeline for the retained trading workflow.

Mainline only:
1. Global market-cap top leaders intersected with Binance USDT-M
2. 1h regime + 15m signal + 5m execution walk-forward
3. Conservative watchlist generation
4. Optional demo network diagnostics
5. Demo execution with automatic downgrade to dry-run when health is poor
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import polars as pl

from binance_universe import fetch_top_usdt_perpetuals
from binance_universe_filter import filter_universe
from market_cap_universe import build_market_cap_intersection_universe
from multi_timeframe_repository import _default_latest_path
from multi_timeframe_execution import run_multitimeframe_cycle
from multi_timeframe_optimizer import run_multitimeframe_walk_forward
from multi_timeframe_strategy import MultiTimeframeStrategyConfig
from network_diagnostics import run_network_diagnostics
from oi_data_repository import download_recent_to_repository
from optimizer import find_latest_report, generate_watchlist_from_report
from strategy_lab import run_strategy_lab
from trade_memory import (
    export_trade_review,
    ingest_cycle_report,
    ingest_cycle_report_and_prune,
    summarize_trade_memory,
)
from evolution_controller import build_evolution_report, export_evolution_report, extract_recommendation_symbols
from champion_controller import (
    advance_probationary_champion,
    reconcile_champion_registry,
    update_shadow_runs,
)


DEFAULT_UNIVERSE_REPORT = "reports/binance_top50_usdt_perpetuals_live.json"
DEFAULT_MARKET_CAP_UNIVERSE_REPORT = "reports/binance_market_cap_top50_intersection_live.json"
DEFAULT_STABLE_UNIVERSE_REPORT = "reports/binance_market_cap_top50_research_pool.json"
DEFAULT_MULTI_TF_DIR = "reports/multi_tf"
DEFAULT_NETWORK_DIR = "reports/network"
DEFAULT_STATE_PATH = "reports/mainline_positions_demo.json"
DEFAULT_SUMMARY_DIR = "reports/mainline"
DEFAULT_STRATEGY_LAB_DIR = "reports/strategy_lab"
DEFAULT_TRADE_MEMORY_DIR = "reports/trade_memory"
DEFAULT_EVOLUTION_DIR = "reports/evolution"
DEFAULT_AI_DIR = "reports/ai"
DEFAULT_REFRESH_DAYS = {
    "1h": 3,
    "15m": 2,
    "5m": 1,
}
DEFAULT_FRESHNESS_THRESHOLDS_MINUTES = {
    "1h": 150.0,
    "15m": 50.0,
    "5m": 20.0,
}
STRATEGY_STATUS_WEIGHTS = {
    "ACTIVE": 1.00,
    "PROBATION": 0.96,
    "SHADOW": 0.92,
    "CHALLENGER": 0.88,
}
STRATEGY_STATUS_CANDIDATE_QUOTAS = {
    "ACTIVE": 4,
    "PROBATION": 3,
    "SHADOW": 2,
    "CHALLENGER": 2,
}


def _configure_windows_event_loop_policy() -> None:
    if os.name != "nt":
        return
    policy_ctor = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
    if policy_ctor is None:
        return
    current = asyncio.get_event_loop_policy()
    if isinstance(current, policy_ctor):
        return
    asyncio.set_event_loop_policy(policy_ctor())


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _read_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _resolve_universe_report(path: str) -> str:
    if Path(path).exists():
        return path
    latest = find_latest_report(pattern="binance_filtered_universe*_stable*.json")
    if latest is not None:
        return str(latest)
    raise FileNotFoundError(f"Stable universe report not found: {path}")


def _resolve_market_cap_universe_report(path: str) -> str:
    if Path(path).exists():
        return path
    latest = find_latest_report(pattern="binance_market_cap_top50_intersection*.json")
    if latest is not None:
        return str(latest)
    raise FileNotFoundError(f"Market-cap intersection universe report not found: {path}")


def _extract_display_symbols(universe_report_path: str) -> List[str]:
    payload = _read_json(universe_report_path)
    symbols = [str(item) for item in payload.get("display_symbols", []) if item]
    if symbols:
        return symbols
    rows = payload.get("rows", [])
    return [str(row.get("display_symbol")) for row in rows if row.get("display_symbol")]


def _refresh_multi_tf_repositories(
    csv_1h: str,
    csv_15m: str,
    csv_5m: str,
    symbols: List[str],
    days_map: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    if not symbols:
        return {"status": "skipped", "reason": "no_symbols", "intervals": {}}

    resolved_days = dict(DEFAULT_REFRESH_DAYS)
    resolved_days.update(days_map or {})
    intervals = {
        "1h": csv_1h,
        "15m": csv_15m,
        "5m": csv_5m,
    }
    results: Dict[str, Any] = {}
    for interval, history_path in intervals.items():
        history = Path(history_path)
        latest = Path(_default_latest_path(str(history.parent), interval, 50))
        results[interval] = download_recent_to_repository(
            symbols=symbols,
            interval=interval,
            days=int(resolved_days.get(interval, DEFAULT_REFRESH_DAYS[interval])),
            history_path=str(history),
            latest_path=str(latest),
        )
    return {
        "status": "ok",
        "symbol_count": len(symbols),
        "symbols": symbols,
        "intervals": results,
    }


def _timestamp_to_datetime(value: Any) -> Optional[datetime]:
    if value in (None, ""):
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        if raw.isdigit() or (raw.startswith("-") and raw[1:].isdigit()):
            numeric = int(raw)
            if abs(numeric) > 10_000_000_000:
                return datetime.fromtimestamp(numeric / 1000.0)
            return datetime.fromtimestamp(numeric)
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return None


def _latest_repo_timestamp(csv_path: str) -> Optional[datetime]:
    path = Path(csv_path)
    if not path.exists():
        return None
    schema = pl.read_csv(path, n_rows=1).columns
    time_column = "timestamp" if "timestamp" in schema else ("datetime" if "datetime" in schema else None)
    if time_column is None:
        return None
    latest = (
        pl.scan_csv(path)
        .select(pl.col(time_column).max().alias("latest"))
        .collect()
        .to_dicts()
    )
    if not latest:
        return None
    return _timestamp_to_datetime(latest[0].get("latest"))


def _assess_data_freshness(
    csv_1h: str,
    csv_15m: str,
    csv_5m: str,
    thresholds_minutes: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    now = datetime.now()
    thresholds = dict(DEFAULT_FRESHNESS_THRESHOLDS_MINUTES)
    thresholds.update(thresholds_minutes or {})
    paths = {
        "1h": csv_1h,
        "15m": csv_15m,
        "5m": csv_5m,
    }
    intervals: Dict[str, Any] = {}
    stale_intervals: List[str] = []
    for interval, csv_path in paths.items():
        latest_dt = _latest_repo_timestamp(csv_path)
        threshold = float(thresholds[interval])
        age_minutes = None
        stale = True
        if latest_dt is not None:
            age_minutes = max(0.0, (now - latest_dt).total_seconds() / 60.0)
            stale = age_minutes > threshold
        if stale:
            stale_intervals.append(interval)
        intervals[interval] = {
            "csv_path": csv_path,
            "latest_timestamp": latest_dt.isoformat() if latest_dt else None,
            "age_minutes": age_minutes,
            "threshold_minutes": threshold,
            "stale": stale,
        }
    return {
        "generated_at": now.isoformat(),
        "intervals": intervals,
        "is_stale": bool(stale_intervals),
        "stale_intervals": stale_intervals,
    }


def _latest_path(pattern: str) -> str:
    latest = find_latest_report(pattern=pattern)
    if latest is None:
        raise FileNotFoundError(f"No report found for pattern: {pattern}")
    return str(latest)


def _derive_dry_run_state_path(state_path: str, output_summary_dir: str) -> str:
    state = Path(state_path)
    summary_dir = Path(output_summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)
    return str(summary_dir / f"{state.stem}_dry_run{state.suffix}")


def _slugify_label(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value or "").strip())
    return cleaned.strip("_") or "shadow"


def _params_hash_from_config(config: Dict[str, Any]) -> str:
    payload = json.dumps(config or {}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def _build_shadow_watchlist_payload(
    challenger: Dict[str, Any],
    *,
    min_positive_rate: float,
    min_compounded_return: float,
    min_trades: int,
    max_worst_drawdown: float,
) -> Dict[str, Any]:
    config = challenger.get("config") or {}
    params_hash = _params_hash_from_config(config)
    candidates: List[Dict[str, Any]] = []
    for row in challenger.get("symbol_summaries", []) or []:
        positive_rate = _safe_float(row.get("positive_window_rate"))
        compounded_return = _safe_float(row.get("compounded_oos_return"))
        total_trades = _safe_int(row.get("total_oos_trades"))
        worst_drawdown = _safe_float(row.get("worst_oos_drawdown"))
        if positive_rate < min_positive_rate:
            continue
        if compounded_return < min_compounded_return:
            continue
        if total_trades < min_trades:
            continue
        if worst_drawdown < -abs(max_worst_drawdown):
            continue
        candidates.append({
            "symbol": row.get("symbol"),
            "strategy_side": "LONG",
            "stability_score": row.get("stability_score"),
            "watchlist_score": row.get("stability_score"),
            "compounded_oos_return": row.get("compounded_oos_return"),
            "positive_window_rate": row.get("positive_window_rate"),
            "average_oos_sharpe": row.get("average_oos_sharpe"),
            "worst_oos_drawdown": row.get("worst_oos_drawdown"),
            "total_oos_trades": row.get("total_oos_trades"),
            "params_hash": params_hash,
            "recommended_params": config,
        })
    candidates.sort(key=lambda item: float(item.get("watchlist_score") or 0.0), reverse=True)
    return {
        "generated_at": datetime.now().isoformat(),
        "source": "shadow_challenger",
        "challenger_name": challenger.get("name"),
        "challenger_family": challenger.get("family"),
        "candidate_count": len(candidates),
        "candidates": candidates,
    }


def _filter_disabled_symbols(
    symbols: Sequence[str],
    disabled_symbols: Sequence[str],
) -> List[str]:
    disabled = {str(symbol).strip() for symbol in disabled_symbols if str(symbol).strip()}
    return [symbol for symbol in symbols if symbol not in disabled]


def _select_shadow_candidates(champion_governance: Dict[str, Any]) -> List[Dict[str, Any]]:
    status_priority = {
        "PROBATION": 0,
        "SHADOW": 1,
        "CHALLENGER": 2,
    }
    active_name = str((champion_governance.get("active_champion") or {}).get("name") or "").strip()
    seen: set[str] = set()
    candidates: List[Dict[str, Any]] = []
    for row in champion_governance.get("strategies", []) or []:
        status = str(row.get("status") or "").upper()
        name = str(row.get("name") or "").strip()
        if status not in status_priority:
            continue
        if not name or name == active_name:
            continue
        signature = json.dumps(
            {
                "name": row.get("name"),
                "family": row.get("family"),
                "config": row.get("config") or {},
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        if signature in seen:
            continue
        seen.add(signature)
        candidates.append(row)
    candidates.sort(
        key=lambda item: (
            status_priority.get(str(item.get("status") or "").upper(), 99),
            -_safe_float(item.get("aggregate_score")),
        )
    )
    return candidates


def _select_parallel_execution_strategies(
    champion_governance: Dict[str, Any],
    *,
    limit: int,
) -> List[Dict[str, Any]]:
    if int(limit) <= 1:
        return []

    active_name = str((champion_governance.get("active_champion") or {}).get("name") or "").strip()
    status_priority = {
        "PROBATION": 0,
        "SHADOW": 1,
        "CHALLENGER": 2,
    }
    selected: List[Dict[str, Any]] = []
    seen: set[str] = set()

    for row in champion_governance.get("strategies", []) or []:
        status = str(row.get("status") or "").upper()
        name = str(row.get("name") or "").strip()
        if status not in status_priority:
            continue
        if not name or name == active_name:
            continue
        signature = _candidate_signature_payload(row)
        if signature in seen:
            continue
        seen.add(signature)
        selected.append(row)

    selected.sort(
        key=lambda item: (
            status_priority.get(str(item.get("status") or "").upper(), 99),
            -_safe_float(item.get("aggregate_score")),
        )
    )
    return selected[: max(0, int(limit) - 1)]


def _strategy_status_weight(status: str) -> float:
    return float(STRATEGY_STATUS_WEIGHTS.get(str(status or "").upper(), 0.85))


def _strategy_candidate_quota(status: str) -> int:
    return int(STRATEGY_STATUS_CANDIDATE_QUOTAS.get(str(status or "").upper(), 2))


def _candidate_signature_payload(candidate: Dict[str, Any]) -> str:
    return json.dumps(
        {
            "name": candidate.get("name"),
            "family": candidate.get("family"),
            "config": candidate.get("config") or {},
        },
        sort_keys=True,
        ensure_ascii=False,
    )


def _build_strategy_watchlist(
    *,
    strategy: Dict[str, Any],
    csv_1h: str,
    csv_15m: str,
    csv_5m: str,
    research_symbols: Sequence[str],
    execution_symbols: Sequence[str],
    disable_symbols: Sequence[str],
    output_summary_dir: str,
    output_multi_tf_dir: str,
    min_positive_rate: float,
    min_compounded_return: float,
    min_trades: int,
    max_worst_drawdown: float,
) -> Dict[str, Any]:
    strategy_name = str(strategy.get("name") or strategy.get("family") or "strategy")
    strategy_family = str(strategy.get("family") or "unknown")
    strategy_status = str(strategy.get("status") or "ACTIVE").upper()
    strategy_weight = _strategy_status_weight(strategy_status)
    strategy_candidate_quota = _strategy_candidate_quota(strategy_status)
    strategy_config = strategy.get("config") or {}
    config_grid = [MultiTimeframeStrategyConfig(**strategy_config)] if strategy_config else None

    walk_forward = run_multitimeframe_walk_forward(
        csv_15m=csv_15m,
        csv_5m=csv_5m,
        csv_1h=csv_1h,
        symbols=research_symbols,
        output_dir=output_multi_tf_dir,
        grid_mode="quick",
        train_size=320,
        test_size=120,
        step_size=120,
        min_trades=2,
        config_grid=config_grid,
    )
    walk_forward_report_path = str(walk_forward.get("report_paths", {}).get("json", ""))
    if not walk_forward_report_path:
        raise RuntimeError(f"Walk-forward report missing for strategy: {strategy_name}")

    watchlist = generate_watchlist_from_report(
        walk_forward_report_path,
        min_positive_rate=min_positive_rate,
        min_compounded_return=min_compounded_return,
        min_trades=min_trades,
        max_worst_drawdown=max_worst_drawdown,
    )
    raw_watchlist_path = _latest_path("watchlist_*.json")
    for row in watchlist.get("candidates", []) or []:
        row["strategy_name"] = strategy_name
        row["strategy_family"] = strategy_family
        row["strategy_status"] = strategy_status
        row["strategy_weight"] = strategy_weight
        row["strategy_aggregate_score"] = strategy.get("aggregate_score")

    watchlist_path = _write_filtered_watchlist(
        watchlist=watchlist,
        output_summary_dir=output_summary_dir,
        disable_symbols=disable_symbols,
        allowed_symbols=execution_symbols,
    )
    candidates = json.loads(Path(watchlist_path).read_text(encoding="utf-8")).get("candidates", [])
    return {
        "strategy_name": strategy_name,
        "strategy_family": strategy_family,
        "strategy_status": strategy_status,
        "strategy_weight": strategy_weight,
        "strategy_candidate_quota": strategy_candidate_quota,
        "aggregate_score": strategy.get("aggregate_score"),
        "walk_forward": walk_forward,
        "walk_forward_report_path": walk_forward_report_path,
        "raw_watchlist_path": raw_watchlist_path,
        "watchlist_path": watchlist_path,
        "candidates": candidates,
    }


def _merge_parallel_watchlists(
    strategy_watchlists: Sequence[Dict[str, Any]],
    cooldown_symbols: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    by_symbol: Dict[str, Dict[str, Any]] = {}
    cooldown = {
        str(symbol).strip()
        for symbol in (cooldown_symbols or [])
        if str(symbol).strip()
    }

    for item in strategy_watchlists:
        strategy_name = item.get("strategy_name")
        strategy_family = item.get("strategy_family")
        strategy_score = item.get("aggregate_score")
        strategy_status = str(item.get("strategy_status") or "ACTIVE").upper()
        strategy_weight = _safe_float(item.get("strategy_weight"), _strategy_status_weight(strategy_status))
        strategy_quota = max(1, _safe_int(item.get("strategy_candidate_quota"), _strategy_candidate_quota(strategy_status)))
        ranked_rows = sorted(
            item.get("candidates", []) or [],
            key=lambda row: _safe_float(row.get("watchlist_score", row.get("stability_score"))),
            reverse=True,
        )[:strategy_quota]
        for row in ranked_rows:
            symbol = str(row.get("symbol") or "").strip()
            if not symbol:
                continue
            merged = by_symbol.get(symbol)
            base_score = _safe_float(row.get("watchlist_score", row.get("stability_score")))
            weighted_score = base_score * strategy_weight
            if symbol in cooldown:
                weighted_score *= 0.85
            source_row = dict(row)
            source_meta = {
                "strategy_name": strategy_name,
                "strategy_family": strategy_family,
                "strategy_status": strategy_status,
                "strategy_weight": strategy_weight,
                "strategy_aggregate_score": strategy_score,
                "watchlist_score": base_score,
                "weighted_score": weighted_score,
            }
            if merged is None:
                source_row["strategy_name"] = strategy_name
                source_row["strategy_family"] = strategy_family
                source_row["strategy_status"] = strategy_status
                source_row["strategy_weight"] = strategy_weight
                source_row["strategy_aggregate_score"] = strategy_score
                source_row["strategy_sources"] = [source_meta]
                source_row["strategy_count"] = 1
                source_row["combined_watchlist_score"] = weighted_score
                source_row["cooldown_penalized"] = symbol in cooldown
                by_symbol[symbol] = source_row
                continue

            merged.setdefault("strategy_sources", []).append(source_meta)
            merged["strategy_count"] = len(merged["strategy_sources"])
            current_score = _safe_float(merged.get("combined_watchlist_score"))
            new_score = weighted_score
            if new_score > current_score:
                preserve_sources = merged["strategy_sources"]
                source_row["strategy_sources"] = preserve_sources
                source_row["strategy_count"] = len(preserve_sources)
                source_row["strategy_name"] = strategy_name
                source_row["strategy_family"] = strategy_family
                source_row["strategy_status"] = strategy_status
                source_row["strategy_weight"] = strategy_weight
                source_row["strategy_aggregate_score"] = strategy_score
                source_row["combined_watchlist_score"] = weighted_score
                source_row["cooldown_penalized"] = symbol in cooldown
                by_symbol[symbol] = source_row

    candidates = list(by_symbol.values())
    for item in candidates:
        overlap_bonus = 0.05 * max(0, _safe_int(item.get("strategy_count")) - 1)
        item["combined_watchlist_score"] = _safe_float(item.get("combined_watchlist_score")) + overlap_bonus
    candidates.sort(key=lambda item: _safe_float(item.get("combined_watchlist_score")), reverse=True)
    return {
        "generated_at": datetime.now().isoformat(),
        "source": "multi_strategy_parallel",
        "strategy_count": len(strategy_watchlists),
        "candidate_count": len(candidates),
        "candidates": candidates,
    }


def _write_filtered_watchlist(
    watchlist: Dict[str, Any],
    output_summary_dir: str,
    disable_symbols: Sequence[str],
    allowed_symbols: Sequence[str],
) -> str:
    filtered = dict(watchlist)
    disabled = {str(symbol).strip() for symbol in disable_symbols if str(symbol).strip()}
    allowed = {str(symbol).strip() for symbol in allowed_symbols if str(symbol).strip()}
    filtered["candidates"] = [
        row for row in watchlist.get("candidates", [])
        if str(row.get("symbol", "")).strip() not in disabled
        and (not allowed or str(row.get("symbol", "")).strip() in allowed)
    ]
    filtered["evolution_filters"] = {
        "disabled_symbols": sorted(disabled),
        "allowed_execution_symbols": sorted(allowed),
        "filtered_candidate_count": len(filtered["candidates"]),
    }
    out_dir = Path(output_summary_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"watchlist_mainline_filtered_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(filtered, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _should_allow_execute(
    requested_execute: bool,
    diagnostics_report: Optional[Dict[str, Any]],
    force_dry_run: bool,
    freshness_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if force_dry_run:
        return {
            "execute": False,
            "reason": "force_dry_run",
        }
    if not requested_execute:
        return {
            "execute": False,
            "reason": "execute_not_requested",
        }
    if diagnostics_report is None:
        return {
            "execute": False,
            "reason": "diagnostics_missing",
        }
    if freshness_report and freshness_report.get("is_stale"):
        return {
            "execute": False,
            "reason": "stale_market_data",
            "stale_intervals": freshness_report.get("stale_intervals", []),
        }
    summary = diagnostics_report.get("summary", {})
    private_ok = _safe_int(summary.get("private_ok_with_proxy"))
    ccxt_ok = bool(summary.get("ccxt_ok_with_proxy"))
    if private_ok <= 0 or not ccxt_ok:
        return {
            "execute": False,
            "reason": "diagnostics_unhealthy",
        }
    return {
        "execute": True,
        "reason": "diagnostics_healthy",
    }


async def _run_shadow_challenger_cycles(
    *,
    challengers: Sequence[Dict[str, Any]],
    csv_1h: str,
    csv_15m: str,
    csv_5m: str,
    research_symbols: Sequence[str],
    execution_symbols: Sequence[str],
    disable_symbols: Sequence[str],
    state_path: str,
    output_summary_dir: str,
    output_multi_tf_dir: str,
    watchlist_min_positive_rate: float,
    watchlist_min_compounded_return: float,
    watchlist_min_trades: int,
    watchlist_max_worst_drawdown: float,
    execution_overrides: Optional[Dict[str, Any]] = None,
    limit: int = 1,
) -> List[Dict[str, Any]]:
    selected = [row for row in (challengers or []) if row][: max(0, int(limit))]
    if not selected:
        return []

    execution_overrides = dict(execution_overrides or {})
    max_open_positions = int(execution_overrides.get("max_open_positions", 3))
    max_long_positions = int(execution_overrides.get("max_long_positions", 2))
    max_short_positions = int(execution_overrides.get("max_short_positions", 2))
    max_new_positions_per_cycle = int(execution_overrides.get("max_new_positions_per_cycle", 2))
    max_total_notional = float(execution_overrides.get("max_total_notional", 300.0))
    risk_usdt = float(execution_overrides.get("risk_usdt", 10.0))
    max_notional = float(execution_overrides.get("max_notional", 100.0))

    shadow_root = Path(output_summary_dir) / "shadow"
    shadow_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results: List[Dict[str, Any]] = []

    for challenger in selected:
        challenger_name = str(challenger.get("name") or challenger.get("family") or "shadow")
        label = _slugify_label(challenger_name)
        stable_shadow_dir = shadow_root / label
        shadow_summary_dir = stable_shadow_dir / "runs" / stamp
        shadow_multi_tf_dir = Path(output_multi_tf_dir) / "shadow" / label / stamp
        stable_shadow_dir.mkdir(parents=True, exist_ok=True)
        shadow_summary_dir.mkdir(parents=True, exist_ok=True)
        shadow_multi_tf_dir.mkdir(parents=True, exist_ok=True)

        watchlist = _build_shadow_watchlist_payload(
            challenger,
            min_positive_rate=watchlist_min_positive_rate,
            min_compounded_return=watchlist_min_compounded_return,
            min_trades=watchlist_min_trades,
            max_worst_drawdown=watchlist_max_worst_drawdown,
        )
        watchlist_path = _write_filtered_watchlist(
            watchlist=watchlist,
            output_summary_dir=str(shadow_summary_dir),
            disable_symbols=disable_symbols,
            allowed_symbols=execution_symbols,
        )

        shadow_state_path = stable_shadow_dir / "shadow_state.json"
        if not shadow_state_path.exists():
            shadow_state_path.write_text(json.dumps({"positions": {}}, ensure_ascii=False), encoding="utf-8")

        trade_result = await run_multitimeframe_cycle(
            csv_15m=csv_15m,
            csv_5m=csv_5m,
            csv_1h=csv_1h,
            watchlist_path=watchlist_path,
            state_path=str(shadow_state_path),
            output_dir=str(shadow_multi_tf_dir),
            risk_usdt=risk_usdt,
            max_notional=max_notional,
            max_open_positions=max_open_positions,
            max_long_positions=max_long_positions,
            max_short_positions=max_short_positions,
            max_new_positions_per_cycle=max_new_positions_per_cycle,
            max_total_notional=max_total_notional,
            execute=False,
            trading_mode="demo",
            sync_with_exchange=False,
        )
        shadow_memory_dir = str(stable_shadow_dir / "trade_memory")
        ingest_cycle_report(
            cycle_report_path=trade_result.get("report_path", ""),
            memory_dir=shadow_memory_dir,
        )
        shadow_memory_summary = summarize_trade_memory(memory_dir=shadow_memory_dir)
        watchlist_candidates = json.loads(Path(watchlist_path).read_text(encoding="utf-8")).get("candidates", [])
        results.append({
            "name": challenger_name,
            "family": challenger.get("family"),
            "aggregate_score": challenger.get("aggregate_score"),
            "walk_forward_report_path": "",
            "watchlist_path": watchlist_path,
            "candidate_count": len(watchlist_candidates),
            "top_candidates": [
                {
                    "symbol": row.get("symbol"),
                    "score": row.get("watchlist_score", row.get("stability_score")),
                    "return": row.get("compounded_oos_return"),
                    "drawdown": row.get("worst_oos_drawdown"),
                    "trades": row.get("total_oos_trades"),
                }
                for row in watchlist_candidates[:5]
            ],
            "cycle_report_path": trade_result.get("report_path", ""),
            "shadow_memory_dir": shadow_memory_dir,
            "shadow_memory_summary": {
                "realized_pnl": shadow_memory_summary.get("realized_pnl"),
                "close_event_count": shadow_memory_summary.get("close_event_count"),
                "partial_take_profit_count": shadow_memory_summary.get("partial_take_profit_count"),
                "break_even_armed_count": shadow_memory_summary.get("break_even_armed_count"),
                "close_reasons": shadow_memory_summary.get("close_reasons", {}),
                "strategies": shadow_memory_summary.get("strategies", []),
            },
            "action_count": len(trade_result.get("actions", [])),
            "open_position_count": len(trade_result.get("open_positions", {})),
            "actions": [
                {
                    "action": row.get("action"),
                    "symbol": row.get("symbol"),
                    "reason": row.get("reason"),
                    "signal": row.get("signal"),
                }
                for row in trade_result.get("actions", [])[:10]
            ],
        })

    return results


def run_mainline_pipeline(
    csv_1h: str,
    csv_15m: str,
    csv_5m: str,
    refresh_universe: bool = False,
    run_diagnostics: bool = False,
    execute: bool = False,
    force_dry_run: bool = False,
    universe_limit: int = 50,
    stable_top_n: int = 50,
    market_cap_limit: int = 50,
    min_quote_volume: float = 75_000_000.0,
    min_trade_count: int = 200_000,
    min_repo_rows: int = 500,
    min_listing_days: float = 365.0,
    output_summary_dir: str = DEFAULT_SUMMARY_DIR,
    output_multi_tf_dir: str = DEFAULT_MULTI_TF_DIR,
    output_network_dir: str = DEFAULT_NETWORK_DIR,
    output_strategy_lab_dir: str = DEFAULT_STRATEGY_LAB_DIR,
    output_trade_memory_dir: str = DEFAULT_TRADE_MEMORY_DIR,
    output_evolution_dir: str = DEFAULT_EVOLUTION_DIR,
    output_ai_dir: str = DEFAULT_AI_DIR,
    state_path: str = DEFAULT_STATE_PATH,
    refresh_data_before_run: bool = True,
    refresh_days_map: Optional[Dict[str, int]] = None,
    watchlist_min_positive_rate: float = 0.5,
    watchlist_min_compounded_return: float = 0.0,
    watchlist_min_trades: int = 150,
    watchlist_max_worst_drawdown: float = 0.10,
    execution_overrides: Optional[Dict[str, Any]] = None,
    shadow_challenger_count: int = 1,
    parallel_strategy_count: int = 3,
    ignore_cooldown_symbols: bool = False,
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "mainline": {
            "universe": "market_cap_top50_intersection_usdtm",
            "strategy": "active_champion_from_governance",
            "execution_environment": "binance_demo",
            "ai_role": "filter_only",
        },
        "steps": {},
    }
    champion_registry_path = str(Path(output_strategy_lab_dir) / "champion_registry.json")

    if refresh_universe:
        live_universe = fetch_top_usdt_perpetuals(
            limit=universe_limit,
            sort_by="quoteVolume",
            output_path=DEFAULT_UNIVERSE_REPORT,
        )
        market_cap_universe = build_market_cap_intersection_universe(
            limit=market_cap_limit,
            output_path=DEFAULT_MARKET_CAP_UNIVERSE_REPORT,
        )
        stable_universe = filter_universe(
            universe_report_path=market_cap_universe["output_path"],
            output_path=DEFAULT_STABLE_UNIVERSE_REPORT,
            repository_csv=csv_1h,
            min_quote_volume=min_quote_volume,
            min_trade_count=min_trade_count,
            min_repo_rows=min_repo_rows,
            min_listing_days=min_listing_days,
            top_n=stable_top_n,
            ascii_only=True,
        )
        research_universe_report_path = market_cap_universe["output_path"]
        execution_universe_report_path = research_universe_report_path
        summary["steps"]["universe"] = {
            "refreshed": True,
            "binance_live_report_path": live_universe["output_path"],
            "market_cap_intersection_report_path": research_universe_report_path,
            "stable_report_path": stable_universe["output_path"],
            "execution_report_path": execution_universe_report_path,
            "research_symbol_count": len(market_cap_universe.get("display_symbols", [])),
            "stable_execution_symbol_count": len(stable_universe.get("display_symbols", [])),
            "execution_symbol_count": len(market_cap_universe.get("display_symbols", [])),
            "source_mode": "global_market_cap_top50_intersection",
            "execution_source_mode": "global_market_cap_top50_intersection",
        }
    else:
        research_universe_report_path = _resolve_market_cap_universe_report(DEFAULT_MARKET_CAP_UNIVERSE_REPORT)
        execution_universe_report_path = research_universe_report_path
        research_payload = _read_json(research_universe_report_path)
        stable_report_path = _resolve_universe_report(DEFAULT_STABLE_UNIVERSE_REPORT)
        stable_payload = _read_json(stable_report_path)
        summary["steps"]["universe"] = {
            "refreshed": False,
            "market_cap_intersection_report_path": research_universe_report_path,
            "stable_report_path": stable_report_path,
            "execution_report_path": execution_universe_report_path,
            "research_symbol_count": len(research_payload.get("display_symbols", [])),
            "stable_execution_symbol_count": len(stable_payload.get("display_symbols", [])),
            "execution_symbol_count": len(research_payload.get("display_symbols", [])),
            "source_mode": "global_market_cap_top50_intersection",
            "execution_source_mode": "global_market_cap_top50_intersection",
        }

    research_symbols = _extract_display_symbols(research_universe_report_path)
    execution_candidate_symbols = _extract_display_symbols(execution_universe_report_path)
    pre_run_memory_summary = summarize_trade_memory(memory_dir=output_trade_memory_dir)
    pre_run_evolution = build_evolution_report(
        memory_dir=output_trade_memory_dir,
        strategy_registry_path=champion_registry_path,
    )
    pre_disable_symbols = sorted(extract_recommendation_symbols(pre_run_evolution, "disable_symbols"))
    pre_execution_pause_symbols = sorted(extract_recommendation_symbols(pre_run_evolution, "execution_pause_symbols"))
    pre_retrain_symbols = sorted(extract_recommendation_symbols(pre_run_evolution, "retrain_symbols"))
    pre_cooldown_symbols = sorted(extract_recommendation_symbols(pre_run_evolution, "cooldown_symbols"))
    if ignore_cooldown_symbols:
        pre_cooldown_symbols = []
    execution_block_symbols = sorted(set(pre_disable_symbols + pre_execution_pause_symbols))
    execution_symbols = _filter_disabled_symbols(execution_candidate_symbols, execution_block_symbols)
    summary["steps"]["pre_run_evolution"] = {
        "memory_realized_pnl": pre_run_evolution.get("memory_summary", {}).get("realized_pnl"),
        "disable_symbols": pre_disable_symbols,
        "execution_pause_symbols": pre_execution_pause_symbols,
        "retrain_symbols": pre_retrain_symbols,
        "cooldown_symbols": pre_cooldown_symbols,
        "ignore_cooldown_symbols": bool(ignore_cooldown_symbols),
        "research_symbol_count": len(research_symbols),
        "execution_candidate_symbol_count": len(execution_candidate_symbols),
        "execution_active_symbol_count": len(execution_symbols),
    }
    if refresh_data_before_run:
        summary["steps"]["data_refresh"] = _refresh_multi_tf_repositories(
            csv_1h=csv_1h,
            csv_15m=csv_15m,
            csv_5m=csv_5m,
            symbols=research_symbols,
            days_map=refresh_days_map,
        )
    freshness_report = _assess_data_freshness(
        csv_1h=csv_1h,
        csv_15m=csv_15m,
        csv_5m=csv_5m,
    )
    summary["steps"]["data_freshness"] = freshness_report
    auto_retrain_symbols = [symbol for symbol in pre_retrain_symbols if symbol in research_symbols]
    auto_retrain_summary: Dict[str, Any] = {
        "requested_symbols": pre_retrain_symbols,
        "active_symbols": auto_retrain_symbols,
        "executed": False,
    }
    if auto_retrain_symbols:
        retrain_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        retrain_strategy_dir = str(Path(output_strategy_lab_dir) / "auto_retrain" / retrain_stamp)
        retrain_ai_dir = str(Path(output_ai_dir) / "auto_retrain" / retrain_stamp)
        retrain_registry = str(Path(retrain_ai_dir) / "registry.json")
        retrain_lab = run_strategy_lab(
            csv_1h=csv_1h,
            csv_15m=csv_15m,
            csv_5m=csv_5m,
            symbols=auto_retrain_symbols,
            output_dir=retrain_strategy_dir,
            train_size=320,
            test_size=120,
            step_size=120,
            min_trades=2,
        )
        retrain_ai: Dict[str, Any] = {}
        ai_error: Optional[str] = None
        try:
            from ai_workflow import run_search_workflow

            retrain_ai = run_search_workflow(
                csv_path=csv_1h,
                symbols=auto_retrain_symbols,
                output_dir=retrain_ai_dir,
                population_size=4,
                generations=2,
                elite_count=2,
                mutation_rate=0.25,
                registry_path=retrain_registry,
            )
        except Exception as exc:
            ai_error = str(exc)
        auto_retrain_summary = {
            "requested_symbols": pre_retrain_symbols,
            "active_symbols": auto_retrain_symbols,
            "executed": True,
            "strategy_lab_report_paths": retrain_lab.get("report_paths", {}),
            "ai_summary": {
                "executed": bool(retrain_ai),
                "error": ai_error,
                "mode": retrain_ai.get("mode"),
                "registry_path": retrain_ai.get("registry_path"),
                "champion_run_id": (retrain_ai.get("champion") or {}).get("run_id"),
                "champion_score": (retrain_ai.get("champion") or {}).get("score"),
                "search_report_path": (retrain_ai.get("search_report") or {}).get("report_path"),
                "best_model_report": (retrain_ai.get("search_report") or {}).get("best_model_report"),
            },
        }
    summary["steps"]["auto_retrain"] = auto_retrain_summary
    strategy_lab = run_strategy_lab(
        csv_1h=csv_1h,
        csv_15m=csv_15m,
        csv_5m=csv_5m,
        symbols=research_symbols,
        output_dir=output_strategy_lab_dir,
        train_size=320,
        test_size=120,
        step_size=120,
        min_trades=2,
    )
    summary["steps"]["strategy_lab"] = {
        "report_paths": strategy_lab.get("report_paths", {}),
        "champion": {
            "name": (strategy_lab.get("champion") or {}).get("name"),
            "family": (strategy_lab.get("champion") or {}).get("family"),
            "aggregate_score": (strategy_lab.get("champion") or {}).get("aggregate_score"),
            "symbol_count": (strategy_lab.get("champion") or {}).get("symbol_count"),
            "average_compounded_return": (strategy_lab.get("champion") or {}).get("average_compounded_return"),
            "profitable_symbol_rate": (strategy_lab.get("champion") or {}).get("profitable_symbol_rate"),
            "config": (strategy_lab.get("champion") or {}).get("config") or {},
        },
        "challengers": [
            {
                "name": row.get("name"),
                "family": row.get("family"),
                "aggregate_score": row.get("aggregate_score"),
                "average_compounded_return": row.get("average_compounded_return"),
            }
            for row in strategy_lab.get("challengers", [])
        ],
    }
    champion_governance = reconcile_champion_registry(
        latest_strategy_lab=strategy_lab,
        memory_summary=pre_run_memory_summary,
        registry_path=champion_registry_path,
        auto_retrain_summary=auto_retrain_summary,
    )
    active_champion = champion_governance.get("active_champion") or strategy_lab.get("champion") or {}
    active_champion_config = active_champion.get("config") or {}
    summary["steps"]["champion_governance"] = {
        "registry_path": champion_registry_path,
        "active_champion": {
            "name": active_champion.get("name"),
            "family": active_champion.get("family"),
            "aggregate_score": active_champion.get("aggregate_score"),
            "profitable_symbol_rate": active_champion.get("profitable_symbol_rate"),
            "average_compounded_return": active_champion.get("average_compounded_return"),
            "config": active_champion_config,
        },
        "strategies": champion_governance.get("strategies", []),
        "latest_lab_champion": {
            "name": (champion_governance.get("latest_lab_champion") or {}).get("name"),
            "family": (champion_governance.get("latest_lab_champion") or {}).get("family"),
            "aggregate_score": (champion_governance.get("latest_lab_champion") or {}).get("aggregate_score"),
        },
        "decision": champion_governance.get("last_decision"),
        "metrics": champion_governance.get("governance_metrics", {}),
    }
    shadow_runs = asyncio.run(_run_shadow_challenger_cycles(
        challengers=_select_shadow_candidates(champion_governance),
        csv_1h=csv_1h,
        csv_15m=csv_15m,
        csv_5m=csv_5m,
        research_symbols=research_symbols,
        execution_symbols=execution_symbols,
        disable_symbols=pre_disable_symbols,
        state_path=state_path,
        output_summary_dir=output_summary_dir,
        output_multi_tf_dir=output_multi_tf_dir,
        watchlist_min_positive_rate=watchlist_min_positive_rate,
        watchlist_min_compounded_return=watchlist_min_compounded_return,
        watchlist_min_trades=watchlist_min_trades,
        watchlist_max_worst_drawdown=watchlist_max_worst_drawdown,
        execution_overrides=execution_overrides,
        limit=shadow_challenger_count,
    ))
    champion_governance = update_shadow_runs(
        shadow_runs=shadow_runs,
        registry_path=champion_registry_path,
    )
    summary["steps"]["shadow_challengers"] = {
        "count": len(shadow_runs),
        "runs": shadow_runs,
    }
    summary["steps"]["shadow_governance"] = champion_governance.get("shadow_evaluation", {})

    parallel_root = Path(output_summary_dir) / "parallel"
    parallel_root.mkdir(parents=True, exist_ok=True)
    strategy_runs: List[Dict[str, Any]] = []
    primary_run = _build_strategy_watchlist(
        strategy=active_champion,
        csv_1h=csv_1h,
        csv_15m=csv_15m,
        csv_5m=csv_5m,
        research_symbols=research_symbols,
        execution_symbols=execution_symbols,
        disable_symbols=execution_block_symbols,
        output_summary_dir=str(parallel_root / _slugify_label(str(active_champion.get("name") or "active"))),
        output_multi_tf_dir=str(Path(output_multi_tf_dir) / "parallel" / _slugify_label(str(active_champion.get("name") or "active"))),
        min_positive_rate=watchlist_min_positive_rate,
        min_compounded_return=watchlist_min_compounded_return,
        min_trades=watchlist_min_trades,
        max_worst_drawdown=watchlist_max_worst_drawdown,
    )
    strategy_runs.append(primary_run)

    for row in _select_parallel_execution_strategies(champion_governance, limit=parallel_strategy_count):
        strategy_runs.append(_build_strategy_watchlist(
            strategy=row,
            csv_1h=csv_1h,
            csv_15m=csv_15m,
            csv_5m=csv_5m,
            research_symbols=research_symbols,
            execution_symbols=execution_symbols,
            disable_symbols=execution_block_symbols,
            output_summary_dir=str(parallel_root / _slugify_label(str(row.get("name") or row.get("family") or "parallel"))),
            output_multi_tf_dir=str(Path(output_multi_tf_dir) / "parallel" / _slugify_label(str(row.get("name") or row.get("family") or "parallel"))),
            min_positive_rate=watchlist_min_positive_rate,
            min_compounded_return=watchlist_min_compounded_return,
            min_trades=watchlist_min_trades,
            max_worst_drawdown=watchlist_max_worst_drawdown,
        ))

    walk_forward = primary_run["walk_forward"]
    walk_forward_report_path = primary_run["walk_forward_report_path"]
    summary["steps"]["walk_forward"] = {
        "report_paths": walk_forward.get("report_paths", {}),
        "summary_count": len(walk_forward.get("summaries", [])),
        "strategy_source": "active_champion_registry",
        "champion_strategy_name": active_champion.get("name"),
        "champion_strategy_family": active_champion.get("family"),
        "top_symbols": [
            {
                "symbol": item.symbol,
                "stability_score": item.stability_score,
                "compounded_oos_return": item.compounded_oos_return,
                "total_oos_trades": item.total_oos_trades,
            }
            for item in walk_forward.get("summaries", [])[:10]
        ],
    }
    summary["steps"]["parallel_execution_strategies"] = {
        "strategy_count": len(strategy_runs),
        "strategies": [
            {
                "strategy_name": item.get("strategy_name"),
                "strategy_family": item.get("strategy_family"),
                "strategy_status": item.get("strategy_status"),
                "strategy_weight": item.get("strategy_weight"),
                "strategy_candidate_quota": item.get("strategy_candidate_quota"),
                "aggregate_score": item.get("aggregate_score"),
                "watchlist_path": item.get("watchlist_path"),
                "candidate_count": len(item.get("candidates", [])),
                "top_candidates": [
                    {
                        "symbol": row.get("symbol"),
                        "score": row.get("watchlist_score", row.get("stability_score")),
                        "return": row.get("compounded_oos_return"),
                        "drawdown": row.get("worst_oos_drawdown"),
                        "trades": row.get("total_oos_trades"),
                    }
                    for row in item.get("candidates", [])[:5]
                ],
            }
            for item in strategy_runs
        ],
    }

    if not walk_forward_report_path:
        raise RuntimeError("Walk-forward report was not generated.")

    merged_watchlist = _merge_parallel_watchlists(strategy_runs, cooldown_symbols=pre_cooldown_symbols)
    raw_watchlist_path = str(Path(output_summary_dir) / f"watchlist_parallel_raw_{datetime.now():%Y%m%d_%H%M%S}.json")
    Path(raw_watchlist_path).write_text(json.dumps(merged_watchlist, indent=2, ensure_ascii=False), encoding="utf-8")
    watchlist_path = _write_filtered_watchlist(
        watchlist=merged_watchlist,
        output_summary_dir=output_summary_dir,
        disable_symbols=pre_disable_symbols,
        allowed_symbols=execution_symbols,
    )
    watchlist_candidates = json.loads(Path(watchlist_path).read_text(encoding="utf-8")).get("candidates", [])
    summary["steps"]["watchlist"] = {
        "watchlist_path": watchlist_path,
        "raw_watchlist_path": raw_watchlist_path,
        "candidate_count": len(watchlist_candidates),
        "disabled_symbols": pre_disable_symbols,
        "execution_pause_symbols": pre_execution_pause_symbols,
        "allowed_execution_symbols": execution_symbols,
        "candidates": [
            {
                "symbol": row.get("symbol"),
                "score": row.get("watchlist_score", row.get("stability_score")),
                "return": row.get("compounded_oos_return"),
                "drawdown": row.get("worst_oos_drawdown"),
                "trades": row.get("total_oos_trades"),
                "strategy_name": row.get("strategy_name"),
                "strategy_family": row.get("strategy_family"),
                "strategy_count": row.get("strategy_count"),
                "combined_watchlist_score": row.get("combined_watchlist_score"),
                "cooldown_penalized": row.get("cooldown_penalized"),
            }
            for row in watchlist_candidates
        ],
    }

    diagnostics_report = None
    if run_diagnostics or execute:
        diagnostics_report = run_network_diagnostics(output_dir=output_network_dir, include_private=True)
        summary["steps"]["network_diagnostics"] = {
            "report_path": diagnostics_report.get("report_path", ""),
            "summary": diagnostics_report.get("summary", {}),
            "diagnosis": diagnostics_report.get("diagnosis", []),
        }

    execution_decision = _should_allow_execute(
        requested_execute=execute,
        diagnostics_report=diagnostics_report,
        force_dry_run=force_dry_run,
        freshness_report=freshness_report,
    )
    execution_overrides = dict(execution_overrides or {})
    max_open_positions = int(execution_overrides.get("max_open_positions", 3))
    max_long_positions = int(execution_overrides.get("max_long_positions", 2))
    max_short_positions = int(execution_overrides.get("max_short_positions", 2))
    max_new_positions_per_cycle = int(execution_overrides.get("max_new_positions_per_cycle", 2))
    max_total_notional = float(execution_overrides.get("max_total_notional", 300.0))
    risk_usdt = float(execution_overrides.get("risk_usdt", 10.0))
    max_notional = float(execution_overrides.get("max_notional", 100.0))
    min_hold_bars_for_signal_exit = int(execution_overrides.get("min_hold_bars_for_signal_exit", 6))
    min_signal_reversal_score_gap = float(execution_overrides.get("min_signal_reversal_score_gap", 1.1))
    execution_state_path = state_path
    if not bool(execution_decision["execute"]):
        execution_state_path = _derive_dry_run_state_path(state_path, output_summary_dir)
        state_source = Path(state_path)
        state_target = Path(execution_state_path)
        state_target.parent.mkdir(parents=True, exist_ok=True)
        if state_source.exists():
            shutil.copyfile(state_source, state_target)
    trade_result = asyncio.run(run_multitimeframe_cycle(
        csv_15m=csv_15m,
        csv_5m=csv_5m,
        csv_1h=csv_1h,
        watchlist_path=watchlist_path,
        state_path=execution_state_path,
        output_dir=output_multi_tf_dir,
        risk_usdt=risk_usdt,
        max_notional=max_notional,
        max_open_positions=max_open_positions,
        max_long_positions=max_long_positions,
        max_short_positions=max_short_positions,
        max_new_positions_per_cycle=max_new_positions_per_cycle,
        max_total_notional=max_total_notional,
        cooldown_symbols=pre_cooldown_symbols,
        min_hold_bars_for_signal_exit=min_hold_bars_for_signal_exit,
        min_signal_reversal_score_gap=min_signal_reversal_score_gap,
        execute=bool(execution_decision["execute"]),
        trading_mode="demo",
    ))
    summary["steps"]["execution"] = {
        "requested_execute": execute,
        "actual_execute": bool(execution_decision["execute"]),
        "decision_reason": execution_decision["reason"],
        "report_path": trade_result.get("report_path", ""),
        "action_count": len(trade_result.get("actions", [])),
        "open_position_count": len(trade_result.get("open_positions", {})),
        "state_path": execution_state_path,
        "managed_state_path": state_path,
    }
    trade_memory = ingest_cycle_report_and_prune(
        cycle_report_path=trade_result.get("report_path", ""),
        memory_dir=output_trade_memory_dir,
        state_path=state_path,
    )
    summary["steps"]["trade_memory"] = trade_memory
    post_run_memory_summary = summarize_trade_memory(memory_dir=output_trade_memory_dir)
    trade_review = export_trade_review(
        post_run_memory_summary,
        output_dir=str(Path(output_trade_memory_dir) / "reviews"),
    )
    summary["steps"]["trade_review"] = {
        "review_path": trade_review.get("review_path"),
        "review_flags": (trade_review.get("review") or {}).get("review_flags", {}),
        "top_loss_symbols": (trade_review.get("review") or {}).get("top_loss_symbols", [])[:5],
        "top_negative_close_reasons": (trade_review.get("review") or {}).get("top_negative_close_reasons", [])[:5],
    }
    champion_governance = advance_probationary_champion(
        memory_summary=post_run_memory_summary,
        registry_path=champion_registry_path,
    )
    summary["steps"]["post_run_champion_governance"] = {
        "registry_path": champion_registry_path,
        "active_champion": {
            "name": (champion_governance.get("active_champion") or {}).get("name"),
            "family": (champion_governance.get("active_champion") or {}).get("family"),
            "aggregate_score": (champion_governance.get("active_champion") or {}).get("aggregate_score"),
        },
        "decision": champion_governance.get("last_decision"),
        "promotion_evaluation": champion_governance.get("promotion_evaluation", {}),
    }
    evolution_report = build_evolution_report(
        memory_dir=output_trade_memory_dir,
        strategy_registry_path=champion_registry_path,
    )
    evolution_report_path = export_evolution_report(
        evolution_report,
        output_dir=output_evolution_dir,
    )
    summary["steps"]["evolution"] = {
        "report_path": evolution_report_path,
        "memory_realized_pnl": evolution_report.get("memory_summary", {}).get("realized_pnl"),
        "retrain_symbols": [
            row.get("symbol")
            for row in evolution_report.get("recommendations", {}).get("retrain_symbols", [])
        ],
        "execution_pause_symbols": [
            row.get("symbol")
            for row in evolution_report.get("recommendations", {}).get("execution_pause_symbols", [])
        ],
        "cooldown_symbols": [
            row.get("symbol")
            for row in evolution_report.get("recommendations", {}).get("cooldown_symbols", [])
        ],
        "disable_symbols": [
            row.get("symbol")
            for row in evolution_report.get("recommendations", {}).get("disable_symbols", [])
        ],
    }

    out_dir = Path(output_summary_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = out_dir / f"mainline_pipeline_{stamp}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["report_path"] = str(summary_path)
    return summary


def main() -> None:
    _configure_windows_event_loop_policy()
    parser = argparse.ArgumentParser(description="Run the retained multi-timeframe mainline pipeline")
    parser.add_argument("--csv-1h", default="data/repository/binance_1h_top50_repository.csv")
    parser.add_argument("--csv-15m", default="data/repository/binance_15m_top50_repository.csv")
    parser.add_argument("--csv-5m", default="data/repository/binance_5m_top50_repository.csv")
    parser.add_argument("--refresh-universe", action="store_true", help="Refresh live top universe and rebuild stable pool")
    parser.add_argument("--diagnose-network", action="store_true", help="Run demo network diagnostics before execution")
    parser.add_argument("--execute", action="store_true", help="Attempt demo execution after diagnostics")
    parser.add_argument("--force-dry-run", action="store_true", help="Always run execution step in dry-run mode")
    parser.add_argument("--summary-dir", default=DEFAULT_SUMMARY_DIR)
    parser.add_argument("--multi-tf-dir", default=DEFAULT_MULTI_TF_DIR)
    parser.add_argument("--network-dir", default=DEFAULT_NETWORK_DIR)
    parser.add_argument("--strategy-lab-dir", default=DEFAULT_STRATEGY_LAB_DIR)
    parser.add_argument("--trade-memory-dir", default=DEFAULT_TRADE_MEMORY_DIR)
    parser.add_argument("--evolution-dir", default=DEFAULT_EVOLUTION_DIR)
    parser.add_argument("--ai-dir", default=DEFAULT_AI_DIR)
    parser.add_argument("--state", default=DEFAULT_STATE_PATH)
    parser.add_argument("--no-refresh-data", action="store_true")
    parser.add_argument("--watchlist-min-positive-rate", type=float, default=0.5)
    parser.add_argument("--watchlist-min-compounded-return", type=float, default=0.0)
    parser.add_argument("--watchlist-min-trades", type=int, default=150)
    parser.add_argument("--watchlist-max-worst-drawdown", type=float, default=0.10)
    parser.add_argument("--market-cap-limit", type=int, default=50)
    parser.add_argument("--max-open-positions", type=int, default=3)
    parser.add_argument("--max-long-positions", type=int, default=2)
    parser.add_argument("--max-short-positions", type=int, default=2)
    parser.add_argument("--max-new-positions-per-cycle", type=int, default=2)
    parser.add_argument("--max-total-notional", type=float, default=300.0)
    parser.add_argument("--risk-usdt", type=float, default=10.0)
    parser.add_argument("--max-notional", type=float, default=100.0)
    parser.add_argument("--min-hold-bars-for-signal-exit", type=int, default=6)
    parser.add_argument("--min-signal-reversal-score-gap", type=float, default=1.1)
    parser.add_argument("--shadow-challenger-count", type=int, default=1)
    parser.add_argument("--parallel-strategy-count", type=int, default=3)
    parser.add_argument("--ignore-cooldown-symbols", action="store_true")
    args = parser.parse_args()

    result = run_mainline_pipeline(
        csv_1h=args.csv_1h,
        csv_15m=args.csv_15m,
        csv_5m=args.csv_5m,
        refresh_universe=args.refresh_universe,
        run_diagnostics=args.diagnose_network,
        execute=args.execute,
        force_dry_run=args.force_dry_run,
        market_cap_limit=args.market_cap_limit,
        output_summary_dir=args.summary_dir,
        output_multi_tf_dir=args.multi_tf_dir,
        output_network_dir=args.network_dir,
        output_strategy_lab_dir=args.strategy_lab_dir,
        output_trade_memory_dir=args.trade_memory_dir,
        output_evolution_dir=args.evolution_dir,
        output_ai_dir=args.ai_dir,
        state_path=args.state,
        refresh_data_before_run=not args.no_refresh_data,
        watchlist_min_positive_rate=args.watchlist_min_positive_rate,
        watchlist_min_compounded_return=args.watchlist_min_compounded_return,
        watchlist_min_trades=args.watchlist_min_trades,
        watchlist_max_worst_drawdown=args.watchlist_max_worst_drawdown,
        execution_overrides={
            "max_open_positions": args.max_open_positions,
            "max_long_positions": args.max_long_positions,
            "max_short_positions": args.max_short_positions,
            "max_new_positions_per_cycle": args.max_new_positions_per_cycle,
            "max_total_notional": args.max_total_notional,
            "risk_usdt": args.risk_usdt,
            "max_notional": args.max_notional,
            "min_hold_bars_for_signal_exit": args.min_hold_bars_for_signal_exit,
            "min_signal_reversal_score_gap": args.min_signal_reversal_score_gap,
        },
        shadow_challenger_count=args.shadow_challenger_count,
        parallel_strategy_count=args.parallel_strategy_count,
        ignore_cooldown_symbols=args.ignore_cooldown_symbols,
    )
    print("\nMAINLINE PIPELINE")
    print("=" * 70)
    print(f"Report:      {result['report_path']}")
    print(f"Universe:    {result['steps']['universe']['stable_report_path']}")
    print(f"WalkForward: {result['steps']['walk_forward']['report_paths'].get('json', '')}")
    print(f"Watchlist:   {result['steps']['watchlist']['watchlist_path']}")
    execution = result["steps"]["execution"]
    print(
        f"Execution:   actual_execute={execution['actual_execute']} "
        f"reason={execution['decision_reason']} actions={execution['action_count']}"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
