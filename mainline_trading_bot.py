"""Long-running bot for the retained mainline trading workflow.

The retained mainline has two rhythms:
1. Research cycle: refresh stable universe, rerun multi-timeframe walk-forward,
   rebuild the conservative watchlist, then execute.
2. Execution-only cycle: reuse the latest watchlist and only manage/open
   positions, which is much lighter and better suited to 5m/15m monitoring.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from mainline_pipeline import (
    DEFAULT_MULTI_TF_DIR,
    DEFAULT_NETWORK_DIR,
    DEFAULT_STATE_PATH,
    DEFAULT_SUMMARY_DIR,
    _configure_windows_event_loop_policy,
    _latest_path,
    _should_allow_execute,
    run_mainline_pipeline,
)
from mainline_governance import (
    DEFAULT_GOVERNANCE_PATH,
    current_entry_policy,
    load_governance_state,
    save_governance_state,
    summarize_cycle_for_governance,
    update_governance_state,
)
from multi_timeframe_repository import _default_latest_path
from multi_timeframe_execution import run_multitimeframe_cycle
from network_diagnostics import run_network_diagnostics
from oi_data_repository import download_recent_to_repository


DEFAULT_REFRESH_DAYS = {
    "1h": 3,
    "15m": 2,
    "5m": 1,
}


def _write_cycle_report(output_dir: str, payload: Dict[str, Any]) -> str:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"mainline_bot_cycle_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _latest_watchlist_or_none() -> Optional[str]:
    try:
        return _latest_path("watchlist_*.json")
    except FileNotFoundError:
        return None


def _parse_days_map(value: Optional[str]) -> Dict[str, int]:
    result = dict(DEFAULT_REFRESH_DAYS)
    if not value:
        return result
    for chunk in value.split(","):
        text = chunk.strip()
        if not text or ":" not in text:
            continue
        key, raw = text.split(":", 1)
        try:
            result[key.strip()] = int(raw.strip())
        except ValueError:
            continue
    return result


def _load_watchlist_symbols(path: str) -> List[str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [str(row.get("symbol")) for row in payload.get("candidates", []) if row.get("symbol")]


def _load_stable_universe_symbols() -> List[str]:
    universe_path = Path("reports/binance_filtered_universe_top30_stable.json")
    if not universe_path.exists():
        return []
    payload = json.loads(universe_path.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    if rows:
        return [str(row.get("display_symbol")) for row in rows if row.get("display_symbol")]
    return [str(item) for item in payload.get("display_symbols", []) if item]


def _refresh_multi_tf_repositories(
    csv_1h: str,
    csv_15m: str,
    csv_5m: str,
    symbols: List[str],
    days_map: Dict[str, int],
) -> Dict[str, Any]:
    if not symbols:
        return {
            "status": "skipped",
            "reason": "no_symbols",
            "intervals": {},
        }

    intervals = {
        "1h": csv_1h,
        "15m": csv_15m,
        "5m": csv_5m,
    }
    results: Dict[str, Any] = {}
    for interval, history_path in intervals.items():
        history = Path(history_path)
        latest = Path(_default_latest_path(str(history.parent), interval, 50))
        result = download_recent_to_repository(
            symbols=symbols,
            interval=interval,
            days=int(days_map.get(interval, DEFAULT_REFRESH_DAYS[interval])),
            history_path=str(history),
            latest_path=str(latest),
        )
        results[interval] = result
    return {
        "status": "ok",
        "symbol_count": len(symbols),
        "symbols": symbols,
        "intervals": results,
    }


async def _run_execution_only_cycle(
    csv_1h: str,
    csv_15m: str,
    csv_5m: str,
    watchlist_path: str,
    state_path: str,
    run_diagnostics: bool,
    execute: bool,
    force_dry_run: bool,
    output_multi_tf_dir: str,
    output_network_dir: str,
    execution_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    diagnostics_report = None
    if run_diagnostics or execute:
        diagnostics_report = run_network_diagnostics(output_dir=output_network_dir, include_private=True)

    execution_decision = _should_allow_execute(
        requested_execute=execute,
        diagnostics_report=diagnostics_report,
        force_dry_run=force_dry_run,
    )
    execution_overrides = dict(execution_overrides or {})
    trade_result = await run_multitimeframe_cycle(
        csv_15m=csv_15m,
        csv_5m=csv_5m,
        csv_1h=csv_1h,
        watchlist_path=watchlist_path,
        state_path=state_path,
        output_dir=output_multi_tf_dir,
        risk_usdt=float(execution_overrides.get("risk_usdt", 10.0)),
        max_notional=float(execution_overrides.get("max_notional", 100.0)),
        max_open_positions=int(execution_overrides.get("max_open_positions", 2)),
        max_long_positions=int(execution_overrides.get("max_long_positions", 2)),
        max_short_positions=int(execution_overrides.get("max_short_positions", 1)),
        max_new_positions_per_cycle=int(execution_overrides.get("max_new_positions_per_cycle", 1)),
        max_total_notional=float(execution_overrides.get("max_total_notional", 200.0)),
        execute=bool(execution_decision["execute"]),
        trading_mode="demo",
        sync_with_exchange=True,
    )
    return {
        "mode": "execution_only",
        "watchlist_path": watchlist_path,
        "network_diagnostics": {
            "report_path": diagnostics_report.get("report_path", "") if diagnostics_report else "",
            "summary": diagnostics_report.get("summary", {}) if diagnostics_report else {},
            "diagnosis": diagnostics_report.get("diagnosis", []) if diagnostics_report else [],
        } if diagnostics_report else None,
        "execution": {
            "requested_execute": execute,
            "actual_execute": bool(execution_decision["execute"]),
            "decision_reason": execution_decision["reason"],
            "report_path": trade_result.get("report_path", ""),
            "action_count": len(trade_result.get("actions", [])),
            "open_position_count": len(trade_result.get("open_positions", {})),
            "state_path": state_path,
        },
        "trade_result": trade_result,
    }


def run_mainline_bot(
    csv_1h: str,
    csv_15m: str,
    csv_5m: str,
    sleep_seconds: int,
    cycles: int,
    execute: bool,
    force_dry_run: bool,
    diagnose_network: bool,
    refresh_universe: bool,
    research_every: int,
    refresh_universe_every: int,
    summary_dir: str,
    multi_tf_dir: str,
    network_dir: str,
    state_path: str,
    refresh_data_every_cycle: bool,
    refresh_days_map: Dict[str, int],
    governance_path: str = DEFAULT_GOVERNANCE_PATH,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    cycle = 0
    governance_state = load_governance_state(governance_path)

    while cycles <= 0 or cycle < cycles:
        cycle += 1
        is_research_cycle = cycle == 1 or (research_every > 0 and (cycle - 1) % research_every == 0)
        should_refresh_universe = refresh_universe and (
            cycle == 1 or (refresh_universe_every > 0 and (cycle - 1) % refresh_universe_every == 0)
        )

        print(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] Mainline bot cycle {cycle} starting")
        payload: Dict[str, Any] = {
            "generated_at": datetime.now().isoformat(),
            "cycle": cycle,
            "execute_requested": execute,
            "force_dry_run": force_dry_run,
            "mode": "research_and_execute" if is_research_cycle else "execution_only",
            "refresh_universe": should_refresh_universe,
            "refresh_data_every_cycle": refresh_data_every_cycle,
        }
        entry_policy = current_entry_policy(governance_state)
        payload["governance_pre_cycle"] = entry_policy

        try:
            data_refresh_result: Optional[Dict[str, Any]] = None
            if refresh_data_every_cycle:
                refresh_symbols = _load_stable_universe_symbols() if is_research_cycle else []
                if not refresh_symbols:
                    latest_watchlist = _latest_watchlist_or_none()
                    if latest_watchlist:
                        refresh_symbols = _load_watchlist_symbols(latest_watchlist)
                data_refresh_result = _refresh_multi_tf_repositories(
                    csv_1h=csv_1h,
                    csv_15m=csv_15m,
                    csv_5m=csv_5m,
                    symbols=refresh_symbols,
                    days_map=refresh_days_map,
                )

            if is_research_cycle:
                result = run_mainline_pipeline(
                    csv_1h=csv_1h,
                    csv_15m=csv_15m,
                    csv_5m=csv_5m,
                    refresh_universe=should_refresh_universe,
                    run_diagnostics=diagnose_network,
                    execute=execute,
                    force_dry_run=force_dry_run,
                    output_summary_dir=summary_dir,
                    output_multi_tf_dir=multi_tf_dir,
                    output_network_dir=network_dir,
                    state_path=state_path,
                    execution_overrides={
                        "max_new_positions_per_cycle": entry_policy["max_new_positions_per_cycle"],
                    },
                )
            else:
                watchlist_path = _latest_watchlist_or_none()
                if not watchlist_path:
                    raise FileNotFoundError("No watchlist found for execution-only cycle.")
                result = asyncio.run(_run_execution_only_cycle(
                    csv_1h=csv_1h,
                    csv_15m=csv_15m,
                    csv_5m=csv_5m,
                    watchlist_path=watchlist_path,
                    state_path=state_path,
                    run_diagnostics=diagnose_network,
                    execute=execute,
                    force_dry_run=force_dry_run,
                    output_multi_tf_dir=multi_tf_dir,
                    output_network_dir=network_dir,
                    execution_overrides={
                        "max_new_positions_per_cycle": entry_policy["max_new_positions_per_cycle"],
                    },
                ))

            payload["status"] = "ok"
            payload["data_refresh"] = data_refresh_result
            payload["result"] = result
        except Exception as exc:
            payload["status"] = "error"
            payload["data_refresh"] = data_refresh_result if "data_refresh_result" in locals() else None
            payload["error"] = str(exc)
            payload["traceback"] = traceback.format_exc()

        cycle_summary = summarize_cycle_for_governance(payload)
        governance_state = update_governance_state(governance_state, cycle_summary)
        governance_report_path = save_governance_state(governance_state, governance_path)
        payload["governance_post_cycle"] = {
            "mode": governance_state.get("mode"),
            "allow_new_entries": governance_state.get("allow_new_entries"),
            "reasons": governance_state.get("reasons", []),
            "report_path": governance_report_path,
        }
        payload["report_path"] = _write_cycle_report(summary_dir, payload)
        results.append(payload)

        result = payload.get("result") or {}
        execution = (
            (result.get("steps") or {}).get("execution", {})
            if payload["mode"] == "research_and_execute"
            else result.get("execution", {})
        )
        print(
            f"Cycle {cycle} complete: status={payload['status']}, "
            f"actual_execute={execution.get('actual_execute', False)}, "
            f"actions={execution.get('action_count', 0)}, "
            f"open_positions={execution.get('open_position_count', 0)}, "
            f"report={payload['report_path']}"
        )

        if cycles > 0 and cycle >= cycles:
            break
        time.sleep(max(1, sleep_seconds))

    return results


def main() -> None:
    _configure_windows_event_loop_policy()
    parser = argparse.ArgumentParser(description="Run the retained mainline bot loop")
    parser.add_argument("--csv-1h", default="data/repository/binance_1h_top50_repository.csv")
    parser.add_argument("--csv-15m", default="data/repository/binance_15m_top50_repository.csv")
    parser.add_argument("--csv-5m", default="data/repository/binance_5m_top50_repository.csv")
    parser.add_argument("--sleep-seconds", type=int, default=300, help="Seconds between cycles")
    parser.add_argument("--cycles", type=int, default=0, help="Number of cycles. 0 means run forever")
    parser.add_argument("--execute", action="store_true", help="Attempt Binance Demo execution")
    parser.add_argument("--force-dry-run", action="store_true", help="Always keep execution in dry-run mode")
    parser.add_argument("--diagnose-network", action="store_true", help="Run demo network diagnostics before execution")
    parser.add_argument("--refresh-universe", action="store_true", help="Allow stable universe refresh on configured cycles")
    parser.add_argument("--research-every", type=int, default=12, help="Run full research pipeline every N cycles")
    parser.add_argument("--refresh-universe-every", type=int, default=72, help="Refresh stable universe every N cycles")
    parser.add_argument("--summary-dir", default=DEFAULT_SUMMARY_DIR)
    parser.add_argument("--multi-tf-dir", default=DEFAULT_MULTI_TF_DIR)
    parser.add_argument("--network-dir", default=DEFAULT_NETWORK_DIR)
    parser.add_argument("--state", default=DEFAULT_STATE_PATH)
    parser.add_argument("--no-refresh-data", action="store_true", help="Skip per-cycle multi-timeframe repository refresh")
    parser.add_argument("--refresh-days-map", default="1h:3,15m:2,5m:1", help="Recent lookback days per interval")
    parser.add_argument("--governance-path", default=DEFAULT_GOVERNANCE_PATH)
    args = parser.parse_args()

    run_mainline_bot(
        csv_1h=args.csv_1h,
        csv_15m=args.csv_15m,
        csv_5m=args.csv_5m,
        sleep_seconds=args.sleep_seconds,
        cycles=args.cycles,
        execute=args.execute,
        force_dry_run=args.force_dry_run,
        diagnose_network=args.diagnose_network,
        refresh_universe=args.refresh_universe,
        research_every=args.research_every,
        refresh_universe_every=args.refresh_universe_every,
        summary_dir=args.summary_dir,
        multi_tf_dir=args.multi_tf_dir,
        network_dir=args.network_dir,
        state_path=args.state,
        refresh_data_every_cycle=not args.no_refresh_data,
        refresh_days_map=_parse_days_map(args.refresh_days_map),
        governance_path=args.governance_path,
    )


if __name__ == "__main__":
    main()
