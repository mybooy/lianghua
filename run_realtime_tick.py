"""Single-tick realtime runner for the retained mainline workflow.

This script is designed for external schedulers/heartbeats.
Each invocation:
1. Computes the latest completed 5m/15m/1h bar close.
2. Chooses the highest-priority interval that has not been processed yet.
3. Runs exactly one matching tick:
   - 1h -> full mainline cycle
   - 15m -> execution-only cycle with 15m+5m refresh
   - 5m -> execution-only cycle with 5m refresh
4. Persists processed bar timestamps to avoid duplicate work on delayed wakeups.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from realtime_mainline_daemon import (
    DEFAULT_MULTI_TF_DIR,
    DEFAULT_NETWORK_DIR,
    DEFAULT_STATE_PATH,
    DEFAULT_SUMMARY_DIR,
    INTERVAL_MINUTES,
    RealtimeMainlineDaemon,
    _configure_windows_event_loop_policy,
    _parse_days_map,
    _parse_execution_overrides,
)


INTERVAL_ORDER = ["1h", "15m", "5m"]
STATE_FILE = Path("reports/mainline/realtime_tick_state.json")


def _interval_close_ms(now: datetime, interval: str) -> int:
    seconds = int(now.timestamp())
    step_seconds = INTERVAL_MINUTES[interval] * 60
    return (seconds // step_seconds) * step_seconds * 1000


def _load_state(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"processed": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"processed": {}}


def _save_state(path: Path, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _choose_due_interval(now: datetime, state: Dict[str, Any]) -> Optional[Tuple[str, int]]:
    processed = state.get("processed", {}) or {}
    closes = {interval: _interval_close_ms(now, interval) for interval in INTERVAL_ORDER}
    for interval in INTERVAL_ORDER:
        last_processed = int(processed.get(interval, 0) or 0)
        if closes[interval] > last_processed:
            return interval, closes[interval]
    return None


def _advance_processed(state: Dict[str, Any], interval: str, close_ms: int) -> None:
    processed = dict(state.get("processed", {}) or {})
    if interval == "1h":
        processed["1h"] = close_ms
        processed["15m"] = max(int(processed.get("15m", 0) or 0), close_ms)
        processed["5m"] = max(int(processed.get("5m", 0) or 0), close_ms)
    elif interval == "15m":
        processed["15m"] = close_ms
        processed["5m"] = max(int(processed.get("5m", 0) or 0), close_ms)
    else:
        processed["5m"] = close_ms
    state["processed"] = processed
    state["last_run_at"] = datetime.now().isoformat()
    state["last_interval"] = interval
    state["last_close_ms"] = close_ms


async def _run_interval_tick(args: argparse.Namespace, interval: str) -> Dict[str, Any]:
    daemon = RealtimeMainlineDaemon(
        csv_1h=args.csv_1h,
        csv_15m=args.csv_15m,
        csv_5m=args.csv_5m,
        execute=args.execute,
        force_dry_run=args.force_dry_run,
        diagnose_network=args.diagnose_network,
        ignore_cooldown_symbols=args.ignore_cooldown_symbols,
        parallel_strategy_count=args.parallel_strategy_count,
        shadow_challenger_count=args.shadow_challenger_count,
        trigger_symbol=args.trigger_symbol,
        summary_dir=args.summary_dir,
        multi_tf_dir=args.multi_tf_dir,
        network_dir=args.network_dir,
        state_path=args.state_path,
        refresh_universe_every_hours=args.refresh_universe_every_hours,
        refresh_days_map=_parse_days_map(args.refresh_days_map),
        execution_overrides=_parse_execution_overrides(args),
        event_source_mode="clock",
        run_seconds=0,
    )
    if interval == "1h":
        return await daemon._run_full_cycle(reason="tick_runner:1h")
    if interval == "15m":
        return await daemon._run_execution_cycle(reason="tick_runner:15m", refresh_intervals=["15m", "5m"])
    return await daemon._run_execution_cycle(reason="tick_runner:5m", refresh_intervals=["5m"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Single-tick runner for realtime mainline scheduling")
    parser.add_argument("--csv-1h", default="data/repository/binance_1h_top50_repository.csv")
    parser.add_argument("--csv-15m", default="data/repository/binance_15m_top50_repository.csv")
    parser.add_argument("--csv-5m", default="data/repository/binance_5m_top50_repository.csv")
    parser.add_argument("--summary-dir", default=DEFAULT_SUMMARY_DIR)
    parser.add_argument("--multi-tf-dir", default=DEFAULT_MULTI_TF_DIR)
    parser.add_argument("--network-dir", default=DEFAULT_NETWORK_DIR)
    parser.add_argument("--state-path", default=DEFAULT_STATE_PATH)
    parser.add_argument("--trigger-symbol", default="BTC/USDT:USDT")
    parser.add_argument("--refresh-universe-every-hours", type=float, default=24.0)
    parser.add_argument("--refresh-days-map", default=None)
    parser.add_argument("--parallel-strategy-count", type=int, default=3)
    parser.add_argument("--shadow-challenger-count", type=int, default=1)
    parser.add_argument("--risk-usdt", type=float, default=10.0)
    parser.add_argument("--max-notional", type=float, default=100.0)
    parser.add_argument("--max-open-positions", type=int, default=3)
    parser.add_argument("--max-long-positions", type=int, default=2)
    parser.add_argument("--max-short-positions", type=int, default=2)
    parser.add_argument("--max-new-positions-per-cycle", type=int, default=2)
    parser.add_argument("--max-total-notional", type=float, default=300.0)
    parser.add_argument("--min-hold-bars-for-signal-exit", type=int, default=6)
    parser.add_argument("--min-signal-reversal-score-gap", type=float, default=1.1)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--diagnose-network", action="store_true")
    parser.add_argument("--force-dry-run", action="store_true")
    parser.add_argument("--ignore-cooldown-symbols", action="store_true")
    parser.add_argument("--interval", choices=INTERVAL_ORDER, default=None, help="Force a specific interval instead of auto-detecting due work.")
    parser.add_argument("--state-file", default=str(STATE_FILE))
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    _configure_windows_event_loop_policy()

    state_path = Path(args.state_file)
    state = _load_state(state_path)
    now = datetime.now()

    if args.interval:
        due = (args.interval, _interval_close_ms(now, args.interval))
    else:
        due = _choose_due_interval(now, state)
        if due is None:
            payload = {
                "generated_at": now.isoformat(),
                "mode": "noop",
                "reason": "no_new_bar_due",
                "processed": state.get("processed", {}),
            }
            print(json.dumps(payload, ensure_ascii=False))
            return

    interval, close_ms = due
    result = asyncio.run(_run_interval_tick(args, interval))
    _advance_processed(state, interval, close_ms)
    _save_state(state_path, state)

    payload = {
        "generated_at": datetime.now().isoformat(),
        "interval": interval,
        "close_ms": close_ms,
        "state_file": str(state_path),
        "result_report_path": (
            result.get("result", {}).get("report_path")
            if interval == "1h"
            else ((result.get("execution_payload") or {}).get("trade_result") or {}).get("report_path")
        ),
    }
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
