"""Event-driven realtime daemon for the retained mainline trading workflow.

Execution model:
1. Bootstrap with one full mainline cycle to build/watch latest governance + watchlist.
2. Subscribe to Binance futures kline close events for one heartbeat symbol on 5m/15m/1h.
3. Collapse overlapping bar closes:
   - 1h close -> full mainline cycle (research + governance + execution)
   - 15m close -> execution-only cycle with 15m + 5m refresh
   - 5m close -> execution-only cycle with 5m refresh

This keeps research relatively slow while making execution respond on bar close.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import traceback
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from time import monotonic
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from live_data_feeder import Kline, LiveDataFeeder
from mainline_pipeline import (
    DEFAULT_MARKET_CAP_UNIVERSE_REPORT,
    DEFAULT_MULTI_TF_DIR,
    DEFAULT_NETWORK_DIR,
    DEFAULT_STATE_PATH,
    DEFAULT_SUMMARY_DIR,
    _configure_windows_event_loop_policy,
    _extract_display_symbols,
    _latest_path,
    _resolve_market_cap_universe_report,
    run_mainline_pipeline,
)
from mainline_trading_bot import _run_execution_only_cycle
from multi_timeframe_repository import _default_latest_path
from oi_data_repository import download_recent_to_repository


INTERVAL_MINUTES = {
    "5m": 5,
    "15m": 15,
    "1h": 60,
}

DEFAULT_REFRESH_DAYS = {
    "1h": 3,
    "15m": 2,
    "5m": 1,
}


@dataclass
class TriggerEvent:
    interval: str
    close_ms: int
    close_iso: str


class RealtimeMainlineDaemon:
    def __init__(
        self,
        *,
        csv_1h: str,
        csv_15m: str,
        csv_5m: str,
        execute: bool,
        force_dry_run: bool,
        diagnose_network: bool,
        ignore_cooldown_symbols: bool,
        parallel_strategy_count: int,
        shadow_challenger_count: int,
        trigger_symbol: str,
        summary_dir: str,
        multi_tf_dir: str,
        network_dir: str,
        state_path: str,
        refresh_universe_every_hours: float,
        refresh_days_map: Optional[Dict[str, int]] = None,
        execution_overrides: Optional[Dict[str, Any]] = None,
        event_source_mode: str = "clock",
        run_seconds: int = 0,
    ) -> None:
        self.csv_1h = csv_1h
        self.csv_15m = csv_15m
        self.csv_5m = csv_5m
        self.execute = execute
        self.force_dry_run = force_dry_run
        self.diagnose_network = diagnose_network
        self.ignore_cooldown_symbols = ignore_cooldown_symbols
        self.parallel_strategy_count = parallel_strategy_count
        self.shadow_challenger_count = shadow_challenger_count
        self.trigger_symbol = trigger_symbol
        self.summary_dir = summary_dir
        self.multi_tf_dir = multi_tf_dir
        self.network_dir = network_dir
        self.state_path = state_path
        self.refresh_universe_every_hours = max(1.0, float(refresh_universe_every_hours))
        self.refresh_days_map = dict(DEFAULT_REFRESH_DAYS)
        self.refresh_days_map.update(refresh_days_map or {})
        self.execution_overrides = dict(execution_overrides or {})
        self.requested_event_source_mode = str(event_source_mode or "clock").lower()
        self.run_seconds = max(0, int(run_seconds))

        self.runtime_dir = Path(summary_dir) / "realtime"
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.runtime_dir / "realtime_daemon_status.json"

        self._queue: asyncio.Queue[TriggerEvent] = asyncio.Queue()
        self._feeders: List[LiveDataFeeder] = []
        self._pump_tasks: List[asyncio.Task[Any]] = []
        self._clock_task: Optional[asyncio.Task[Any]] = None
        self._pending_event: Optional[TriggerEvent] = None
        self._stop_requested = False
        self._started_at = datetime.now()
        self._last_universe_refresh_at: Optional[datetime] = None
        self._last_full_cycle_at: Optional[datetime] = None
        self._cycle_index = 0
        self._event_source_mode = "unknown"

    def _write_status(self, payload: Dict[str, Any]) -> None:
        snapshot = {
            "generated_at": datetime.now().isoformat(),
            "started_at": self._started_at.isoformat(),
            "trigger_symbol": self.trigger_symbol,
            "execute": self.execute,
            "force_dry_run": self.force_dry_run,
            "ignore_cooldown_symbols": self.ignore_cooldown_symbols,
            "event_source_mode": self._event_source_mode,
            "last_universe_refresh_at": self._last_universe_refresh_at.isoformat() if self._last_universe_refresh_at else None,
            "last_full_cycle_at": self._last_full_cycle_at.isoformat() if self._last_full_cycle_at else None,
            **payload,
        }
        self.status_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")

    def _next_cycle_report_path(self, prefix: str) -> Path:
        self._cycle_index += 1
        return self.runtime_dir / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}_{self._cycle_index:04d}.json"

    def _load_research_symbols(self) -> List[str]:
        report_path = _resolve_market_cap_universe_report(DEFAULT_MARKET_CAP_UNIVERSE_REPORT)
        return _extract_display_symbols(report_path)

    def _latest_watchlist_path(self) -> Optional[str]:
        try:
            return _latest_path("watchlist_mainline_filtered_*.json")
        except FileNotFoundError:
            return None

    def _load_watchlist_symbols(self) -> List[str]:
        watchlist_path = self._latest_watchlist_path()
        if not watchlist_path:
            return []
        payload = json.loads(Path(watchlist_path).read_text(encoding="utf-8"))
        return [str(row.get("symbol")) for row in payload.get("candidates", []) if row.get("symbol")]

    def _load_position_symbols(self) -> List[str]:
        path = Path(self.state_path)
        if not path.exists():
            return []
        payload = json.loads(path.read_text(encoding="utf-8"))
        positions = payload.get("positions", {})
        return [str(symbol) for symbol in positions.keys()]

    def _execution_refresh_symbols(self) -> List[str]:
        seen: set[str] = set()
        ordered: List[str] = []
        for symbol in self._load_watchlist_symbols() + self._load_position_symbols():
            name = str(symbol).strip()
            if not name or name in seen:
                continue
            seen.add(name)
            ordered.append(name)
        if ordered:
            return ordered
        return self._load_research_symbols()

    def _refresh_selected_intervals(self, symbols: Sequence[str], intervals: Sequence[str]) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        target_symbols = [str(symbol) for symbol in symbols if str(symbol).strip()]
        if not target_symbols:
            return {
                "status": "skipped",
                "reason": "no_symbols",
                "intervals": {},
            }
        csv_map = {
            "1h": self.csv_1h,
            "15m": self.csv_15m,
            "5m": self.csv_5m,
        }
        for interval in intervals:
            history = Path(csv_map[interval])
            latest = Path(_default_latest_path(str(history.parent), interval, 50))
            results[interval] = download_recent_to_repository(
                symbols=target_symbols,
                interval=interval,
                days=int(self.refresh_days_map.get(interval, DEFAULT_REFRESH_DAYS[interval])),
                history_path=str(history),
                latest_path=str(latest),
            )
        return {
            "status": "ok",
            "symbol_count": len(target_symbols),
            "symbols": target_symbols,
            "intervals": results,
        }

    def _should_refresh_universe(self) -> bool:
        if self._last_universe_refresh_at is None:
            return True
        elapsed = datetime.now() - self._last_universe_refresh_at
        return elapsed >= timedelta(hours=self.refresh_universe_every_hours)

    async def _run_full_cycle(self, *, reason: str) -> Dict[str, Any]:
        refresh_universe = self._should_refresh_universe()
        result = await asyncio.to_thread(
            run_mainline_pipeline,
            csv_1h=self.csv_1h,
            csv_15m=self.csv_15m,
            csv_5m=self.csv_5m,
            refresh_universe=refresh_universe,
            run_diagnostics=self.diagnose_network,
            execute=self.execute,
            force_dry_run=self.force_dry_run,
            output_summary_dir=self.summary_dir,
            output_multi_tf_dir=self.multi_tf_dir,
            output_network_dir=self.network_dir,
            state_path=self.state_path,
            refresh_data_before_run=True,
            refresh_days_map=self.refresh_days_map,
            execution_overrides=self.execution_overrides,
            shadow_challenger_count=self.shadow_challenger_count,
            parallel_strategy_count=self.parallel_strategy_count,
            ignore_cooldown_symbols=self.ignore_cooldown_symbols,
        )
        now = datetime.now()
        self._last_full_cycle_at = now
        if refresh_universe:
            self._last_universe_refresh_at = now

        payload = {
            "mode": "full_pipeline",
            "reason": reason,
            "result": result,
        }
        report_path = self._next_cycle_report_path("realtime_full_cycle")
        report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self._write_status({
            "mode": "full_pipeline",
            "reason": reason,
            "report_path": str(report_path),
            "mainline_report_path": result.get("report_path"),
        })
        return payload

    async def _run_execution_cycle(self, *, reason: str, refresh_intervals: Sequence[str]) -> Dict[str, Any]:
        watchlist_path = self._latest_watchlist_path()
        if not watchlist_path:
            return await self._run_full_cycle(reason=f"{reason}:bootstrap_no_watchlist")

        refresh_result = self._refresh_selected_intervals(
            symbols=self._execution_refresh_symbols(),
            intervals=refresh_intervals,
        )
        execution_payload = await _run_execution_only_cycle(
            csv_1h=self.csv_1h,
            csv_15m=self.csv_15m,
            csv_5m=self.csv_5m,
            watchlist_path=watchlist_path,
            state_path=self.state_path,
            run_diagnostics=self.diagnose_network,
            execute=self.execute,
            force_dry_run=self.force_dry_run,
            output_multi_tf_dir=self.multi_tf_dir,
            output_network_dir=self.network_dir,
            execution_overrides=self.execution_overrides,
        )
        payload = {
            "mode": "execution_only",
            "reason": reason,
            "refresh_intervals": list(refresh_intervals),
            "refresh_result": refresh_result,
            "execution_payload": execution_payload,
        }
        report_path = self._next_cycle_report_path("realtime_execution_cycle")
        report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self._write_status({
            "mode": "execution_only",
            "reason": reason,
            "report_path": str(report_path),
            "trade_report_path": (((execution_payload.get("trade_result") or {}).get("report_path"))),
            "watchlist_path": watchlist_path,
        })
        return payload

    async def _handle_close(self, *, close_iso: str, intervals: Sequence[str]) -> Dict[str, Any]:
        ordered = sorted(set(intervals), key=lambda item: INTERVAL_MINUTES[item], reverse=True)
        reason = f"bar_close:{','.join(ordered)}@{close_iso}"
        if "1h" in ordered:
            return await self._run_full_cycle(reason=reason)
        if "15m" in ordered:
            return await self._run_execution_cycle(reason=reason, refresh_intervals=["15m", "5m"])
        return await self._run_execution_cycle(reason=reason, refresh_intervals=["5m"])

    async def _pump_stream(self, feeder: LiveDataFeeder) -> None:
        async for kline in feeder.stream():
            close_ms = int(kline.timestamp) + (INTERVAL_MINUTES[feeder._interval] * 60 * 1000)
            close_iso = datetime.fromtimestamp(close_ms / 1000.0).isoformat()
            await self._queue.put(TriggerEvent(interval=feeder._interval, close_ms=close_ms, close_iso=close_iso))

    async def _start_feeders(self) -> None:
        self._event_source_mode = "websocket"
        for interval in ("5m", "15m", "1h"):
            feeder = LiveDataFeeder(symbol=self.trigger_symbol, interval=interval)
            await feeder.start()
            self._feeders.append(feeder)
            self._pump_tasks.append(asyncio.create_task(self._pump_stream(feeder)))

    async def _clock_source(self) -> None:
        self._event_source_mode = "clock_fallback"
        last_fired: Dict[str, int] = {}
        while not self._stop_requested:
            now = datetime.now()
            epoch_minute = int(now.timestamp() // 60)
            for interval, minutes in INTERVAL_MINUTES.items():
                if epoch_minute % minutes != 0:
                    continue
                close_ms = epoch_minute * 60 * 1000
                if last_fired.get(interval) == close_ms:
                    continue
                last_fired[interval] = close_ms
                close_iso = datetime.fromtimestamp(close_ms / 1000.0).isoformat()
                await self._queue.put(TriggerEvent(interval=interval, close_ms=close_ms, close_iso=close_iso))
            await asyncio.sleep(1.0)

    async def _start_event_source(self) -> None:
        if self.requested_event_source_mode == "clock":
            self._clock_task = asyncio.create_task(self._clock_source())
            return
        if self.requested_event_source_mode == "websocket":
            await self._start_feeders()
            return
        try:
            await self._start_feeders()
            return
        except Exception as exc:
            self._write_status({
                "mode": "event_source_fallback",
                "reason": "websocket_start_failed",
                "error": str(exc),
            })
            await self._stop_feeders()
        self._clock_task = asyncio.create_task(self._clock_source())

    async def _stop_feeders(self) -> None:
        self._stop_requested = True
        for task in self._pump_tasks:
            task.cancel()
        for task in self._pump_tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        for feeder in self._feeders:
            await feeder.stop()
        self._pump_tasks.clear()
        self._feeders.clear()
        if self._clock_task is not None:
            self._clock_task.cancel()
            try:
                await self._clock_task
            except asyncio.CancelledError:
                pass
            self._clock_task = None

    async def _coalesce_event(self, first: TriggerEvent) -> Tuple[str, List[str]]:
        close_ms = first.close_ms
        close_iso = first.close_iso
        intervals = {first.interval}
        deadline = monotonic() + 1.25
        while True:
            timeout = deadline - monotonic()
            if timeout <= 0:
                break
            try:
                event = self._pending_event or await asyncio.wait_for(self._queue.get(), timeout=timeout)
                self._pending_event = None
            except asyncio.TimeoutError:
                break
            if event.close_ms != close_ms:
                self._pending_event = event
                break
            intervals.add(event.interval)
        return close_iso, sorted(intervals, key=lambda item: INTERVAL_MINUTES[item], reverse=True)

    async def run_forever(self) -> None:
        self._write_status({"mode": "starting"})
        await self._run_full_cycle(reason="startup")
        await self._start_event_source()
        started = monotonic()
        try:
            while not self._stop_requested:
                if self.run_seconds and (monotonic() - started) >= self.run_seconds:
                    break
                if self._pending_event is not None:
                    event = self._pending_event
                    self._pending_event = None
                else:
                    event = await self._queue.get()
                close_iso, intervals = await self._coalesce_event(event)
                try:
                    await self._handle_close(close_iso=close_iso, intervals=intervals)
                except Exception as exc:
                    error_report = {
                        "generated_at": datetime.now().isoformat(),
                        "mode": "error",
                        "close_iso": close_iso,
                        "intervals": intervals,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                    report_path = self._next_cycle_report_path("realtime_error")
                    report_path.write_text(json.dumps(error_report, indent=2, ensure_ascii=False), encoding="utf-8")
                    self._write_status({
                        "mode": "error",
                        "report_path": str(report_path),
                        "error": str(exc),
                    })
                    raise
        finally:
            await self._stop_feeders()
            self._write_status({"mode": "stopped"})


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


def _parse_execution_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "risk_usdt": args.risk_usdt,
        "max_notional": args.max_notional,
        "max_open_positions": args.max_open_positions,
        "max_long_positions": args.max_long_positions,
        "max_short_positions": args.max_short_positions,
        "max_new_positions_per_cycle": args.max_new_positions_per_cycle,
        "max_total_notional": args.max_total_notional,
        "min_hold_bars_for_signal_exit": args.min_hold_bars_for_signal_exit,
        "min_signal_reversal_score_gap": args.min_signal_reversal_score_gap,
    }


async def _run_once(args: argparse.Namespace) -> None:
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
        event_source_mode=args.event_source_mode,
    )
    if args.once_mode == "startup" or args.once_mode == "1h":
        await daemon._run_full_cycle(reason=f"once:{args.once_mode}")
    elif args.once_mode == "15m":
        await daemon._run_execution_cycle(reason="once:15m", refresh_intervals=["15m", "5m"])
    elif args.once_mode == "5m":
        await daemon._run_execution_cycle(reason="once:5m", refresh_intervals=["5m"])
    else:
        raise ValueError(f"Unsupported once mode: {args.once_mode}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Realtime bar-close daemon for the retained mainline workflow")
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
    parser.add_argument("--event-source-mode", choices=["clock", "websocket", "auto"], default="clock")
    parser.add_argument("--run-seconds", type=int, default=0, help="Stop after N seconds; 0 means run forever.")
    parser.add_argument("--once-mode", choices=["startup", "5m", "15m", "1h"], default=None)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    _configure_windows_event_loop_policy()
    try:
        if args.once_mode:
            asyncio.run(_run_once(args))
            return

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
            event_source_mode=args.event_source_mode,
            run_seconds=args.run_seconds,
        )
        asyncio.run(daemon.run_forever())
    except Exception as exc:
        runtime_dir = Path(args.summary_dir) / "realtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        fatal_path = runtime_dir / f"realtime_fatal_{datetime.now():%Y%m%d_%H%M%S}.json"
        fatal_path.write_text(
            json.dumps(
                {
                    "generated_at": datetime.now().isoformat(),
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    main()
