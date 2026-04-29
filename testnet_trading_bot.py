"""Long-running Binance USDT-M testnet bot loop.

Each cycle can:
1. Download recent 1h OI data and merge it into the local repository.
2. Run the testnet execution cycle to open/close bot-managed positions.
3. Sleep until the next cycle.

The bot is dry-run by default. Use `--execute` only for Binance testnet orders.
"""

import argparse
import asyncio
import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from oi_data_repository import DEFAULT_WATCHLIST_SYMBOLS, download_recent_to_repository, parse_symbols
from testnet_trader import run_testnet_cycle


def _configure_windows_event_loop_policy() -> None:
    import os
    if os.name != "nt":
        return
    policy_ctor = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
    if policy_ctor is None:
        return
    current = asyncio.get_event_loop_policy()
    if isinstance(current, policy_ctor):
        return
    asyncio.set_event_loop_policy(policy_ctor())


def _write_cycle_report(output_dir: str, payload: Dict[str, object]) -> str:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"testnet_bot_cycle_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)


async def run_bot_loop(
    history_csv: str,
    latest_csv: str,
    watchlist_path: str,
    symbols: List[str],
    interval: str,
    download_days: int,
    sleep_seconds: int,
    cycles: int,
    execute: bool,
    trading_mode: str,
    risk_usdt: float,
    max_notional: float,
    max_open_positions: int,
    max_long_positions: int,
    max_short_positions: int,
    max_new_positions_per_cycle: int,
    max_total_notional: float,
    use_ai_filter: bool,
    ai_registry_path: str,
    ai_min_long_prob: float,
    ai_max_risk_score: float,
    state_path: str,
    output_dir: str,
    skip_download: bool = False,
) -> List[Dict[str, object]]:
    results = []
    cycle = 0
    while cycles <= 0 or cycle < cycles:
        cycle += 1
        print(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] Testnet bot cycle {cycle} starting")
        payload = {
            "generated_at": datetime.now().isoformat(),
            "cycle": cycle,
            "execute": execute,
            "history_csv": history_csv,
            "latest_csv": latest_csv,
            "watchlist_path": watchlist_path,
        }
        try:
            download_result = None
            if not skip_download:
                download_result = download_recent_to_repository(
                    symbols=symbols,
                    interval=interval,
                    days=download_days,
                    history_path=history_csv,
                    latest_path=latest_csv,
                )

            trade_result = await run_testnet_cycle(
                csv_path=history_csv,
                watchlist_path=watchlist_path,
                state_path=state_path,
                risk_usdt=risk_usdt,
                max_notional=max_notional,
                execute=execute,
                trading_mode=trading_mode,
                max_open_positions=max_open_positions,
                max_long_positions=max_long_positions,
                max_short_positions=max_short_positions,
                max_new_positions_per_cycle=max_new_positions_per_cycle,
                max_total_notional=max_total_notional,
                use_ai_filter=use_ai_filter,
                ai_registry_path=ai_registry_path,
                ai_min_long_prob=ai_min_long_prob,
                ai_max_risk_score=ai_max_risk_score,
            )
            payload["download_result"] = download_result
            payload["trade_result"] = trade_result
            payload["status"] = "ok"
        except Exception as exc:
            payload["download_result"] = download_result if "download_result" in locals() else None
            payload["trade_result"] = None
            payload["status"] = "error"
            payload["error"] = str(exc)
            payload["traceback"] = traceback.format_exc()

        payload["report_path"] = _write_cycle_report(output_dir, payload)
        results.append(payload)

        trade_result = payload.get("trade_result") or {}
        print(
            f"Cycle {cycle} complete: status={payload.get('status')}, "
            f"actions={len(trade_result.get('actions', []))}, "
            f"open_positions={len(trade_result.get('open_positions', {}))}, "
            f"report={payload['report_path']}"
        )

        if cycles > 0 and cycle >= cycles:
            break
        time.sleep(max(1, sleep_seconds))

    return results


def main() -> None:
    _configure_windows_event_loop_policy()
    parser = argparse.ArgumentParser(description="Run the long-lived Binance testnet trading bot")
    parser.add_argument("--history-csv", default="data/binance_1h_oi_repository.csv", help="Merged OI repository CSV")
    parser.add_argument("--latest-csv", default="data/binance_1h_oi_latest.csv", help="Latest download CSV")
    parser.add_argument("--watchlist", required=True, help="Watchlist JSON with tradable params")
    parser.add_argument("--symbols", default=DEFAULT_WATCHLIST_SYMBOLS, help="Comma-separated Binance REST symbols")
    parser.add_argument("--interval", default="1h", help="Download interval")
    parser.add_argument("--download-days", type=int, default=2, help="Recent days to fetch each cycle")
    parser.add_argument("--sleep-seconds", type=int, default=3600, help="Seconds between cycles")
    parser.add_argument("--cycles", type=int, default=0, help="Number of cycles. 0 means run forever")
    parser.add_argument("--execute", action="store_true", help="Actually place Binance testnet orders")
    parser.add_argument("--trading-mode", choices=["demo", "legacy_testnet"], default="demo", help="Binance paper trading environment")
    parser.add_argument("--risk-usdt", type=float, default=20.0)
    parser.add_argument("--max-notional", type=float, default=200.0)
    parser.add_argument("--max-open-positions", type=int, default=5)
    parser.add_argument("--max-long-positions", type=int, default=5)
    parser.add_argument("--max-short-positions", type=int, default=5)
    parser.add_argument("--max-new-positions-per-cycle", type=int, default=2)
    parser.add_argument("--max-total-notional", type=float, default=800.0)
    parser.add_argument("--use-ai-filter", action="store_true")
    parser.add_argument("--ai-registry", default="reports/ai/registry.json")
    parser.add_argument("--ai-min-long-prob", type=float, default=0.55)
    parser.add_argument("--ai-max-risk-score", type=float, default=0.75)
    parser.add_argument("--state", default="reports/testnet_positions.json")
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--skip-download", action="store_true", help="Use existing history CSV without downloading")
    args = parser.parse_args()

    asyncio.run(run_bot_loop(
        history_csv=args.history_csv,
        latest_csv=args.latest_csv,
        watchlist_path=args.watchlist,
        symbols=parse_symbols(args.symbols),
        interval=args.interval,
        download_days=args.download_days,
        sleep_seconds=args.sleep_seconds,
        cycles=args.cycles,
        execute=args.execute,
        trading_mode=args.trading_mode,
        risk_usdt=args.risk_usdt,
        max_notional=args.max_notional,
        max_open_positions=args.max_open_positions,
        max_long_positions=args.max_long_positions,
        max_short_positions=args.max_short_positions,
        max_new_positions_per_cycle=args.max_new_positions_per_cycle,
        max_total_notional=args.max_total_notional,
        use_ai_filter=args.use_ai_filter,
        ai_registry_path=args.ai_registry,
        ai_min_long_prob=args.ai_min_long_prob,
        ai_max_risk_score=args.ai_max_risk_score,
        state_path=args.state,
        output_dir=args.output_dir,
        skip_download=args.skip_download,
    ))


if __name__ == "__main__":
    main()
