"""Dry-run execution bridge for the 15m main signal + 5m execution workflow."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import polars as pl

from multi_timeframe_features import (
    _normalize_market_frame,
    _symbol_aliases,
    build_unified_multitimeframe_features,
)
from multi_timeframe_strategy import MultiTimeframeStrategyConfig, score_multitimeframe_frame
from testnet_trader import (
    ManagedPosition,
    _build_broker,
    _can_open_position,
    _close_position_quantity,
    _exit_reason,
    _load_broker_credentials,
    _load_state,
    _load_watchlist_symbols,
    _manage_open_position,
    _missing_credentials_message,
    _normalize_trading_mode,
    _place_or_dry_run,
    _save_state,
)
from live_broker import LiveBroker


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


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _load_watchlist(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_m15_rows_by_symbol(csv_15m: str, symbols: Sequence[str]) -> Dict[str, List[Dict[str, Any]]]:
    frame = _normalize_market_frame(csv_15m, symbols=symbols)
    rows_by_symbol: Dict[str, List[Dict[str, Any]]] = {}
    for row in frame.to_dicts():
        raw_symbol = str(row.get("symbol", ""))
        aliases = _symbol_aliases(raw_symbol) or [raw_symbol]
        for alias in aliases:
            rows_by_symbol.setdefault(alias, []).append(row)
    return rows_by_symbol


def _config_from_candidate(candidate: Dict[str, Any]) -> MultiTimeframeStrategyConfig:
    params = candidate.get("recommended_params", {}) or {}
    return MultiTimeframeStrategyConfig(
        family=str(params.get("family", "breakout_confirm")),
        h1_trend_threshold=_safe_float(params.get("h1_trend_threshold"), 0.002),
        h1_short_threshold=_safe_float(params.get("h1_short_threshold"), -0.002),
        m15_volume_ratio_threshold=_safe_float(params.get("m15_volume_ratio_threshold"), 1.2),
        m15_oi_ratio_threshold=_safe_float(params.get("m15_oi_ratio_threshold"), 1.0),
        m15_breakout_ret_threshold=_safe_float(params.get("m15_breakout_ret_threshold"), 0.0015),
        m5_execution_volume_threshold=_safe_float(params.get("m5_execution_volume_threshold"), 1.05),
        m5_execution_ret_threshold=_safe_float(params.get("m5_execution_ret_threshold"), 0.0005),
        long_score_threshold=_safe_float(params.get("long_score_threshold"), 3.0),
        short_score_threshold=_safe_float(params.get("short_score_threshold"), 3.0),
        require_oi_confirmation=bool(params.get("require_oi_confirmation", False)),
    )


def _position_from_multitimeframe_signal(
    row: Dict[str, Any],
    candidate: Dict[str, Any],
    risk_usdt: float,
    max_notional: float,
) -> Optional[ManagedPosition]:
    side = str(row.get("signal", "")).upper()
    if side not in {"LONG", "SHORT"}:
        return None
    entry = _safe_float(row.get("m15_close", row.get("close")))
    atr_pct = max(_safe_float(row.get("m15_atr_pct_14")), 0.0025)
    stop_atr_multiplier = _safe_float((candidate.get("recommended_params") or {}).get("stop_atr_multiplier"), 1.5)
    stop_distance = entry * atr_pct * stop_atr_multiplier
    if entry <= 0 or stop_distance <= 0:
        return None

    stop = entry - stop_distance if side == "LONG" else entry + stop_distance
    price_risk = abs(entry - stop)
    if price_risk <= 0:
        return None

    risk_sized_qty = risk_usdt / price_risk
    max_qty = max_notional / entry if max_notional > 0 else risk_sized_qty
    quantity = max(0.0, min(risk_sized_qty, max_qty))
    if quantity <= 0:
        return None

    params = candidate.get("recommended_params", {}) or {}
    take_profit_r = _safe_float(params.get("take_profit_r"), 2.0)
    partial_take_profit_r = _safe_float(params.get("partial_take_profit_r"), 1.0)
    partial_take_profit_fraction = _safe_float(params.get("partial_take_profit_fraction"), 0.5)
    break_even_r = _safe_float(params.get("break_even_r"), 1.0)
    break_even_offset_r = _safe_float(params.get("break_even_offset_r"), 0.0)
    if side == "LONG":
        take_profit = entry + take_profit_r * price_risk
        partial_take_profit = entry + partial_take_profit_r * price_risk
        break_even_trigger = entry + break_even_r * price_risk
        break_even_stop = entry + break_even_offset_r * price_risk
    else:
        take_profit = entry - take_profit_r * price_risk
        partial_take_profit = entry - partial_take_profit_r * price_risk
        break_even_trigger = entry - break_even_r * price_risk
        break_even_stop = entry - break_even_offset_r * price_risk

    timestamp = str(row.get("timestamp", ""))
    return ManagedPosition(
        symbol=str(row.get("symbol")),
        side=side,
        quantity=quantity,
        entry_price=entry,
        stop_price=stop,
        take_profit_price=take_profit,
        opened_at=datetime.now().isoformat(),
        opened_timestamp=timestamp,
        bars_held=0,
        params_hash=str(candidate.get("params_hash", "")),
        max_holding_bars=int(_safe_float(params.get("max_holding_bars"), 16)),
        enable_oi_fade_exit=False,
        oi_fade_lookback=0,
        initial_quantity=quantity,
        partial_take_profit_price=partial_take_profit,
        partial_take_profit_fraction=max(0.0, min(partial_take_profit_fraction, 0.9)),
        partial_take_profit_done=False,
        break_even_trigger_price=break_even_trigger,
        break_even_stop_price=break_even_stop,
        break_even_armed=False,
        highest_price=entry,
        lowest_price=entry,
    )


def _apply_fill_to_position(position: ManagedPosition, order: Any) -> ManagedPosition:
    actual_quantity = _safe_float(getattr(order, "filled_quantity", 0.0), position.quantity)
    if actual_quantity <= 0:
        actual_quantity = position.quantity

    actual_entry = _safe_float(getattr(order, "average_price", 0.0), position.entry_price)
    if actual_entry <= 0:
        actual_entry = position.entry_price

    stop_distance = abs(position.entry_price - position.stop_price)
    take_profit_distance = abs(position.take_profit_price - position.entry_price)
    partial_take_profit_distance = abs(position.partial_take_profit_price - position.entry_price)
    break_even_trigger_distance = abs(position.break_even_trigger_price - position.entry_price)
    break_even_stop_distance = abs(position.break_even_stop_price - position.entry_price)

    position.quantity = actual_quantity
    position.initial_quantity = actual_quantity
    position.entry_price = actual_entry
    position.highest_price = actual_entry
    position.lowest_price = actual_entry

    if position.side == "LONG":
        position.stop_price = actual_entry - stop_distance
        position.take_profit_price = actual_entry + take_profit_distance
        position.partial_take_profit_price = actual_entry + partial_take_profit_distance
        position.break_even_trigger_price = actual_entry + break_even_trigger_distance
        position.break_even_stop_price = actual_entry + break_even_stop_distance
    else:
        position.stop_price = actual_entry + stop_distance
        position.take_profit_price = actual_entry - take_profit_distance
        position.partial_take_profit_price = actual_entry - partial_take_profit_distance
        position.break_even_trigger_price = actual_entry - break_even_trigger_distance
        position.break_even_stop_price = actual_entry - break_even_stop_distance

    return position


def _refresh_local_from_exchange(position: ManagedPosition, exchange_position: Any) -> ManagedPosition:
    actual_quantity = abs(_safe_float(getattr(exchange_position, "size", 0.0), position.quantity))
    actual_entry = _safe_float(getattr(exchange_position, "entry_price", 0.0), position.entry_price)
    if actual_quantity <= 0 and actual_entry <= 0:
        return position

    stub_order = type("OrderStub", (), {
        "filled_quantity": actual_quantity if actual_quantity > 0 else position.quantity,
        "average_price": actual_entry if actual_entry > 0 else position.entry_price,
    })()
    return _apply_fill_to_position(position, stub_order)


async def _sync_positions_with_exchange(
    broker: Optional[LiveBroker],
    positions: Dict[str, ManagedPosition],
    watchlist_symbols: List[str],
) -> tuple[Dict[str, ManagedPosition], List[Dict[str, Any]]]:
    if broker is None:
        return positions, []

    actions: List[Dict[str, Any]] = []
    tracked_symbols = sorted(set(list(positions.keys()) + list(watchlist_symbols)))
    exchange_positions = await broker.get_all_positions(tracked_symbols)

    for symbol in sorted(list(positions.keys())):
        if symbol in exchange_positions:
            continue
        stale = positions.pop(symbol)
        actions.append({
            "action": "SYNC_DROP_LOCAL",
            "symbol": symbol,
            "reason": "missing_on_exchange",
            "local_position": asdict(stale),
        })

    for symbol, exchange_position in sorted(exchange_positions.items()):
        if symbol not in positions:
            actions.append({
                "action": "SYNC_ORPHAN_EXCHANGE",
                "symbol": symbol,
                "reason": "present_on_exchange_but_missing_locally",
                "exchange_position": {
                    "symbol": exchange_position.symbol,
                    "side": exchange_position.side,
                    "size": exchange_position.size,
                    "entry_price": exchange_position.entry_price,
                    "unrealized_pnl": exchange_position.unrealized_pnl,
                    "leverage": exchange_position.leverage,
                    "margin": exchange_position.margin,
                    "liquidation_price": exchange_position.liquidation_price,
                    "margin_ratio": exchange_position.margin_ratio,
                },
            })
            continue

        local_position = positions[symbol]
        size_diff = abs(local_position.quantity - abs(_safe_float(exchange_position.size)))
        entry_diff = abs(local_position.entry_price - _safe_float(exchange_position.entry_price))
        if size_diff <= 1e-12 and entry_diff <= 1e-9:
            continue

        before = asdict(local_position)
        positions[symbol] = _refresh_local_from_exchange(local_position, exchange_position)
        actions.append({
            "action": "SYNC_REFRESH_LOCAL",
            "symbol": symbol,
            "reason": "reconciled_with_exchange_fill",
            "before": before,
            "after": asdict(positions[symbol]),
        })

    return positions, actions


async def run_multitimeframe_cycle(
    csv_15m: str,
    csv_5m: str,
    csv_1h: str,
    watchlist_path: str,
    state_path: str = "reports/multi_tf_positions.json",
    output_dir: str = "reports/multi_tf",
    risk_usdt: float = 20.0,
    max_notional: float = 200.0,
    max_open_positions: int = 5,
    max_long_positions: int = 5,
    max_short_positions: int = 5,
    max_new_positions_per_cycle: int = 2,
    max_total_notional: float = 800.0,
    cooldown_symbols: Optional[Sequence[str]] = None,
    min_hold_bars_for_signal_exit: int = 6,
    min_signal_reversal_score_gap: float = 1.1,
    execute: bool = False,
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
    trading_mode: str = "demo",
    sync_with_exchange: bool = True,
) -> Dict[str, Any]:
    api_key, api_secret = _load_broker_credentials(trading_mode, api_key=api_key, api_secret=api_secret)
    if execute and (not api_key or not api_secret):
        raise ValueError(_missing_credentials_message(trading_mode, execute=True))

    watchlist = _load_watchlist(watchlist_path)
    candidates = list(watchlist.get("candidates", []))
    symbols = [str(row.get("symbol")) for row in candidates if row.get("symbol")]

    built = build_unified_multitimeframe_features(
        csv_15m=csv_15m,
        csv_5m=csv_5m,
        csv_1h=csv_1h,
        symbols=symbols,
        output_dir=output_dir,
    )
    frame = pl.read_parquet(built["feature_path"])
    latest = (
        frame.sort(["symbol", "timestamp"])
        .group_by("symbol")
        .tail(1)
        .to_dicts()
    )
    latest_by_symbol = {str(row["symbol"]): row for row in latest}
    cooldown_blocklist = {
        str(symbol).strip()
        for symbol in (cooldown_symbols or [])
        if str(symbol).strip()
    }

    positions = _load_state(state_path)
    lifecycle_symbols = sorted(set(symbols + list(positions.keys())))
    m15_rows_by_symbol = _load_m15_rows_by_symbol(csv_15m, lifecycle_symbols)
    actions: List[Dict[str, Any]] = []
    closed_symbols_this_cycle: set[str] = set()
    broker: Optional[LiveBroker] = None
    if execute:
        broker = _build_broker(trading_mode, api_key, api_secret)
        await broker.initialize()

    try:
        if execute and sync_with_exchange:
            watchlist_symbols = _load_watchlist_symbols(watchlist_path)
            positions, sync_actions = await _sync_positions_with_exchange(
                broker=broker,
                positions=positions,
                watchlist_symbols=watchlist_symbols,
            )
            actions.extend(sync_actions)

        for symbol, position in list(positions.items()):
            rows = m15_rows_by_symbol.get(symbol, [])
            actions.extend(await _manage_open_position(
                broker=broker,
                execute=execute,
                position=position,
                rows=rows,
            ))
            if position.quantity <= 0:
                positions.pop(symbol, None)
                continue

            candidate = next((row for row in candidates if row.get("symbol") == symbol), None)
            latest_row = latest_by_symbol.get(symbol)
            close_reason = None
            new_signal = "NONE"
            lifecycle_reason = _exit_reason(position, rows)
            if lifecycle_reason:
                close_reason = lifecycle_reason
            elif candidate is None or latest_row is None:
                close_reason = "candidate_removed_from_watchlist" if candidate is None else "missing_latest_features"
            else:
                cfg = _config_from_candidate(candidate)
                scored = score_multitimeframe_frame(pl.DataFrame([latest_row]), cfg)[0]
                new_signal = str(scored.get("signal", "NONE")).upper()
                long_score = _safe_float(scored.get("long_score"))
                short_score = _safe_float(scored.get("short_score"))
                score_gap = abs(long_score - short_score)
                if new_signal == "NONE":
                    if position.bars_held >= max(1, int(min_hold_bars_for_signal_exit)) and score_gap >= (float(min_signal_reversal_score_gap) * 0.5):
                        close_reason = "signal_lost_after_min_hold"
                elif new_signal != position.side:
                    if position.bars_held >= max(1, int(min_hold_bars_for_signal_exit)) and score_gap >= float(min_signal_reversal_score_gap):
                        close_reason = "signal_reversal_confirmed"
            if not close_reason:
                continue
            action = await _close_position_quantity(
                broker=broker,
                execute=execute,
                position=position,
                quantity=position.quantity,
                reason=close_reason,
            )
            action.update({
                "action": "CLOSE",
                "symbol": symbol,
                "bars_held": position.bars_held,
                "previous_side": position.side,
                "new_signal": new_signal,
            })
            actions.append(action)
            if action["order"].get("order_id") and action["order"].get("error") is None and action.get("filled_quantity", 0.0) > 0:
                position.quantity = max(0.0, action.get("remaining_quantity", position.quantity))
                if position.quantity <= 1e-12:
                    closed_symbols_this_cycle.add(symbol)
                    positions.pop(symbol, None)

        new_positions_this_cycle = 0
        for candidate in candidates:
            symbol = str(candidate.get("symbol"))
            if symbol in positions:
                continue
            if symbol in closed_symbols_this_cycle:
                actions.append({"action": "SKIP", "symbol": symbol, "reason": "closed_this_cycle"})
                continue
            latest_row = latest_by_symbol.get(symbol)
            if latest_row is None:
                actions.append({"action": "SKIP", "symbol": symbol, "reason": "missing_latest_row"})
                continue
            if symbol in cooldown_blocklist:
                actions.append({"action": "SKIP", "symbol": symbol, "reason": "symbol_cooldown"})
                continue
            cfg = _config_from_candidate(candidate)
            scored = score_multitimeframe_frame(pl.DataFrame([latest_row]), cfg)[0]
            if scored.get("signal") == "NONE":
                actions.append({"action": "SKIP", "symbol": symbol, "reason": "no_signal"})
                continue
            position = _position_from_multitimeframe_signal(scored | latest_row, candidate, risk_usdt=risk_usdt, max_notional=max_notional)
            if position is None:
                actions.append({"action": "SKIP", "symbol": symbol, "reason": "invalid_position"})
                continue
            block_reason = _can_open_position(
                position=position,
                positions=positions,
                new_positions_this_cycle=new_positions_this_cycle,
                max_open_positions=max_open_positions,
                max_long_positions=max_long_positions,
                max_short_positions=max_short_positions,
                max_new_positions_per_cycle=max_new_positions_per_cycle,
                max_total_notional=max_total_notional,
            )
            if block_reason:
                actions.append({"action": "SKIP", "symbol": symbol, "reason": block_reason})
                continue
            open_side = "buy" if position.side == "LONG" else "sell"
            new_positions_this_cycle += 1
            order = await _place_or_dry_run(
                broker=broker,
                execute=execute,
                symbol=symbol,
                side=open_side,
                quantity=position.quantity,
                reduce_only=False,
            )
            actions.append({
                "action": "OPEN",
                "symbol": symbol,
                "signal": position.side,
                "strategy_name": candidate.get("strategy_name"),
                "strategy_family": candidate.get("strategy_family"),
                "quantity": position.quantity,
                "entry_price": position.entry_price,
                "stop_price": position.stop_price,
                "take_profit_price": position.take_profit_price,
                "params_hash": position.params_hash,
                "execute": execute,
                "order": asdict(order),
            })
            if order.is_success:
                positions[symbol] = _apply_fill_to_position(position, order)
        _save_state(state_path, positions)
    finally:
        if broker is not None:
            await broker.close()

    report = {
        "generated_at": datetime.now().isoformat(),
        "watchlist_path": watchlist_path,
        "state_path": state_path,
        "feature_path": built["feature_path"],
        "execute": execute,
        "trading_mode": _normalize_trading_mode(trading_mode),
        "actions": actions,
        "open_positions": {symbol: asdict(position) for symbol, position in positions.items()},
    }
    output = Path(output_dir) / f"multitimeframe_cycle_{datetime.now():%Y%m%d_%H%M%S}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Dry-run execution bridge for the multi-timeframe strategy")
    parser.add_argument("--csv-15m", required=True)
    parser.add_argument("--csv-5m", required=True)
    parser.add_argument("--csv-1h", required=True)
    parser.add_argument("--watchlist", required=True)
    parser.add_argument("--state", default="reports/multi_tf_positions.json")
    parser.add_argument("--output-dir", default="reports/multi_tf")
    parser.add_argument("--risk-usdt", type=float, default=20.0)
    parser.add_argument("--max-notional", type=float, default=200.0)
    parser.add_argument("--max-open-positions", type=int, default=5)
    parser.add_argument("--max-long-positions", type=int, default=5)
    parser.add_argument("--max-short-positions", type=int, default=5)
    parser.add_argument("--max-new-positions-per-cycle", type=int, default=2)
    parser.add_argument("--max-total-notional", type=float, default=800.0)
    parser.add_argument("--min-hold-bars-for-signal-exit", type=int, default=6)
    parser.add_argument("--min-signal-reversal-score-gap", type=float, default=1.1)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--trading-mode", choices=["demo", "legacy_testnet"], default="demo")
    args = parser.parse_args()

    _configure_windows_event_loop_policy()
    result = asyncio.run(run_multitimeframe_cycle(
        csv_15m=args.csv_15m,
        csv_5m=args.csv_5m,
        csv_1h=args.csv_1h,
        watchlist_path=args.watchlist,
        state_path=args.state,
        output_dir=args.output_dir,
        risk_usdt=args.risk_usdt,
        max_notional=args.max_notional,
        max_open_positions=args.max_open_positions,
        max_long_positions=args.max_long_positions,
        max_short_positions=args.max_short_positions,
        max_new_positions_per_cycle=args.max_new_positions_per_cycle,
        max_total_notional=args.max_total_notional,
        min_hold_bars_for_signal_exit=args.min_hold_bars_for_signal_exit,
        min_signal_reversal_score_gap=args.min_signal_reversal_score_gap,
        execute=args.execute,
        trading_mode=args.trading_mode,
    ))
    print("\nMULTI-TIMEFRAME EXECUTION")
    print("=" * 70)
    print(f"Actions:        {len(result['actions'])}")
    print(f"Open positions: {len(result['open_positions'])}")
    print(f"Report:         {result['report_path']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
