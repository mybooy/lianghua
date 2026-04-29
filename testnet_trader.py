"""Binance USDT-M testnet execution loop for watchlist signals.

This is the bridge from paper monitoring to testnet trading. It intentionally
stays conservative:
- testnet only
- dry-run by default
- opens only from `signal_scanner` LONG/SHORT rows
- closes only existing bot-managed positions with reduceOnly orders
- persists local position state for repeatable one-shot cycles
"""

import argparse
import asyncio
import json
import os
import traceback
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
import polars as pl

from live_broker import LiveBroker, OrderResult
from signal_scanner import scan_watchlist

DEFAULT_BROKER_LEVERAGE = 5
DEFAULT_BROKER_MARGIN_MODE = "isolated"


@dataclass
class ManagedPosition:
    symbol: str
    side: str
    quantity: float
    entry_price: float
    stop_price: float
    take_profit_price: float
    opened_at: str
    opened_timestamp: str
    bars_held: int
    params_hash: str = ""
    max_holding_bars: int = 12
    enable_oi_fade_exit: bool = False
    oi_fade_lookback: int = 3
    initial_quantity: float = 0.0
    partial_take_profit_price: float = 0.0
    partial_take_profit_fraction: float = 0.5
    partial_take_profit_done: bool = False
    break_even_trigger_price: float = 0.0
    break_even_stop_price: float = 0.0
    break_even_armed: bool = False
    highest_price: float = 0.0
    lowest_price: float = 0.0


def _load_state(path: str) -> Dict[str, ManagedPosition]:
    source = Path(path)
    if not source.exists():
        return {}
    payload = json.loads(source.read_text(encoding="utf-8"))
    positions: Dict[str, ManagedPosition] = {}
    for symbol, row in payload.get("positions", {}).items():
        position = ManagedPosition(**row)
        if position.initial_quantity <= 0:
            position.initial_quantity = position.quantity
        if position.highest_price <= 0:
            position.highest_price = position.entry_price
        if position.lowest_price <= 0:
            position.lowest_price = position.entry_price
        positions[symbol] = position
    return positions


def _save_state(path: str, positions: Dict[str, ManagedPosition]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now().isoformat(),
        "positions": {symbol: asdict(position) for symbol, position in positions.items()},
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_data(csv_path: str) -> pl.DataFrame:
    df = pl.read_csv(csv_path, try_parse_dates=True, infer_schema_length=10000)
    if "symbol" not in df.columns:
        df = df.with_columns(pl.lit("DEFAULT").alias("symbol"))
    if "datetime" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"datetime": "timestamp"})
    if "timestamp" not in df.columns:
        raise ValueError("CSV must contain timestamp or datetime column.")
    return df.sort(["symbol", "timestamp"])


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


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


def _normalize_trading_mode(trading_mode: str) -> str:
    mode = str(trading_mode or "demo").strip().lower()
    if mode not in {"demo", "legacy_testnet"}:
        raise ValueError(f"Unsupported trading mode: {trading_mode}")
    return mode


def _load_broker_credentials(
    trading_mode: str,
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    load_dotenv()
    mode = _normalize_trading_mode(trading_mode)
    if api_key and api_secret:
        return api_key, api_secret

    if mode == "demo":
        key = api_key or os.getenv("BINANCE_DEMO_API_KEY") or os.getenv("DEMO_API_KEY") or os.getenv("TESTNET_API_KEY")
        secret = api_secret or os.getenv("BINANCE_DEMO_API_SECRET") or os.getenv("DEMO_API_SECRET") or os.getenv("TESTNET_API_SECRET")
        return key, secret

    key = api_key or os.getenv("TESTNET_API_KEY") or os.getenv("BINANCE_DEMO_API_KEY") or os.getenv("DEMO_API_KEY")
    secret = api_secret or os.getenv("TESTNET_API_SECRET") or os.getenv("BINANCE_DEMO_API_SECRET") or os.getenv("DEMO_API_SECRET")
    return key, secret


def _missing_credentials_message(trading_mode: str, execute: bool = False) -> str:
    action = "required for --execute" if execute else "are required"
    mode = _normalize_trading_mode(trading_mode)
    if mode == "demo":
        return f"BINANCE_DEMO_API_KEY and BINANCE_DEMO_API_SECRET {action}"
    return f"TESTNET_API_KEY and TESTNET_API_SECRET {action}"


def _build_broker(
    trading_mode: str,
    api_key: Optional[str],
    api_secret: Optional[str],
) -> LiveBroker:
    mode = _normalize_trading_mode(trading_mode)
    return LiveBroker(
        api_key=api_key,
        api_secret=api_secret,
        testnet=(mode == "legacy_testnet"),
        environment=mode,
        leverage=DEFAULT_BROKER_LEVERAGE,
        margin_mode=DEFAULT_BROKER_MARGIN_MODE,
    )


def _load_watchlist_symbols(path: str) -> List[str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    candidates = payload.get("candidates", [])
    return [
        str(row.get("symbol"))
        for row in candidates
        if row.get("symbol")
    ]


def _load_watchlist_candidates(path: str) -> List[Dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(payload.get("candidates", []))


def _load_ai_predictions_for_watchlist(
    csv_path: str,
    watchlist_path: str,
    fallback_registry_path: str,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    from ai_inference import predict_with_champion

    by_registry: Dict[str, List[str]] = defaultdict(list)
    symbols_without_registry: List[str] = []
    for candidate in _load_watchlist_candidates(watchlist_path):
        symbol = str(candidate.get("symbol") or "")
        if not symbol:
            continue
        registry_path = str(candidate.get("ai_registry_path") or "").strip()
        if registry_path:
            by_registry[registry_path].append(symbol)
        else:
            symbols_without_registry.append(symbol)

    results: Dict[str, Dict[str, Any]] = {}
    reports: List[Dict[str, Any]] = []
    for registry_path, symbols in by_registry.items():
        inference = predict_with_champion(
            csv_path=csv_path,
            symbols=symbols,
            registry_path=registry_path,
            output_dir="reports/ai",
        )
        reports.append({
            "registry_path": registry_path,
            "report_path": inference.get("report_path", ""),
            "symbols": symbols,
        })
        for row in inference.get("predictions", []):
            results[str(row["symbol"])] = row

    if symbols_without_registry:
        inference = predict_with_champion(
            csv_path=csv_path,
            symbols=symbols_without_registry,
            registry_path=fallback_registry_path,
            output_dir="reports/ai",
        )
        reports.append({
            "registry_path": fallback_registry_path,
            "report_path": inference.get("report_path", ""),
            "symbols": symbols_without_registry,
        })
        for row in inference.get("predictions", []):
            results[str(row["symbol"])] = row

    return results, reports


def _get_oi(row: Dict[str, Any]) -> Optional[float]:
    for key in ("open_interest", "openInterest", "oi", "OI", "sumOpenInterest", "sum_open_interest"):
        value = row.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    return None


def _symbol_rows(df: pl.DataFrame, symbol: str) -> List[Dict[str, Any]]:
    return df.filter(pl.col("symbol") == symbol).sort("timestamp").to_dicts()


def _latest_close(rows: List[Dict[str, Any]]) -> float:
    return _safe_float(rows[-1].get("close")) if rows else 0.0


def _latest_high(rows: List[Dict[str, Any]]) -> float:
    return _safe_float(rows[-1].get("high")) if rows else 0.0


def _latest_low(rows: List[Dict[str, Any]]) -> float:
    return _safe_float(rows[-1].get("low")) if rows else 0.0


def _entry_index(rows: List[Dict[str, Any]], opened_timestamp: str) -> int:
    target = str(opened_timestamp)
    for idx, row in enumerate(rows):
        if str(row.get("timestamp")) == target:
            return idx
    return max(0, len(rows) - 1)


def _oi_fade_exit(position: ManagedPosition, rows: List[Dict[str, Any]]) -> bool:
    if not position.enable_oi_fade_exit or position.oi_fade_lookback < 2:
        return False
    if len(rows) < position.oi_fade_lookback:
        return False
    recent = rows[-position.oi_fade_lookback:]
    ois = [_get_oi(row) for row in recent]
    if any(value is None or value <= 0 for value in ois):
        return False
    oi_falling = all(float(ois[i]) < float(ois[i - 1]) for i in range(1, len(ois)))
    if not oi_falling:
        return False
    current_close = _safe_float(recent[-1].get("close"))
    previous_close = _safe_float(recent[-2].get("close"))
    if position.side == "LONG":
        return current_close <= previous_close
    return current_close >= previous_close


def _risk_per_unit(position: ManagedPosition) -> float:
    return abs(position.entry_price - position.stop_price)


def _partial_triggered(position: ManagedPosition, current_high: float, current_low: float) -> bool:
    if position.partial_take_profit_done:
        return False
    if position.partial_take_profit_price <= 0 or position.quantity <= 0:
        return False
    if position.side == "LONG":
        return current_high >= position.partial_take_profit_price
    return current_low <= position.partial_take_profit_price


def _break_even_triggered(position: ManagedPosition, current_high: float, current_low: float) -> bool:
    if position.break_even_armed:
        return False
    if position.break_even_trigger_price <= 0:
        return False
    if position.side == "LONG":
        return current_high >= position.break_even_trigger_price
    return current_low <= position.break_even_trigger_price


def _update_position_extremes(position: ManagedPosition, current_high: float, current_low: float) -> None:
    if current_high > 0:
        position.highest_price = max(position.highest_price or position.entry_price, current_high)
    if current_low > 0:
        base_low = position.lowest_price or position.entry_price
        position.lowest_price = min(base_low, current_low)


def _exit_reason(position: ManagedPosition, rows: List[Dict[str, Any]]) -> Optional[str]:
    if not rows:
        return None
    current_close = _latest_close(rows)
    current_high = _latest_high(rows)
    current_low = _latest_low(rows)
    entry_idx = _entry_index(rows, position.opened_timestamp)
    position.bars_held = max(position.bars_held, len(rows) - entry_idx - 1)
    _update_position_extremes(position, current_high=current_high, current_low=current_low)

    if position.side == "LONG":
        if current_low <= position.stop_price:
            return "STOP_LOSS"
        if position.take_profit_price > 0 and current_high >= position.take_profit_price:
            return "TAKE_PROFIT"
    else:
        if current_high >= position.stop_price:
            return "STOP_LOSS"
        if position.take_profit_price > 0 and current_low <= position.take_profit_price:
            return "TAKE_PROFIT"

    if position.max_holding_bars > 0 and position.bars_held >= position.max_holding_bars:
        return "TIME_EXIT"
    if _oi_fade_exit(position, rows):
        return "OI_FADE"
    return None


def _position_from_signal(row: Dict[str, Any], risk_usdt: float, max_notional: float) -> Optional[ManagedPosition]:
    side = str(row.get("signal", "")).upper()
    if side not in ("LONG", "SHORT"):
        return None

    entry = _safe_float(row.get("close"))
    stop = _safe_float(row.get("stop_price"))
    if entry <= 0 or stop <= 0 or entry == stop:
        return None

    price_risk = abs(entry - stop)
    risk_sized_qty = risk_usdt / price_risk
    max_qty = max_notional / entry if max_notional > 0 else risk_sized_qty
    quantity = max(0.0, min(risk_sized_qty, max_qty))
    if quantity <= 0:
        return None

    params = row.get("recommended_params", {}) if isinstance(row.get("recommended_params"), dict) else {}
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

    return ManagedPosition(
        symbol=str(row.get("symbol")),
        side=side,
        quantity=quantity,
        entry_price=entry,
        stop_price=stop,
        take_profit_price=take_profit,
        opened_at=datetime.now().isoformat(),
        opened_timestamp=str(row.get("timestamp", "")),
        bars_held=0,
        params_hash=str(row.get("params_hash", "")),
        max_holding_bars=int(_safe_float(params.get("max_holding_bars"), 12)),
        enable_oi_fade_exit=bool(params.get("enable_oi_fade_exit", False)),
        oi_fade_lookback=int(_safe_float(params.get("oi_fade_lookback"), 3)),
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


def _portfolio_counts(positions: Dict[str, ManagedPosition]) -> Dict[str, int]:
    return {
        "total": len(positions),
        "long": sum(1 for position in positions.values() if position.side == "LONG"),
        "short": sum(1 for position in positions.values() if position.side == "SHORT"),
    }


def _portfolio_notional(positions: Dict[str, ManagedPosition]) -> float:
    return sum(abs(position.entry_price * position.quantity) for position in positions.values())


def _can_open_position(
    position: ManagedPosition,
    positions: Dict[str, ManagedPosition],
    new_positions_this_cycle: int,
    max_open_positions: int,
    max_long_positions: int,
    max_short_positions: int,
    max_new_positions_per_cycle: int,
    max_total_notional: float,
) -> Optional[str]:
    counts = _portfolio_counts(positions)
    if max_open_positions > 0 and counts["total"] >= max_open_positions:
        return "max_open_positions"
    if position.side == "LONG" and max_long_positions > 0 and counts["long"] >= max_long_positions:
        return "max_long_positions"
    if position.side == "SHORT" and max_short_positions > 0 and counts["short"] >= max_short_positions:
        return "max_short_positions"
    if max_new_positions_per_cycle > 0 and new_positions_this_cycle >= max_new_positions_per_cycle:
        return "max_new_positions_per_cycle"
    if max_total_notional > 0:
        projected = _portfolio_notional(positions) + abs(position.entry_price * position.quantity)
        if projected > max_total_notional:
            return "max_total_notional"
    return None


async def _place_or_dry_run(
    broker: Optional[LiveBroker],
    execute: bool,
    symbol: str,
    side: str,
    quantity: float,
    reduce_only: bool,
) -> OrderResult:
    if not execute:
        return OrderResult(
            order_id="DRY_RUN",
            symbol=symbol,
            side=side,
            order_type="market",
            quantity=quantity,
            filled_quantity=quantity,
            status="dry_run",
        )
    if broker is None:
        return OrderResult(
            order_id=None,
            symbol=symbol,
            side=side,
            order_type="market",
            quantity=quantity,
            error="Broker is not initialized",
        )
    return await broker.place_order(
        symbol=symbol,
        order_type="market",
        side=side,
        quantity=quantity,
        reduce_only=reduce_only,
    )


async def _sync_positions_with_exchange(
    broker: Optional[LiveBroker],
    positions: Dict[str, ManagedPosition],
    watchlist_symbols: List[str],
) -> Tuple[Dict[str, ManagedPosition], List[Dict[str, Any]]]:
    if broker is None:
        return positions, []

    actions: List[Dict[str, Any]] = []
    tracked_symbols = sorted(set(list(positions.keys()) + list(watchlist_symbols)))
    exchange_positions = await broker.get_all_positions(tracked_symbols)

    # Local state says there is a position, but the exchange does not.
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

    # Exchange has a position the bot is not tracking locally.
    for symbol, exchange_position in sorted(exchange_positions.items()):
        if symbol in positions:
            continue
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

    return positions, actions


async def inspect_testnet_positions(
    watchlist_path: str,
    state_path: str = "reports/testnet_positions.json",
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
    trading_mode: str = "demo",
) -> Dict[str, Any]:
    """Inspect local managed positions and actual exchange positions."""
    api_key, api_secret = _load_broker_credentials(trading_mode, api_key=api_key, api_secret=api_secret)
    if not api_key or not api_secret:
        raise ValueError(_missing_credentials_message(trading_mode))

    watchlist_symbols = _load_watchlist_symbols(watchlist_path)
    local_positions = _load_state(state_path)
    broker = _build_broker(trading_mode, api_key, api_secret)
    try:
        await broker.initialize()
        exchange_positions = await broker.get_all_positions(
            sorted(set(list(local_positions.keys()) + list(watchlist_symbols)))
        )
    finally:
        await broker.close()

    report = {
        "generated_at": datetime.now().isoformat(),
        "watchlist_path": watchlist_path,
        "state_path": state_path,
        "trading_mode": _normalize_trading_mode(trading_mode),
        "local_positions": {symbol: asdict(position) for symbol, position in local_positions.items()},
        "exchange_positions": {
            symbol: {
                "symbol": position.symbol,
                "side": position.side,
                "size": position.size,
                "entry_price": position.entry_price,
                "unrealized_pnl": position.unrealized_pnl,
                "leverage": position.leverage,
                "margin": position.margin,
                "liquidation_price": position.liquidation_price,
                "margin_ratio": position.margin_ratio,
            }
            for symbol, position in exchange_positions.items()
        },
        "missing_on_exchange": sorted(set(local_positions.keys()) - set(exchange_positions.keys())),
        "orphan_on_exchange": sorted(set(exchange_positions.keys()) - set(local_positions.keys())),
    }
    output = Path("reports") / f"testnet_inspect_{datetime.now():%Y%m%d_%H%M%S}.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(output)
    return report


async def _close_position_quantity(
    broker: Optional[LiveBroker],
    execute: bool,
    position: ManagedPosition,
    quantity: float,
    reason: str,
) -> Dict[str, Any]:
    close_side = "sell" if position.side == "LONG" else "buy"
    result = await _place_or_dry_run(
        broker=broker,
        execute=execute,
        symbol=position.symbol,
        side=close_side,
        quantity=quantity,
        reduce_only=True,
    )
    requested_quantity = abs(_safe_float(result.quantity, quantity))
    filled_quantity = abs(_safe_float(result.filled_quantity, 0.0))
    if filled_quantity <= 0 and not execute:
        filled_quantity = requested_quantity
    elif filled_quantity <= 0 and result.status in {"closed", "filled"}:
        filled_quantity = requested_quantity
    if position.quantity > 0 and filled_quantity >= position.quantity * 0.999999:
        filled_quantity = position.quantity
    elif position.quantity > 0:
        filled_quantity = min(position.quantity, filled_quantity)
    remaining_quantity = max(0.0, position.quantity - filled_quantity)
    return {
        "action": "CLOSE",
        "reason": reason,
        "symbol": position.symbol,
        "side": close_side,
        "quantity": requested_quantity,
        "filled_quantity": filled_quantity,
        "remaining_quantity": remaining_quantity,
        "execute": execute,
        "order": asdict(result),
    }


async def _manage_open_position(
    broker: Optional[LiveBroker],
    execute: bool,
    position: ManagedPosition,
    rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    actions: List[Dict[str, Any]] = []
    if not rows:
        return actions

    current_high = _latest_high(rows)
    current_low = _latest_low(rows)

    if _break_even_triggered(position, current_high=current_high, current_low=current_low):
        old_stop = position.stop_price
        if position.side == "LONG":
            position.stop_price = max(position.stop_price, position.break_even_stop_price or position.entry_price)
        else:
            target = position.break_even_stop_price or position.entry_price
            if position.stop_price <= 0:
                position.stop_price = target
            else:
                position.stop_price = min(position.stop_price, target)
        position.break_even_armed = True
        actions.append({
            "action": "ADJUST_STOP",
            "reason": "BREAK_EVEN_ARMED",
            "symbol": position.symbol,
            "old_stop_price": old_stop,
            "new_stop_price": position.stop_price,
            "bars_held": position.bars_held,
        })

    if _partial_triggered(position, current_high=current_high, current_low=current_low):
        close_qty = position.quantity * position.partial_take_profit_fraction
        close_qty = min(close_qty, position.quantity)
        if close_qty > 0:
            action = await _close_position_quantity(
                broker=broker,
                execute=execute,
                position=position,
                quantity=close_qty,
                reason="PARTIAL_TAKE_PROFIT",
            )
            actions.append(action)
            result = action["order"]
            if result.get("order_id") and result.get("error") is None and action.get("filled_quantity", 0.0) > 0:
                position.quantity = max(0.0, action.get("remaining_quantity", position.quantity))
                position.partial_take_profit_done = True
                old_stop = position.stop_price
                if position.side == "LONG":
                    position.stop_price = max(position.stop_price, position.break_even_stop_price or position.entry_price)
                else:
                    target = position.break_even_stop_price or position.entry_price
                    position.stop_price = min(position.stop_price, target) if position.stop_price > 0 else target
                position.break_even_armed = True
                actions.append({
                    "action": "ADJUST_STOP",
                    "reason": "POST_PARTIAL_BREAK_EVEN",
                    "symbol": position.symbol,
                    "old_stop_price": old_stop,
                    "new_stop_price": position.stop_price,
                    "remaining_quantity": position.quantity,
                })

    return actions


async def run_testnet_cycle(
    csv_path: str,
    watchlist_path: str,
    state_path: str = "reports/testnet_positions.json",
    risk_usdt: float = 20.0,
    max_notional: float = 200.0,
    execute: bool = False,
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
    trading_mode: str = "demo",
    sync_with_exchange: bool = True,
    max_open_positions: int = 5,
    max_long_positions: int = 5,
    max_short_positions: int = 5,
    max_new_positions_per_cycle: int = 2,
    max_total_notional: float = 800.0,
    use_ai_filter: bool = False,
    ai_registry_path: str = "reports/ai/registry.json",
    ai_min_long_prob: float = 0.55,
    ai_max_risk_score: float = 0.75,
) -> Dict[str, Any]:
    """Run one testnet execution cycle."""
    api_key, api_secret = _load_broker_credentials(trading_mode, api_key=api_key, api_secret=api_secret)

    if execute and (not api_key or not api_secret):
        raise ValueError(_missing_credentials_message(trading_mode, execute=True))

    df = _load_data(csv_path)
    positions = _load_state(state_path)
    broker: Optional[LiveBroker] = None
    if execute:
        broker = _build_broker(trading_mode, api_key, api_secret)
        await broker.initialize()

    actions: List[Dict[str, Any]] = []
    ai_prediction_result: Optional[Dict[str, Any]] = None
    ai_prediction_map: Dict[str, Dict[str, Any]] = {}
    ai_prediction_reports: List[Dict[str, Any]] = []
    try:
        if execute and sync_with_exchange:
            watchlist_symbols = _load_watchlist_symbols(watchlist_path)
            positions, sync_actions = await _sync_positions_with_exchange(
                broker=broker,
                positions=positions,
                watchlist_symbols=watchlist_symbols,
            )
            actions.extend(sync_actions)

        if use_ai_filter:
            ai_prediction_map, ai_prediction_reports = _load_ai_predictions_for_watchlist(
                csv_path=csv_path,
                watchlist_path=watchlist_path,
                fallback_registry_path=ai_registry_path,
            )
            ai_prediction_result = {
                "report_path": ai_prediction_reports[0]["report_path"] if ai_prediction_reports else "",
                "report_count": len(ai_prediction_reports),
                "reports": ai_prediction_reports,
            }

        for symbol, position in list(positions.items()):
            rows = _symbol_rows(df, symbol)
            actions.extend(await _manage_open_position(
                broker=broker,
                execute=execute,
                position=position,
                rows=rows,
            ))
            if position.quantity <= 0:
                positions.pop(symbol, None)
                continue
            reason = _exit_reason(position, rows)
            if not reason:
                continue
            action = await _close_position_quantity(
                broker=broker,
                execute=execute,
                position=position,
                quantity=position.quantity,
                reason=reason,
            )
            actions.append(action)
            if action["order"].get("order_id") and action["order"].get("error") is None and action.get("filled_quantity", 0.0) > 0:
                position.quantity = max(0.0, action.get("remaining_quantity", position.quantity))
                if position.quantity <= 1e-12:
                    positions.pop(symbol, None)

        scan = scan_watchlist(csv_path=csv_path, watchlist_path=watchlist_path)
        new_positions_this_cycle = 0
        for row in scan.get("signals", []):
            symbol = str(row.get("symbol"))
            if symbol in positions:
                continue
            ai_prediction = ai_prediction_map.get(symbol)
            signal_side = str(row.get("signal", "")).upper()
            if use_ai_filter:
                if ai_prediction is None:
                    actions.append({"action": "SKIP", "symbol": symbol, "reason": "ai_missing_prediction"})
                    continue
                if ai_prediction.get("risk_score", 0.0) > ai_max_risk_score:
                    actions.append({
                        "action": "SKIP",
                        "symbol": symbol,
                        "reason": "ai_risk_too_high",
                        "ai_prediction": ai_prediction,
                    })
                    continue
                if signal_side == "LONG" and ai_prediction.get("p_up", 0.0) < ai_min_long_prob:
                    actions.append({
                        "action": "SKIP",
                        "symbol": symbol,
                        "reason": "ai_long_probability_too_low",
                        "ai_prediction": ai_prediction,
                    })
                    continue
                if signal_side == "SHORT" and ai_prediction.get("p_down", 0.0) < ai_min_long_prob:
                    actions.append({
                        "action": "SKIP",
                        "symbol": symbol,
                        "reason": "ai_short_probability_too_low",
                        "ai_prediction": ai_prediction,
                    })
                    continue
            position = _position_from_signal(row, risk_usdt=risk_usdt, max_notional=max_notional)
            if position is None:
                actions.append({"action": "SKIP", "symbol": symbol, "reason": "invalid_signal_position"})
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
            result = await _place_or_dry_run(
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
                "side": open_side,
                "quantity": position.quantity,
                "entry_price": position.entry_price,
                "stop_price": position.stop_price,
                "take_profit_price": position.take_profit_price,
                "execute": execute,
                "ai_prediction": ai_prediction,
                "order": asdict(result),
            })
            if result.is_success:
                positions[symbol] = position
                new_positions_this_cycle += 1

        _save_state(state_path, positions)
    finally:
        if broker is not None:
            await broker.close()

    report = {
        "generated_at": datetime.now().isoformat(),
        "csv_path": csv_path,
        "watchlist_path": watchlist_path,
        "state_path": state_path,
        "execute": execute,
        "trading_mode": _normalize_trading_mode(trading_mode),
        "risk_controls": {
            "max_open_positions": max_open_positions,
            "max_long_positions": max_long_positions,
            "max_short_positions": max_short_positions,
            "max_new_positions_per_cycle": max_new_positions_per_cycle,
            "max_total_notional": max_total_notional,
        },
        "ai_filter": {
            "enabled": use_ai_filter,
            "registry_path": ai_registry_path if use_ai_filter else "",
            "min_long_prob": ai_min_long_prob,
            "max_risk_score": ai_max_risk_score,
            "prediction_report_path": ai_prediction_result.get("report_path") if ai_prediction_result else "",
            "prediction_reports": ai_prediction_reports,
        },
        "actions": actions,
        "open_positions": {symbol: asdict(position) for symbol, position in positions.items()},
    }
    output = Path("reports") / f"testnet_cycle_{datetime.now():%Y%m%d_%H%M%S}.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(output)
    return report


async def run_self_test_order(
    symbol: str,
    quantity: float,
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
    trading_mode: str = "demo",
) -> Dict[str, Any]:
    """Place and immediately close a tiny testnet order."""
    api_key, api_secret = _load_broker_credentials(trading_mode, api_key=api_key, api_secret=api_secret)
    if not api_key or not api_secret:
        raise ValueError(_missing_credentials_message(trading_mode))
    if quantity <= 0:
        raise ValueError("quantity must be positive")

    broker = _build_broker(trading_mode, api_key, api_secret)
    open_order: Optional[OrderResult] = None
    close_order: Optional[OrderResult] = None
    error: Optional[str] = None
    try:
        await broker.initialize()
        open_order = await broker.place_order(
            symbol=symbol,
            order_type="market",
            side="buy",
            quantity=quantity,
            reduce_only=False,
        )
        close_order = await broker.place_order(
            symbol=symbol,
            order_type="market",
            side="sell",
            quantity=quantity,
            reduce_only=True,
        )
    except Exception as exc:
        error = str(exc)
    finally:
        await broker.close()

    report = {
        "generated_at": datetime.now().isoformat(),
        "symbol": symbol,
        "quantity": quantity,
        "trading_mode": _normalize_trading_mode(trading_mode),
        "error": error,
        "open_order": asdict(open_order) if open_order else None,
        "close_order": asdict(close_order) if close_order else None,
    }
    output = Path("reports") / f"testnet_self_test_{datetime.now():%Y%m%d_%H%M%S}.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(output)
    return report


async def run_close_position(
    symbol: str,
    quantity: Optional[float] = None,
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
    trading_mode: str = "demo",
) -> Dict[str, Any]:
    """Close an existing testnet position with a reduceOnly market order."""
    api_key, api_secret = _load_broker_credentials(trading_mode, api_key=api_key, api_secret=api_secret)
    if not api_key or not api_secret:
        raise ValueError(_missing_credentials_message(trading_mode))

    broker = _build_broker(trading_mode, api_key, api_secret)
    await broker.initialize()
    try:
        position = await broker.get_current_position(symbol)
        if not position.has_position:
            order = OrderResult(
                order_id=None,
                symbol=symbol,
                side="none",
                order_type="market",
                quantity=0.0,
                status="no_position",
            )
        else:
            close_qty = min(quantity or position.size, position.size)
            close_side = "sell" if position.is_long else "buy"
            order = await broker.place_order(
                symbol=symbol,
                order_type="market",
                side=close_side,
                quantity=close_qty,
                reduce_only=True,
            )
    finally:
        await broker.close()

    report = {
        "generated_at": datetime.now().isoformat(),
        "symbol": symbol,
        "quantity": quantity,
        "trading_mode": _normalize_trading_mode(trading_mode),
        "order": asdict(order),
    }
    output = Path("reports") / f"testnet_close_{datetime.now():%Y%m%d_%H%M%S}.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(output)
    return report


async def run_close_all_managed_positions(
    state_path: str = "reports/testnet_positions.json",
    symbols: Optional[List[str]] = None,
    execute: bool = False,
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
    trading_mode: str = "demo",
) -> Dict[str, Any]:
    """Close all locally managed positions, optionally filtered by symbols."""
    api_key, api_secret = _load_broker_credentials(trading_mode, api_key=api_key, api_secret=api_secret)
    positions = _load_state(state_path)
    target_symbols = set(symbols or positions.keys())
    selected = {symbol: position for symbol, position in positions.items() if symbol in target_symbols}

    broker: Optional[LiveBroker] = None
    if execute:
        if not api_key or not api_secret:
            raise ValueError(_missing_credentials_message(trading_mode))
        broker = _build_broker(trading_mode, api_key, api_secret)
        await broker.initialize()

    actions: List[Dict[str, Any]] = []
    try:
        for symbol, position in list(selected.items()):
            action = await _close_position_quantity(
                broker=broker,
                execute=execute,
                position=position,
                quantity=position.quantity,
                reason="MANUAL_CLOSE_ALL",
            )
            actions.append(action)
            order = action["order"]
            if order.get("order_id") and order.get("error") is None and action.get("filled_quantity", 0.0) > 0:
                position.quantity = max(0.0, action.get("remaining_quantity", position.quantity))
                if position.quantity <= 1e-12:
                    positions.pop(symbol, None)
    finally:
        if broker is not None:
            await broker.close()

    _save_state(state_path, positions)
    report = {
        "generated_at": datetime.now().isoformat(),
        "state_path": state_path,
        "execute": execute,
        "trading_mode": _normalize_trading_mode(trading_mode),
        "symbols": sorted(target_symbols),
        "actions": actions,
        "remaining_positions": {symbol: asdict(position) for symbol, position in positions.items()},
    }
    output = Path("reports") / f"testnet_close_all_{datetime.now():%Y%m%d_%H%M%S}.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(output)
    return report


def main() -> None:
    _configure_windows_event_loop_policy()
    parser = argparse.ArgumentParser(description="Execute watchlist signals on Binance USDT-M testnet")
    parser.add_argument("--csv", default="data/binance_1h_oi_expanded.csv", help="CSV with latest OI bars")
    parser.add_argument("--watchlist", required=True, help="Watchlist JSON path")
    parser.add_argument("--state", default="reports/testnet_positions.json", help="Local managed position state")
    parser.add_argument("--risk-usdt", type=float, default=20.0, help="USDT risk budget per trade")
    parser.add_argument("--max-notional", type=float, default=200.0, help="Maximum notional per trade")
    parser.add_argument("--execute", action="store_true", help="Actually place testnet orders. Default is dry-run.")
    parser.add_argument("--self-test-order", action="store_true", help="Place and immediately close a tiny testnet order")
    parser.add_argument("--self-test-symbol", default="BTC/USDT:USDT", help="Symbol for --self-test-order")
    parser.add_argument("--self-test-quantity", type=float, default=0.001, help="Quantity for --self-test-order")
    parser.add_argument("--close-position", action="store_true", help="Close an existing testnet position with reduceOnly")
    parser.add_argument("--close-symbol", default="BTC/USDT:USDT", help="Symbol for --close-position")
    parser.add_argument("--close-quantity", type=float, default=None, help="Optional close quantity")
    parser.add_argument("--close-all-managed", action="store_true", help="Close every locally managed position")
    parser.add_argument("--close-all-symbols", default="", help="Optional comma-separated subset for --close-all-managed")
    parser.add_argument("--inspect-positions", action="store_true", help="Inspect local state vs exchange positions")
    parser.add_argument("--no-sync-with-exchange", action="store_true", help="Skip startup reconciliation with exchange")
    parser.add_argument("--max-open-positions", type=int, default=5)
    parser.add_argument("--max-long-positions", type=int, default=5)
    parser.add_argument("--max-short-positions", type=int, default=5)
    parser.add_argument("--max-new-positions-per-cycle", type=int, default=2)
    parser.add_argument("--max-total-notional", type=float, default=800.0)
    parser.add_argument("--use-ai-filter", action="store_true", help="Use champion AI model to filter new entries")
    parser.add_argument("--ai-registry", default="reports/ai/registry.json", help="Champion registry JSON path")
    parser.add_argument("--ai-min-long-prob", type=float, default=0.55, help="Minimum p_up for LONG or p_down for SHORT")
    parser.add_argument("--ai-max-risk-score", type=float, default=0.75, help="Maximum allowed AI risk score")
    parser.add_argument("--trading-mode", choices=["demo", "legacy_testnet"], default="demo", help="Binance paper trading environment")
    args = parser.parse_args()

    if args.close_position:
        if not args.execute:
            raise SystemExit("--close-position requires --execute")
        report = asyncio.run(run_close_position(
            symbol=args.close_symbol,
            quantity=args.close_quantity,
            trading_mode=args.trading_mode,
        ))
        print("\nTESTNET CLOSE POSITION")
        print("=" * 70)
        order = report.get("order") or {}
        print(f"Order:  {order.get('order_id')} status={order.get('status')} error={order.get('error')}")
        print(f"Report: {report['report_path']}")
        print("=" * 70)
        return

    if args.close_all_managed:
        symbols = [item.strip() for item in args.close_all_symbols.split(",") if item.strip()]
        report = asyncio.run(run_close_all_managed_positions(
            state_path=args.state,
            symbols=symbols or None,
            execute=args.execute,
            trading_mode=args.trading_mode,
        ))
        print("\nTESTNET CLOSE ALL MANAGED")
        print("=" * 70)
        print(f"Mode:       {'EXECUTE TESTNET ORDERS' if args.execute else 'DRY RUN'}")
        print(f"Actions:    {len(report['actions'])}")
        print(f"Remaining:  {len(report['remaining_positions'])}")
        print(f"Report:     {report['report_path']}")
        print("=" * 70)
        return

    if args.self_test_order:
        if not args.execute:
            raise SystemExit("--self-test-order requires --execute")
        report = asyncio.run(run_self_test_order(
            symbol=args.self_test_symbol,
            quantity=args.self_test_quantity,
            trading_mode=args.trading_mode,
        ))
        print("\nTESTNET SELF TEST ORDER")
        print("=" * 70)
        print(f"Error:       {report.get('error')}")
        open_order = report.get("open_order") or {}
        close_order = report.get("close_order") or {}
        print(f"Open order:  {open_order.get('order_id')} error={open_order.get('error')}")
        print(f"Close order: {close_order.get('order_id')} error={close_order.get('error')}")
        print(f"Report:      {report['report_path']}")
        print("=" * 70)
        return

    if args.inspect_positions:
        report = asyncio.run(inspect_testnet_positions(
            watchlist_path=args.watchlist,
            state_path=args.state,
            trading_mode=args.trading_mode,
        ))
        print("\nTESTNET POSITION INSPECT")
        print("=" * 70)
        print(f"Local positions:    {len(report['local_positions'])}")
        print(f"Exchange positions: {len(report['exchange_positions'])}")
        print(f"Missing exchange:   {len(report['missing_on_exchange'])}")
        print(f"Exchange orphan:    {len(report['orphan_on_exchange'])}")
        print(f"Report:             {report['report_path']}")
        print("=" * 70)
        return

    report = asyncio.run(run_testnet_cycle(
        csv_path=args.csv,
        watchlist_path=args.watchlist,
        state_path=args.state,
        risk_usdt=args.risk_usdt,
        max_notional=args.max_notional,
        execute=args.execute,
        trading_mode=args.trading_mode,
        sync_with_exchange=not args.no_sync_with_exchange,
        max_open_positions=args.max_open_positions,
        max_long_positions=args.max_long_positions,
        max_short_positions=args.max_short_positions,
        max_new_positions_per_cycle=args.max_new_positions_per_cycle,
        max_total_notional=args.max_total_notional,
        use_ai_filter=args.use_ai_filter,
        ai_registry_path=args.ai_registry,
        ai_min_long_prob=args.ai_min_long_prob,
        ai_max_risk_score=args.ai_max_risk_score,
    ))

    print("\nTESTNET TRADER")
    print("=" * 70)
    print(f"Mode:           {'EXECUTE TESTNET ORDERS' if args.execute else 'DRY RUN'}")
    print(f"Actions:        {len(report['actions'])}")
    for action in report["actions"]:
        print(
            f"{action.get('action')} {action.get('symbol')} "
            f"{action.get('side')} qty={action.get('quantity')} "
            f"reason={action.get('reason', '')} order={action.get('order', {}).get('order_id')}"
        )
    print(f"Open positions: {len(report['open_positions'])}")
    print(f"Report:         {report['report_path']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
