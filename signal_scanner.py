"""Scan the latest OI watchlist for fresh strategy signals.

This script is a lightweight bridge between historical optimization and
paper/live validation. It reads a generated watchlist, applies each symbol's
own walk-forward parameters to the latest available bar, and writes a scan log
with both signals and the underlying volume/price/OI diagnostics.
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from queue import Queue
from typing import Any, Dict, List, Optional

import polars as pl

from event import MarketEvent, SignalEvent
from optimizer import find_latest_report
from strategy import MacroTrendStrategy


class SnapshotDataHandler:
    """Minimal data handler exposing the latest in-memory bars to a strategy."""

    def __init__(self, symbol: str, bars: List[Dict[str, Any]]) -> None:
        self._symbol = symbol
        self._bars = bars

    @property
    def symbols(self) -> List[str]:
        return [self._symbol]

    def get_latest_bars(self, symbol: str, N: int) -> List[Dict[str, Any]]:
        if symbol != self._symbol:
            return []
        return self._bars[-N:]


def _strategy_config_from_params(params: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Convert optimizer params to the strategy config shape."""
    return {
        "GLOBAL": {
            "lookback_period": params.get("lookback_period", 100),
            "bbw_period": params.get("bbw_period", 20),
            "bbw_percentile_threshold": params.get("bbw_percentile", 0.30),
            "donchian_period": params.get("donchian_period", 20),
            "volume_multiplier": params.get("volume_multiplier", 1.0),
            "atr_multiplier": params.get("atr_multiplier", 2.0),
            "atr_period": params.get("atr_period", 14),
            "exit_period": params.get("atr_period", 14),
            "enable_bbw_filter": params.get("enable_bbw_filter", False),
            "enable_volume_filter": params.get("enable_volume_filter", False),
            "enable_macro_filter": params.get("enable_macro_filter", False),
            "macro_ema_period": params.get("macro_ema_period", 100),
            "allow_long": params.get("allow_long", True),
            "allow_short": params.get("allow_short", False),
            "enable_participation_setup": params.get("enable_participation_setup", True),
            "participation_as_entry": params.get("participation_as_entry", True),
            "participation_lookback": params.get("participation_lookback", 16),
            "participation_volume_multiplier": params.get("participation_volume_multiplier", 1.2),
            "participation_oi_multiplier": params.get("participation_oi_multiplier", 1.0),
            "participation_require_open_interest": params.get("participation_require_open_interest", True),
            "participation_downtrend_threshold": params.get("participation_downtrend_threshold", -0.02),
            "participation_uptrend_threshold": params.get("participation_uptrend_threshold", 0.02),
            "participation_choppy_threshold": params.get("participation_choppy_threshold", 0.01),
            "participation_min_price_change": params.get("participation_min_price_change", 0.0005),
            "enable_take_profit": params.get("enable_take_profit", True),
            "take_profit_r": params.get("take_profit_r", 2.0),
            "enable_break_even_stop": params.get("enable_break_even_stop", True),
            "break_even_r": params.get("break_even_r", 1.0),
            "max_holding_bars": params.get("max_holding_bars", 24),
            "enable_oi_fade_exit": params.get("enable_oi_fade_exit", True),
            "oi_fade_lookback": params.get("oi_fade_lookback", 3),
            "analysis_timeframe": params.get("analysis_timeframe", "1h"),
        }
    }


def _get_open_interest(bar: Dict[str, Any]) -> Optional[float]:
    for key in ("open_interest", "openInterest", "oi", "OI", "sumOpenInterest", "sum_open_interest"):
        value = bar.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    return None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _participation_diagnostics(symbol: str, bars: List[Dict[str, Any]], params: Dict[str, Any]) -> Dict[str, Any]:
    """Expose the OI participation components for human review."""
    lookback = int(params.get("participation_lookback", 16))
    if len(bars) < lookback + 1:
        return {
            "symbol": symbol,
            "status": "insufficient_bars",
            "bars": len(bars),
            "required_bars": lookback + 1,
        }

    prior_bars = bars[-lookback - 1:-1]
    current_bar = bars[-1]
    previous_bar = bars[-2]

    first_close = _safe_float(prior_bars[0].get("close"))
    prior_close = _safe_float(prior_bars[-1].get("close"))
    current_close = _safe_float(current_bar.get("close"))
    previous_close = _safe_float(previous_bar.get("close"))
    current_volume = _safe_float(current_bar.get("volume"))

    prior_return = (prior_close / first_close) - 1.0 if first_close > 0 else 0.0
    short_mode = bool(params.get("allow_short", False)) and not bool(params.get("allow_long", True))
    downtrend_threshold = float(params.get("participation_downtrend_threshold", -0.02))
    uptrend_threshold = float(params.get("participation_uptrend_threshold", 0.02))
    choppy_threshold = float(params.get("participation_choppy_threshold", 0.01))
    was_down_or_choppy = prior_return <= downtrend_threshold or abs(prior_return) <= choppy_threshold
    was_up_or_choppy = prior_return >= uptrend_threshold or abs(prior_return) <= choppy_threshold

    min_price_change = float(params.get("participation_min_price_change", 0.0005))
    price_change = (current_close / previous_close) - 1.0 if previous_close > 0 else 0.0
    price_is_rising = price_change >= min_price_change
    price_is_falling = price_change <= -min_price_change

    volumes = [_safe_float(bar.get("volume")) for bar in prior_bars]
    avg_volume = sum(volumes) / len(volumes) if volumes else 0.0
    volume_ratio = current_volume / avg_volume if avg_volume > 0 else 0.0
    volume_multiplier = float(params.get("participation_volume_multiplier", 1.2))
    volume_is_rising = volume_ratio >= volume_multiplier

    current_oi = _get_open_interest(current_bar)
    previous_oi = _get_open_interest(previous_bar)
    prior_ois = [_get_open_interest(bar) for bar in prior_bars]
    prior_ois = [value for value in prior_ois if value is not None and value > 0]
    avg_oi = sum(prior_ois) / len(prior_ois) if prior_ois else 0.0
    oi_ratio = (current_oi / avg_oi) if current_oi is not None and avg_oi > 0 else 0.0
    oi_change = (current_oi / previous_oi) - 1.0 if current_oi and previous_oi and previous_oi > 0 else 0.0
    oi_multiplier = float(params.get("participation_oi_multiplier", 1.0))
    require_oi = bool(params.get("participation_require_open_interest", True))

    if current_oi is None or previous_oi is None or not prior_ois:
        oi_is_rising = not require_oi
    else:
        oi_is_rising = current_oi > previous_oi and oi_ratio >= oi_multiplier

    return {
        "symbol": symbol,
        "status": "ok",
        "timestamp": str(current_bar.get("timestamp", current_bar.get("datetime", ""))),
        "close": current_close,
        "prior_return": prior_return,
        "price_change": price_change,
        "volume_ratio": volume_ratio,
        "oi_change": oi_change,
        "oi_ratio": oi_ratio,
        "was_down_or_choppy": was_down_or_choppy,
        "was_up_or_choppy": was_up_or_choppy,
        "price_is_rising": price_is_rising,
        "price_is_falling": price_is_falling,
        "volume_is_rising": volume_is_rising,
        "oi_is_rising": oi_is_rising,
        "participation_setup": (
            (was_up_or_choppy and price_is_falling and volume_is_rising and oi_is_rising)
            if short_mode
            else (was_down_or_choppy and price_is_rising and volume_is_rising and oi_is_rising)
        ),
        "setup_side": "SHORT" if short_mode else "LONG",
    }


def _load_watchlist(path: Optional[str]) -> Dict[str, Any]:
    watchlist_path = Path(path) if path else find_latest_report(pattern="watchlist_*.json")
    if watchlist_path is None:
        raise FileNotFoundError("No watchlist_*.json file found in reports.")
    return json.loads(watchlist_path.read_text(encoding="utf-8"))


def _load_data(csv_path: str) -> pl.DataFrame:
    df = pl.read_csv(csv_path, try_parse_dates=True, infer_schema_length=10000)
    if "symbol" not in df.columns:
        df = df.with_columns(pl.lit("DEFAULT").alias("symbol"))
    if "timestamp" in df.columns:
        return df.sort(["symbol", "timestamp"])
    if "datetime" in df.columns:
        return df.rename({"datetime": "timestamp"}).sort(["symbol", "timestamp"])
    raise ValueError("CSV must contain timestamp or datetime column.")


def scan_watchlist(
    csv_path: str,
    watchlist_path: Optional[str] = None,
    output_dir: str = "reports",
    symbols: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Scan the latest bar for all watchlist candidates."""
    watchlist = _load_watchlist(watchlist_path)
    df = _load_data(csv_path)
    requested = set(symbols or [])
    candidates = [
        row for row in watchlist.get("candidates", [])
        if not requested or row.get("symbol") in requested
    ]

    rows = []
    signals = []
    for candidate in candidates:
        symbol = candidate["symbol"]
        params = candidate.get("recommended_params", {})
        symbol_df = df.filter(pl.col("symbol") == symbol)
        if symbol_df.is_empty():
            rows.append({"symbol": symbol, "status": "missing_symbol", "signal": "NONE"})
            continue

        max_bars = max(
            int(params.get("lookback_period", 100)),
            int(params.get("macro_ema_period", 100)),
            int(params.get("participation_lookback", 16)) + 1,
            int(params.get("donchian_period", 20)) + 1,
            int(params.get("atr_period", 14)) + 1,
        )
        bars = symbol_df.tail(max_bars).to_dicts()
        diagnostics = _participation_diagnostics(symbol, bars, params)

        events: Queue = Queue()
        handler = SnapshotDataHandler(symbol, bars)
        strategy = MacroTrendStrategy(
            name="SignalScanner",
            events_queue=events,
            config=_strategy_config_from_params(params),
        )
        strategy.set_data_handler(handler)

        latest_time = bars[-1].get("timestamp", datetime.now())
        strategy.on_market_event(MarketEvent(timestamp=latest_time))

        signal: Optional[SignalEvent] = None
        while not events.empty():
            event = events.get()
            if isinstance(event, SignalEvent):
                signal = event

        row = dict(diagnostics)
        row.update({
            "strategy_side": candidate.get("strategy_side", "LONG"),
            "watchlist_score": candidate.get("watchlist_score", candidate.get("stability_score")),
            "watchlist_oos_return": candidate.get("compounded_oos_return"),
            "params_hash": candidate.get("params_hash"),
            "ai_model_score": candidate.get("ai_model_score"),
            "ai_p_up": candidate.get("ai_p_up"),
            "ai_risk_score": candidate.get("ai_risk_score"),
            "ai_registry_path": candidate.get("ai_registry_path"),
            "signal": signal.signal_type.value.upper() if signal else "NONE",
            "stop_price": signal.stop_price if signal else "",
        })
        rows.append(row)
        if signal is not None:
            signals.append(row)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path(output_dir) / f"signal_scan_{stamp}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path = Path(output_dir) / f"signal_scan_{stamp}.json"
    json_path.write_text(
        json.dumps({
            "csv_path": csv_path,
            "watchlist_source": watchlist.get("source_report"),
            "generated_at": datetime.now().isoformat(),
            "scan_csv": str(output_path),
            "symbols_scanned": len(rows),
            "signals": signals,
            "rows": rows,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "scan_csv": str(output_path),
        "scan_json": str(json_path),
        "symbols_scanned": len(rows),
        "signals": signals,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan watchlist symbols for fresh OI participation signals")
    parser.add_argument("--csv", default="data/binance_1h_oi_expanded.csv", help="CSV with OHLCV and OI data")
    parser.add_argument("--watchlist", default=None, help="Watchlist JSON path. Defaults to latest reports/watchlist_*.json")
    parser.add_argument("--output-dir", default="reports", help="Directory for scan outputs")
    parser.add_argument("--symbols", default=None, help="Optional comma-separated symbol subset")
    args = parser.parse_args()

    selected_symbols = [item.strip() for item in args.symbols.split(",") if item.strip()] if args.symbols else None
    result = scan_watchlist(
        csv_path=args.csv,
        watchlist_path=args.watchlist,
        output_dir=args.output_dir,
        symbols=selected_symbols,
    )

    print("\nSIGNAL SCAN")
    print("=" * 70)
    print(f"Symbols scanned: {result['symbols_scanned']}")
    print(f"Signals:         {len(result['signals'])}")
    for row in result["signals"]:
        print(
            f"{row['symbol']:<18} {row['signal']:<5} "
            f"close={row.get('close', 0):.6g} stop={row.get('stop_price')} "
            f"vol_ratio={row.get('volume_ratio', 0):.2f} oi_ratio={row.get('oi_ratio', 0):.2f}"
        )
    print(f"CSV:             {result['scan_csv']}")
    print(f"JSON:            {result['scan_json']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
