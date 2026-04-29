"""Track post-signal performance from signal scan outputs.

The tracker reads a `signal_scan_*.json` or `signal_scan_*.csv` file, finds rows
where a LONG/SHORT signal was emitted, and evaluates what happened after the
entry over configurable future bar horizons.
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import polars as pl


def _load_data(csv_path: str) -> pl.DataFrame:
    df = pl.read_csv(csv_path, try_parse_dates=True, infer_schema_length=10000)
    if "symbol" not in df.columns:
        df = df.with_columns(pl.lit("DEFAULT").alias("symbol"))
    if "timestamp" in df.columns:
        return df.sort(["symbol", "timestamp"])
    if "datetime" in df.columns:
        return df.rename({"datetime": "timestamp"}).sort(["symbol", "timestamp"])
    raise ValueError("CSV must contain timestamp or datetime column.")


def _load_scan(scan_path: str) -> Dict[str, Any]:
    path = Path(scan_path)
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))

    rows = []
    with path.open("r", newline="", encoding="utf-8") as f:
        rows.extend(csv.DictReader(f))
    return {
        "scan_csv": str(path),
        "generated_at": "",
        "signals": [row for row in rows if str(row.get("signal", "")).upper() not in ("", "NONE")],
        "rows": rows,
    }


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _timestamp_key(value: Any) -> str:
    return str(value)


def _find_trigger_index(rows: List[Dict[str, Any]], timestamp: Any) -> Optional[int]:
    target = _timestamp_key(timestamp)
    for idx, row in enumerate(rows):
        if _timestamp_key(row.get("timestamp")) == target:
            return idx
    return None


def _return_for_side(side: str, entry: float, exit_price: float) -> float:
    if entry <= 0 or exit_price <= 0:
        return 0.0
    if side == "SHORT":
        return (entry / exit_price) - 1.0
    return (exit_price / entry) - 1.0


def _max_favorable(side: str, entry: float, future_rows: List[Dict[str, Any]]) -> float:
    if entry <= 0 or not future_rows:
        return 0.0
    if side == "SHORT":
        min_low = min(_safe_float(row.get("low")) for row in future_rows)
        return (entry / min_low) - 1.0 if min_low > 0 else 0.0
    max_high = max(_safe_float(row.get("high")) for row in future_rows)
    return (max_high / entry) - 1.0 if max_high > 0 else 0.0


def _max_adverse(side: str, entry: float, future_rows: List[Dict[str, Any]]) -> float:
    if entry <= 0 or not future_rows:
        return 0.0
    if side == "SHORT":
        max_high = max(_safe_float(row.get("high")) for row in future_rows)
        return (entry / max_high) - 1.0 if max_high > 0 else 0.0
    min_low = min(_safe_float(row.get("low")) for row in future_rows)
    return (min_low / entry) - 1.0 if min_low > 0 else 0.0


def _first_stop_bar(side: str, stop_price: float, future_rows: List[Dict[str, Any]]) -> Optional[int]:
    if stop_price <= 0:
        return None
    for offset, row in enumerate(future_rows, start=1):
        high = _safe_float(row.get("high"))
        low = _safe_float(row.get("low"))
        if side == "SHORT" and high >= stop_price:
            return offset
        if side == "LONG" and low <= stop_price:
            return offset
    return None


def _build_tracking_row(
    signal: Dict[str, Any],
    symbol_rows: List[Dict[str, Any]],
    horizons: List[int],
) -> Dict[str, Any]:
    symbol = str(signal.get("symbol", ""))
    side = str(signal.get("signal", "")).upper()
    trigger_timestamp = signal.get("timestamp")
    trigger_idx = _find_trigger_index(symbol_rows, trigger_timestamp)
    entry_price = _safe_float(signal.get("close"))
    stop_price = _safe_float(signal.get("stop_price"))

    row: Dict[str, Any] = {
        "symbol": symbol,
        "signal": side,
        "trigger_timestamp": trigger_timestamp,
        "entry_price": entry_price,
        "stop_price": stop_price,
        "status": "ok",
    }

    if side not in ("LONG", "SHORT"):
        row["status"] = "not_a_signal"
        return row
    if trigger_idx is None:
        row["status"] = "missing_trigger_bar"
        return row
    if entry_price <= 0:
        entry_price = _safe_float(symbol_rows[trigger_idx].get("close"))
        row["entry_price"] = entry_price
    if entry_price <= 0:
        row["status"] = "invalid_entry_price"
        return row

    max_horizon = max(horizons) if horizons else 0
    future_rows = symbol_rows[trigger_idx + 1: trigger_idx + 1 + max_horizon]
    row["available_future_bars"] = len(future_rows)
    row["first_stop_bar"] = _first_stop_bar(side, stop_price, future_rows)
    row["max_favorable"] = _max_favorable(side, entry_price, future_rows)
    row["max_adverse"] = _max_adverse(side, entry_price, future_rows)

    for horizon in horizons:
        if len(future_rows) < horizon:
            row[f"return_{horizon}b"] = ""
            row[f"close_{horizon}b"] = ""
            row[f"status_{horizon}b"] = "pending"
            continue
        exit_price = _safe_float(future_rows[horizon - 1].get("close"))
        row[f"close_{horizon}b"] = exit_price
        row[f"return_{horizon}b"] = _return_for_side(side, entry_price, exit_price)
        stop_bar = row.get("first_stop_bar")
        row[f"status_{horizon}b"] = "stopped" if stop_bar and stop_bar <= horizon else "open"

    return row


def _append_history(rows: List[Dict[str, Any]], history_path: str) -> str:
    if not rows:
        return history_path

    output = Path(history_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()} | {"tracked_at"})
    write_header = not output.exists()
    tracked_at = datetime.now().isoformat()

    with output.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in rows:
            item = dict(row)
            item["tracked_at"] = tracked_at
            writer.writerow(item)
    return str(output)


def track_signal_scan(
    csv_path: str,
    scan_path: str,
    output_dir: str = "reports",
    horizons: Optional[List[int]] = None,
    history_path: str = "reports/signal_tracking_history.csv",
) -> Dict[str, Any]:
    """Track all emitted signals in one scan report."""
    horizons = horizons or [1, 3, 6, 12]
    data = _load_data(csv_path)
    scan = _load_scan(scan_path)
    signals = [
        row for row in scan.get("signals", [])
        if str(row.get("signal", "")).upper() in ("LONG", "SHORT")
    ]

    rows = []
    for signal in signals:
        symbol = str(signal.get("symbol", ""))
        symbol_rows = data.filter(pl.col("symbol") == symbol).sort("timestamp").to_dicts()
        if not symbol_rows:
            rows.append({
                "symbol": symbol,
                "signal": str(signal.get("signal", "")).upper(),
                "trigger_timestamp": signal.get("timestamp"),
                "status": "missing_symbol",
            })
            continue
        rows.append(_build_tracking_row(signal, symbol_rows, horizons))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_output = output / f"signal_tracking_{stamp}.csv"
    json_output = output / f"signal_tracking_{stamp}.json"

    fieldnames = sorted({key for row in rows for key in row.keys()})
    with csv_output.open("w", newline="", encoding="utf-8") as f:
        if fieldnames:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        else:
            f.write("status\n")

    history = _append_history(rows, history_path)
    payload = {
        "csv_path": csv_path,
        "scan_path": scan_path,
        "generated_at": datetime.now().isoformat(),
        "horizons": horizons,
        "signals_tracked": len(rows),
        "tracking_csv": str(csv_output),
        "tracking_json": str(json_output),
        "history_path": history,
        "rows": rows,
    }
    json_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Track performance after emitted OI scan signals")
    parser.add_argument("--csv", default="data/binance_1h_oi_expanded.csv", help="CSV with OHLCV and OI data")
    parser.add_argument("--scan", required=True, help="signal_scan_*.json or signal_scan_*.csv file")
    parser.add_argument("--output-dir", default="reports", help="Directory for tracking outputs")
    parser.add_argument("--horizons", default="1,3,6,12", help="Comma-separated future bar horizons")
    parser.add_argument("--history", default="reports/signal_tracking_history.csv", help="Append-only tracking history CSV")
    args = parser.parse_args()

    horizons = [int(item.strip()) for item in args.horizons.split(",") if item.strip()]
    result = track_signal_scan(
        csv_path=args.csv,
        scan_path=args.scan,
        output_dir=args.output_dir,
        horizons=horizons,
        history_path=args.history,
    )

    print("\nSIGNAL TRACKING")
    print("=" * 70)
    print(f"Signals tracked: {result['signals_tracked']}")
    for row in result["rows"]:
        print(
            f"{row.get('symbol', ''):<18} {row.get('signal', ''):<5} "
            f"status={row.get('status', '')} "
            f"mfe={_safe_float(row.get('max_favorable'))*100:.2f}% "
            f"mae={_safe_float(row.get('max_adverse'))*100:.2f}% "
            f"stop={row.get('first_stop_bar', '')}"
        )
    print(f"CSV:             {result['tracking_csv']}")
    print(f"JSON:            {result['tracking_json']}")
    print(f"History:         {result['history_path']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
