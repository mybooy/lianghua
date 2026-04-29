"""Trading result dashboard for testnet bot runs."""

import argparse
import json
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Tuple

import polars as pl


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _load_cycle_reports(reports_dir: str) -> List[Dict[str, Any]]:
    files = sorted(Path(reports_dir).glob("testnet_bot_cycle_*.json"))
    payloads: List[Dict[str, Any]] = []
    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["_path"] = str(path)
            payloads.append(payload)
        except Exception:
            continue
    return payloads


def _load_state(state_path: str) -> Dict[str, Any]:
    path = Path(state_path)
    if not path.exists():
        return {"positions": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _latest_prices(csv_path: str) -> Dict[str, float]:
    df = pl.read_csv(csv_path, try_parse_dates=True, infer_schema_length=10000)
    if "symbol" not in df.columns:
        return {}
    latest = (
        df.sort(["symbol", "timestamp"])
        .group_by("symbol")
        .tail(1)
        .select(["symbol", "close"])
        .to_dicts()
    )
    return {str(row["symbol"]): _safe_float(row["close"]) for row in latest}


def build_dashboard(reports_dir: str, state_path: str, csv_path: str, output_dir: str) -> Dict[str, Any]:
    cycles = _load_cycle_reports(reports_dir)
    state = _load_state(state_path)
    positions = state.get("positions", {})
    prices = _latest_prices(csv_path)

    action_rows: List[Dict[str, Any]] = []
    close_reason_counter: Counter[str] = Counter()
    lots: Dict[str, Deque[Dict[str, float]]] = defaultdict(deque)
    realized_by_symbol: Dict[str, float] = defaultdict(float)
    open_count_by_symbol: Counter[str] = Counter()
    close_count_by_symbol: Counter[str] = Counter()

    for cycle in cycles:
        trade_result = cycle.get("trade_result") or {}
        for action in trade_result.get("actions", []):
            symbol = str(action.get("symbol", ""))
            order = action.get("order") or {}
            quantity = _safe_float(action.get("quantity"))
            average_price = _safe_float(order.get("average_price"))
            row = {
                "generated_at": cycle.get("generated_at"),
                "cycle": cycle.get("cycle"),
                "action": action.get("action"),
                "reason": action.get("reason", ""),
                "symbol": symbol,
                "side": action.get("side", ""),
                "quantity": quantity,
                "average_price": average_price,
                "status": order.get("status", ""),
                "error": order.get("error", ""),
            }
            action_rows.append(row)

            if action.get("action") == "OPEN":
                lots[symbol].append({
                    "quantity": quantity,
                    "entry_price": average_price or _safe_float(action.get("entry_price")),
                    "side": "LONG" if str(action.get("side")).lower() == "buy" else "SHORT",
                })
                open_count_by_symbol[symbol] += 1
            elif action.get("action") == "CLOSE":
                close_reason_counter[str(action.get("reason", ""))] += 1
                close_count_by_symbol[symbol] += 1
                remaining = quantity
                while remaining > 1e-12 and lots[symbol]:
                    lot = lots[symbol][0]
                    matched = min(remaining, lot["quantity"])
                    if lot["side"] == "LONG":
                        pnl = (average_price - lot["entry_price"]) * matched
                    else:
                        pnl = (lot["entry_price"] - average_price) * matched
                    realized_by_symbol[symbol] += pnl
                    lot["quantity"] -= matched
                    remaining -= matched
                    if lot["quantity"] <= 1e-12:
                        lots[symbol].popleft()

    unrealized_positions: List[Dict[str, Any]] = []
    unrealized_total = 0.0
    for symbol, position in positions.items():
        entry = _safe_float(position.get("entry_price"))
        quantity = _safe_float(position.get("quantity"))
        last_close = prices.get(symbol, entry)
        side = str(position.get("side", "LONG")).upper()
        if side == "LONG":
            pnl = (last_close - entry) * quantity
            pnl_pct = ((last_close / entry) - 1.0) * 100 if entry else 0.0
        else:
            pnl = (entry - last_close) * quantity
            pnl_pct = ((entry / last_close) - 1.0) * 100 if last_close else 0.0
        unrealized_total += pnl
        unrealized_positions.append({
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "entry_price": entry,
            "last_close": last_close,
            "unrealized_pnl": round(pnl, 6),
            "unrealized_pct": round(pnl_pct, 4),
            "bars_held": position.get("bars_held", 0),
            "stop_price": _safe_float(position.get("stop_price")),
            "take_profit_price": _safe_float(position.get("take_profit_price")),
            "partial_take_profit_done": bool(position.get("partial_take_profit_done", False)),
            "break_even_armed": bool(position.get("break_even_armed", False)),
        })

    symbols = sorted(set(list(open_count_by_symbol.keys()) + list(close_count_by_symbol.keys()) + list(positions.keys())))
    symbol_rows: List[Dict[str, Any]] = []
    for symbol in symbols:
        symbol_rows.append({
            "symbol": symbol,
            "opens": open_count_by_symbol[symbol],
            "closes": close_count_by_symbol[symbol],
            "realized_pnl": round(realized_by_symbol.get(symbol, 0.0), 6),
            "has_open_position": symbol in positions,
        })

    dashboard = {
        "generated_at": datetime.now().isoformat(),
        "reports_dir": reports_dir,
        "state_path": state_path,
        "csv_path": csv_path,
        "summary": {
            "cycle_count": len(cycles),
            "action_count": len(action_rows),
            "open_count": sum(1 for row in action_rows if row["action"] == "OPEN"),
            "close_count": sum(1 for row in action_rows if row["action"] == "CLOSE"),
            "realized_pnl": round(sum(realized_by_symbol.values()), 6),
            "unrealized_pnl": round(unrealized_total, 6),
            "open_position_count": len(positions),
            "close_reasons": dict(close_reason_counter),
        },
        "symbols": symbol_rows,
        "open_positions": unrealized_positions,
        "actions": action_rows,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"trading_dashboard_{stamp}.json"
    md_path = out_dir / f"trading_dashboard_{stamp}.md"
    csv_summary_path = out_dir / f"trading_dashboard_symbols_{stamp}.csv"
    json_path.write_text(json.dumps(dashboard, indent=2, ensure_ascii=False), encoding="utf-8")
    pl.DataFrame(symbol_rows).write_csv(csv_summary_path)

    lines = [
        "# Trading Dashboard",
        "",
        f"- Generated: {dashboard['generated_at']}",
        f"- Cycles: {dashboard['summary']['cycle_count']}",
        f"- Actions: {dashboard['summary']['action_count']}",
        f"- Opens: {dashboard['summary']['open_count']}",
        f"- Closes: {dashboard['summary']['close_count']}",
        f"- Realized PnL: {dashboard['summary']['realized_pnl']:.4f} USDT",
        f"- Unrealized PnL: {dashboard['summary']['unrealized_pnl']:.4f} USDT",
        f"- Open Positions: {dashboard['summary']['open_position_count']}",
        "",
        "## Close Reasons",
        "",
    ]
    if close_reason_counter:
        lines.extend([f"- {reason}: {count}" for reason, count in close_reason_counter.items()])
    else:
        lines.append("- None")
    lines.extend(["", "## Open Positions", ""])
    if unrealized_positions:
        for row in unrealized_positions:
            lines.append(
                f"- {row['symbol']}: {row['unrealized_pnl']:.4f} USDT ({row['unrealized_pct']:.2f}%), "
                f"bars={row['bars_held']}, partial={row['partial_take_profit_done']}, be={row['break_even_armed']}"
            )
    else:
        lines.append("- None")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    dashboard["report_paths"] = {
        "json": str(json_path),
        "markdown": str(md_path),
        "symbols_csv": str(csv_summary_path),
    }
    return dashboard


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a trading dashboard from bot reports")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--state", default="reports/testnet_positions.json")
    parser.add_argument("--csv", default="data/binance_1h_oi_repository.csv")
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()

    dashboard = build_dashboard(
        reports_dir=args.reports_dir,
        state_path=args.state,
        csv_path=args.csv,
        output_dir=args.output_dir,
    )
    summary = dashboard["summary"]
    print("\nTRADING DASHBOARD")
    print("=" * 70)
    print(f"Cycles:         {summary['cycle_count']}")
    print(f"Actions:        {summary['action_count']}")
    print(f"Realized PnL:   {summary['realized_pnl']:.4f} USDT")
    print(f"Unrealized PnL: {summary['unrealized_pnl']:.4f} USDT")
    print(f"Open positions: {summary['open_position_count']}")
    print(f"Report:         {dashboard['report_paths']['json']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
