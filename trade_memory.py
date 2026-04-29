"""Persistent trade memory built from mainline execution cycle reports.

This module turns raw execution actions into a reusable trade ledger:
- incremental ingestion of `multitimeframe_cycle_*.json`
- realized PnL attribution by symbol and side
- per-trade lifecycle events for future re-training / challenger promotion
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple


DEFAULT_MEMORY_DIR = "reports/trade_memory"
DEFAULT_REVIEW_DIR = "reports/trade_memory/reviews"


@dataclass
class OpenLot:
    symbol: str
    side: str
    quantity: float
    entry_price: float
    opened_at: str
    opened_timestamp: str
    params_hash: str
    cycle_report_path: str
    strategy_name: str = ""
    strategy_family: str = ""


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _load_json(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _load_state(path: Path) -> Dict[str, Any]:
    payload = _load_json(path, default={"processed_reports": [], "open_lots": {}, "events": []})
    payload.setdefault("processed_reports", [])
    payload.setdefault("open_lots", {})
    payload.setdefault("events", [])
    return payload


def _load_position_state(path: Path) -> Dict[str, Any]:
    payload = _load_json(path, default={"positions": {}})
    return payload.get("positions", {}) or {}


def _save_state(path: Path, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_open_lots(payload: Dict[str, Any]) -> Dict[str, Deque[OpenLot]]:
    lots: Dict[str, Deque[OpenLot]] = {}
    for symbol, rows in payload.get("open_lots", {}).items():
        queue: Deque[OpenLot] = deque()
        for row in rows:
            queue.append(OpenLot(**row))
        lots[symbol] = queue
    return lots


def _dump_open_lots(lots: Dict[str, Deque[OpenLot]]) -> Dict[str, List[Dict[str, Any]]]:
    dumped: Dict[str, List[Dict[str, Any]]] = {}
    for symbol, queue in lots.items():
        if not queue:
            continue
        dumped[symbol] = [asdict(item) for item in queue]
    return dumped


def _iter_cycle_reports(reports_dir: str) -> Iterable[Path]:
    reports = sorted(Path(reports_dir).glob("multitimeframe_cycle_*.json"))
    for path in reports:
        yield path


def _record_event(
    state: Dict[str, Any],
    event_type: str,
    symbol: str,
    payload: Dict[str, Any],
) -> None:
    state["events"].append({
        "timestamp": datetime.now().isoformat(),
        "event_type": event_type,
        "symbol": symbol,
        **payload,
    })


def _open_position_from_action(action: Dict[str, Any], report_path: str, generated_at: str) -> Optional[OpenLot]:
    order = action.get("order") or {}
    signal = str(action.get("signal", "LONG")).upper()
    quantity = _safe_float(order.get("filled_quantity"), _safe_float(action.get("quantity")))
    entry_price = _safe_float(order.get("average_price"), _safe_float(action.get("entry_price")))
    if quantity <= 0 or entry_price <= 0:
        return None
    return OpenLot(
        symbol=str(action.get("symbol")),
        side=signal,
        quantity=quantity,
        entry_price=entry_price,
        opened_at=generated_at,
        opened_timestamp=str(order.get("timestamp") or action.get("opened_timestamp") or ""),
        params_hash=str(action.get("params_hash", "")),
        cycle_report_path=report_path,
        strategy_name=str(action.get("strategy_name", "")),
        strategy_family=str(action.get("strategy_family", "")),
    )


def _holding_bucket(hold_bars: int) -> str:
    if hold_bars <= 0:
        return "unknown"
    if hold_bars <= 3:
        return "1-3"
    if hold_bars <= 8:
        return "4-8"
    if hold_bars <= 16:
        return "9-16"
    return "17+"


def _is_reversal_reason(reason: str) -> bool:
    normalized = str(reason or "").upper()
    return normalized in {
        "SIGNAL_REVERSAL_OR_NONE",
        "SIGNAL_REVERSAL_CONFIRMED",
        "SIGNAL_LOST_AFTER_MIN_HOLD",
        "SIGNAL_REVERSAL_AFTER_MIN_HOLD",
    }


def _close_against_lots(
    lots: Dict[str, Deque[OpenLot]],
    action: Dict[str, Any],
    report_path: str,
    generated_at: str,
) -> List[Dict[str, Any]]:
    symbol = str(action.get("symbol"))
    queue = lots.setdefault(symbol, deque())
    order = action.get("order") or {}
    close_qty = _safe_float(action.get("filled_quantity"), _safe_float(order.get("filled_quantity"), _safe_float(action.get("quantity"))))
    close_price = _safe_float(order.get("average_price"))
    close_reason = str(action.get("reason", "UNKNOWN"))
    hold_bars = _safe_int(action.get("bars_held"))
    realized_events: List[Dict[str, Any]] = []

    if close_qty <= 0 or close_price <= 0:
        return realized_events

    remaining = close_qty
    while remaining > 1e-12 and queue:
        lot = queue[0]
        matched = min(remaining, lot.quantity)
        if lot.side == "LONG":
            pnl = (close_price - lot.entry_price) * matched
        else:
            pnl = (lot.entry_price - close_price) * matched
        realized_events.append({
            "event_type": "TRADE_CLOSE",
            "symbol": symbol,
            "side": lot.side,
            "strategy_name": lot.strategy_name,
            "strategy_family": lot.strategy_family,
            "opened_at": lot.opened_at,
            "closed_at": generated_at,
            "entry_price": lot.entry_price,
            "exit_price": close_price,
            "quantity": matched,
            "realized_pnl": pnl,
            "close_reason": close_reason,
            "hold_bars": hold_bars,
            "holding_bucket": _holding_bucket(hold_bars),
            "params_hash": lot.params_hash,
            "open_cycle_report_path": lot.cycle_report_path,
            "close_cycle_report_path": report_path,
        })
        lot.quantity -= matched
        remaining -= matched
        if lot.quantity <= 1e-12:
            queue.popleft()

    if remaining > 1e-12:
        realized_events.append({
            "event_type": "UNMATCHED_CLOSE",
            "symbol": symbol,
            "side": str(action.get("previous_side", "")),
            "opened_at": None,
            "closed_at": generated_at,
            "entry_price": None,
            "exit_price": close_price,
            "quantity": remaining,
            "realized_pnl": None,
            "close_reason": close_reason,
            "params_hash": "",
            "open_cycle_report_path": None,
            "close_cycle_report_path": report_path,
        })
    return realized_events


def ingest_cycle_report(
    cycle_report_path: str,
    memory_dir: str = DEFAULT_MEMORY_DIR,
) -> Dict[str, Any]:
    memory_root = Path(memory_dir)
    state_path = memory_root / "memory_state.json"
    ledger_path = memory_root / "trade_ledger.jsonl"
    summary_path = memory_root / "trade_memory_summary.json"
    state = _load_state(state_path)

    cycle_report = str(Path(cycle_report_path).resolve())
    if cycle_report in state["processed_reports"]:
        return {
            "status": "skipped",
            "reason": "already_processed",
            "cycle_report_path": cycle_report,
            "memory_state_path": str(state_path),
            "ledger_path": str(ledger_path),
            "summary_path": str(summary_path),
        }

    payload = json.loads(Path(cycle_report_path).read_text(encoding="utf-8"))
    generated_at = str(payload.get("generated_at") or datetime.now().isoformat())
    open_lots = _load_open_lots(state)
    ledger_events: List[Dict[str, Any]] = []

    for action in payload.get("actions", []):
        event_type = str(action.get("action", "")).upper()
        symbol = str(action.get("symbol", ""))
        if not symbol:
            continue
        if event_type == "OPEN":
            lot = _open_position_from_action(action, report_path=cycle_report, generated_at=generated_at)
            if lot is None:
                continue
            open_lots.setdefault(symbol, deque()).append(lot)
            ledger_events.append({
                "event_type": "TRADE_OPEN",
                "symbol": symbol,
                "side": lot.side,
                "strategy_name": lot.strategy_name,
                "strategy_family": lot.strategy_family,
                "opened_at": lot.opened_at,
                "entry_price": lot.entry_price,
                "quantity": lot.quantity,
                "params_hash": lot.params_hash,
                "cycle_report_path": cycle_report,
            })
        elif event_type in {"CLOSE", "PARTIAL_TAKE_PROFIT"}:
            ledger_events.extend(
                _close_against_lots(
                    lots=open_lots,
                    action=action,
                    report_path=cycle_report,
                    generated_at=generated_at,
                )
            )
        elif event_type in {"BREAK_EVEN_ARMED", "SYNC_REFRESH_LOCAL", "SYNC_DROP_LOCAL"}:
            ledger_events.append({
                "event_type": event_type,
                "symbol": symbol,
                "generated_at": generated_at,
                "cycle_report_path": cycle_report,
                "payload": action,
            })

    memory_root.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as handle:
        for row in ledger_events:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    state["processed_reports"].append(cycle_report)
    state["open_lots"] = _dump_open_lots(open_lots)
    state["events"].extend(ledger_events)
    _save_state(state_path, state)

    summary = summarize_trade_memory(memory_dir=memory_dir)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "status": "ok",
        "cycle_report_path": cycle_report,
        "events_added": len(ledger_events),
        "memory_state_path": str(state_path),
        "ledger_path": str(ledger_path),
        "summary_path": str(summary_path),
    }


def summarize_trade_memory(memory_dir: str = DEFAULT_MEMORY_DIR) -> Dict[str, Any]:
    memory_root = Path(memory_dir)
    state = _load_state(memory_root / "memory_state.json")
    events = state.get("events", [])
    closes = [row for row in events if row.get("event_type") == "TRADE_CLOSE"]
    opens = [row for row in events if row.get("event_type") == "TRADE_OPEN"]
    break_even_armed = [row for row in events if row.get("event_type") == "BREAK_EVEN_ARMED"]
    partials = [row for row in closes if row.get("close_reason") == "PARTIAL_TAKE_PROFIT"]
    by_symbol: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "opens": 0,
        "closes": 0,
        "realized_pnl": 0.0,
        "wins": 0,
        "losses": 0,
        "close_reasons": Counter(),
        "hold_bars_total": 0,
        "hold_bars_count": 0,
    })
    by_strategy: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "family": "",
        "opens": 0,
        "closes": 0,
        "realized_pnl": 0.0,
        "wins": 0,
        "losses": 0,
        "close_reasons": Counter(),
        "hold_bars_total": 0,
        "hold_bars_count": 0,
    })
    close_reasons = Counter()
    close_reason_pnl: Dict[str, float] = defaultdict(float)
    symbol_close_reason_pnl: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    holding_bars: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"closes": 0, "realized_pnl": 0.0})
    for row in opens:
        by_symbol[row["symbol"]]["opens"] += 1
        strategy_name = str(row.get("strategy_name") or row.get("strategy_family") or "unknown")
        by_strategy[strategy_name]["family"] = str(row.get("strategy_family") or by_strategy[strategy_name]["family"] or "unknown")
        by_strategy[strategy_name]["opens"] += 1
    for row in closes:
        symbol = row["symbol"]
        pnl = row.get("realized_pnl")
        strategy_name = str(row.get("strategy_name") or row.get("strategy_family") or "unknown")
        by_symbol[symbol]["closes"] += 1
        by_strategy[strategy_name]["family"] = str(row.get("strategy_family") or by_strategy[strategy_name]["family"] or "unknown")
        by_strategy[strategy_name]["closes"] += 1
        if pnl is not None:
            by_symbol[symbol]["realized_pnl"] += float(pnl)
            by_strategy[strategy_name]["realized_pnl"] += float(pnl)
            if float(pnl) >= 0:
                by_symbol[symbol]["wins"] += 1
                by_strategy[strategy_name]["wins"] += 1
            else:
                by_symbol[symbol]["losses"] += 1
                by_strategy[strategy_name]["losses"] += 1
        reason = str(row.get("close_reason", "UNKNOWN"))
        by_symbol[symbol]["close_reasons"][reason] += 1
        by_strategy[strategy_name]["close_reasons"][reason] += 1
        close_reasons[reason] += 1
        close_reason_pnl[reason] += float(pnl or 0.0)
        symbol_close_reason_pnl[symbol][reason] += float(pnl or 0.0)
        hold_bars = _safe_int(row.get("hold_bars"))
        if hold_bars > 0:
            by_symbol[symbol]["hold_bars_total"] += hold_bars
            by_symbol[symbol]["hold_bars_count"] += 1
            by_strategy[strategy_name]["hold_bars_total"] += hold_bars
            by_strategy[strategy_name]["hold_bars_count"] += 1
        bucket = str(row.get("holding_bucket") or _holding_bucket(hold_bars))
        holding_bars[bucket]["closes"] += 1
        holding_bars[bucket]["realized_pnl"] += float(pnl or 0.0)

    rows = []
    for symbol, stats in by_symbol.items():
        wins = int(stats["wins"])
        losses = int(stats["losses"])
        closed = wins + losses
        reversal_count = sum(count for reason, count in stats["close_reasons"].items() if _is_reversal_reason(reason))
        rows.append({
            "symbol": symbol,
            "opens": int(stats["opens"]),
            "closes": int(stats["closes"]),
            "realized_pnl": round(float(stats["realized_pnl"]), 6),
            "win_rate": (wins / closed) if closed else None,
            "signal_reversal_rate": (reversal_count / int(stats["closes"])) if int(stats["closes"]) else 0.0,
            "avg_hold_bars": (
                float(stats["hold_bars_total"]) / float(stats["hold_bars_count"])
                if int(stats["hold_bars_count"]) > 0 else None
            ),
            "close_reasons": dict(stats["close_reasons"]),
        })
    rows.sort(key=lambda row: row["realized_pnl"], reverse=True)

    strategy_rows = []
    for strategy_name, stats in by_strategy.items():
        wins = int(stats["wins"])
        losses = int(stats["losses"])
        closed = wins + losses
        reversal_count = sum(count for reason, count in stats["close_reasons"].items() if _is_reversal_reason(reason))
        strategy_rows.append({
            "strategy_name": strategy_name,
            "strategy_family": stats["family"] or "unknown",
            "opens": int(stats["opens"]),
            "closes": int(stats["closes"]),
            "realized_pnl": round(float(stats["realized_pnl"]), 6),
            "win_rate": (wins / closed) if closed else None,
            "signal_reversal_rate": (reversal_count / int(stats["closes"])) if int(stats["closes"]) else 0.0,
            "avg_hold_bars": (
                float(stats["hold_bars_total"]) / float(stats["hold_bars_count"])
                if int(stats["hold_bars_count"]) > 0 else None
            ),
            "close_reasons": dict(stats["close_reasons"]),
        })
    strategy_rows.sort(key=lambda row: row["realized_pnl"], reverse=True)

    return {
        "generated_at": datetime.now().isoformat(),
        "memory_dir": str(memory_root),
        "processed_report_count": len(state.get("processed_reports", [])),
        "open_event_count": len(opens),
        "close_event_count": len(closes),
        "break_even_armed_count": len(break_even_armed),
        "partial_take_profit_count": len(partials),
        "realized_pnl": round(sum(float(row.get("realized_pnl") or 0.0) for row in closes if row.get("realized_pnl") is not None), 6),
        "close_reasons": dict(close_reasons),
        "close_reason_pnl": {reason: round(value, 6) for reason, value in close_reason_pnl.items()},
        "symbol_close_reason_pnl": {
            symbol: {reason: round(value, 6) for reason, value in payload.items()}
            for symbol, payload in symbol_close_reason_pnl.items()
        },
        "holding_bars": {
            bucket: {
                "closes": int(payload["closes"]),
                "realized_pnl": round(float(payload["realized_pnl"]), 6),
            }
            for bucket, payload in holding_bars.items()
        },
        "symbols": rows,
        "strategies": strategy_rows,
        "open_lots": state.get("open_lots", {}),
    }


def build_trade_review(summary: Dict[str, Any]) -> Dict[str, Any]:
    symbols = list(summary.get("symbols", []) or [])
    strategies = list(summary.get("strategies", []) or [])
    close_reason_pnl = dict(summary.get("close_reason_pnl", {}) or {})
    symbol_close_reason_pnl = dict(summary.get("symbol_close_reason_pnl", {}) or {})

    negative_reasons = sorted(
        (
            {"close_reason": reason, "realized_pnl": float(value)}
            for reason, value in close_reason_pnl.items()
            if float(value) < 0
        ),
        key=lambda row: row["realized_pnl"],
    )
    top_loss_symbols = sorted(
        (
            {
                "symbol": row.get("symbol"),
                "realized_pnl": float(row.get("realized_pnl") or 0.0),
                "signal_reversal_rate": float(row.get("signal_reversal_rate") or 0.0),
                "avg_hold_bars": row.get("avg_hold_bars"),
                "close_reasons": row.get("close_reasons", {}),
            }
            for row in symbols
        ),
        key=lambda row: row["realized_pnl"],
    )[:10]

    symbol_reason_matrix: List[Dict[str, Any]] = []
    for row in top_loss_symbols:
        symbol = str(row.get("symbol") or "")
        reason_payload = symbol_close_reason_pnl.get(symbol, {}) or {}
        negative_symbol_reasons = sorted(
            (
                {"close_reason": reason, "realized_pnl": float(value)}
                for reason, value in reason_payload.items()
                if float(value) < 0
            ),
            key=lambda item: item["realized_pnl"],
        )
        symbol_reason_matrix.append({
            "symbol": symbol,
            "realized_pnl": row["realized_pnl"],
            "signal_reversal_rate": row["signal_reversal_rate"],
            "avg_hold_bars": row["avg_hold_bars"],
            "negative_close_reasons": negative_symbol_reasons,
        })

    strategy_losses = sorted(
        (
            {
                "strategy_name": row.get("strategy_name"),
                "strategy_family": row.get("strategy_family"),
                "realized_pnl": float(row.get("realized_pnl") or 0.0),
                "signal_reversal_rate": float(row.get("signal_reversal_rate") or 0.0),
                "avg_hold_bars": row.get("avg_hold_bars"),
            }
            for row in strategies
        ),
        key=lambda row: row["realized_pnl"],
    )

    review_flags = {
        "high_signal_reversal": [
            row["symbol"]
            for row in top_loss_symbols
            if row["signal_reversal_rate"] >= 0.30
        ],
        "deep_loss_symbols": [
            row["symbol"]
            for row in top_loss_symbols
            if row["realized_pnl"] <= -1.0
        ],
        "negative_exit_reasons": [row["close_reason"] for row in negative_reasons[:5]],
    }

    return {
        "generated_at": datetime.now().isoformat(),
        "memory_dir": summary.get("memory_dir"),
        "realized_pnl": summary.get("realized_pnl"),
        "close_event_count": summary.get("close_event_count"),
        "signal_reversal_rate": (
            (
                sum(int(row.get("close_reasons", {}).get("signal_reversal_or_none", 0)) +
                    int(row.get("close_reasons", {}).get("signal_reversal_confirmed", 0)) +
                    int(row.get("close_reasons", {}).get("signal_lost_after_min_hold", 0))
                    for row in symbols)
            ) / max(1, int(summary.get("close_event_count") or 0))
        ),
        "top_loss_symbols": top_loss_symbols,
        "top_negative_close_reasons": negative_reasons[:10],
        "symbol_close_reason_matrix": symbol_reason_matrix,
        "strategy_losses": strategy_losses[:10],
        "review_flags": review_flags,
    }


def export_trade_review(
    summary: Dict[str, Any],
    output_dir: str = DEFAULT_REVIEW_DIR,
) -> Dict[str, Any]:
    review = build_trade_review(summary)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"trade_review_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(review, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "review_path": str(path),
        "review": review,
    }


def backfill_trade_memory(
    reports_dir: str = "reports/multi_tf",
    memory_dir: str = DEFAULT_MEMORY_DIR,
) -> Dict[str, Any]:
    processed = 0
    skipped = 0
    last_result: Optional[Dict[str, Any]] = None
    for path in _iter_cycle_reports(reports_dir):
        result = ingest_cycle_report(str(path), memory_dir=memory_dir)
        last_result = result
        if result.get("status") == "skipped":
            skipped += 1
        else:
            processed += 1
    summary = summarize_trade_memory(memory_dir=memory_dir)
    return {
        "processed": processed,
        "skipped": skipped,
        "last_result": last_result,
        "summary": summary,
    }


def rebuild_trade_memory(
    reports_dir: str = "reports/multi_tf",
    memory_dir: str = DEFAULT_MEMORY_DIR,
) -> Dict[str, Any]:
    memory_root = Path(memory_dir)
    archive_dir = memory_root.parent / f"{memory_root.name}_archive_{datetime.now():%Y%m%d_%H%M%S}"
    if memory_root.exists():
        archive_dir.parent.mkdir(parents=True, exist_ok=True)
        memory_root.rename(archive_dir)
    result = backfill_trade_memory(reports_dir=reports_dir, memory_dir=memory_dir)
    result["archive_dir"] = str(archive_dir) if archive_dir.exists() else None
    return result


def prune_open_lots_to_state(
    memory_dir: str = DEFAULT_MEMORY_DIR,
    state_path: str = "reports/mainline_positions_demo.json",
) -> Dict[str, Any]:
    memory_root = Path(memory_dir)
    state = _load_state(memory_root / "memory_state.json")
    open_lots = _load_open_lots(state)
    positions = _load_position_state(Path(state_path))

    removed_symbols: List[str] = []
    trimmed_symbols: List[Dict[str, Any]] = []
    kept: Dict[str, Deque[OpenLot]] = {}

    for symbol, queue in open_lots.items():
        current = positions.get(symbol)
        if not current:
            removed_symbols.append(symbol)
            continue
        target_qty = _safe_float(current.get("quantity"))
        if target_qty <= 0:
            removed_symbols.append(symbol)
            continue
        running = 0.0
        kept_rows: List[OpenLot] = []
        for lot in reversed(list(queue)):
            if running >= target_qty - 1e-12:
                break
            if lot.quantity <= 0 or lot.entry_price <= 0:
                continue
            keep_qty = min(lot.quantity, target_qty - running)
            if keep_qty <= 0:
                continue
            if keep_qty != lot.quantity:
                lot = OpenLot(**{**asdict(lot), "quantity": keep_qty})
            kept_rows.append(lot)
            running += keep_qty
        kept_rows.reverse()
        if not kept_rows:
            removed_symbols.append(symbol)
            continue
        kept[symbol] = deque(kept_rows)
        original_qty = sum(item.quantity for item in queue)
        kept_qty = sum(item.quantity for item in kept_rows)
        if abs(original_qty - kept_qty) > 1e-9 or len(queue) != len(kept_rows):
            trimmed_symbols.append({
                "symbol": symbol,
                "before_quantity": original_qty,
                "after_quantity": kept_qty,
                "before_lots": len(queue),
                "after_lots": len(kept_rows),
            })

    state["open_lots"] = _dump_open_lots(kept)
    _save_state(memory_root / "memory_state.json", state)
    summary = summarize_trade_memory(memory_dir=memory_dir)
    (memory_root / "trade_memory_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "memory_dir": str(memory_root),
        "state_path": state_path,
        "removed_symbols": removed_symbols,
        "trimmed_symbols": trimmed_symbols,
        "summary_path": str(memory_root / "trade_memory_summary.json"),
    }


def ingest_cycle_report_and_prune(
    cycle_report_path: str,
    memory_dir: str = DEFAULT_MEMORY_DIR,
    state_path: str = "reports/mainline_positions_demo.json",
) -> Dict[str, Any]:
    ingest_result = ingest_cycle_report(
        cycle_report_path=cycle_report_path,
        memory_dir=memory_dir,
    )
    prune_result = prune_open_lots_to_state(
        memory_dir=memory_dir,
        state_path=state_path,
    )
    return {
        **ingest_result,
        "prune": prune_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Maintain persistent trade memory from multi-timeframe cycle reports")
    parser.add_argument("--cycle-report", default="", help="Single cycle report to ingest")
    parser.add_argument("--reports-dir", default="reports/multi_tf", help="Directory for backfill")
    parser.add_argument("--memory-dir", default=DEFAULT_MEMORY_DIR)
    parser.add_argument("--backfill", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--prune-to-state", action="store_true")
    parser.add_argument("--state-path", default="reports/mainline_positions_demo.json")
    args = parser.parse_args()

    if args.rebuild:
        result = rebuild_trade_memory(reports_dir=args.reports_dir, memory_dir=args.memory_dir)
    elif args.prune_to_state:
        result = prune_open_lots_to_state(memory_dir=args.memory_dir, state_path=args.state_path)
    elif args.backfill or not args.cycle_report:
        result = backfill_trade_memory(reports_dir=args.reports_dir, memory_dir=args.memory_dir)
    else:
        result = ingest_cycle_report(args.cycle_report, memory_dir=args.memory_dir)

    print("\nTRADE MEMORY")
    print("=" * 70)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("=" * 70)


if __name__ == "__main__":
    main()
