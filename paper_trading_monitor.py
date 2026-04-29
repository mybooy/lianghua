"""One-shot paper trading monitor for the OI strategy watchlist.

This module wires together the research pipeline:
1. Scan the current watchlist for fresh LONG/SHORT signals.
2. Track all recent scan reports against the latest local bars.
3. Assess whether any watchlist symbols need re-optimization.
4. Export a concise JSON and Markdown report.

It never places real orders. Treat it as the paper-trading control loop that
precedes live automation.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from signal_scanner import scan_watchlist
from signal_tracker import track_signal_scan
from strategy_health import assess_strategy_health, export_health_report


def _latest_file(pattern: str, directory: str = "reports") -> Optional[Path]:
    paths = sorted(Path(directory).glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True)
    return paths[0] if paths else None


def _recent_scan_reports(output_dir: str, limit: int) -> List[Path]:
    paths = sorted(Path(output_dir).glob("signal_scan_*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    return paths[:limit]


def _format_percent(value: Any) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return ""


def _write_markdown_report(payload: Dict[str, Any], output_path: Path) -> None:
    lines = [
        "# Paper Trading Monitor",
        "",
        f"- Generated at: {payload['generated_at']}",
        f"- CSV: `{payload['csv_path']}`",
        f"- Watchlist: `{payload['watchlist_path']}`",
        f"- New signals: {len(payload['scan'].get('signals', []))}",
        f"- Tracked scans: {len(payload.get('tracking_reports', []))}",
        f"- Re-optimize symbols: {', '.join(payload['health'].get('reoptimize_symbols', [])) or 'None'}",
        "",
        "## Fresh Signals",
        "",
    ]

    signals = payload["scan"].get("signals", [])
    if signals:
        lines.append("| Symbol | Signal | Close | Stop | Volume Ratio | OI Ratio |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for row in signals:
            lines.append(
                f"| {row.get('symbol', '')} | {row.get('signal', '')} | "
                f"{row.get('close', '')} | {row.get('stop_price', '')} | "
                f"{float(row.get('volume_ratio') or 0):.2f} | "
                f"{float(row.get('oi_ratio') or 0):.2f} |"
            )
    else:
        lines.append("No fresh LONG/SHORT signals.")

    lines.extend(["", "## Latest Tracking", ""])
    for report in payload.get("tracking_reports", []):
        lines.append(f"### `{report.get('scan_path', '')}`")
        rows = report.get("rows", [])
        if not rows:
            lines.append("No emitted signals in this scan.")
            lines.append("")
            continue
        lines.append("| Symbol | Signal | Status | MFE | MAE | 3 Bars | 6 Bars | Stop Bar |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in rows:
            lines.append(
                f"| {row.get('symbol', '')} | {row.get('signal', '')} | {row.get('status', '')} | "
                f"{_format_percent(row.get('max_favorable'))} | {_format_percent(row.get('max_adverse'))} | "
                f"{_format_percent(row.get('return_3b')) or row.get('status_3b', '')} | "
                f"{_format_percent(row.get('return_6b')) or row.get('status_6b', '')} | "
                f"{row.get('first_stop_bar', '')} |"
            )
        lines.append("")

    lines.extend(["", "## Health", ""])
    health_rows = payload["health"].get("rows", [])
    if health_rows:
        lines.append("| Symbol | Action | Reasons | Tracked Signals | Avg Recent Return |")
        lines.append("|---|---:|---|---:|---:|")
        for row in health_rows:
            lines.append(
                f"| {row.get('symbol', '')} | {row.get('action', '')} | {row.get('reasons', '')} | "
                f"{row.get('tracked_signals', '')} | {_format_percent(row.get('avg_recent_return'))} |"
            )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_monitor_once(
    csv_path: str,
    watchlist_path: Optional[str] = None,
    output_dir: str = "reports",
    track_recent_scans: int = 5,
) -> Dict[str, Any]:
    """Run one complete paper-trading monitor cycle."""
    watchlist = Path(watchlist_path) if watchlist_path else _latest_file("watchlist_*.json", output_dir)
    if watchlist is None:
        raise FileNotFoundError("No watchlist_*.json file found.")

    scan = scan_watchlist(
        csv_path=csv_path,
        watchlist_path=str(watchlist),
        output_dir=output_dir,
    )

    scan_reports = _recent_scan_reports(output_dir, track_recent_scans)
    tracking_reports = []
    for scan_report in reversed(scan_reports):
        tracking_reports.append(
            track_signal_scan(
                csv_path=csv_path,
                scan_path=str(scan_report),
                output_dir=output_dir,
            )
        )

    health = assess_strategy_health(watchlist_path=str(watchlist))
    health_paths = export_health_report(health, output_dir=output_dir)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {
        "generated_at": datetime.now().isoformat(),
        "csv_path": csv_path,
        "watchlist_path": str(watchlist),
        "scan": scan,
        "tracking_reports": tracking_reports,
        "health": health,
        "health_paths": health_paths,
    }

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / f"paper_monitor_{stamp}.json"
    markdown_path = output / f"paper_monitor_{stamp}.md"
    payload["monitor_json"] = str(json_path)
    payload["monitor_markdown"] = str(markdown_path)

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown_report(payload, markdown_path)
    return payload


def _download_oi_data(
    symbols: str,
    interval: str,
    days: int,
    output: str,
) -> Dict[str, Any]:
    """Run the Binance downloader before a monitor cycle."""
    command = [
        sys.executable,
        "binance_data_downloader.py",
        "--symbols",
        symbols,
        "--interval",
        interval,
        "--days",
        str(days),
        "--output",
        output,
    ]
    started_at = datetime.now().isoformat()
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    return {
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(),
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "command": command,
    }


def run_monitor_loop(
    csv_path: str,
    watchlist_path: Optional[str],
    output_dir: str,
    track_recent_scans: int,
    interval_seconds: int,
    cycles: int,
    download_symbols: Optional[str] = None,
    download_interval: str = "1h",
    download_days: int = 180,
) -> List[Dict[str, Any]]:
    """Run repeated paper monitor cycles with optional data refresh."""
    results = []
    cycle_index = 0
    while cycles <= 0 or cycle_index < cycles:
        cycle_index += 1
        print(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] Monitor cycle {cycle_index} starting...")

        download_result = None
        if download_symbols:
            download_result = _download_oi_data(
                symbols=download_symbols,
                interval=download_interval,
                days=download_days,
                output=csv_path,
            )
            print(f"Data refresh return code: {download_result['returncode']}")
            if download_result["returncode"] != 0:
                print(download_result.get("stderr", ""))

        result = run_monitor_once(
            csv_path=csv_path,
            watchlist_path=watchlist_path,
            output_dir=output_dir,
            track_recent_scans=track_recent_scans,
        )
        result["cycle_index"] = cycle_index
        result["download_result"] = download_result
        results.append(result)

        signals = len(result["scan"].get("signals", []))
        reoptimize = result["health"].get("reoptimize_symbols", [])
        print(
            f"Cycle {cycle_index} complete: signals={signals}, "
            f"reoptimize={', '.join(reoptimize) or 'None'}, "
            f"report={result['monitor_markdown']}"
        )

        if cycles > 0 and cycle_index >= cycles:
            break
        time.sleep(max(1, interval_seconds))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one paper-trading monitor cycle")
    parser.add_argument("--csv", default="data/binance_1h_oi_expanded.csv", help="CSV with latest OHLCV/OI bars")
    parser.add_argument("--watchlist", default=None, help="Watchlist JSON path. Defaults to latest reports/watchlist_*.json")
    parser.add_argument("--output-dir", default="reports", help="Directory for reports")
    parser.add_argument("--track-recent-scans", type=int, default=5, help="How many recent scan reports to re-track")
    parser.add_argument("--loop", action="store_true", help="Run repeated monitor cycles")
    parser.add_argument("--interval-seconds", type=int, default=3600, help="Seconds between loop cycles")
    parser.add_argument("--cycles", type=int, default=0, help="Number of cycles. 0 means run forever when --loop is set")
    parser.add_argument("--download-symbols", default=None, help="Optional Binance symbols to refresh before each cycle")
    parser.add_argument("--download-interval", default="1h", help="Downloader interval when --download-symbols is set")
    parser.add_argument("--download-days", type=int, default=180, help="Downloader days when --download-symbols is set")
    args = parser.parse_args()

    if args.loop:
        run_monitor_loop(
            csv_path=args.csv,
            watchlist_path=args.watchlist,
            output_dir=args.output_dir,
            track_recent_scans=args.track_recent_scans,
            interval_seconds=args.interval_seconds,
            cycles=args.cycles,
            download_symbols=args.download_symbols,
            download_interval=args.download_interval,
            download_days=args.download_days,
        )
        return

    result = run_monitor_once(
        csv_path=args.csv,
        watchlist_path=args.watchlist,
        output_dir=args.output_dir,
        track_recent_scans=args.track_recent_scans,
    )

    print("\nPAPER TRADING MONITOR")
    print("=" * 70)
    print(f"Watchlist:          {result['watchlist_path']}")
    print(f"New signals:        {len(result['scan'].get('signals', []))}")
    print(f"Tracked scans:      {len(result.get('tracking_reports', []))}")
    print(f"Re-optimize:        {', '.join(result['health'].get('reoptimize_symbols', [])) or 'None'}")
    print(f"JSON:               {result['monitor_json']}")
    print(f"Markdown:           {result['monitor_markdown']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
