"""Dynamic Binance USDT-M perpetual universe selection."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.request import Request, urlopen

from binance_data_downloader import BASE_URL, display_symbol
from proxy_utils import ensure_local_proxy_env


def _request_json(path: str, timeout: float = 20.0) -> Any:
    ensure_local_proxy_env()
    request = Request(f"{BASE_URL}{path}", headers={"User-Agent": "quant-crypto-strategy-lab/1.0"})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_top_usdt_perpetuals(
    limit: Optional[int] = 50,
    sort_by: str = "quoteVolume",
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Fetch the current top Binance USDT-M perpetual contracts by 24h liquidity."""
    exchange_info = _request_json("/fapi/v1/exchangeInfo")
    tickers = _request_json("/fapi/v1/ticker/24hr")
    now = datetime.now(timezone.utc)

    tradable_symbols: Dict[str, Dict[str, Any]] = {}
    for item in exchange_info.get("symbols", []):
        if item.get("quoteAsset") != "USDT":
            continue
        if item.get("contractType") != "PERPETUAL":
            continue
        if item.get("status") != "TRADING":
            continue
        tradable_symbols[str(item["symbol"])] = item

    rows: List[Dict[str, Any]] = []
    for item in tickers:
        symbol = str(item.get("symbol") or "")
        if symbol not in tradable_symbols:
            continue
        exchange_row = tradable_symbols[symbol]
        try:
            quote_volume = float(item.get("quoteVolume", 0.0))
            volume = float(item.get("volume", 0.0))
            trade_count = int(item.get("count", 0))
            last_price = float(item.get("lastPrice", 0.0))
            price_change_percent = float(item.get("priceChangePercent", 0.0))
            onboard_ms = int(exchange_row.get("onboardDate") or 0)
        except (TypeError, ValueError):
            continue
        onboard_at = None
        listing_days = None
        if onboard_ms > 0:
            onboard_at = datetime.fromtimestamp(onboard_ms / 1000, tz=timezone.utc)
            listing_days = max(0.0, (now - onboard_at).total_seconds() / 86400.0)
        rows.append({
            "rank_metric": quote_volume if sort_by == "quoteVolume" else volume,
            "symbol": symbol,
            "display_symbol": display_symbol(symbol),
            "quote_volume": quote_volume,
            "base_volume": volume,
            "trade_count": trade_count,
            "last_price": last_price,
            "price_change_percent": price_change_percent,
            "onboard_date": onboard_at.isoformat() if onboard_at else None,
            "onboard_timestamp": onboard_ms or None,
            "listing_days": listing_days,
        })

    rows.sort(key=lambda row: float(row["rank_metric"]), reverse=True)
    top_rows = rows if limit is None else rows[:limit]
    for idx, row in enumerate(top_rows, start=1):
        row["rank"] = idx

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "limit": limit,
        "sort_by": sort_by,
        "symbols": [row["symbol"] for row in top_rows],
        "display_symbols": [row["display_symbol"] for row in top_rows],
        "rows": top_rows,
    }

    if output_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = "all" if limit is None else f"top{limit}"
        output_path = str(Path("reports") / f"binance_{suffix}_usdt_perpetuals_{stamp}.json")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    result["output_path"] = str(output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch the current Binance USDT-M perpetual top-liquidity universe")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--sort-by", choices=["quoteVolume", "volume"], default="quoteVolume")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    result = fetch_top_usdt_perpetuals(limit=args.limit, sort_by=args.sort_by, output_path=args.output)
    print("\nBINANCE UNIVERSE")
    print("=" * 70)
    print(f"Report: {result['output_path']}")
    for row in result["rows"][: min(10, len(result["rows"]))]:
        print(
            f"{row['rank']:02d}. {row['symbol']:<16} "
            f"quoteVolume={row['quote_volume']:.2f} "
            f"trades={row['trade_count']}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
