"""Build a research universe from global market-cap leaders intersected with Binance USDT-M."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from binance_universe import fetch_top_usdt_perpetuals
from proxy_utils import ensure_local_proxy_env


COINGECKO_BASE_URL = "https://api.coingecko.com/api/v3"


def _request_json(url: str, timeout: float = 20.0) -> Any:
    ensure_local_proxy_env()
    request = Request(url, headers={"User-Agent": "quant-crypto-strategy-lab/1.0"})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_market_cap_top_coins(
    limit: int = 50,
    vs_currency: str = "usd",
) -> List[Dict[str, Any]]:
    query = urlencode(
        {
            "vs_currency": vs_currency,
            "order": "market_cap_desc",
            "per_page": limit,
            "page": 1,
            "sparkline": "false",
            "price_change_percentage": "24h",
        }
    )
    url = f"{COINGECKO_BASE_URL}/coins/markets?{query}"
    rows = _request_json(url)
    results: List[Dict[str, Any]] = []
    for row in rows:
        symbol = str(row.get("symbol") or "").upper()
        if not symbol:
            continue
        results.append(
            {
                "market_cap_rank": row.get("market_cap_rank"),
                "coingecko_id": row.get("id"),
                "name": row.get("name"),
                "base_symbol": symbol,
                "market_cap": row.get("market_cap"),
                "fully_diluted_valuation": row.get("fully_diluted_valuation"),
                "total_volume": row.get("total_volume"),
                "current_price": row.get("current_price"),
                "price_change_percentage_24h": row.get("price_change_percentage_24h"),
            }
        )
    return results


def build_market_cap_intersection_universe(
    limit: int = 50,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    market_cap_rows = fetch_market_cap_top_coins(limit=limit)
    binance_rows = fetch_top_usdt_perpetuals(limit=None, sort_by="quoteVolume")
    binance_by_base = {
        str(row.get("symbol", ""))[:-4]: row
        for row in binance_rows.get("rows", [])
        if str(row.get("symbol", "")).endswith("USDT")
    }

    selected: List[Dict[str, Any]] = []
    missing_on_binance: List[Dict[str, Any]] = []
    for row in market_cap_rows:
        base_symbol = str(row.get("base_symbol", "")).upper()
        binance_row = binance_by_base.get(base_symbol)
        if not binance_row:
            missing_on_binance.append(dict(row))
            continue
        merged = dict(binance_row)
        merged.update(
            {
                "market_cap_rank": row.get("market_cap_rank"),
                "coingecko_id": row.get("coingecko_id"),
                "asset_name": row.get("name"),
                "base_symbol": base_symbol,
                "market_cap": row.get("market_cap"),
                "fully_diluted_valuation": row.get("fully_diluted_valuation"),
                "coingecko_total_volume": row.get("total_volume"),
                "coingecko_current_price": row.get("current_price"),
                "coingecko_price_change_percentage_24h": row.get("price_change_percentage_24h"),
            }
        )
        selected.append(merged)

    selected.sort(
        key=lambda item: (
            int(item.get("market_cap_rank") or 10**9),
            -float(item.get("quote_volume") or 0.0),
        )
    )
    for idx, row in enumerate(selected, start=1):
        row["intersection_rank"] = idx

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "market_cap_provider": "CoinGecko",
            "market_cap_limit": limit,
            "binance_market": "USDT-M perpetual",
        },
        "symbols": [row["symbol"] for row in selected],
        "display_symbols": [row["display_symbol"] for row in selected],
        "rows": selected,
        "missing_on_binance": missing_on_binance,
        "intersection_count": len(selected),
    }

    if output_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = str(Path("reports") / f"binance_market_cap_top{limit}_intersection_{stamp}.json")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    result["output_path"] = str(output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Binance USDT-M universe from global market-cap top coins")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    result = build_market_cap_intersection_universe(limit=args.limit, output_path=args.output)
    print("\nMARKET-CAP INTERSECTION UNIVERSE")
    print("=" * 70)
    print(f"Report:      {result['output_path']}")
    print(f"Intersection:{result['intersection_count']}")
    print(f"Missing:     {len(result['missing_on_binance'])}")
    for row in result["rows"][: min(10, len(result["rows"]))]:
        print(
            f"{row['intersection_rank']:02d}. {row['symbol']:<16} "
            f"mcap_rank={row.get('market_cap_rank')} "
            f"quoteVolume={float(row.get('quote_volume', 0.0)):.2f}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
