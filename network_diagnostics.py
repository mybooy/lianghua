"""Network diagnostics for Binance demo trading connectivity.

This module focuses on read-only checks so we can distinguish:
1. Public endpoint reachability
2. Private endpoint reachability
3. Proxy/environment inheritance differences
4. Cached market availability for the local broker
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

import ccxt
import requests
from dotenv import load_dotenv
from proxy_utils import detect_local_http_proxy, ensure_local_proxy_env


PUBLIC_ENDPOINTS = [
    "https://demo-fapi.binance.com/fapi/v1/exchangeInfo",
    "https://demo-fapi.binance.com/fapi/v1/time",
]

PRIVATE_ENDPOINTS = [
    "/fapi/v2/balance",
    "/fapi/v1/leverageBracket",
]


def _configure_windows_socket_defaults() -> None:
    # The diagnostics use sync requests/ccxt, but we still prefer IPv4 first on Windows.
    if os.name != "nt":
        return
    try:
        socket.setdefaulttimeout(20.0)
    except Exception:
        return


def _load_demo_credentials() -> Dict[str, Any]:
    load_dotenv(".env")
    api_key = (
        os.getenv("BINANCE_DEMO_API_KEY")
        or os.getenv("DEMO_API_KEY")
        or os.getenv("TESTNET_API_KEY")
    )
    api_secret = (
        os.getenv("BINANCE_DEMO_API_SECRET")
        or os.getenv("DEMO_API_SECRET")
        or os.getenv("TESTNET_API_SECRET")
    )
    return {
        "api_key": api_key,
        "api_secret": api_secret,
        "api_key_present": bool(api_key),
        "api_secret_present": bool(api_secret),
        "source_hint": (
            "BINANCE_DEMO_API_*"
            if os.getenv("BINANCE_DEMO_API_KEY") and os.getenv("BINANCE_DEMO_API_SECRET")
            else "TESTNET_API_* fallback"
        ),
    }


def _proxy_snapshot() -> Dict[str, str]:
    keys = [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "NO_PROXY",
        "no_proxy",
    ]
    return {key: os.getenv(key, "") for key in keys if os.getenv(key)}


def _mask_secret(value: Optional[str]) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}***{value[-4:]}"


def _check_http(url: str, trust_env: bool, timeout: float = 20.0) -> Dict[str, Any]:
    started = time.perf_counter()
    session = requests.Session()
    session.trust_env = trust_env
    try:
        response = session.get(url, timeout=timeout)
        elapsed = time.perf_counter() - started
        return {
            "url": url,
            "trust_env": trust_env,
            "ok": 200 <= response.status_code < 300,
            "status_code": response.status_code,
            "elapsed_ms": round(elapsed * 1000, 2),
            "body_preview": response.text[:160],
        }
    except Exception as exc:
        elapsed = time.perf_counter() - started
        return {
            "url": url,
            "trust_env": trust_env,
            "ok": False,
            "status_code": None,
            "elapsed_ms": round(elapsed * 1000, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        session.close()


def _signed_demo_request(
    path: str,
    api_key: str,
    api_secret: str,
    trust_env: bool,
    timeout: float = 20.0,
) -> Dict[str, Any]:
    started = time.perf_counter()
    params = {
        "timestamp": int(time.time() * 1000),
        "recvWindow": 10000,
    }
    query = urlencode(params)
    signature = hmac.new(api_secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256).hexdigest()
    url = f"https://demo-fapi.binance.com{path}?{query}&signature={signature}"
    session = requests.Session()
    session.trust_env = trust_env
    headers = {"X-MBX-APIKEY": api_key}
    try:
        response = session.get(url, headers=headers, timeout=timeout)
        elapsed = time.perf_counter() - started
        return {
            "path": path,
            "trust_env": trust_env,
            "ok": 200 <= response.status_code < 300,
            "status_code": response.status_code,
            "elapsed_ms": round(elapsed * 1000, 2),
            "body_preview": response.text[:160],
        }
    except Exception as exc:
        elapsed = time.perf_counter() - started
        return {
            "path": path,
            "trust_env": trust_env,
            "ok": False,
            "status_code": None,
            "elapsed_ms": round(elapsed * 1000, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        session.close()


def _ccxt_demo_market_check(trust_env: bool) -> Dict[str, Any]:
    started = time.perf_counter()
    exchange = ccxt.binance({
        "enableRateLimit": True,
        "timeout": 30000,
        "trust_env": trust_env,
        "requests_trust_env": trust_env,
        "aiohttp_trust_env": trust_env,
        "options": {
            "defaultType": "future",
            "fetchMarkets": ["linear"],
            "adjustForTimeDifference": True,
        },
    })
    exchange.enable_demo_trading(True)
    try:
        markets = exchange.load_markets()
        elapsed = time.perf_counter() - started
        return {
            "trust_env": trust_env,
            "ok": True,
            "market_count": len(markets),
            "elapsed_ms": round(elapsed * 1000, 2),
        }
    except Exception as exc:
        elapsed = time.perf_counter() - started
        return {
            "trust_env": trust_env,
            "ok": False,
            "market_count": 0,
            "elapsed_ms": round(elapsed * 1000, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }


def _market_cache_status(environment: str = "demo") -> Dict[str, Any]:
    path = Path("reports") / "cache" / f"binance_{environment}_markets.json"
    if not path.exists():
        return {"path": str(path), "exists": False}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        generated_at = str(payload.get("generated_at") or "")
        markets = payload.get("markets") or {}
        age_seconds = None
        ts = float(payload.get("generated_at_ts") or 0.0)
        if ts > 0:
            age_seconds = round(datetime.now(timezone.utc).timestamp() - ts, 2)
        return {
            "path": str(path),
            "exists": True,
            "generated_at": generated_at,
            "market_count": len(markets),
            "age_seconds": age_seconds,
        }
    except Exception as exc:
        return {
            "path": str(path),
            "exists": True,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_network_diagnostics(
    output_dir: str = "reports/network",
    include_private: bool = True,
) -> Dict[str, Any]:
    _configure_windows_socket_defaults()
    auto_proxy_snapshot = ensure_local_proxy_env(enable_auto=True)
    credentials = _load_demo_credentials()

    public_results: List[Dict[str, Any]] = []
    for url in PUBLIC_ENDPOINTS:
        public_results.append(_check_http(url, trust_env=False))
        public_results.append(_check_http(url, trust_env=True))

    ccxt_results = [
        _ccxt_demo_market_check(trust_env=False),
        _ccxt_demo_market_check(trust_env=True),
    ]

    private_results: List[Dict[str, Any]] = []
    if include_private and credentials["api_key_present"] and credentials["api_secret_present"]:
        for path in PRIVATE_ENDPOINTS:
            private_results.append(
                _signed_demo_request(
                    path=path,
                    api_key=str(credentials["api_key"]),
                    api_secret=str(credentials["api_secret"]),
                    trust_env=False,
                )
            )
            private_results.append(
                _signed_demo_request(
                    path=path,
                    api_key=str(credentials["api_key"]),
                    api_secret=str(credentials["api_secret"]),
                    trust_env=True,
                )
            )

    summary = {
        "public_ok_without_proxy": sum(1 for row in public_results if row["trust_env"] is False and row.get("ok")),
        "public_ok_with_proxy": sum(1 for row in public_results if row["trust_env"] is True and row.get("ok")),
        "private_ok_without_proxy": sum(1 for row in private_results if row["trust_env"] is False and row.get("ok")),
        "private_ok_with_proxy": sum(1 for row in private_results if row["trust_env"] is True and row.get("ok")),
        "ccxt_ok_without_proxy": any(row.get("ok") for row in ccxt_results if row["trust_env"] is False),
        "ccxt_ok_with_proxy": any(row.get("ok") for row in ccxt_results if row["trust_env"] is True),
    }

    diagnosis: List[str] = []
    if summary["public_ok_with_proxy"] > summary["public_ok_without_proxy"]:
        diagnosis.append("Public demo endpoints look healthier when Python inherits system proxy settings.")
    if summary["private_ok_with_proxy"] > summary["private_ok_without_proxy"]:
        diagnosis.append("Private demo endpoints also look healthier with proxy inheritance enabled.")
    if summary["ccxt_ok_with_proxy"] and not summary["ccxt_ok_without_proxy"]:
        diagnosis.append("ccxt demo market loading depends on trust_env in this environment.")
    if not private_results:
        diagnosis.append("Private endpoint diagnostics were skipped because no demo credentials were found.")
    if not diagnosis:
        diagnosis.append("No strong proxy bias was detected from this run; instability may still be endpoint-side or intermittent.")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output / f"network_diagnostics_{stamp}.json"

    report = {
        "generated_at": datetime.now().isoformat(),
        "credentials": {
            "api_key_present": credentials["api_key_present"],
            "api_secret_present": credentials["api_secret_present"],
            "source_hint": credentials["source_hint"],
            "api_key_masked": _mask_secret(credentials["api_key"]),
            "api_secret_masked": _mask_secret(credentials["api_secret"]),
        },
        "auto_detected_local_proxy": detect_local_http_proxy(),
        "effective_proxy_env": auto_proxy_snapshot,
        "proxy_env": _proxy_snapshot(),
        "market_cache": _market_cache_status("demo"),
        "public_checks": public_results,
        "private_checks": private_results,
        "ccxt_demo_checks": ccxt_results,
        "summary": summary,
        "diagnosis": diagnosis,
    }
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(json_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose Binance demo network/proxy connectivity")
    parser.add_argument("--output-dir", default="reports/network")
    parser.add_argument("--skip-private", action="store_true", help="Skip signed private endpoint checks")
    args = parser.parse_args()

    report = run_network_diagnostics(
        output_dir=args.output_dir,
        include_private=not args.skip_private,
    )
    print("\nNETWORK DIAGNOSTICS")
    print("=" * 70)
    print(f"Report: {report['report_path']}")
    print(f"Proxy env vars: {len(report['proxy_env'])}")
    print(f"Market cache: {report['market_cache'].get('path', '')} exists={report['market_cache'].get('exists')}")
    print("Diagnosis:")
    for item in report["diagnosis"]:
        print(f"- {item}")
    print("=" * 70)


if __name__ == "__main__":
    main()
