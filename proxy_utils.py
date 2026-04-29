"""Helpers for conservative local proxy auto-detection."""

from __future__ import annotations

import os
import socket
from typing import Dict, List, Optional
from urllib.parse import urlparse


COMMON_LOCAL_HTTP_PROXIES = [
    "http://127.0.0.1:7890",
    "http://127.0.0.1:7897",
    "http://127.0.0.1:20171",
    "http://127.0.0.1:2022",
    "http://localhost:7890",
    "http://localhost:7897",
]


def _port_is_open(host: str, port: int, timeout: float = 0.6) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def detect_local_http_proxy(candidates: Optional[List[str]] = None) -> Optional[str]:
    items = candidates or COMMON_LOCAL_HTTP_PROXIES
    for candidate in items:
        parsed = urlparse(candidate)
        host = parsed.hostname
        port = parsed.port
        if not host or not port:
            continue
        if _port_is_open(host, port):
            return candidate
    return None


def ensure_local_proxy_env(enable_auto: bool = True) -> Dict[str, str]:
    """Ensure Python network libraries can inherit a usable proxy when possible.

    Priority:
    1. Respect existing explicit env proxy settings
    2. If auto mode enabled, detect common local HTTP proxy ports and export them
    3. Otherwise do nothing
    """
    snapshot = {
        key: os.getenv(key, "")
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy")
        if os.getenv(key)
    }
    if snapshot:
        return snapshot

    if not enable_auto:
        return {}

    candidate = detect_local_http_proxy()
    if not candidate:
        return {}

    os.environ.setdefault("HTTP_PROXY", candidate)
    os.environ.setdefault("HTTPS_PROXY", candidate)
    os.environ.setdefault("http_proxy", candidate)
    os.environ.setdefault("https_proxy", candidate)
    no_proxy = os.getenv("NO_PROXY") or os.getenv("no_proxy") or ""
    suffix = "127.0.0.1,localhost"
    if suffix not in no_proxy:
        merged = f"{no_proxy},{suffix}".strip(",")
        os.environ["NO_PROXY"] = merged
        os.environ["no_proxy"] = merged

    return {
        "HTTP_PROXY": os.getenv("HTTP_PROXY", ""),
        "HTTPS_PROXY": os.getenv("HTTPS_PROXY", ""),
        "http_proxy": os.getenv("http_proxy", ""),
        "https_proxy": os.getenv("https_proxy", ""),
        "NO_PROXY": os.getenv("NO_PROXY", ""),
        "source": "auto_local_proxy",
    }
