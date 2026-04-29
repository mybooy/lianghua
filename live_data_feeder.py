"""Live Data Feeder Module for Binance USDT Futures.

This module implements a robust data feed system that:
1. REST Cold Start: Fetches 250 hourly klines on startup
2. WebSocket Seamless Takeover: Connects to kline WebSocket after REST data loaded
3. Auto-Reconnect: Re-fetches REST snapshot on WS disconnect

Usage:
    feeder = LiveDataFeeder(symbol="BTC/USDT:USDT")
    await feeder.start()
    
    # Access current indicators
    print(feeder.current_ema)
    print(feeder.current_bbw)
    
    # Or iterate over klines
    async for kline in feeder.stream():
        print(kline)
"""

import asyncio
import json
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, Dict, List, Optional

import websockets

try:
    import aiohttp
    from aiohttp import resolver as aiohttp_resolver
except ImportError:
    aiohttp = None
    aiohttp_resolver = None

logger = logging.getLogger(__name__)


@dataclass
class Kline:
    """Represents a single kline/candlestick."""
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    closed: bool = True
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Kline":
        """Create Kline from Binance API response dict."""
        return cls(
            timestamp=int(data[0]),
            open=float(data[1]),
            high=float(data[2]),
            low=float(data[3]),
            close=float(data[4]),
            volume=float(data[5]),
            closed=data[9] == 1 if isinstance(data[9], int) else bool(data[9]),
        )
    
    @classmethod
    def from_ws_update(cls, update: Dict[str, Any]) -> "Kline":
        """Create Kline from WebSocket kline update."""
        k = update["k"]
        return cls(
            timestamp=int(k["t"]),
            open=float(k["o"]),
            high=float(k["h"]),
            low=float(k["l"]),
            close=float(k["c"]),
            volume=float(k["v"]),
            closed=k["x"],
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "timestamp": self.timestamp,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "closed": self.closed,
        }


@dataclass
class IndicatorState:
    """Container for current technical indicators."""
    ema_200: float = 0.0
    bbw: float = 0.0
    donchian_high: float = 0.0
    donchian_low: float = 0.0
    atr: float = 0.0
    volume_avg: float = 0.0
    
    def is_valid(self) -> bool:
        """Check if all indicators are computed."""
        return all([
            self.ema_200 > 0,
            self.bbw >= 0,
            self.donchian_high > 0,
            self.donchian_low > 0,
            self.atr >= 0,
            self.volume_avg >= 0,
        ])


class LiveDataFeeder:
    """Live market data feeder with REST/WebSocket dual-mode operation.
    
    This class manages the complete data pipeline:
    1. REST API: Initial snapshot of 250 klines
    2. WebSocket: Real-time updates after snapshot loaded
    3. Auto-reconnect: Seamless recovery from network failures
    """
    
    BASE_URL_REST = "https://fapi.binance.com"
    WS_URL = "wss://stream.binancefuture.com/ws/"
    
    MAX_KLINES = 250
    DONCHIAN_PERIOD = 20
    ATR_PERIOD = 14
    BBW_LOOKBACK = 100
    
    RECONNECT_DELAY_BASE = 1.0
    RECONNECT_DELAY_MAX = 30.0
    REQUEST_TIMEOUT = 10.0
    
    def __init__(
        self,
        symbol: str = "BTC/USDT:USDT",
        interval: str = "1h",
        log_level: int = logging.INFO,
    ) -> None:
        """Initialize the live data feeder.
        
        Args:
            symbol: Trading symbol in ccxt format (e.g., "BTC/USDT:USDT")
            interval: Kline interval (default: "1h")
            log_level: Logging level
        """
        self._symbol = symbol
        self._interval = interval
        self._symbol_ws = self._to_binance_symbol(symbol)
        
        self._klines: deque[Kline] = deque(maxlen=self.MAX_KLINES)
        self._indicators = IndicatorState()
        self._closed_klines: deque[Kline] = deque(maxlen=50)
        
        self._running = False
        self._ws_task: Optional[asyncio.Task] = None
        self._reconnect_attempts = 0
        
        self._last_update_time: Optional[int] = None
        self._ws_connection: Optional[websockets.WebSocketClientProtocol] = None
        self._session: Optional[aiohttp.ClientSession] = None
        
        logging.basicConfig(
            level=log_level,
            format="%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self._logger = logging.getLogger(self.__class__.__name__)

    @staticmethod
    def _to_binance_symbol(symbol: str) -> str:
        """Convert ccxt futures symbols such as BTC/USDT:USDT to BTCUSDT."""
        base_quote = symbol.split(":", 1)[0]
        return base_quote.replace("/", "").upper()
    
    @property
    def symbol(self) -> str:
        """Get trading symbol."""
        return self._symbol

    @property
    def symbols(self) -> List[str]:
        """Return symbols in the same shape expected by MacroTrendStrategy."""
        return [self._symbol]
    
    @property
    def current_klines(self) -> List[Kline]:
        """Get current klines as list (oldest to newest)."""
        return list(self._klines)
    
    @property
    def current_indicators(self) -> IndicatorState:
        """Get current technical indicators."""
        return self._indicators
    
    @property
    def current_ema(self) -> float:
        """Get current EMA 200 value."""
        return self._indicators.ema_200
    
    @property
    def current_bbw(self) -> float:
        """Get current Bollinger Band Width value."""
        return self._indicators.bbw
    
    @property
    def is_ready(self) -> bool:
        """Check if feeder has enough data for analysis."""
        return len(self._klines) >= self.MAX_KLINES and self._indicators.is_valid()
    
    async def _ensure_session(self) -> aiohttp.ClientSession:
        """Ensure aiohttp session exists."""
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.REQUEST_TIMEOUT)
            connector = None
            threaded_resolver = getattr(aiohttp_resolver, "ThreadedResolver", None)
            if threaded_resolver is not None:
                connector = aiohttp.TCPConnector(resolver=threaded_resolver())
            self._session = aiohttp.ClientSession(
                timeout=timeout,
                trust_env=True,
                connector=connector,
            )
        return self._session
    
    async def _fetch_rest_snapshot(self) -> List[Kline]:
        """Fetch initial kline snapshot from REST API.
        
        Returns:
            List of klines from Binance
            
        Raises:
            aiohttp.ClientError: On network errors
            asyncio.TimeoutError: On request timeout
        """
        self._logger.info(f"Fetching REST snapshot: {self.MAX_KLINES} klines")
        
        session = await self._ensure_session()
        url = f"{self.BASE_URL_REST}/fapi/v1/klines"
        params = {
            "symbol": self._symbol_ws,
            "interval": self._interval,
            "limit": self.MAX_KLINES,
        }
        
        async with session.get(url, params=params) as resp:
            resp.raise_for_status()
            data = await resp.json()
            
        klines = [Kline.from_dict(k) for k in data]
        self._logger.info(f"REST snapshot received: {len(klines)} klines")
        
        return klines
    
    def _calculate_indicators(self, klines: List[Kline]) -> IndicatorState:
        """Calculate technical indicators from klines.
        
        Args:
            klines: List of klines (oldest to newest)
            
        Returns:
            Calculated indicators
        """
        indicators = IndicatorState()
        
        if len(klines) < self.MAX_KLINES:
            return indicators
        
        closes = [k.close for k in klines]
        
        indicators.ema_200 = self._calc_ema(closes, 200)
        
        indicators.bbw = self._calc_bbw(closes[-self.BBW_LOOKBACK:])
        
        donchian_bars = klines[-self.DONCHIAN_PERIOD:]
        indicators.donchian_high = max(k.high for k in donchian_bars)
        indicators.donchian_low = min(k.low for k in donchian_bars)
        
        indicators.atr = self._calc_atr(klines, self.ATR_PERIOD)
        
        recent_volumes = [k.volume for k in klines[-self.DONCHIAN_PERIOD:]]
        indicators.volume_avg = sum(recent_volumes) / len(recent_volumes)
        
        return indicators
    
    def _calc_ema(self, closes: List[float], period: int) -> float:
        """Calculate Exponential Moving Average.
        
        Args:
            closes: List of closing prices
            period: EMA period
            
        Returns:
            EMA value
        """
        if len(closes) < period:
            return 0.0
        
        multiplier = 2.0 / (period + 1)
        ema = sum(closes[:period]) / period
        
        for price in closes[period:]:
            ema = (price - ema) * multiplier + ema
        
        return ema
    
    def _calc_bbw(self, closes: List[float]) -> float:
        """Calculate Bollinger Band Width.
        
        BBW = (Upper - Lower) / Middle
        
        Args:
            closes: List of closing prices
            
        Returns:
            BBW as percentage
        """
        if len(closes) < 20:
            return 0.0
        
        period = 20
        mid_band = sum(closes[-period:]) / period
        
        variance = sum((x - mid_band) ** 2 for x in closes[-period:]) / (period - 1)
        std_dev = variance ** 0.5
        
        upper_band = mid_band + 2 * std_dev
        lower_band = mid_band - 2 * std_dev
        
        if mid_band == 0:
            return 0.0
        
        return (upper_band - lower_band) / mid_band
    
    def _calc_atr(self, klines: List[Kline], period: int) -> float:
        """Calculate Average True Range.
        
        Args:
            klines: List of klines
            period: ATR period
            
        Returns:
            ATR value
        """
        if len(klines) < period + 1:
            return 0.0
        
        true_ranges = []
        for i in range(1, len(klines)):
            high = klines[i].high
            low = klines[i].low
            prev_close = klines[i - 1].close
            
            tr = max(
                high - low,
                abs(high - prev_close),
                abs(low - prev_close)
            )
            true_ranges.append(tr)
        
        if len(true_ranges) < period:
            return 0.0
        
        return sum(true_ranges[-period:]) / period
    
    def _update_kline(self, new_kline: Kline) -> None:
        """Update internal kline storage with new data.
        
        Args:
            new_kline: New kline from WebSocket
        """
        if not new_kline.closed:
            if len(self._klines) > 0:
                self._klines[-1] = new_kline
            return
        
        if len(self._klines) > 0 and self._klines[-1].timestamp == new_kline.timestamp:
            self._klines[-1] = new_kline
        else:
            self._klines.append(new_kline)
            self._closed_klines.append(new_kline)
        
        self._last_update_time = new_kline.timestamp
    
    async def _handle_ws_message(self, msg: Dict[str, Any]) -> None:
        """Handle incoming WebSocket message.
        
        Args:
            msg: Parsed WebSocket message
        """
        if msg.get("e") != "kline":
            return
        
        kline = Kline.from_ws_update(msg)
        
        if kline.closed:
            self._logger.debug(
                f"Closed kline: O={kline.open:.2f} H={kline.high:.2f} "
                f"L={kline.low:.2f} C={kline.close:.2f}"
            )
        
        self._update_kline(kline)
        
        if kline.closed and len(self._klines) >= self.MAX_KLINES:
            self._indicators = self._calculate_indicators(list(self._klines))
    
    async def _ws_connect(self) -> websockets.WebSocketClientProtocol:
        """Establish WebSocket connection.
        
        Returns:
            WebSocket connection
            
        Raises:
            websockets.exceptions.WebSocketException: On connection failure
        """
        stream_path = f"{self._symbol_ws.lower()}@kline_{self._interval}"
        ws_url = f"{self.WS_URL}/{stream_path}"
        
        self._logger.info(f"Connecting to WebSocket: {ws_url}")
        
        self._ws_connection = await websockets.connect(
            ws_url,
            ping_interval=20,
            ping_timeout=10,
            close_timeout=5,
        )
        
        self._logger.info("WebSocket connected")
        self._reconnect_attempts = 0
        
        return self._ws_connection
    
    async def _ws_listen(self) -> None:
        """Main WebSocket listening loop with auto-reconnect."""
        while self._running:
            try:
                ws = await self._ws_connect()
                
                async for raw_msg in ws:
                    if not self._running:
                        break
                    
                    try:
                        msg = json.loads(raw_msg)
                        await self._handle_ws_message(msg)
                    except json.JSONDecodeError:
                        self._logger.warning(f"Invalid JSON: {raw_msg[:100]}")
                    except Exception as e:
                        self._logger.error(f"Message handling error: {e}")
                        
            except websockets.exceptions.ConnectionClosed as e:
                self._logger.warning(f"WebSocket disconnected: {e.code} {e.reason}")
            except Exception as e:
                self._logger.error(f"WebSocket error: {e}")
            
            if not self._running:
                break
            
            await self._reconnect_delay()
            
            self._logger.info("Reconnecting after disconnect...")
            
            await self._warm_restart()
    
    async def _warm_restart(self) -> None:
        """Perform REST warm restart on reconnection.
        
        This fetches a fresh REST snapshot to ensure no data gaps
        after a WebSocket disconnection.
        """
        self._logger.info("Performing REST warm restart...")
        
        try:
            klines = await self._fetch_rest_snapshot()
            
            self._klines.clear()
            for kline in klines:
                self._klines.append(kline)
            
            self._indicators = self._calculate_indicators(list(self._klines))
            
            self._logger.info(
                f"Warm restart complete: {len(self._klines)} klines loaded, "
                f"EMA={self._indicators.ema_200:.2f}, "
                f"BBW={self._indicators.bbw:.6f}"
            )
            
        except Exception as e:
            self._logger.error(f"Warm restart failed: {e}")
            raise
    
    async def _reconnect_delay(self) -> None:
        """Calculate and sleep for reconnect delay with exponential backoff."""
        delay = min(
            self.RECONNECT_DELAY_BASE * (2 ** self._reconnect_attempts),
            self.RECONNECT_DELAY_MAX,
        )
        self._reconnect_attempts += 1
        
        self._logger.info(f"Reconnecting in {delay:.1f}s (attempt {self._reconnect_attempts})")
        await asyncio.sleep(delay)
    
    async def start(self) -> None:
        """Start the data feeder.
        
        This method:
        1. Fetches initial REST snapshot
        2. Calculates indicators
        3. Starts WebSocket connection for live updates
        """
        self._logger.info(f"Starting LiveDataFeeder for {self._symbol}")
        self._running = True
        
        await self._warm_restart()
        
        self._ws_task = asyncio.create_task(self._ws_listen())
        
        while not self.is_ready and self._running:
            await asyncio.sleep(0.1)
        
        self._logger.info(
            f"LiveDataFeeder ready: {len(self._klines)} klines, "
            f"EMA={self._indicators.ema_200:.2f}"
        )
    
    async def stop(self) -> None:
        """Stop the data feeder gracefully."""
        self._logger.info("Stopping LiveDataFeeder...")
        self._running = False
        
        if self._ws_task:
            self._ws_task.cancel()
            try:
                await self._ws_task
            except asyncio.CancelledError:
                pass
        
        if self._ws_connection:
            await self._ws_connection.close()
        
        if self._session:
            await self._session.close()
        
        self._logger.info("LiveDataFeeder stopped")
    
    async def stream(self) -> AsyncGenerator[Kline, None]:
        """Stream closed klines as they arrive.
        
        Yields:
            Closed klines from WebSocket feed
            
        Example:
            async for kline in feeder.stream():
                print(f"Closed: {kline.close}")
        """
        while self._running:
            if len(self._closed_klines) > 0:
                yield self._closed_klines.popleft()
            else:
                await asyncio.sleep(0.01)
    
    def get_latest_bars(self, symbol_or_n: Any, n: Optional[int] = None) -> List[Any]:
        """Get the latest N klines (for strategy consumption).
        
        Args:
            symbol_or_n: Either the symbol or number of klines to retrieve.
            n: Number of klines when the first argument is a symbol.
            
        Returns:
            List of latest N klines (oldest to newest)
        """
        if n is None:
            count = int(symbol_or_n)
            return list(self._klines)[-count:]

        if symbol_or_n != self._symbol:
            return []

        return [k.to_dict() for k in list(self._klines)[-n:]]
    
    def __repr__(self) -> str:
        """String representation."""
        status = "READY" if self.is_ready else "LOADING"
        return (
            f"LiveDataFeeder(symbol={self._symbol}, "
            f"status={status}, "
            f"klines={len(self._klines)}, "
            f"EMA={self._indicators.ema_200:.2f}, "
            f"BBW={self._indicators.bbw:.6f})"
        )


async def demo() -> None:
    """Demo function showing basic usage."""
    feeder = LiveDataFeeder(symbol="BTC/USDT:USDT")
    
    try:
        await feeder.start()
        
        for _ in range(5):
            await asyncio.sleep(5)
            print(f"\n{feeder}")
            print(f"  Donchian: H={feeder.current_indicators.donchian_high:.2f} "
                  f"L={feeder.current_indicators.donchian_low:.2f}")
            print(f"  ATR: {feeder.current_indicators.atr:.2f}")
            print(f"  Vol Avg: {feeder.current_indicators.volume_avg:.2f}")
            
    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        await feeder.stop()


if __name__ == "__main__":
    asyncio.run(demo())
