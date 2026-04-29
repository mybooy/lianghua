"""Live Broker Module for Binance USDT Futures.

This module provides async order execution capabilities:
1. Market/Limit orders with full error handling
2. Emergency position close with order splitting
3. Rate limit backoff and retry logic
4. Position tracking

Usage:
    broker = LiveBroker(api_key, api_secret, environment="demo")
    await broker.initialize()
    
    # Place order
    order = await broker.place_order("BTC/USDT:USDT", "limit", "buy", 0.01, 95000)
    
    # Emergency close
    await broker.emergency_close_position("BTC/USDT:USDT", 0.1)
    
    # Get position
    pos = await broker.get_current_position("BTC/USDT:USDT")
"""

import asyncio
import json
import logging
import random
import socket
import time
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp
import ccxt as ccxt_sync
import ccxt.async_support as ccxt
from proxy_utils import ensure_local_proxy_env

logger = logging.getLogger(__name__)


class OrderSide(Enum):
    """Order side enumeration."""
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    """Order type enumeration."""
    MARKET = "market"
    LIMIT = "limit"


@dataclass
class OrderResult:
    """Result of an order operation."""
    order_id: Optional[str]
    symbol: str
    side: str
    order_type: str
    quantity: float
    price: Optional[float] = None
    filled_quantity: float = 0.0
    average_price: float = 0.0
    status: str = "pending"
    error: Optional[str] = None
    timestamp: Optional[int] = None
    
    @property
    def is_success(self) -> bool:
        """Check if order succeeded."""
        return self.order_id is not None and self.error is None
    
    @property
    def is_filled(self) -> bool:
        """Check if order is fully filled."""
        return self.status in ("filled", "closed") and self.filled_quantity >= self.quantity


@dataclass
class PositionInfo:
    """Position information."""
    symbol: str
    side: str
    size: float
    entry_price: float
    unrealized_pnl: float
    leverage: int
    margin: float
    liquidation_price: Optional[float] = None
    margin_ratio: Optional[float] = None
    
    @property
    def is_long(self) -> bool:
        """Check if position is long."""
        return self.side.lower() == "long"
    
    @property
    def is_short(self) -> bool:
        """Check if position is short."""
        return self.side.lower() == "short"
    
    @property
    def has_position(self) -> bool:
        """Check if position exists."""
        return abs(self.size) > 0


class LiveBroker:
    """Async broker for Binance USDT Futures.
    
    Features:
    - Market/Limit order placement with retry logic
    - Emergency position close with order splitting
    - Rate limit handling with exponential backoff
    - Position tracking
    """
    
    TESTNET_API = "https://testnet.binancefuture.com"
    TESTNET_WS = "wss://stream.binancefuture.com/ws"
    
    DEFAULT_RETRY_DELAY = 1.0
    MAX_RETRY_DELAY = 30.0
    RATE_LIMIT_RETRY_DELAY = 5.0
    MAX_RETRIES = 5
    MARKET_CACHE_TTL_SECONDS = 24 * 60 * 60
    
    EMERGENCY_SLICE_COUNT = 5
    EMERGENCY_MIN_DELAY = 0.1
    EMERGENCY_MAX_DELAY = 0.3
    MIN_AMOUNT_EPSILON = Decimal("0.001")
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        testnet: bool = True,
        environment: Optional[str] = None,
        leverage: int = 5,
        margin_mode: str = "isolated",
        log_level: int = logging.INFO,
    ) -> None:
        """Initialize the live broker.
        
        Args:
            api_key: Binance API key (None for read-only operations)
            api_secret: Binance API secret (None for read-only operations)
            testnet: Legacy compatibility flag. True maps to legacy_testnet unless environment is set.
            environment: One of live, demo, legacy_testnet
            leverage: Default leverage to use
            margin_mode: Default margin mode to use (isolated or cross)
            log_level: Logging level
        """
        self._api_key = api_key
        self._api_secret = api_secret
        self._environment = environment or ("legacy_testnet" if testnet else "live")
        self._leverage = leverage
        self._margin_mode = str(margin_mode or "isolated").strip().lower()
        if self._margin_mode not in {"isolated", "cross"}:
            raise ValueError(f"Unsupported margin mode: {margin_mode}")
        
        self._exchange: Optional[ccxt.binance] = None
        self._external_session: Optional[aiohttp.ClientSession] = None
        self._position_cache: Dict[str, PositionInfo] = {}
        self._last_update: Dict[str, float] = {}
        self._configured_symbols: set[str] = set()
        
        logging.basicConfig(
            level=log_level,
            format="%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self._logger = logging.getLogger(self.__class__.__name__)

    def _exchange_config(self) -> Dict[str, Any]:
        ensure_local_proxy_env(enable_auto=True)
        return {
            "apiKey": self._api_key,
            "secret": self._api_secret,
            "enableRateLimit": True,
            "timeout": 30000,
            "trust_env": True,
            "requests_trust_env": True,
            "aiohttp_trust_env": True,
            "options": {
                "defaultType": "future",
                "fetchMarkets": ["linear"],
                "adjustForTimeDifference": True,
            },
        }

    def _market_cache_path(self) -> Path:
        return Path("reports") / "cache" / f"binance_{self._environment}_markets.json"

    def _load_cached_markets(self) -> bool:
        path = self._market_cache_path()
        if not path.exists():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            generated_at = float(payload.get("generated_at_ts") or 0.0)
            if generated_at <= 0:
                return False
            age_seconds = max(0.0, datetime.now(timezone.utc).timestamp() - generated_at)
            if age_seconds > self.MARKET_CACHE_TTL_SECONDS:
                return False
            markets = payload.get("markets")
            currencies = payload.get("currencies")
            if not markets:
                return False
            self._exchange.set_markets(markets, currencies)
            self._logger.info(f"Loaded cached markets from {path}")
            return True
        except Exception as exc:
            self._logger.warning(f"Failed to load market cache {path}: {exc}")
            return False

    def _write_market_cache(self) -> None:
        if self._exchange is None or not self._exchange.markets:
            return
        path = self._market_cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "generated_at_ts": datetime.now(timezone.utc).timestamp(),
            "environment": self._environment,
            "markets": self._exchange.markets,
            "currencies": self._exchange.currencies,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _load_markets_sync_fallback(self) -> Dict[str, Any]:
        last_error = None
        for attempt in range(1, 4):
            exchange = ccxt_sync.binance(self._exchange_config())
            try:
                if self._environment == "legacy_testnet":
                    exchange.set_sandbox_mode(True)
                elif self._environment == "demo":
                    exchange.enable_demo_trading(True)
                markets = exchange.load_markets()
                return {
                    "markets": markets,
                    "currencies": exchange.currencies,
                }
            except Exception as exc:
                last_error = exc
                if attempt < 3:
                    time.sleep(float(attempt))
            finally:
                if hasattr(exchange, "close"):
                    exchange.close()
        raise last_error

    async def _initialize_markets(self) -> None:
        if self._load_cached_markets():
            return
        if self._environment == "demo":
            try:
                sync_result = await asyncio.to_thread(self._load_markets_sync_fallback)
                self._exchange.set_markets(sync_result["markets"], sync_result.get("currencies"))
                self._write_market_cache()
                self._logger.info("Loaded markets through sync ccxt demo path")
                return
            except Exception as sync_error:
                self._logger.warning(f"Sync demo loadMarkets fallback failed: {sync_error}")
        try:
            await self._retry_with_backoff(
                self._exchange.load_markets,
                "loadMarkets",
            )
            self._write_market_cache()
            return
        except Exception as async_error:
            self._logger.warning(f"Async loadMarkets failed, trying fallbacks: {async_error}")
            raise async_error
    
    async def initialize(self) -> None:
        """Initialize the exchange connection.
        
        This must be called before any trading operations.
        
        Raises:
            Exception: On connection failure
        """
        self._exchange = ccxt.binance(self._exchange_config())
        
        if self._environment == "legacy_testnet":
            self._exchange.set_sandbox_mode(True)
            self._logger.info("Using Binance Legacy Futures Testnet")
        elif self._environment == "demo":
            self._exchange.enable_demo_trading(True)
            self._external_session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(
                    family=socket.AF_INET,
                    enable_cleanup_closed=True,
                ),
                trust_env=self._exchange.aiohttp_trust_env,
            )
            self._exchange.session = self._external_session
            self._exchange.own_session = False
            self._logger.info("Using Binance Demo Trading")
        else:
            self._logger.info("Using Binance Live Trading Endpoints")
        
        try:
            await self._initialize_markets()
            self._logger.info(f"Connected. Markets loaded: {len(self._exchange.markets)}")
            
            if self._api_key and self._api_secret:
                await self._refresh_positions()
                
        except Exception as e:
            self._logger.error(f"Initialization failed: {e}")
            await self.close()
            raise

    async def _ensure_symbol_trading_settings(self, symbol: str) -> None:
        """Apply default margin mode and leverage for a tradable symbol."""
        if self._exchange is None or not self._api_key or not self._api_secret:
            return
        if symbol in self._configured_symbols:
            return

        market = self._exchange.market(symbol)
        market_id = market["id"]
        margin_type = "ISOLATED" if self._margin_mode == "isolated" else "CROSSED"

        try:
            await self._exchange.fapiPrivatePostMarginType({
                "symbol": market_id,
                "marginType": margin_type,
            })
            self._logger.info(f"Margin mode set to {self._margin_mode} for {symbol}")
        except Exception as exc:
            message = str(exc)
            if "No need to change margin type" in message or "code\":-4046" in message:
                self._logger.info(f"Margin mode already {self._margin_mode} for {symbol}")
            else:
                self._logger.warning(f"Failed to set margin mode for {symbol}: {exc}")

        try:
            await self._exchange.fapiPrivatePostLeverage({
                "symbol": market_id,
                "leverage": self._leverage,
            })
            self._logger.info(f"Leverage set to {self._leverage}x for {symbol}")
        except Exception as exc:
            self._logger.warning(f"Failed to set leverage for {symbol}: {exc}")

        self._configured_symbols.add(symbol)
    
    async def _retry_with_backoff(
        self,
        operation,
        operation_name: str,
        max_retries: int = MAX_RETRIES,
    ) -> Any:
        """Execute operation with exponential backoff retry.
        
        Args:
            operation: Async operation to execute
            operation_name: Name for logging
            max_retries: Maximum retry attempts
            
        Returns:
            Operation result
            
        Raises:
            Last exception if all retries fail
        """
        last_error = None
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                return await operation()
                
            except ccxt.RateLimitExceeded as e:
                retry_count += 1
                delay = self.RATE_LIMIT_RETRY_DELAY * (2 ** min(retry_count, 5))
                delay = min(delay, self.MAX_RETRY_DELAY)
                self._logger.warning(
                    f"Rate limited on {operation_name}, "
                    f"retry {retry_count}/{max_retries} in {delay:.1f}s"
                )
                await asyncio.sleep(delay)
                last_error = e
                
            except ccxt.NetworkError as e:
                retry_count += 1
                delay = self.DEFAULT_RETRY_DELAY * (2 ** min(retry_count, 5))
                delay = min(delay, self.MAX_RETRY_DELAY)
                self._logger.warning(
                    f"Network error on {operation_name}, "
                    f"retry {retry_count}/{max_retries} in {delay:.1f}s: {e}"
                )
                await asyncio.sleep(delay)
                last_error = e
                
            except ccxt.InsufficientFunds as e:
                self._logger.error(f"Insufficient funds for {operation_name}: {e}")
                raise
                
            except Exception as e:
                retry_count += 1
                if retry_count >= max_retries:
                    self._logger.error(f"{operation_name} failed after {max_retries} retries: {e}")
                    raise
                self._logger.warning(
                    f"Error on {operation_name}, "
                    f"retry {retry_count}/{max_retries}: {e}"
                )
                await asyncio.sleep(self.DEFAULT_RETRY_DELAY * retry_count)
                last_error = e
        
        raise last_error
    
    async def place_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        quantity: float,
        price: Optional[float] = None,
        reduce_only: bool = False,
    ) -> OrderResult:
        """Place an order (limit or market).
        
        Args:
            symbol: Trading symbol (e.g., "BTC/USDT:USDT")
            order_type: "limit" or "market"
            side: "buy" or "sell"
            quantity: Order quantity
            price: Limit price (required for limit orders)
            reduce_only: Whether order should only reduce position
            
        Returns:
            OrderResult with order details
        """
        if self._exchange is None:
            return OrderResult(
                order_id=None,
                symbol=symbol,
                side=side,
                order_type=order_type,
                quantity=quantity,
                error="Exchange not initialized",
            )
        
        try:
            normalized_quantity, amount, amount_error = self._normalize_order_amount(
                symbol=symbol,
                quantity=quantity,
                reduce_only=reduce_only,
            )
            if amount_error is not None or normalized_quantity is None or amount is None:
                return OrderResult(
                    order_id=None,
                    symbol=symbol,
                    side=side,
                    order_type=order_type,
                    quantity=quantity,
                    price=price,
                    error=amount_error or "Failed to normalize order quantity",
                )
            if not reduce_only:
                await self._ensure_symbol_trading_settings(symbol)
            params: Dict[str, Any] = {}
            
            if order_type.lower() == "limit" and price:
                precise_price = self._exchange.price_to_precision(symbol, price)
                params["timeInForce"] = "GTC"
            elif order_type.lower() == "market":
                precise_price = None
            else:
                return OrderResult(
                    order_id=None,
                    symbol=symbol,
                    side=side,
                    order_type=order_type,
                    quantity=quantity,
                    error=f"Invalid order type: {order_type}",
                )
            
            if reduce_only:
                params["reduceOnly"] = True
            
            async def _place():
                return await self._exchange.create_order(
                    symbol=symbol,
                    type=order_type.lower(),
                    side=side.lower(),
                    amount=amount,
                    price=precise_price,
                    params=params,
                )
            
            result = await self._retry_with_backoff(_place, f"place_order({symbol})")
            
            order_result = OrderResult(
                order_id=str(result["id"]),
                symbol=symbol,
                side=side,
                order_type=order_type,
                quantity=normalized_quantity,
                price=price,
                filled_quantity=float(result.get("filled", 0)),
                average_price=float(result.get("average", 0)),
                status=result.get("status", "unknown"),
                timestamp=int(result.get("timestamp", 0)),
            )
            
            self._logger.info(
                f"Order placed: {order_result.order_id} {side.upper()} {normalized_quantity} {symbol} "
                f"@ {price or 'MARKET'}"
            )
            
            await self._refresh_positions()
            
            return order_result
            
        except ccxt.InsufficientFunds as e:
            self._logger.error(f"Insufficient funds for {symbol}: {e}")
            return OrderResult(
                order_id=None,
                symbol=symbol,
                side=side,
                order_type=order_type,
                quantity=quantity,
                price=price,
                error=f"InsufficientFunds: {e}",
            )
            
        except ccxt.RateLimitExceeded as e:
            self._logger.warning(f"Rate limit hit for {symbol}: {e}")
            return OrderResult(
                order_id=None,
                symbol=symbol,
                side=side,
                order_type=order_type,
                quantity=quantity,
                price=price,
                error=f"RateLimitExceeded: {e}",
            )
            
        except Exception as e:
            self._logger.error(f"Order placement failed for {symbol}: {e}")
            return OrderResult(
                order_id=None,
                symbol=symbol,
                side=side,
                order_type=order_type,
                quantity=quantity,
                price=price,
                error=str(e),
            )

    def _normalize_order_amount(
        self,
        symbol: str,
        quantity: float,
        reduce_only: bool = False,
    ) -> tuple[Optional[float], Optional[str], Optional[str]]:
        if self._exchange is None:
            return None, None, "Exchange not initialized"
        try:
            raw_quantity = Decimal(str(abs(quantity)))
        except (InvalidOperation, TypeError, ValueError):
            return None, None, f"Invalid order quantity: {quantity}"
        if raw_quantity <= 0:
            return None, None, "Order quantity must be positive"

        market = self._exchange.market(symbol)
        amount_limits = ((market.get("limits") or {}).get("amount") or {})
        min_amount_value = amount_limits.get("min")
        min_amount = Decimal(str(min_amount_value)) if min_amount_value not in (None, "", 0) else Decimal("0")
        step_size = Decimal("0")
        for filter_item in (market.get("info", {}).get("filters") or []):
            if filter_item.get("filterType") in {"LOT_SIZE", "MARKET_LOT_SIZE"}:
                step_value = filter_item.get("stepSize")
                if step_value not in (None, "", 0, "0"):
                    step_size = Decimal(str(step_value))
                    break

        amount_candidate = raw_quantity
        if reduce_only and min_amount > 0:
            lower_bound = min_amount * (Decimal("1") - self.MIN_AMOUNT_EPSILON)
            upper_bound = min_amount * (Decimal("1") + self.MIN_AMOUNT_EPSILON)
            if raw_quantity >= lower_bound and raw_quantity <= upper_bound:
                amount_candidate = min_amount + (step_size if step_size > 0 else min_amount)

        try:
            precise_text = str(self._exchange.amount_to_precision(symbol, format(amount_candidate, "f")))
            precise_quantity = Decimal(precise_text)
        except (InvalidOperation, ccxt.InvalidOrder) as exc:
            return None, None, str(exc)

        if reduce_only and min_amount > 0 and precise_quantity < min_amount:
            lower_bound = min_amount * (Decimal("1") - self.MIN_AMOUNT_EPSILON)
            if raw_quantity >= lower_bound:
                precise_text = str(self._exchange.amount_to_precision(symbol, format(min_amount, "f")))
                precise_quantity = Decimal(precise_text)

        if precise_quantity <= 0:
            return None, None, f"amount_rounds_to_zero:{raw_quantity}"
        if min_amount > 0 and precise_quantity < min_amount:
            return None, None, f"amount_below_market_minimum:{precise_quantity}<{min_amount}"

        return float(precise_quantity), precise_text, None
    
    async def _refresh_positions(self) -> None:
        """Refresh cached position information."""
        if self._exchange is None:
            return
        
        try:
            positions = await self._retry_with_backoff(
                self._exchange.fetchPositions,
                "fetchPositions",
            )
            
            self._position_cache.clear()
            
            for pos in positions:
                symbol = pos.get("symbol")
                info = pos.get("info") or {}
                contracts = float(pos.get("contracts") or 0)
                position_amt = float(info.get("positionAmt") or 0)
                raw_side = str(
                    pos.get("side")
                    or pos.get("positionSide")
                    or info.get("positionSide")
                    or ""
                ).strip().lower()
                resolved_side = ""
                if raw_side in {"long", "short"}:
                    resolved_side = raw_side
                elif position_amt != 0:
                    resolved_side = "long" if position_amt > 0 else "short"
                elif contracts != 0:
                    resolved_side = "long" if contracts > 0 else "short"

                size = abs(position_amt) if position_amt != 0 else abs(contracts)
                if symbol and size > 0 and resolved_side:
                    entry_price = float(pos.get("entryPrice") or 0)
                    unrealized = float(pos.get("unrealizedPnl") or 0)
                    
                    self._position_cache[symbol] = PositionInfo(
                        symbol=symbol,
                        side=resolved_side,
                        size=size,
                        entry_price=entry_price,
                        unrealized_pnl=unrealized,
                        leverage=int(pos.get("leverage") or 1),
                        margin=float(pos.get("margin") or 0),
                        liquidation_price=float(pos.get("liquidationPrice") or 0) or None,
                        margin_ratio=float(pos.get("marginRatio") or 0) or None,
                    )
            
            self._logger.debug(f"Positions refreshed: {len(self._position_cache)} active")
            
        except Exception as e:
            self._logger.warning(f"Failed to refresh positions: {e}")
    
    async def get_current_position(self, symbol: str) -> PositionInfo:
        """Get current position for a symbol.
        
        Args:
            symbol: Trading symbol (e.g., "BTC/USDT:USDT")
            
        Returns:
            PositionInfo (empty position if none exists)
        """
        await self._refresh_positions()
        
        return self._position_cache.get(symbol, PositionInfo(
            symbol=symbol,
            side="none",
            size=0.0,
            entry_price=0.0,
            unrealized_pnl=0.0,
            leverage=1,
            margin=0.0,
        ))

    async def get_all_positions(self, symbols: Optional[List[str]] = None) -> Dict[str, PositionInfo]:
        """Get all active positions from the latest exchange snapshot.

        Args:
            symbols: Optional symbol allowlist

        Returns:
            Dict keyed by symbol
        """
        await self._refresh_positions()
        if not symbols:
            return dict(self._position_cache)
        allowed = set(symbols)
        return {
            symbol: position
            for symbol, position in self._position_cache.items()
            if symbol in allowed
        }
    
    async def emergency_close_position(
        self,
        symbol: str,
        total_quantity: Optional[float] = None,
    ) -> List[OrderResult]:
        """Emergency close position with order splitting.
        
        This method splits the total quantity into multiple slices
        and sends them concurrently with randomized delays to avoid
        triggering high-frequency trading protection.
        
        Args:
            symbol: Trading symbol (e.g., "BTC/USDT:USDT")
            total_quantity: Quantity to close (None = close entire position)
            
        Returns:
            List of OrderResult from all slice orders
        """
        if self._exchange is None:
            self._logger.error("Exchange not initialized")
            return []
        
        current_pos = await self.get_current_position(symbol)
        
        if not current_pos.has_position:
            self._logger.info(f"No position to close for {symbol}")
            return []
        
        if total_quantity is None:
            total_quantity = current_pos.size
        else:
            total_quantity = min(total_quantity, current_pos.size)
        
        close_side = "sell" if current_pos.is_long else "buy"
        
        slice_count = self.EMERGENCY_SLICE_COUNT
        slice_qty = self._exchange.amount_to_precision(
            symbol, 
            total_quantity / slice_count
        )
        
        self._logger.warning(
            f"EMERGENCY CLOSE: {symbol} {total_quantity} ({slice_count} slices of {slice_qty})"
        )
        
        async def _place_slice(i: int) -> OrderResult:
            delay = random.uniform(
                self.EMERGENCY_MIN_DELAY,
                self.EMERGENCY_MAX_DELAY
            )
            await asyncio.sleep(delay)
            
            self._logger.info(f"Emergency slice {i+1}/{slice_count}: sending {slice_qty}")
            
            result = await self.place_order(
                symbol=symbol,
                order_type="market",
                side=close_side,
                quantity=float(slice_qty),
                reduce_only=True,
            )
            
            if result.is_success:
                self._logger.info(
                    f"Emergency slice {i+1}/{slice_count} filled: {result.order_id}"
                )
            else:
                self._logger.error(
                    f"Emergency slice {i+1}/{slice_count} failed: {result.error}"
                )
            
            return result
        
        results = await asyncio.gather(
            *[_place_slice(i) for i in range(slice_count)],
            return_exceptions=True,
        )
        
        order_results = []
        for r in results:
            if isinstance(r, Exception):
                self._logger.error(f"Slice raised exception: {r}")
                order_results.append(OrderResult(
                    order_id=None,
                    symbol=symbol,
                    side=close_side,
                    order_type="market",
                    quantity=0,
                    error=str(r),
                ))
            else:
                order_results.append(r)
        
        await self._refresh_positions()
        
        final_pos = await self.get_current_position(symbol)
        self._logger.warning(
            f"Emergency close complete. "
            f"Final position: {final_pos.size} {final_pos.side}"
        )
        
        return order_results
    
    async def cancel_all_orders(self, symbol: Optional[str] = None) -> int:
        """Cancel all open orders.
        
        Args:
            symbol: Symbol to cancel orders for (None = all symbols)
            
        Returns:
            Number of orders cancelled
        """
        if self._exchange is None:
            return 0
        
        try:
            if symbol:
                market = self._exchange.market(symbol)
                orders = await self._retry_with_backoff(
                    lambda: self._exchange.fetchOpenOrders(symbol),
                    f"fetchOpenOrders({symbol})",
                )
                
                cancelled = 0
                for order in orders:
                    await self._retry_with_backoff(
                        lambda oid=order["id"], sym=market["id"]: 
                            self._exchange.cancelOrder(oid, sym),
                        f"cancelOrder({symbol})",
                    )
                    cancelled += 1
                
                self._logger.info(f"Cancelled {cancelled} orders for {symbol}")
                return cancelled
            else:
                orders = await self._retry_with_backoff(
                    self._exchange.fetchOpenOrders,
                    "fetchOpenOrders(all)",
                )
                
                cancelled = 0
                for order in orders:
                    await self._retry_with_backoff(
                        lambda oid=order["id"], sym=order["symbol"]: 
                            self._exchange.cancelOrder(oid, sym),
                        f"cancelOrder({order['symbol']})",
                    )
                    cancelled += 1
                
                self._logger.info(f"Cancelled {cancelled} orders total")
                return cancelled
                
        except Exception as e:
            self._logger.error(f"Failed to cancel orders: {e}")
            return 0
    
    async def get_account_balance(self) -> Dict[str, float]:
        """Get account balance information.
        
        Returns:
            Dict of asset -> free USDT value
        """
        if self._exchange is None:
            return {}
        
        try:
            balance = await self._retry_with_backoff(
                self._exchange.fetchBalance,
                "fetchBalance",
            )
            
            result = {}
            for asset, data in balance.items():
                if isinstance(data, dict) and asset != "free" and asset != "used":
                    free = float(data.get("free", 0))
                    if free > 0:
                        result[asset] = free
            
            return result
            
        except Exception as e:
            self._logger.error(f"Failed to fetch balance: {e}")
            return {}
    
    async def get_open_orders(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all open orders.
        
        Args:
            symbol: Symbol to query (None = all symbols)
            
        Returns:
            List of open order dicts
        """
        if self._exchange is None:
            return []
        
        try:
            if symbol:
                return await self._retry_with_backoff(
                    lambda: self._exchange.fetchOpenOrders(symbol),
                    f"fetchOpenOrders({symbol})",
                )
            else:
                return await self._retry_with_backoff(
                    self._exchange.fetchOpenOrders,
                    "fetchOpenOrders(all)",
                )
        except Exception as e:
            self._logger.error(f"Failed to fetch open orders: {e}")
            return []
    
    async def get_order_status(self, order_id: str, symbol: str) -> Optional[Dict[str, Any]]:
        """Get status of a specific order.
        
        Args:
            order_id: Order ID
            symbol: Trading symbol
            
        Returns:
            Order dict or None if not found
        """
        if self._exchange is None:
            return None
        
        try:
            market = self._exchange.market(symbol)
            return await self._retry_with_backoff(
                lambda: self._exchange.fetchOrder(order_id, market["id"]),
                f"fetchOrder({order_id})",
            )
        except ccxt.OrderNotFound:
            self._logger.warning(f"Order {order_id} not found")
            return None
        except Exception as e:
            self._logger.error(f"Failed to fetch order {order_id}: {e}")
            return None
    
    async def close(self) -> None:
        """Close the broker connection."""
        if self._exchange:
            await self._exchange.close()
            self._exchange = None
        if self._external_session is not None:
            await self._external_session.close()
            self._external_session = None
        if not self._exchange:
            self._logger.info("Broker connection closed")
    
    def __repr__(self) -> str:
        """String representation."""
        status = "connected" if self._exchange else "disconnected"
        positions = len(self._position_cache)
        return f"LiveBroker(status={status}, active_positions={positions})"


async def demo() -> None:
    """Demo function showing basic usage."""
    import os
    
    api_key = os.getenv("BINANCE_API_KEY")
    api_secret = os.getenv("BINANCE_API_SECRET")
    
    broker = LiveBroker(
        api_key=api_key,
        api_secret=api_secret,
        testnet=True,
        leverage=1,
    )
    
    try:
        await broker.initialize()
        print(f"\n{broker}")
        
        pos = await broker.get_current_position("BTC/USDT:USDT")
        print(f"\nBTC Position: {pos.size} {pos.side}")
        print(f"  Entry: ${pos.entry_price:.2f}")
        print(f"  Unrealized PnL: ${pos.unrealized_pnl:.2f}")
        
        balance = await broker.get_account_balance()
        print(f"\nBalance: {balance}")
        
    except Exception as e:
        print(f"Demo error: {e}")
    finally:
        await broker.close()


if __name__ == "__main__":
    asyncio.run(demo())
