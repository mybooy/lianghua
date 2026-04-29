"""Execution handler module for the event-driven backtesting engine.

This module simulates exchange execution with realistic friction costs,
including commission and slippage. No strategy shall profit from
informational edge.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from queue import Queue
from typing import Optional

from event import OrderEvent, FillEvent, Direction, OrderType
from data import DataHandler


class ExecutionHandler(ABC):
    """Abstract base class for execution handlers.

    All execution handlers must implement the execute_order method
    to process OrderEvents and generate FillEvents.
    """

    @abstractmethod
    def execute_order(self, order: OrderEvent, fill_timestamp: datetime) -> Optional[FillEvent]:
        """Execute an order and generate a fill event.

        Args:
            order: The order event to execute.
            fill_timestamp: Timestamp when the fill occurs.

        Returns:
            FillEvent if execution successful, None otherwise.
        """
        pass


class SimulatedExecutionHandler(ExecutionHandler):
    """Simulated exchange execution handler with严密的 friction modeling.

    This handler simulates market execution with realistic costs:
    - Commission: 0.1% (0.001) of trade value
    - Slippage: 0.05% (0.0005) of trade value

    Slippage model:
    - BUY orders: executed at higher price (adverse to buyer)
    - SELL orders: executed at lower price (adverse to seller)

    Attributes:
        data_handler: Reference to DataHandler for price discovery.
        event_queue: Queue for placing FillEvents.
        commission_rate: Commission rate (default 0.001 = 0.1%).
        slippage_rate: Slippage rate (default 0.0005 = 0.05%).
        exchange_name: Simulated exchange name.
    """

    def __init__(
        self,
        data_handler: DataHandler,
        event_queue: Queue,
        commission_rate: float = 0.001,
        slippage_rate: float = 0.0005,
        exchange_name: str = "SIMULATED_EXCHANGE",
    ) -> None:
        """Initialize the execution handler with friction parameters.

        Args:
            data_handler: Reference to DataHandler for price lookup.
            event_queue: Queue for placing FillEvents.
            commission_rate: Commission rate as decimal (default 0.001).
            slippage_rate: Slippage rate as decimal (default 0.0005).
            exchange_name: Name of the simulated exchange.
        """
        self._data_handler = data_handler
        self._event_queue = event_queue
        self._commission_rate = commission_rate
        self._slippage_rate = slippage_rate
        self._exchange_name = exchange_name

    def execute_order(self, order: OrderEvent, fill_timestamp: datetime) -> Optional[FillEvent]:
        """Execute an order with full friction cost modeling.

        This method applies both commission and slippage to calculate
        the true execution cost. The strategy bears the full burden
        of trading friction.

        Args:
            order: The order event to execute.
            fill_timestamp: Timestamp of the fill.

        Returns:
            FillEvent containing execution details and true costs.
        """
        latest_bars = self._data_handler.get_latest_bars(order.symbol, 1)
        if not latest_bars:
            return None

        close_price = float(latest_bars[-1].get("close", 0.0))
        if close_price <= 0:
            return None

        quantity = abs(order.quantity)

        if order.direction == Direction.BUY:
            slippage_adjusted_price = close_price * (1.0 + self._slippage_rate)
        else:
            slippage_adjusted_price = close_price * (1.0 - self._slippage_rate)

        fill_cost = slippage_adjusted_price * quantity

        commission = fill_cost * self._commission_rate

        slippage_cost = abs(close_price - slippage_adjusted_price) * quantity

        total_slippage_and_commission = commission + slippage_cost

        fill_event = FillEvent(
            timeindex=fill_timestamp,
            symbol=order.symbol,
            exchange=self._exchange_name,
            quantity=quantity,
            direction=order.direction,
            fill_cost=slippage_adjusted_price,
            commission=commission,
            slippage=slippage_cost,
            exit_reason=order.exit_reason,
        )

        self._event_queue.put(fill_event)

        return fill_event

    def execute_market_order(self, order: OrderEvent, fill_timestamp: datetime) -> Optional[FillEvent]:
        """Execute a market order immediately.

        Args:
            order: The market order to execute.
            fill_timestamp: Timestamp of the fill.

        Returns:
            FillEvent if successful, None otherwise.
        """
        if order.order_type != OrderType.MKT:
            return None
        return self.execute_order(order, fill_timestamp)

    def execute_limit_order(self, order: OrderEvent, fill_timestamp: datetime, limit_price: float) -> Optional[FillEvent]:
        """Execute a limit order if price conditions are met.

        For LIMIT orders, execution only occurs if market price touches
        or exceeds the limit price (for buys) or falls to or below
        the limit price (for sells).

        Args:
            order: The limit order to execute.
            fill_timestamp: Timestamp of the fill.
            limit_price: The limit price threshold.

        Returns:
            FillEvent if executed, None otherwise.
        """
        if order.order_type != OrderType.LMT:
            return None

        latest_bars = self._data_handler.get_latest_bars(order.symbol, 1)
        if not latest_bars:
            return None

        close_price = float(latest_bars[-1].get("close", 0.0))

        should_execute = False
        if order.direction == Direction.BUY and close_price <= limit_price:
            should_execute = True
        elif order.direction == Direction.SELL and close_price >= limit_price:
            should_execute = True

        if should_execute:
            return self.execute_order(order, fill_timestamp)

        return None
