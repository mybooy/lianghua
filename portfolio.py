"""Portfolio module for the event-driven backtesting engine.

This module manages account state, positions, holdings, and generates
performance statistics. It strictly enforces no look-ahead bias by
only updating positions on FillEvents and marking to market on MarketEvents.
"""

import numpy as np
import polars as pl
from datetime import datetime
from queue import Queue
from typing import Dict, Optional, Any

from event import MarketEvent, FillEvent, SignalEvent, SignalType, Direction, OrderEvent, OrderType


class Portfolio:
    """Portfolio manager for tracking positions and account equity.

    This class maintains the core account state and responds to events
    to update positions and calculate performance metrics.

    Attributes:
        initial_capital: Starting cash balance in USD.
        symbol: Trading symbol being backtested.
        events_queue: Queue for placing OrderEvents.
    """

    def __init__(
        self,
        initial_capital: float,
        symbol: str,
        events_queue: Queue,
        verbose: bool = True,
        risk_per_trade: Optional[float] = None,
        max_position_fraction: float = 0.95,
    ) -> None:
        """Initialize the portfolio with starting capital.

        Args:
            initial_capital: Starting cash balance in USD.
            symbol: Trading symbol for position tracking.
            events_queue: Queue for placing generated orders.
        """
        self._initial_capital = initial_capital
        self._symbol = symbol
        self._events_queue = events_queue
        self._verbose = verbose
        self._risk_per_trade = risk_per_trade
        self._max_position_fraction = max_position_fraction

        self._cash: float = initial_capital
        self._current_positions: Dict[str, float] = {symbol: 0.0}
        self._current_holdings: Dict[str, float] = {symbol: 0.0}
        self._avg_cost: Dict[str, float] = {symbol: 0.0}

        self._equity_curve: pl.DataFrame = pl.DataFrame()
        self._timestamp_equity_pairs: list = []

    @property
    def cash(self) -> float:
        """Get current available cash."""
        return self._cash

    @property
    def total_equity(self) -> float:
        """Get total equity (cash + holdings)."""
        return self._cash + self._get_total_holdings_value()

    @property
    def current_position(self) -> float:
        """Get current position size for the tracked symbol."""
        return self._current_positions.get(self._symbol, 0.0)

    @property
    def equity_curve(self) -> pl.DataFrame:
        """Get the equity curve DataFrame."""
        return self._equity_curve

    def _get_total_holdings_value(self) -> float:
        """Calculate total market value of all holdings."""
        return sum(self._current_holdings.values())

    def update_on_market_event(self, market_event: MarketEvent) -> None:
        """Update holdings valuation on new market data.

        This method is called on every MarketEvent to mark positions
        to market at the latest prices. This ensures accurate equity
        calculation without look-ahead bias.

        Args:
            market_event: The market event containing new price data.
        """
        latest_bars = self._data_handler.get_latest_bars(self._symbol, 1)
        if not latest_bars:
            return

        current_price = float(latest_bars[-1].get("close", 0.0))
        if current_price <= 0:
            return

        position = self._current_positions.get(self._symbol, 0.0)
        self._current_holdings[self._symbol] = position * current_price

        self._timestamp_equity_pairs.append({
            "timestamp": market_event.timestamp,
            "equity": self.total_equity,
        })

    def update_on_fill_event(self, fill_event: FillEvent) -> None:
        """Update positions and cash on order fill.

        This method processes a FillEvent to update the position size,
        average cost basis, and cash balance. All friction costs are
        deducted from cash immediately.

        Args:
            fill_event: The fill event from executed order.
        """
        symbol = fill_event.symbol
        quantity = fill_event.quantity
        fill_price = fill_event.fill_cost
        direction = fill_event.direction
        commission = fill_event.commission
        slippage = fill_event.slippage
        exit_reason = fill_event.exit_reason

        current_position = self._current_positions.get(symbol, 0.0)
        current_avg_cost = self._avg_cost.get(symbol, 0.0)

        if direction == Direction.BUY:
            if current_position < 0:
                abs_position = abs(current_position)
                if quantity >= abs_position:
                    close_quantity = abs_position
                    remaining_quantity = quantity - close_quantity
                    close_ratio = close_quantity / quantity if quantity else 0.0
                    close_commission = commission * close_ratio
                    close_slippage = slippage * close_ratio
                    
                    realized_pnl = close_quantity * (current_avg_cost - fill_price)
                    self._cash -= (fill_price * close_quantity + close_commission + close_slippage)
                    
                    self._log_trade(
                        symbol=symbol,
                        direction="CLOSE SHORT",
                        quantity=close_quantity,
                        fill_price=fill_price,
                        commission=close_commission,
                        slippage=close_slippage,
                        realized_pnl=realized_pnl,
                        exit_reason=exit_reason,
                    )
                    
                    if remaining_quantity > 0:
                        open_ratio = remaining_quantity / quantity
                        open_commission = commission * open_ratio
                        open_slippage = slippage * open_ratio
                        self._current_positions[symbol] = remaining_quantity
                        self._avg_cost[symbol] = fill_price
                        self._cash -= (fill_price * remaining_quantity + open_commission + open_slippage)
                        
                        self._log_trade(
                            symbol=symbol,
                            direction="OPEN LONG",
                            quantity=remaining_quantity,
                            fill_price=fill_price,
                            commission=open_commission,
                            slippage=open_slippage,
                        )
                    else:
                        self._current_positions[symbol] = 0.0
                        self._avg_cost[symbol] = 0.0
                else:
                    close_quantity = quantity
                    realized_pnl = close_quantity * (current_avg_cost - fill_price)
                    self._cash -= (fill_price * close_quantity + commission + slippage)
                    
                    self._log_trade(
                        symbol=symbol,
                        direction="CLOSE SHORT",
                        quantity=close_quantity,
                        fill_price=fill_price,
                        commission=commission,
                        slippage=slippage,
                        realized_pnl=realized_pnl,
                        exit_reason=exit_reason,
                    )
                    
                    self._current_positions[symbol] = current_position + close_quantity
                    self._avg_cost[symbol] = current_avg_cost
            else:
                new_position = current_position + quantity
                new_avg_cost = (current_position * current_avg_cost + quantity * fill_price) / new_position
                self._current_positions[symbol] = new_position
                self._avg_cost[symbol] = new_avg_cost
                self._cash -= (fill_price * quantity + commission + slippage)

                self._log_trade(
                    symbol=symbol,
                    direction="ADD LONG",
                    quantity=quantity,
                    fill_price=fill_price,
                    commission=commission,
                    slippage=slippage,
                )

        elif direction == Direction.SELL:
            if current_position > 0:
                abs_position = current_position
                if quantity >= abs_position:
                    close_quantity = abs_position
                    remaining_quantity = quantity - close_quantity
                    close_ratio = close_quantity / quantity if quantity else 0.0
                    close_commission = commission * close_ratio
                    close_slippage = slippage * close_ratio
                    
                    realized_pnl = close_quantity * (fill_price - current_avg_cost)
                    self._cash += (fill_price * close_quantity - close_commission - close_slippage)
                    
                    self._log_trade(
                        symbol=symbol,
                        direction="CLOSE LONG",
                        quantity=close_quantity,
                        fill_price=fill_price,
                        commission=close_commission,
                        slippage=close_slippage,
                        realized_pnl=realized_pnl,
                        exit_reason=exit_reason,
                    )
                    
                    if remaining_quantity > 0:
                        open_ratio = remaining_quantity / quantity
                        open_commission = commission * open_ratio
                        open_slippage = slippage * open_ratio
                        self._current_positions[symbol] = -remaining_quantity
                        self._avg_cost[symbol] = fill_price
                        self._cash += (fill_price * remaining_quantity - open_commission - open_slippage)
                        
                        self._log_trade(
                            symbol=symbol,
                            direction="OPEN SHORT",
                            quantity=remaining_quantity,
                            fill_price=fill_price,
                            commission=open_commission,
                            slippage=open_slippage,
                        )
                    else:
                        self._current_positions[symbol] = 0.0
                        self._avg_cost[symbol] = 0.0
                else:
                    close_quantity = quantity
                    realized_pnl = close_quantity * (fill_price - current_avg_cost)
                    self._cash += (fill_price * close_quantity - commission - slippage)
                    
                    self._log_trade(
                        symbol=symbol,
                        direction="CLOSE LONG",
                        quantity=close_quantity,
                        fill_price=fill_price,
                        commission=commission,
                        slippage=slippage,
                        realized_pnl=realized_pnl,
                        exit_reason=exit_reason,
                    )
                    
                    self._current_positions[symbol] = current_position - close_quantity
                    self._avg_cost[symbol] = current_avg_cost
            else:
                new_position = current_position - quantity
                if current_position < 0:
                    new_avg_cost = (
                        abs(current_position) * current_avg_cost + quantity * fill_price
                    ) / abs(new_position)
                else:
                    new_avg_cost = fill_price
                self._current_positions[symbol] = new_position
                self._avg_cost[symbol] = new_avg_cost
                self._cash += (fill_price * quantity - commission - slippage)

                self._log_trade(
                    symbol=symbol,
                    direction="ADD SHORT",
                    quantity=quantity,
                    fill_price=fill_price,
                    commission=commission,
                    slippage=slippage,
                )

    def _log_trade(
        self,
        symbol: str,
        direction: str,
        quantity: float,
        fill_price: float,
        commission: float,
        slippage: float,
        realized_pnl: float = 0.0,
        exit_reason: Optional[str] = None,
    ) -> None:
        """Log trade execution details to console.

        Args:
            symbol: Trading symbol.
            direction: Trade direction description.
            quantity: Trade quantity.
            fill_price: Fill price.
            commission: Commission cost.
            slippage: Slippage cost.
            realized_pnl: Realized PnL (for closes).
            exit_reason: Exit reason for close trades.
        """
        if not self._verbose:
            return

        total_cost = commission + slippage
        border = "=" * 70

        print(f"\n{border}")
        print(f"[TRADE EXECUTION] {direction} {symbol}")
        print(f"{border}")

        if exit_reason:
            exit_label = ""
            if exit_reason == "STOP_LOSS_INITIAL":
                exit_label = "2x ATR Initial Stop Loss"
            elif exit_reason == "STOP_LOSS_CHANDELIER":
                exit_label = "3x ATR Chandelier Trailing Stop"
            elif exit_reason == "TAKE_PROFIT":
                exit_label = "Fixed R-Multiple Take Profit"
            elif exit_reason == "BREAK_EVEN_STOP":
                exit_label = "Break-Even Stop"
            elif exit_reason == "TIME_EXIT":
                exit_label = "Maximum Holding Time Exit"
            elif exit_reason == "OI_FADE":
                exit_label = "Open Interest Fade Exit"
            elif exit_reason == "SIGNAL_REVERSAL":
                exit_label = "Reverse Signal (Flatten & Reverse)"
            else:
                exit_label = exit_reason

            print(f"  EXIT REASON:     {exit_label}")

        print(f"  Quantity:       {quantity:.6f}")
        print(f"  Fill Price:     ${fill_price:.2f}")
        print(f"  Commission:      -${commission:.2f}")
        print(f"  Slippage:       -${slippage:.2f}")
        print(f"  Total Friction: -${total_cost:.2f}")

        if realized_pnl != 0.0:
            pnl_color = "+" if realized_pnl > 0 else ""
            print(f"  Realized PnL:   {pnl_color}${realized_pnl:.2f}")

        print(f"  Cash Balance:   ${self._cash:.2f}")
        print(f"{border}\n")

    def update_data_handler(self, data_handler: Any) -> None:
        """Set the data handler reference for price lookups.

        Args:
            data_handler: Reference to DataHandler instance.
        """
        self._data_handler = data_handler

    def generate_order_from_signal(self, signal: SignalEvent) -> None:
        """Convert a signal event into an order event.

        This method translates strategy signals into executable orders
        with position sizing based on signal strength.

        Args:
            signal: The signal event from strategy.
        """
        signal_type = signal.signal_type
        symbol = signal.symbol
        strength = signal.strength

        current_pos = self._current_positions.get(symbol, 0.0)

        order_quantity = self._calculate_position_size(signal)
        if order_quantity <= 0:
            return

        if signal_type == SignalType.LONG and current_pos <= 0:
            order = OrderEvent(
                symbol=symbol,
                order_type=OrderType.MKT,
                quantity=order_quantity,
                direction=Direction.BUY,
            )
            self._events_queue.put(order)

        elif signal_type == SignalType.SHORT and current_pos >= 0:
            order = OrderEvent(
                symbol=symbol,
                order_type=OrderType.MKT,
                quantity=order_quantity,
                direction=Direction.SELL,
            )
            self._events_queue.put(order)

        elif signal_type == SignalType.EXIT and current_pos != 0:
            exit_fraction = min(max(strength, 0.0), 1.0)
            order_quantity = abs(current_pos) * exit_fraction
            if order_quantity <= 0:
                return
            direction = Direction.SELL if current_pos > 0 else Direction.BUY
            order = OrderEvent(
                symbol=symbol,
                order_type=OrderType.MKT,
                quantity=order_quantity,
                direction=direction,
                exit_reason=signal.exit_reason,
            )
            self._events_queue.put(order)

    def _calculate_position_size(self, signal: SignalEvent) -> float:
        """Calculate position size based on signal strength and available cash.

        Args:
            signal: Strategy signal, optionally carrying a stop price for
                risk-based sizing.

        Returns:
            Position size in units.
        """
        symbol = signal.symbol
        strength = signal.strength
        latest_bars = self._data_handler.get_latest_bars(symbol, 1)
        if not latest_bars:
            return 0.0

        current_price = float(latest_bars[-1].get("close", 0.0))
        if current_price <= 0:
            return 0.0

        max_target_value = self.total_equity * strength * self._max_position_fraction

        if self._risk_per_trade is not None and signal.stop_price is not None:
            price_risk = abs(current_price - signal.stop_price)
            if price_risk > 0:
                risk_amount = self.total_equity * self._risk_per_trade
                risk_sized_value = (risk_amount / price_risk) * current_price
                target_value = min(risk_sized_value, max_target_value)
            else:
                target_value = max_target_value
        else:
            target_value = max_target_value

        position_size = target_value / current_price

        return position_size

    def create_equity_curve(self) -> pl.DataFrame:
        """Create equity curve DataFrame from timestamped equity records.

        Returns:
            Polars DataFrame with columns: timestamp, equity.
        """
        if not self._timestamp_equity_pairs:
            return pl.DataFrame({"timestamp": [], "equity": []})

        self._equity_curve = pl.DataFrame(self._timestamp_equity_pairs)
        self._equity_curve = self._equity_curve.sort("timestamp")

        return self._equity_curve

    def output_summary_stats(self) -> Dict[str, float]:
        """Calculate and print comprehensive performance statistics.

        Computes:
        - Final equity
        - Total return
        - Annualized return
        - Maximum drawdown (vectorized with NumPy)
        - Sharpe ratio (assuming risk-free rate = 0)

        Returns:
            Dictionary containing all performance metrics.
        """
        equity_df = self.create_equity_curve()

        if equity_df.is_empty():
            print("No equity data available for statistics.")
            return {}

        equity_array = equity_df["equity"].to_numpy()
        timestamps = equity_df["timestamp"].to_numpy()

        final_equity = float(equity_array[-1])
        total_return = (final_equity - self._initial_capital) / self._initial_capital

        if len(timestamps) > 1:
            time_diffs = np.diff(timestamps.astype('datetime64[s]').astype(float))
            total_days = time_diffs.sum() / 86400.0
            if total_days > 0:
                years = total_days / 365.25
                annualized_return = (1 + total_return) ** (1 / years) - 1
            else:
                annualized_return = 0.0
        else:
            annualized_return = 0.0

        running_max = np.maximum.accumulate(equity_array)
        drawdowns = (equity_array - running_max) / running_max
        max_drawdown = float(np.min(drawdowns))

        if len(equity_array) > 1:
            returns = np.diff(equity_array) / equity_array[:-1]
            returns = np.insert(returns, 0, 0.0)

            mean_daily_return = np.mean(returns)
            std_daily_return = np.std(returns)

            if std_daily_return > 0:
                sharpe_ratio = (mean_daily_return / std_daily_return) * np.sqrt(365.25 * 24)
            else:
                sharpe_ratio = 0.0
        else:
            sharpe_ratio = 0.0

        stats = {
            "final_equity": final_equity,
            "total_return": total_return,
            "total_return_pct": total_return * 100,
            "annualized_return": annualized_return,
            "annualized_return_pct": annualized_return * 100,
            "max_drawdown": max_drawdown,
            "max_drawdown_pct": max_drawdown * 100,
            "sharpe_ratio": sharpe_ratio,
        }

        print("\n" + "=" * 50)
        print("BACKTEST PERFORMANCE SUMMARY")
        print("=" * 50)
        print(f"Final Equity:        ${final_equity:,.2f}")
        print(f"Total Return:        {total_return * 100:.2f}%")
        print(f"Annualized Return:   {annualized_return * 100:.2f}%")
        print(f"Max Drawdown:        {max_drawdown * 100:.2f}%")
        print(f"Sharpe Ratio:        {sharpe_ratio:.4f}")
        print("=" * 50 + "\n")

        return stats
