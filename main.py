"""Main entry point for the event-driven backtesting engine.

This module orchestrates all components (DataHandler, Strategy, Portfolio,
ExecutionHandler) into a cohesive backtesting system with strict
event-driven architecture.
"""

import sys
from queue import Queue
from typing import Optional

from event import (
    Event,
    MarketEvent,
    SignalEvent,
    OrderEvent,
    FillEvent,
)
from data import HistoricCSVDataHandler
from portfolio import Portfolio
from strategy import MacroTrendStrategy
from execution import SimulatedExecutionHandler


class BacktestEngine:
    """Main backtesting engine coordinating all components.

    This class manages the event-driven backtesting loop, ensuring
    proper event flow between all components.
    """

    def __init__(
        self,
        csv_path: str,
        symbol: str,
        initial_capital: float = 10000.0,
        commission_rate: float = 0.001,
        slippage_rate: float = 0.0005,
        lookback_period: int = 200,
        bbw_percentile: float = 0.20,
        donchian_period: int = 20,
        volume_multiplier: float = 1.5,
        atr_multiplier: float = 3.0,
        atr_period: int = 22,
    ) -> None:
        """Initialize the backtest engine with all components.

        Args:
            csv_path: Path to the CSV file with historical data.
            symbol: Trading symbol to backtest.
            initial_capital: Starting capital in USD.
            commission_rate: Commission rate (default 0.001 = 0.1%).
            slippage_rate: Slippage rate (default 0.0005 = 0.05%).
            lookback_period: BBW lookback period (default 200).
            bbw_percentile: BBW percentile threshold (default 0.20).
            donchian_period: Donchian channel period (default 20).
            volume_multiplier: Volume confirmation multiplier (default 1.5).
            atr_multiplier: ATR multiplier for stop loss (default 3.0).
            atr_period: ATR calculation period (default 22).
        """
        self._csv_path = csv_path
        self._symbol = symbol
        self._initial_capital = initial_capital

        self._events_queue: Queue[Optional[Event]] = Queue()

        self._data_handler = HistoricCSVDataHandler(
            csv_path=self._csv_path,
            event_queue=self._events_queue,
            symbol=self._symbol,
        )

        actual_symbol = self._data_handler.symbols[0] if self._data_handler.symbols else symbol
        self._symbol = actual_symbol

        self._portfolio = Portfolio(
            initial_capital=self._initial_capital,
            symbol=self._symbol,
            events_queue=self._events_queue,
            risk_per_trade=0.02,
            max_position_fraction=0.95,
        )
        self._portfolio.update_data_handler(self._data_handler)

        strategy_config = {
            "GLOBAL": {
                "lookback_period": lookback_period,
                "bbw_period": 20,
                "bbw_percentile_threshold": bbw_percentile,
                "donchian_period": donchian_period,
                "volume_multiplier": volume_multiplier,
                "atr_multiplier": atr_multiplier,
                "atr_period": atr_period,
                "exit_period": atr_period,
                "enable_bbw_filter": True,
                "enable_volume_filter": True,
                "enable_macro_filter": True,
                "macro_ema_period": lookback_period,
                "allow_long": True,
                "allow_short": True,
                "enable_participation_setup": False,
                "participation_as_entry": True,
                "participation_lookback": 48,
                "participation_volume_multiplier": 1.5,
                "participation_oi_multiplier": 1.02,
                "participation_require_open_interest": False,
                "participation_downtrend_threshold": -0.02,
                "participation_uptrend_threshold": 0.02,
                "participation_choppy_threshold": 0.015,
                "participation_min_price_change": 0.001,
                "enable_take_profit": True,
                "take_profit_r": 2.0,
                "enable_break_even_stop": True,
                "break_even_r": 1.0,
                "max_holding_bars": 24,
                "enable_oi_fade_exit": True,
                "oi_fade_lookback": 3,
                "analysis_timeframe": "1h",
            }
        }

        self._strategy = MacroTrendStrategy(
            name="MacroTrendStrategy",
            events_queue=self._events_queue,
            config=strategy_config,
        )
        self._strategy.set_data_handler(self._data_handler)

        self._execution_handler = SimulatedExecutionHandler(
            data_handler=self._data_handler,
            event_queue=self._events_queue,
            commission_rate=commission_rate,
            slippage_rate=slippage_rate,
        )

        self._data_handler._portfolio = self._portfolio

        self._bars_processed = 0
        self._signals_generated = 0
        self._orders_executed = 0

    def _dispatch_market_event(self, event: MarketEvent) -> None:
        """Dispatch market event to strategy and portfolio.

        Args:
            event: The market event to dispatch.
        """
        self._strategy.on_market_event(event)
        self._portfolio.update_on_market_event(event)

    def _dispatch_signal_event(self, event: SignalEvent) -> None:
        """Dispatch signal event to portfolio for order generation.

        Args:
            event: The signal event to dispatch.
        """
        self._portfolio.generate_order_from_signal(event)
        self._signals_generated += 1

    def _dispatch_order_event(self, event: OrderEvent) -> None:
        """Dispatch order event to execution handler for filling.

        Args:
            event: The order event to dispatch.
        """
        fill_event = self._execution_handler.execute_order(
            order=event,
            fill_timestamp=event.timestamp if hasattr(event, 'timestamp') else None,
        )
        if fill_event:
            self._orders_executed += 1

    def _dispatch_fill_event(self, event: FillEvent) -> None:
        """Dispatch fill event back to portfolio for position update.

        Args:
            event: The fill event to dispatch.
        """
        self._portfolio.update_on_fill_event(event)

    def _process_event(self, event: Event) -> None:
        """Process a single event based on its type.

        Args:
            event: The event to process.
        """
        if isinstance(event, MarketEvent):
            self._dispatch_market_event(event)

        elif isinstance(event, SignalEvent):
            self._dispatch_signal_event(event)

        elif isinstance(event, OrderEvent):
            self._dispatch_order_event(event)

        elif isinstance(event, FillEvent):
            self._dispatch_fill_event(event)

    def run(self) -> dict:
        """Execute the main backtesting loop.

        This method runs the event-driven backtesting engine,
        processing market data and events until all data is consumed.
        """
        print("\n" + "=" * 50)
        print("INITIALIZING BACKTEST ENGINE")
        print("=" * 50)
        print(f"Symbol:              {self._symbol}")
        print(f"Initial Capital:     ${self._initial_capital:,.2f}")
        print(f"Data Source:         {self._csv_path}")
        print("=" * 50 + "\n")

        print("Starting backtest...")
        print("-" * 50)

        while True:
            market_event = self._data_handler.update_bars()

            if market_event is None:
                break

            self._bars_processed += 1

            while not self._events_queue.empty():
                try:
                    event = self._events_queue.get_nowait()
                    if event is not None:
                        self._process_event(event)
                except Exception as e:
                    print(f"Error processing event: {e}")
                    continue

            if self._bars_processed % 1000 == 0:
                print(f"  Processed {self._bars_processed} bars, "
                      f"Equity: ${self._portfolio.total_equity:,.2f}")

        while not self._events_queue.empty():
            try:
                event = self._events_queue.get_nowait()
                if event is not None:
                    self._process_event(event)
            except Exception:
                break

        print("-" * 50)
        print(f"\nBacktest Complete.")
        print(f"Bars Processed:      {self._bars_processed}")
        print(f"Signals Generated:   {self._signals_generated}")
        print(f"Orders Executed:     {self._orders_executed}")
        print(f"Final Position:      {self._portfolio.current_position}")

        stats = self._portfolio.output_summary_stats()
        return {
            "symbol": self._symbol,
            "bars_processed": self._bars_processed,
            "signals_generated": self._signals_generated,
            "orders_executed": self._orders_executed,
            "final_position": self._portfolio.current_position,
            "stats": stats,
        }


def main() -> None:
    """Main entry point for running the backtest."""
    csv_path = "data/crypto_bars.csv"
    symbol = "DEFAULT"
    initial_capital = 10000.0

    try:
        engine = BacktestEngine(
            csv_path=csv_path,
            symbol=symbol,
            initial_capital=initial_capital,
            commission_rate=0.001,
            slippage_rate=0.0005,
            lookback_period=200,
            bbw_percentile=0.20,
            donchian_period=20,
            volume_multiplier=1.5,
            atr_multiplier=3.0,
            atr_period=22,
        )
        engine.run()

    except FileNotFoundError:
        print(f"\nError: Data file not found at '{csv_path}'")
        print("Please ensure the CSV file exists and update the path.")
        sys.exit(1)

    except Exception as e:
        print(f"\nBacktest failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
