"""Strategy module for the event-driven backtesting engine.

This module provides the strategy base class and implementations
for generating trading signals based on market events.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from queue import Queue
from typing import Any, Callable, Dict, Optional

from event import MarketEvent, SignalEvent, SignalType


class Strategy(ABC):
    """Abstract base class for all trading strategies.

    Strategies receive market events and generate signal events
    based on their implemented logic. All strategies must inherit
    from this class and implement the on_market_event method.
    """

    def __init__(self, name: str, events_queue: Queue) -> None:
        """Initialize the strategy.

        Args:
            name: Unique identifier for this strategy instance.
            events_queue: Queue for placing generated SignalEvents.
        """
        self._name = name
        self._events_queue = events_queue
        self._data_handler = None
        self._position_provider: Optional[Callable[[str], float]] = None

    @property
    def name(self) -> str:
        """Get strategy name."""
        return self._name

    def set_data_handler(self, data_handler: Any) -> None:
        """Set the data handler reference for price lookups.

        Args:
            data_handler: Reference to DataHandler instance.
        """
        self._data_handler = data_handler

    @property
    def events_queue(self) -> Queue:
        """Expose the signal queue for live orchestration code."""
        return self._events_queue

    def set_position_provider(self, provider: Callable[[str], float]) -> None:
        """Set a callable used by live trading to report current exposure."""
        self._position_provider = provider

    @abstractmethod
    def on_market_event(self, market_event: MarketEvent) -> None:
        """Process a market event and generate signals if conditions are met.

        Args:
            market_event: The market event containing new price data.
        """
        pass


class MacroTrendStrategy(Strategy):
    """Macro trend-following strategy with volatility squeeze filter.

    This strategy implements a multi-stage filtering system:
    1. Volatility Squeeze: Only trade when Bollinger Band Width (BBW)
       is at its lowest Nth percentile of the lookback period.
    2. Breakout Entry: Price breaks above Donchian high (20-period)
       with volume confirmation (1.5x average).
    3. Parabolic Exit: Trailing stop based on 22-period highest high
       minus 3x ATR (chandelier exit).

    Parameters are configured via hierarchical config dictionary with
    "GLOBAL" fallback and optional symbol-specific overrides.
    """

    def __init__(
        self,
        name: str,
        events_queue: Queue,
        config: Dict[str, Dict[str, Any]],
    ) -> None:
        """Initialize the macro trend strategy with hierarchical config.

        Args:
            name: Strategy identifier.
            events_queue: Queue for placing SignalEvents.
            config: Hierarchical parameter configuration dictionary.
                Must contain "GLOBAL" key with all default parameters.
                Optional symbol-specific keys (e.g., "BTC/USDT") override
                GLOBAL values for that symbol.

                Example config structure:
                {
                    "GLOBAL": {
                        "lookback_period": 200,
                        "bbw_percentile_threshold": 0.20,
                        "donchian_period": 20,
                        "volume_multiplier": 1.5,
                        "atr_multiplier": 3.0,
                        "atr_period": 22,
                        "exit_period": 22,
                        "enable_macro_filter": True,
                        "macro_ema_period": 200,
                    },
                    "BTC/USDT": {
                        "lookback_period": 150,  # Symbol-specific override
                    }
                }
        """
        super().__init__(name, events_queue)

        if "GLOBAL" not in config:
            raise ValueError(
                "Config must contain 'GLOBAL' key with default parameters. "
                f"Received config keys: {list(config.keys())}"
            )

        self._config = config

        self._stop_loss_prices: Dict[str, float] = {}
        self._entry_prices: Dict[str, float] = {}
        self._take_profit_prices: Dict[str, float] = {}
        self._partial_take_profit_prices: Dict[str, float] = {}
        self._partial_take_profit_fractions: Dict[str, float] = {}
        self._partial_take_profit_done: Dict[str, bool] = {}
        self._entry_risks: Dict[str, float] = {}
        self._bars_held: Dict[str, int] = {}
        self._stop_loss_types: Dict[str, str] = {}
        self._atr_multiplier_initial: float = 2.0
        self._atr_multiplier_chandelier: float = 3.0

    def _get_optional_param(self, symbol: str, param_name: str, default: Any) -> Any:
        """Get a config value with a default for optional research features."""
        try:
            return self._get_param(symbol, param_name)
        except ValueError:
            return default

    def _get_param(self, symbol: str, param_name: str) -> Any:
        """Get parameter value with hierarchical fallback.

        This method implements hierarchical parameter routing:
        1. First lookup: config[symbol][param_name] (symbol-specific override)
        2. Second lookup: config['GLOBAL'][param_name] (global default)
        3. If neither found: raise ValueError

        Args:
            symbol: Trading symbol (e.g., "BTC/USDT").
            param_name: Parameter name to retrieve.

        Returns:
            Parameter value.

        Raises:
            ValueError: If parameter not found in either symbol-specific
                or GLOBAL config.
        """
        if symbol in self._config and param_name in self._config[symbol]:
            return self._config[symbol][param_name]

        if param_name in self._config["GLOBAL"]:
            return self._config["GLOBAL"][param_name]

        raise ValueError(
            f"Parameter '{param_name}' not found for symbol '{symbol}' "
            f"and not defined in GLOBAL config. "
            f"Available GLOBAL params: {list(self._config['GLOBAL'].keys())}"
        )

    def on_market_event(self, market_event: MarketEvent) -> None:
        """Process market event and evaluate strategy conditions.

        Args:
            market_event: The market event containing new price data.
        """
        if self._data_handler is None:
            return

        symbol = self._data_handler.symbols[0] if self._data_handler.symbols else "DEFAULT"

        lookback_period = self._get_param(symbol, "lookback_period")

        bars = self._data_handler.get_latest_bars(symbol, lookback_period)
        if len(bars) < lookback_period:
            return

        current_bar = bars[-1]
        current_close = float(current_bar.get("close", 0))
        current_volume = float(current_bar.get("volume", 0))
        current_high = float(current_bar.get("high", 0))
        current_low = float(current_bar.get("low", 0))

        if current_close <= 0 or current_volume <= 0:
            return

        enable_bbw_filter = self._get_param(symbol, "enable_bbw_filter")

        if enable_bbw_filter:
            bbw_value = self._calculate_bbw(symbol, bars)
            is_squeeze = self._check_bbw_squeeze(symbol, bars, bbw_value)
        else:
            is_squeeze = True

        current_position = 0.0
        if self._position_provider is not None:
            current_position = self._position_provider(symbol)
        elif hasattr(self._data_handler, '_portfolio'):
            current_position = self._data_handler._portfolio.current_position

        if current_position != 0:
            self._bars_held[symbol] = self._bars_held.get(symbol, 0) + 1
            self._update_chandelier_stop(symbol, bars, current_position)
            self._check_exit_condition(symbol, bars, current_close, current_position)
        elif is_squeeze:
            self._check_entry_condition(symbol, bars, current_close, current_volume, lookback_period)

    def _get_open_interest(self, bar: Dict[str, Any]) -> Optional[float]:
        """Read open interest from common CSV column names."""
        for key in (
            "open_interest",
            "openInterest",
            "oi",
            "OI",
            "sumOpenInterest",
            "sum_open_interest",
        ):
            value = bar.get(key)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return None
        return None

    def _check_participation_long_setup(self, symbol: str, bars: list) -> bool:
        """Detect volume/price/open-interest participation after weakness.

        The pattern is:
        - prior market was down or choppy
        - current close rises versus previous close
        - current volume surges versus prior average volume
        - open interest rises, when OI data is available or required
        """
        setup_lookback = self._get_optional_param(symbol, "participation_lookback", 48)
        if len(bars) < setup_lookback + 1:
            return False

        prior_bars = bars[-setup_lookback - 1:-1]
        current_bar = bars[-1]
        previous_bar = bars[-2]

        first_close = float(prior_bars[0].get("close", 0.0))
        prior_close = float(prior_bars[-1].get("close", 0.0))
        current_close = float(current_bar.get("close", 0.0))
        previous_close = float(previous_bar.get("close", 0.0))
        current_volume = float(current_bar.get("volume", 0.0))

        if min(first_close, prior_close, current_close, previous_close, current_volume) <= 0:
            return False

        prior_return = (prior_close / first_close) - 1.0
        downtrend_threshold = self._get_optional_param(symbol, "participation_downtrend_threshold", -0.02)
        choppy_threshold = self._get_optional_param(symbol, "participation_choppy_threshold", 0.015)
        was_down_or_choppy = prior_return <= downtrend_threshold or abs(prior_return) <= choppy_threshold

        min_price_change = self._get_optional_param(symbol, "participation_min_price_change", 0.001)
        price_is_rising = current_close >= previous_close * (1.0 + min_price_change)

        volumes = [float(b.get("volume", 0.0)) for b in prior_bars]
        avg_volume = sum(volumes) / len(volumes) if volumes else 0.0
        volume_multiplier = self._get_optional_param(symbol, "participation_volume_multiplier", 1.5)
        volume_is_rising = avg_volume > 0 and current_volume >= avg_volume * volume_multiplier

        require_oi = self._get_optional_param(symbol, "participation_require_open_interest", False)
        oi_multiplier = self._get_optional_param(symbol, "participation_oi_multiplier", 1.02)
        current_oi = self._get_open_interest(current_bar)
        previous_oi = self._get_open_interest(previous_bar)
        prior_ois = [self._get_open_interest(b) for b in prior_bars]
        prior_ois = [value for value in prior_ois if value is not None and value > 0]

        if current_oi is None or previous_oi is None or not prior_ois:
            oi_is_rising = not require_oi
        else:
            avg_oi = sum(prior_ois) / len(prior_ois)
            oi_is_rising = current_oi > previous_oi and current_oi >= avg_oi * oi_multiplier

        return was_down_or_choppy and price_is_rising and volume_is_rising and oi_is_rising

    def _check_participation_short_setup(self, symbol: str, bars: list) -> bool:
        """Detect volume/price/open-interest participation before downside.

        The pattern is the bearish mirror of the long setup:
        - prior market was up or choppy
        - current close falls versus previous close
        - current volume surges versus prior average volume
        - open interest rises, when OI data is available or required
        """
        setup_lookback = self._get_optional_param(symbol, "participation_lookback", 48)
        if len(bars) < setup_lookback + 1:
            return False

        prior_bars = bars[-setup_lookback - 1:-1]
        current_bar = bars[-1]
        previous_bar = bars[-2]

        first_close = float(prior_bars[0].get("close", 0.0))
        prior_close = float(prior_bars[-1].get("close", 0.0))
        current_close = float(current_bar.get("close", 0.0))
        previous_close = float(previous_bar.get("close", 0.0))
        current_volume = float(current_bar.get("volume", 0.0))

        if min(first_close, prior_close, current_close, previous_close, current_volume) <= 0:
            return False

        prior_return = (prior_close / first_close) - 1.0
        uptrend_threshold = self._get_optional_param(symbol, "participation_uptrend_threshold", 0.02)
        choppy_threshold = self._get_optional_param(symbol, "participation_choppy_threshold", 0.015)
        was_up_or_choppy = prior_return >= uptrend_threshold or abs(prior_return) <= choppy_threshold

        min_price_change = self._get_optional_param(symbol, "participation_min_price_change", 0.001)
        price_is_falling = current_close <= previous_close * (1.0 - min_price_change)

        volumes = [float(b.get("volume", 0.0)) for b in prior_bars]
        avg_volume = sum(volumes) / len(volumes) if volumes else 0.0
        volume_multiplier = self._get_optional_param(symbol, "participation_volume_multiplier", 1.5)
        volume_is_rising = avg_volume > 0 and current_volume >= avg_volume * volume_multiplier

        require_oi = self._get_optional_param(symbol, "participation_require_open_interest", False)
        oi_multiplier = self._get_optional_param(symbol, "participation_oi_multiplier", 1.02)
        current_oi = self._get_open_interest(current_bar)
        previous_oi = self._get_open_interest(previous_bar)
        prior_ois = [self._get_open_interest(b) for b in prior_bars]
        prior_ois = [value for value in prior_ois if value is not None and value > 0]

        if current_oi is None or previous_oi is None or not prior_ois:
            oi_is_rising = not require_oi
        else:
            avg_oi = sum(prior_ois) / len(prior_ois)
            oi_is_rising = current_oi > previous_oi and current_oi >= avg_oi * oi_multiplier

        return was_up_or_choppy and price_is_falling and volume_is_rising and oi_is_rising

    def _calculate_bbw(self, symbol: str, bars: list) -> float:
        """Calculate current Bollinger Band Width.

        BBW = (Upper Band - Lower Band) / Middle Band

        Args:
            bars: List of bar dictionaries.

        Returns:
            BBW value as float.
        """
        bbw_period = self._get_param(symbol, "bbw_period")
        if len(bars) < bbw_period:
            return 0.0

        closes = [float(b.get("close", 0)) for b in bars[-bbw_period:]]
        mid_band = sum(closes) / len(closes)

        std_dev = self._calculate_std(closes)

        upper_band = mid_band + 2 * std_dev
        lower_band = mid_band - 2 * std_dev

        if mid_band == 0:
            return 0.0

        bbw = (upper_band - lower_band) / mid_band
        return bbw

    def _calculate_std(self, values: list) -> float:
        """Calculate standard deviation.

        Args:
            values: List of numeric values.

        Returns:
            Standard deviation.
        """
        n = len(values)
        if n < 2:
            return 0.0

        mean = sum(values) / n
        variance = sum((x - mean) ** 2 for x in values) / (n - 1)
        return variance ** 0.5

    def _calculate_atr(self, symbol: str, bars: list) -> float:
        """Calculate Average True Range.

        Args:
            symbol: Trading symbol for parameter lookup.
            bars: List of bar dictionaries.

        Returns:
            ATR value.
        """
        atr_period = self._get_param(symbol, "atr_period")

        if len(bars) < atr_period:
            return 0.0

        true_ranges = []
        for i in range(1, len(bars)):
            high = float(bars[i].get("high", 0))
            low = float(bars[i].get("low", 0))
            prev_close = float(bars[i - 1].get("close", 0))

            tr = max(
                high - low,
                abs(high - prev_close),
                abs(low - prev_close)
            )
            true_ranges.append(tr)

        if len(true_ranges) < atr_period:
            return 0.0

        atr = sum(true_ranges[-atr_period:]) / atr_period
        return atr

    def _calculate_ema(self, symbol: str, bars: list) -> float:
        """Calculate Exponential Moving Average of close prices.

        Args:
            symbol: Trading symbol for parameter lookup.
            bars: List of bar dictionaries.

        Returns:
            EMA value, or 0.0 if insufficient data.
        """
        ema_period = self._get_param(symbol, "macro_ema_period")

        if len(bars) < ema_period:
            return 0.0

        closes = [float(b.get("close", 0)) for b in bars]

        multiplier = 2.0 / (ema_period + 1)

        ema = sum(closes[:ema_period]) / ema_period

        for price in closes[ema_period:]:
            ema = (price - ema) * multiplier + ema

        return ema

    def _check_bbw_squeeze(self, symbol: str, bars: list, current_bbw: float) -> bool:
        """Check if BBW is at lowest percentile threshold.

        Args:
            symbol: Trading symbol for parameter lookup.
            bars: List of all bars.
            current_bbw: Current BBW value.

        Returns:
            True if BBW is at or below threshold percentile.
        """
        lookback_period = self._get_param(symbol, "lookback_period")
        bbw_percentile_threshold = self._get_param(symbol, "bbw_percentile_threshold")

        lookback_bars = bars[-lookback_period:]
        bbw_period = self._get_param(symbol, "bbw_period")
        bbw_values = [
            self._calculate_bbw(symbol, lookback_bars[i - bbw_period + 1:i + 1])
            for i in range(bbw_period - 1, len(lookback_bars) - 1)
        ]

        if len(bbw_values) < 10:
            return False

        sorted_bbw = sorted(bbw_values)
        threshold_index = int(len(sorted_bbw) * bbw_percentile_threshold)
        threshold_value = sorted_bbw[max(0, threshold_index)]

        return current_bbw <= threshold_value

    def _check_entry_condition(
        self,
        symbol: str,
        bars: list,
        current_close: float,
        current_volume: float,
        lookback_period: int
    ) -> None:
        """Check and execute entry conditions.

        Args:
            symbol: Trading symbol.
            bars: Current bar data.
            current_close: Latest closing price.
            current_volume: Latest volume.
            lookback_period: Lookback period for EMA calculation if needed.
        """
        donchian_period = self._get_param(symbol, "donchian_period")
        volume_multiplier = self._get_param(symbol, "volume_multiplier")
        atr_multiplier = self._get_param(symbol, "atr_multiplier")
        enable_volume_filter = self._get_param(symbol, "enable_volume_filter")
        enable_macro_filter = self._get_param(symbol, "enable_macro_filter")
        allow_long = self._get_param(symbol, "allow_long")
        allow_short = self._get_param(symbol, "allow_short")
        enable_participation_setup = self._get_optional_param(symbol, "enable_participation_setup", False)
        participation_as_entry = self._get_optional_param(symbol, "participation_as_entry", True)

        recent_bars = bars[-donchian_period - 1:-1]

        donchian_high = max(float(b.get("high", 0)) for b in recent_bars)
        donchian_low = min(float(b.get("low", 0)) for b in recent_bars)

        atr = self._calculate_atr(symbol, bars)

        if atr <= 0:
            return

        macro_condition_long = True
        macro_condition_short = True
        if enable_macro_filter:
            macro_ema_period = self._get_param(symbol, "macro_ema_period")
            ema_bars_needed = max(lookback_period, macro_ema_period)
            if self._data_handler is not None:
                ema_bars = self._data_handler.get_latest_bars(symbol, ema_bars_needed)
                if len(ema_bars) >= macro_ema_period:
                    ema = self._calculate_ema(symbol, ema_bars)
                    if ema > 0:
                        macro_condition_long = current_close > ema
                        macro_condition_short = current_close < ema

        volume_condition_met = True
        if enable_volume_filter:
            volumes = [float(b.get("volume", 0)) for b in recent_bars]
            avg_volume = sum(volumes) / len(volumes) if volumes else 0
            volume_condition_met = current_volume > avg_volume * volume_multiplier

        donchian_breakout_up = current_close > donchian_high
        donchian_breakout_down = current_close < donchian_low
        participation_long_setup = (
            self._check_participation_long_setup(symbol, bars)
            if enable_participation_setup
            else False
        )
        participation_short_setup = (
            self._check_participation_short_setup(symbol, bars)
            if enable_participation_setup
            else False
        )
        long_trigger = donchian_breakout_up or (participation_as_entry and participation_long_setup)
        short_trigger = donchian_breakout_down or (participation_as_entry and participation_short_setup)
        long_participation_filter_met = (
            (not enable_participation_setup) or participation_long_setup or participation_as_entry
        )
        short_participation_filter_met = (
            (not enable_participation_setup) or participation_short_setup or participation_as_entry
        )

        if allow_long and long_trigger and volume_condition_met and macro_condition_long and long_participation_filter_met:
            initial_stop = current_close - self._atr_multiplier_initial * atr
            entry_risk = current_close - initial_stop
            signal = SignalEvent(
                strategy_id=self._name,
                symbol=symbol,
                datetime=bars[-1].get("timestamp", datetime.now()),
                signal_type=SignalType.LONG,
                strength=1.0,
                stop_price=initial_stop,
            )
            self._events_queue.put(signal)

            self._entry_prices[symbol] = current_close
            self._entry_risks[symbol] = entry_risk
            self._bars_held[symbol] = 0
            self._stop_loss_prices[symbol] = initial_stop
            self._stop_loss_types[symbol] = "initial"
            self._set_take_profit(symbol, current_close, entry_risk, is_long=True)
            self._set_partial_take_profit(symbol, current_close, entry_risk, is_long=True)

        elif allow_short and short_trigger and volume_condition_met and macro_condition_short and short_participation_filter_met:
            initial_stop = current_close + self._atr_multiplier_initial * atr
            entry_risk = initial_stop - current_close
            signal = SignalEvent(
                strategy_id=self._name,
                symbol=symbol,
                datetime=bars[-1].get("timestamp", datetime.now()),
                signal_type=SignalType.SHORT,
                strength=1.0,
                stop_price=initial_stop,
            )
            self._events_queue.put(signal)

            self._entry_prices[symbol] = current_close
            self._entry_risks[symbol] = entry_risk
            self._bars_held[symbol] = 0
            self._stop_loss_prices[symbol] = initial_stop
            self._stop_loss_types[symbol] = "initial"
            self._set_take_profit(symbol, current_close, entry_risk, is_long=False)
            self._set_partial_take_profit(symbol, current_close, entry_risk, is_long=False)

    def _set_take_profit(self, symbol: str, entry_price: float, entry_risk: float, is_long: bool) -> None:
        """Set a fixed R-multiple take-profit level when enabled."""
        if not self._get_optional_param(symbol, "enable_take_profit", True):
            return
        take_profit_r = float(self._get_optional_param(symbol, "take_profit_r", 2.0))
        if entry_risk <= 0 or take_profit_r <= 0:
            return
        if is_long:
            self._take_profit_prices[symbol] = entry_price + take_profit_r * entry_risk
        else:
            self._take_profit_prices[symbol] = entry_price - take_profit_r * entry_risk

    def _set_partial_take_profit(self, symbol: str, entry_price: float, entry_risk: float, is_long: bool) -> None:
        """Set the first partial take-profit level when enabled."""
        partial_r = float(self._get_optional_param(symbol, "partial_take_profit_r", 1.0))
        partial_fraction = float(self._get_optional_param(symbol, "partial_take_profit_fraction", 0.5))
        if entry_risk <= 0 or partial_r <= 0 or partial_fraction <= 0:
            return
        if is_long:
            self._partial_take_profit_prices[symbol] = entry_price + partial_r * entry_risk
        else:
            self._partial_take_profit_prices[symbol] = entry_price - partial_r * entry_risk
        self._partial_take_profit_fractions[symbol] = min(max(partial_fraction, 0.0), 0.95)
        self._partial_take_profit_done[symbol] = False

    def _maybe_move_stop_to_break_even(self, symbol: str, current_close: float, current_position: float) -> None:
        """Move stop to entry once the trade has reached a configured R multiple."""
        if not self._get_optional_param(symbol, "enable_break_even_stop", True):
            return
        entry_price = self._entry_prices.get(symbol)
        entry_risk = self._entry_risks.get(symbol)
        if entry_price is None or entry_risk is None or entry_risk <= 0:
            return
        break_even_r = float(self._get_optional_param(symbol, "break_even_r", 1.0))
        break_even_offset_r = float(self._get_optional_param(symbol, "break_even_offset_r", 0.0))
        if break_even_r <= 0:
            return

        if current_position > 0:
            reached = current_close >= entry_price + break_even_r * entry_risk
            adjusted_stop = entry_price + break_even_offset_r * entry_risk
            if reached and self._stop_loss_prices.get(symbol, 0.0) < adjusted_stop:
                self._stop_loss_prices[symbol] = adjusted_stop
                self._stop_loss_types[symbol] = "break_even"
        elif current_position < 0:
            reached = current_close <= entry_price - break_even_r * entry_risk
            existing_stop = self._stop_loss_prices.get(symbol)
            adjusted_stop = entry_price - break_even_offset_r * entry_risk
            if reached and existing_stop is not None and existing_stop > adjusted_stop:
                self._stop_loss_prices[symbol] = adjusted_stop
                self._stop_loss_types[symbol] = "break_even"

    def _maybe_take_partial_profit(self, symbol: str, current_close: float, current_position: float) -> None:
        """Emit a partial exit once the first target is reached."""
        partial_price = self._partial_take_profit_prices.get(symbol)
        partial_fraction = self._partial_take_profit_fractions.get(symbol, 0.0)
        already_done = self._partial_take_profit_done.get(symbol, False)
        entry_price = self._entry_prices.get(symbol)
        entry_risk = self._entry_risks.get(symbol)
        if partial_price is None or already_done or partial_fraction <= 0:
            return
        if entry_price is None or entry_risk is None or entry_risk <= 0:
            return

        reached = (
            current_position > 0 and current_close >= partial_price
        ) or (
            current_position < 0 and current_close <= partial_price
        )
        if not reached:
            return

        signal = SignalEvent(
            strategy_id=self._name,
            symbol=symbol,
            datetime=datetime.now(),
            signal_type=SignalType.EXIT,
            strength=partial_fraction,
            exit_reason="PARTIAL_TAKE_PROFIT",
        )
        self._events_queue.put(signal)
        self._partial_take_profit_done[symbol] = True
        self._stop_loss_types[symbol] = "break_even"
        break_even_offset_r = float(self._get_optional_param(symbol, "break_even_offset_r", 0.0))
        if current_position > 0:
            self._stop_loss_prices[symbol] = max(
                self._stop_loss_prices.get(symbol, entry_price),
                entry_price + break_even_offset_r * entry_risk,
            )
        else:
            self._stop_loss_prices[symbol] = min(
                self._stop_loss_prices.get(symbol, entry_price),
                entry_price - break_even_offset_r * entry_risk,
            )

    def _check_oi_fade_exit(self, symbol: str, bars: list, current_position: float) -> bool:
        """Exit when participation fades after entry."""
        if not self._get_optional_param(symbol, "enable_oi_fade_exit", True):
            return False
        lookback = int(self._get_optional_param(symbol, "oi_fade_lookback", 3))
        if lookback < 2 or len(bars) < lookback:
            return False

        recent = bars[-lookback:]
        ois = [self._get_open_interest(bar) for bar in recent]
        if any(value is None or value <= 0 for value in ois):
            return False
        oi_falling = all(float(ois[i]) < float(ois[i - 1]) for i in range(1, len(ois)))
        if not oi_falling:
            return False

        current_close = float(recent[-1].get("close", 0.0))
        previous_close = float(recent[-2].get("close", 0.0))
        if min(current_close, previous_close) <= 0:
            return False
        if current_position > 0:
            return current_close <= previous_close
        if current_position < 0:
            return current_close >= previous_close
        return False

    def _clear_position_state(self, symbol: str) -> None:
        """Clear per-symbol trade state after an exit signal."""
        for store in (
            self._stop_loss_prices,
            self._entry_prices,
            self._take_profit_prices,
            self._partial_take_profit_prices,
            self._partial_take_profit_fractions,
            self._partial_take_profit_done,
            self._entry_risks,
            self._bars_held,
            self._stop_loss_types,
        ):
            store.pop(symbol, None)

    def _emit_exit(self, symbol: str, reason: str) -> None:
        signal = SignalEvent(
            strategy_id=self._name,
            symbol=symbol,
            datetime=datetime.now(),
            signal_type=SignalType.EXIT,
            strength=1.0,
            exit_reason=reason,
        )
        self._events_queue.put(signal)
        self._clear_position_state(symbol)

    def _check_exit_condition(self, symbol: str, bars: list, current_close: float, current_position: float) -> None:
        """Check and execute exit (stop loss) conditions.

        Chandelier Exit for long positions:
        Stop = Highest High (22-period) - 3 * ATR

        Args:
            symbol: Trading symbol.
            current_close: Latest closing price.
            current_position: Current position size.
        """
        if symbol not in self._stop_loss_prices:
            return

        stop_price = self._stop_loss_prices[symbol]
        self._maybe_take_partial_profit(symbol, current_close, current_position)
        self._maybe_move_stop_to_break_even(symbol, current_close, current_position)
        stop_price = self._stop_loss_prices[symbol]

        should_exit = False
        exit_reason = ""

        take_profit = self._take_profit_prices.get(symbol)
        if take_profit is not None:
            if current_position > 0 and current_close >= take_profit:
                should_exit = True
                exit_reason = "TAKE_PROFIT"
            elif current_position < 0 and current_close <= take_profit:
                should_exit = True
                exit_reason = "TAKE_PROFIT"

        max_holding_bars = int(self._get_optional_param(symbol, "max_holding_bars", 24))
        if not should_exit and max_holding_bars > 0 and self._bars_held.get(symbol, 0) >= max_holding_bars:
            should_exit = True
            exit_reason = "TIME_EXIT"

        if not should_exit and self._check_oi_fade_exit(symbol, bars, current_position):
            should_exit = True
            exit_reason = "OI_FADE"

        if not should_exit and current_position > 0 and current_close < stop_price:
            should_exit = True
        elif not should_exit and current_position < 0 and current_close > stop_price:
            should_exit = True

        if should_exit and not exit_reason:
            stop_type = self._stop_loss_types.get(symbol, "unknown")
            if stop_type == "initial":
                exit_reason = "STOP_LOSS_INITIAL"
            elif stop_type == "chandelier":
                exit_reason = "STOP_LOSS_CHANDELIER"
            elif stop_type == "break_even":
                exit_reason = "BREAK_EVEN_STOP"
            else:
                exit_reason = "STOP_LOSS_UNKNOWN"

        if should_exit:
            self._emit_exit(symbol, exit_reason)

    def _update_chandelier_stop(self, symbol: str, bars: list, current_position: float) -> None:
        """Update chandelier trailing stop based on highest high.

        After initial stop, switch to chandelier exit:
        Long: Stop = Highest High (22-period) - 3 * ATR

        Args:
            symbol: Trading symbol.
            bars: Current bar data.
            current_position: Current position size.
        """
        exit_period = self._get_param(symbol, "exit_period")
        atr_multiplier = self._get_param(symbol, "atr_multiplier")
        atr = self._calculate_atr(symbol, bars)

        if atr <= 0:
            return

        recent_bars = bars[-exit_period:]
        highest_high = max(float(b.get("high", 0)) for b in recent_bars)
        lowest_low = min(float(b.get("low", 0)) for b in recent_bars)

        if current_position > 0:
            new_stop = highest_high - atr_multiplier * atr
            if symbol in self._stop_loss_prices:
                if new_stop > self._stop_loss_prices[symbol]:
                    self._stop_loss_prices[symbol] = new_stop
                    self._stop_loss_types[symbol] = "chandelier"
        elif current_position < 0:
            new_stop = lowest_low + atr_multiplier * atr
            if symbol in self._stop_loss_prices:
                if new_stop < self._stop_loss_prices[symbol]:
                    self._stop_loss_prices[symbol] = new_stop
                    self._stop_loss_types[symbol] = "chandelier"
