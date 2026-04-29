"""Optimizer module for grid search and parameter plateau evaluation.

This module provides tools for optimizing strategy parameters using grid search,
evaluating parameter neighborhoods for robustness, and detecting overfitting
through in-sample (IS) and out-of-sample (OOS) testing.
"""

import itertools
import csv
import hashlib
import json
import numpy as np
import polars as pl
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from data import HistoricCSVDataHandler
from portfolio import Portfolio
from strategy import MacroTrendStrategy
from execution import SimulatedExecutionHandler
from event import MarketEvent, SignalEvent, OrderEvent, FillEvent


@dataclass
class BacktestResult:
    """Container for backtest performance metrics.

    Attributes:
        params: Parameter dictionary used for this backtest.
        final_equity: Final account equity.
        total_return: Total return as decimal.
        annualized_return: Annualized return as decimal.
        max_drawdown: Maximum drawdown as decimal (negative).
        sharpe_ratio: Sharpe ratio (assuming risk-free rate = 0).
        win_rate: Win rate of trades.
        trade_count: Total number of trades executed.
        equity_curve: List of equity values over time.
    """
    params: Dict[str, Any]
    final_equity: float
    total_return: float
    annualized_return: float
    max_drawdown: float
    sharpe_ratio: float
    win_rate: float
    trade_count: int
    robust_score: float
    equity_curve: List[float] = field(default_factory=list)


@dataclass
class WalkForwardWindowResult:
    """Result for one train/test walk-forward window."""
    symbol: str
    window_index: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    selected_params: Dict[str, Any]
    train_return: float
    train_sharpe: float
    train_max_drawdown: float
    train_trades: int
    train_robust_score: float
    test_return: float
    test_sharpe: float
    test_max_drawdown: float
    test_trades: int
    test_robust_score: float


@dataclass
class WalkForwardSymbolSummary:
    """Aggregated walk-forward performance for one symbol."""
    symbol: str
    window_count: int
    positive_window_rate: float
    compounded_oos_return: float
    average_oos_return: float
    average_oos_sharpe: float
    worst_oos_drawdown: float
    total_oos_trades: int
    stability_score: float
    windows: List[WalkForwardWindowResult] = field(default_factory=list)


@dataclass
class ParameterGrid:
    """Definition of parameter grid for optimization.

    Attributes:
        lookback_period: Range for Bollinger Band lookback period.
        bbw_percentile: Range for BBW percentile threshold.
        donchian_period: Range for Donchian channel period.
        volume_multiplier: Range for volume confirmation multiplier.
        atr_multiplier: Range for ATR stop loss multiplier.
        atr_period: Range for ATR calculation period.
    """
    lookback_period: List[int] = field(default_factory=lambda: [100, 150, 200])
    bbw_percentile: List[float] = field(default_factory=lambda: [0.10, 0.15, 0.20, 0.25])
    donchian_period: List[int] = field(default_factory=lambda: [15, 20, 25, 30])
    volume_multiplier: List[float] = field(default_factory=lambda: [1.2, 1.5, 1.8, 2.0])
    atr_multiplier: List[float] = field(default_factory=lambda: [2.0, 3.0, 4.0])
    atr_period: List[int] = field(default_factory=lambda: [14, 22, 30])

    def to_dict(self) -> Dict[str, List]:
        """Convert grid to dictionary format."""
        return {
            "lookback_period": self.lookback_period,
            "bbw_percentile": self.bbw_percentile,
            "donchian_period": self.donchian_period,
            "volume_multiplier": self.volume_multiplier,
            "atr_multiplier": self.atr_multiplier,
            "atr_period": self.atr_period,
        }

    def generate_combinations(self) -> List[Dict[str, Any]]:
        """Generate all parameter combinations using itertools.product.

        Returns:
            List of parameter dictionaries, one for each combination.
        """
        keys = list(self.to_dict().keys())
        values = list(self.to_dict().values())
        combinations = list(itertools.product(*values))
        return [dict(zip(keys, combo)) for combo in combinations]


def _read_csv_with_symbol(csv_path: str) -> pl.DataFrame:
    """Read a CSV and add DEFAULT symbol when the file is single-instrument."""
    df = pl.read_csv(csv_path, try_parse_dates=True, infer_schema_length=10000)
    if "symbol" not in df.columns:
        df = df.with_columns(pl.lit("DEFAULT").alias("symbol"))
    if "timestamp" in df.columns:
        df = df.sort(["symbol", "timestamp"])
    elif "datetime" in df.columns:
        df = df.rename({"datetime": "timestamp"}).sort(["symbol", "timestamp"])
    return df


def _available_symbols_from_df(df: pl.DataFrame) -> List[str]:
    return sorted(str(s) for s in df["symbol"].unique().to_list())


def _filter_symbol_df(df: pl.DataFrame, symbol: str) -> pl.DataFrame:
    return df.filter(pl.col("symbol") == symbol).sort("timestamp")


def _direction_variants(base_params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Expand one parameter set into both/long-only/short-only variants."""
    variants = []
    for mode, allow_long, allow_short in (
        ("both", True, True),
        ("long-only", True, False),
        ("short-only", False, True),
    ):
        params = dict(base_params)
        params["mode"] = mode
        params["allow_long"] = allow_long
        params["allow_short"] = allow_short
        variants.append(params)
    return variants


def _participation_variants(base_params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Expand a parameter set into baseline and volume/OI participation setup."""
    baseline = dict(base_params)
    baseline["participation_mode"] = "off"
    baseline["enable_participation_setup"] = False

    variants = [baseline]
    for mode, require_oi in (
        ("volume-price", False),
        ("volume-price-oi", True),
    ):
        participation = dict(base_params)
        participation["participation_mode"] = mode
        participation["enable_participation_setup"] = True
        participation["participation_as_entry"] = True
        participation["participation_lookback"] = participation.get("participation_lookback", 48)
        participation["participation_volume_multiplier"] = participation.get("participation_volume_multiplier", 1.5)
        participation["participation_oi_multiplier"] = participation.get("participation_oi_multiplier", 1.02)
        participation["participation_require_open_interest"] = require_oi
        participation["participation_downtrend_threshold"] = participation.get("participation_downtrend_threshold", -0.02)
        participation["participation_choppy_threshold"] = participation.get("participation_choppy_threshold", 0.015)
        participation["participation_min_price_change"] = participation.get("participation_min_price_change", 0.001)
        variants.append(participation)

    return variants


def generate_walk_forward_grid(
    param_grid: ParameterGrid,
    include_direction_modes: bool = True,
    include_participation_modes: bool = True,
) -> List[Dict[str, Any]]:
    """Generate walk-forward parameter combinations."""
    combinations = param_grid.generate_combinations()
    if include_participation_modes:
        expanded_by_participation = []
        for params in combinations:
            expanded_by_participation.extend(_participation_variants(params))
        combinations = expanded_by_participation

    if not include_direction_modes:
        return combinations

    expanded = []
    for params in combinations:
        expanded.extend(_direction_variants(params))
    return expanded


def compact_walk_forward_grid() -> ParameterGrid:
    """A small default grid that is practical for local GUI/desktop runs."""
    return ParameterGrid(
        lookback_period=[100, 200],
        bbw_percentile=[0.20, 0.30],
        donchian_period=[15, 20],
        volume_multiplier=[1.2, 1.5],
        atr_multiplier=[2.0],
        atr_period=[14, 22],
    )


def quick_walk_forward_grid() -> ParameterGrid:
    """A tiny grid for fast smoke tests and GUI sanity checks."""
    return ParameterGrid(
        lookback_period=[100],
        bbw_percentile=[0.30],
        donchian_period=[20],
        volume_multiplier=[1.2],
        atr_multiplier=[2.0],
        atr_period=[14],
    )


def generate_oi_participation_grid() -> List[Dict[str, Any]]:
    """Generate a focused grid for the volume/price/open-interest long setup."""
    base = {
        "lookback_period": 100,
        "bbw_period": 20,
        "bbw_percentile": 0.30,
        "donchian_period": 20,
        "volume_multiplier": 1.0,
        "atr_multiplier": 2.0,
        "atr_period": 14,
        "risk_per_trade": 0.02,
        "enable_bbw_filter": False,
        "enable_volume_filter": False,
        "enable_macro_filter": False,
        "macro_ema_period": 100,
        "allow_long": True,
        "allow_short": False,
        "mode": "long-only",
        "participation_mode": "volume-price-oi",
        "enable_participation_setup": True,
        "participation_as_entry": True,
        "participation_require_open_interest": True,
        "participation_downtrend_threshold": -0.02,
        "participation_choppy_threshold": 0.015,
        "enable_take_profit": True,
        "take_profit_r": 2.0,
        "enable_break_even_stop": True,
        "break_even_r": 1.0,
        "break_even_offset_r": 0.0,
        "partial_take_profit_r": 1.0,
        "partial_take_profit_fraction": 0.5,
        "max_holding_bars": 24,
        "enable_oi_fade_exit": True,
        "oi_fade_lookback": 3,
    }

    combinations = []
    for lookback, vol_mult, oi_mult, min_price_change, choppy_threshold, take_profit_r, partial_take_profit_r, partial_take_profit_fraction, break_even_r, break_even_offset_r, max_holding_bars, enable_oi_fade_exit in itertools.product(
        [16, 24, 48],
        [1.2, 1.5, 2.0],
        [1.0, 1.01, 1.02, 1.05],
        [0.0005, 0.001, 0.002],
        [0.01, 0.015, 0.025],
        [1.5, 2.0],
        [0.8, 1.0, 1.2],
        [0.4, 0.5],
        [0.8, 1.0],
        [0.0, 0.1],
        [12, 24],
        [False, True],
    ):
        params = dict(base)
        params.update({
            "participation_lookback": lookback,
            "participation_volume_multiplier": vol_mult,
            "participation_oi_multiplier": oi_mult,
            "participation_min_price_change": min_price_change,
            "participation_choppy_threshold": choppy_threshold,
            "take_profit_r": take_profit_r,
            "partial_take_profit_r": partial_take_profit_r,
            "partial_take_profit_fraction": partial_take_profit_fraction,
            "break_even_r": break_even_r,
            "break_even_offset_r": break_even_offset_r,
            "max_holding_bars": max_holding_bars,
            "enable_oi_fade_exit": enable_oi_fade_exit,
        })
        combinations.append(params)

    return combinations


def generate_oi_short_participation_grid() -> List[Dict[str, Any]]:
    """Generate a focused grid for the bearish volume/price/OI setup."""
    base = {
        "lookback_period": 100,
        "bbw_period": 20,
        "bbw_percentile": 0.30,
        "donchian_period": 20,
        "volume_multiplier": 1.0,
        "atr_multiplier": 2.0,
        "atr_period": 14,
        "risk_per_trade": 0.02,
        "enable_bbw_filter": False,
        "enable_volume_filter": False,
        "enable_macro_filter": False,
        "macro_ema_period": 100,
        "allow_long": False,
        "allow_short": True,
        "mode": "short-only",
        "participation_mode": "volume-price-oi-short",
        "enable_participation_setup": True,
        "participation_as_entry": True,
        "participation_require_open_interest": True,
        "participation_uptrend_threshold": 0.02,
        "participation_choppy_threshold": 0.015,
        "enable_take_profit": True,
        "take_profit_r": 2.0,
        "enable_break_even_stop": True,
        "break_even_r": 1.0,
        "break_even_offset_r": 0.0,
        "partial_take_profit_r": 1.0,
        "partial_take_profit_fraction": 0.5,
        "max_holding_bars": 24,
        "enable_oi_fade_exit": True,
        "oi_fade_lookback": 3,
    }

    combinations = []
    for lookback, vol_mult, oi_mult, min_price_change, choppy_threshold, take_profit_r, partial_take_profit_r, partial_take_profit_fraction, break_even_r, break_even_offset_r, max_holding_bars, enable_oi_fade_exit in itertools.product(
        [16, 24, 48],
        [1.2, 1.5, 2.0],
        [1.0, 1.01, 1.02, 1.05],
        [0.0005, 0.001, 0.002],
        [0.01, 0.015, 0.025],
        [1.5, 2.0],
        [0.8, 1.0, 1.2],
        [0.4, 0.5],
        [0.8, 1.0],
        [0.0, 0.1],
        [12, 24],
        [False, True],
    ):
        params = dict(base)
        params.update({
            "participation_lookback": lookback,
            "participation_volume_multiplier": vol_mult,
            "participation_oi_multiplier": oi_mult,
            "participation_min_price_change": min_price_change,
            "participation_choppy_threshold": choppy_threshold,
            "take_profit_r": take_profit_r,
            "partial_take_profit_r": partial_take_profit_r,
            "partial_take_profit_fraction": partial_take_profit_fraction,
            "break_even_r": break_even_r,
            "break_even_offset_r": break_even_offset_r,
            "max_holding_bars": max_holding_bars,
            "enable_oi_fade_exit": enable_oi_fade_exit,
        })
        combinations.append(params)

    return combinations


def recommended_oi_participation_params(symbol: Optional[str] = None) -> Dict[str, Any]:
    """Return current recommended 1h OI participation parameters.

    These are based on the first successful 1h walk-forward pass and should be
    treated as research defaults, not production guarantees.
    """
    params = {
        "lookback_period": 100,
        "bbw_period": 20,
        "bbw_percentile": 0.30,
        "donchian_period": 20,
        "volume_multiplier": 1.0,
        "atr_multiplier": 2.0,
        "atr_period": 14,
        "risk_per_trade": 0.02,
        "enable_bbw_filter": False,
        "enable_volume_filter": False,
        "enable_macro_filter": False,
        "macro_ema_period": 100,
        "allow_long": True,
        "allow_short": False,
        "mode": "long-only",
        "participation_mode": "volume-price-oi",
        "enable_participation_setup": True,
        "participation_as_entry": True,
        "participation_require_open_interest": True,
        "participation_lookback": 16,
        "participation_volume_multiplier": 1.2,
        "participation_oi_multiplier": 1.0,
        "participation_downtrend_threshold": -0.02,
        "participation_choppy_threshold": 0.01,
        "participation_min_price_change": 0.0005,
        "enable_take_profit": True,
        "take_profit_r": 2.0,
        "enable_break_even_stop": True,
        "break_even_r": 1.0,
        "break_even_offset_r": 0.0,
        "partial_take_profit_r": 1.0,
        "partial_take_profit_fraction": 0.5,
        "max_holding_bars": 24,
        "enable_oi_fade_exit": True,
        "oi_fade_lookback": 3,
        "analysis_timeframe": "1h",
    }

    overrides = {
        "ETH/USDT:USDT": {
            "participation_lookback": 24,
            "participation_volume_multiplier": 1.2,
            "participation_oi_multiplier": 1.0,
        },
        "SOL/USDT:USDT": {
            "participation_lookback": 24,
            "participation_volume_multiplier": 1.5,
            "participation_oi_multiplier": 1.0,
        },
        "LINK/USDT:USDT": {
            "participation_lookback": 16,
            "participation_volume_multiplier": 1.2,
            "participation_oi_multiplier": 1.02,
        },
        "BTC/USDT:USDT": {
            "participation_lookback": 16,
            "participation_volume_multiplier": 1.2,
            "participation_oi_multiplier": 1.01,
        },
    }

    if symbol in overrides:
        params.update(overrides[symbol])
    return params


def _window_slices(
    df: pl.DataFrame,
    train_size: int,
    test_size: int,
    step_size: int,
) -> List[Tuple[int, pl.DataFrame, pl.DataFrame]]:
    """Create rolling train/test windows from one symbol's DataFrame."""
    windows = []
    start = 0
    window_index = 0
    n_rows = len(df)

    while start + train_size + test_size <= n_rows:
        train_df = df[start:start + train_size]
        test_df = df[start + train_size:start + train_size + test_size]
        windows.append((window_index, train_df, test_df))
        window_index += 1
        start += step_size

    return windows


def _clean_params_for_strategy(params: Dict[str, Any]) -> Dict[str, Any]:
    """Remove reporting-only keys before passing params into backtests."""
    cleaned = dict(params)
    cleaned.pop("mode", None)
    cleaned.pop("participation_mode", None)
    return cleaned


def run_single_backtest(
    csv_path: str,
    symbol: str,
    initial_capital: float,
    params: Dict[str, Any],
    data_df: Optional[pl.DataFrame] = None,
) -> Optional[BacktestResult]:
    """Run a single backtest with given parameters.

    Args:
        csv_path: Path to CSV data file.
        symbol: Trading symbol.
        initial_capital: Starting capital.
        params: Strategy parameters.
        data_df: Optional pre-loaded Polars DataFrame to avoid reloading.

    Returns:
        BacktestResult if successful, None otherwise.
    """
    from queue import Queue
    import tempfile
    import os

    events_queue: Queue = Queue()

    if data_df is not None:
        temp_csv = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False)
        data_df.write_csv(temp_csv.name)
        temp_csv.close()
        data_handler = HistoricCSVDataHandler(temp_csv.name, events_queue, symbol=symbol)
        os.unlink(temp_csv.name)
    else:
        data_handler = HistoricCSVDataHandler(csv_path, events_queue, symbol=symbol)

    symbol = data_handler.symbols[0] if data_handler.symbols else symbol

    portfolio = Portfolio(
        initial_capital,
        symbol,
        events_queue,
        verbose=False,
        risk_per_trade=params.get("risk_per_trade", 0.02),
        max_position_fraction=params.get("max_position_fraction", 0.95),
    )
    portfolio.update_data_handler(data_handler)

    strategy_config = {
        "GLOBAL": {
            "lookback_period": params.get("lookback_period", 200),
            "bbw_period": params.get("bbw_period", 20),
            "bbw_percentile_threshold": params.get("bbw_percentile", 0.20),
            "donchian_period": params.get("donchian_period", 20),
            "volume_multiplier": params.get("volume_multiplier", 1.5),
            "atr_multiplier": params.get("atr_multiplier", 3.0),
            "atr_period": params.get("atr_period", 22),
            "exit_period": params.get("atr_period", 22),
            "enable_bbw_filter": params.get("enable_bbw_filter", True),
            "enable_volume_filter": params.get("enable_volume_filter", True),
            "enable_macro_filter": params.get("enable_macro_filter", True),
            "macro_ema_period": params.get("macro_ema_period", 200),
            "allow_long": params.get("allow_long", True),
            "allow_short": params.get("allow_short", True),
            "enable_participation_setup": params.get("enable_participation_setup", False),
            "participation_as_entry": params.get("participation_as_entry", True),
            "participation_lookback": params.get("participation_lookback", 48),
            "participation_volume_multiplier": params.get("participation_volume_multiplier", 1.5),
            "participation_oi_multiplier": params.get("participation_oi_multiplier", 1.02),
            "participation_require_open_interest": params.get("participation_require_open_interest", False),
            "participation_downtrend_threshold": params.get("participation_downtrend_threshold", -0.02),
            "participation_uptrend_threshold": params.get("participation_uptrend_threshold", 0.02),
            "participation_choppy_threshold": params.get("participation_choppy_threshold", 0.015),
            "participation_min_price_change": params.get("participation_min_price_change", 0.001),
            "enable_take_profit": params.get("enable_take_profit", True),
            "take_profit_r": params.get("take_profit_r", 2.0),
            "enable_break_even_stop": params.get("enable_break_even_stop", True),
            "break_even_r": params.get("break_even_r", 1.0),
            "break_even_offset_r": params.get("break_even_offset_r", 0.0),
            "partial_take_profit_r": params.get("partial_take_profit_r", 1.0),
            "partial_take_profit_fraction": params.get("partial_take_profit_fraction", 0.5),
            "max_holding_bars": params.get("max_holding_bars", 24),
            "enable_oi_fade_exit": params.get("enable_oi_fade_exit", True),
            "oi_fade_lookback": params.get("oi_fade_lookback", 3),
            "analysis_timeframe": params.get("analysis_timeframe", "1h"),
        }
    }

    strategy = MacroTrendStrategy(
        name="OptimizerStrategy",
        events_queue=events_queue,
        config=strategy_config,
    )
    strategy.set_data_handler(data_handler)

    execution_handler = SimulatedExecutionHandler(
        data_handler=data_handler,
        event_queue=events_queue,
        commission_rate=0.001,
        slippage_rate=0.0005,
    )

    data_handler._portfolio = portfolio

    bars_processed = 0
    signals_generated = 0
    trades = []

    while True:
        market_event = data_handler.update_bars()
        if market_event is None:
            break

        bars_processed += 1

        strategy.on_market_event(market_event)
        portfolio.update_on_market_event(market_event)

        while not events_queue.empty():
            try:
                event = events_queue.get_nowait()
                if isinstance(event, SignalEvent):
                    signals_generated += 1
                    portfolio.generate_order_from_signal(event)
                elif isinstance(event, OrderEvent):
                    execution_handler.execute_order(
                        order=event,
                        fill_timestamp=event.timestamp if hasattr(event, 'timestamp') else None,
                    )
                elif isinstance(event, FillEvent):
                    portfolio.update_on_fill_event(event)
                    trades.append({
                        "timestamp": event.timeindex,
                        "direction": event.direction,
                        "fill_cost": event.fill_cost,
                        "quantity": event.quantity,
                    })
            except Exception:
                break

    equity_curve = portfolio.create_equity_curve()
    if equity_curve.is_empty():
        return None

    equity_values = equity_curve["equity"].to_list()
    equity_array = np.array(equity_values)

    final_equity = float(equity_array[-1])
    total_return = (final_equity - initial_capital) / initial_capital

    if len(equity_values) > 1:
        timestamps = equity_curve["timestamp"].to_numpy()
        time_diffs = np.diff(timestamps.astype('datetime64[s]').astype(float))
        total_days = time_diffs.sum() / 86400.0
        years = total_days / 365.25 if total_days > 0 else 1.0
        annualized_return = (1 + total_return) ** (1 / years) - 1

        running_max = np.maximum.accumulate(equity_array)
        drawdowns = (equity_array - running_max) / running_max
        max_drawdown = float(np.min(drawdowns))

        returns = np.diff(equity_array) / equity_array[:-1]
        returns = np.insert(returns, 0, 0.0)
        mean_ret = np.mean(returns)
        std_ret = np.std(returns)
        sharpe_ratio = (mean_ret / std_ret) * np.sqrt(365.25 * 24) if std_ret > 0 else 0.0
    else:
        annualized_return = 0.0
        max_drawdown = 0.0
        sharpe_ratio = 0.0

    win_rate = 0.0
    if len(trades) >= 2:
        realized_pnls = []
        for i in range(1, len(trades)):
            if trades[i]["direction"] != trades[i-1]["direction"]:
                pnl = (trades[i]["fill_cost"] - trades[i-1]["fill_cost"]) * trades[i]["quantity"]
                realized_pnls.append(pnl)
        if realized_pnls:
            wins = sum(1 for p in realized_pnls if p > 0)
            win_rate = wins / len(realized_pnls)

    sample_factor = min(1.0, len(trades) / 50.0)
    robust_score = sample_factor * (
        sharpe_ratio
        + total_return
        - abs(max_drawdown) * 2.0
    )

    return BacktestResult(
        params=params,
        final_equity=final_equity,
        total_return=total_return,
        annualized_return=annualized_return,
        max_drawdown=max_drawdown,
        sharpe_ratio=sharpe_ratio,
        win_rate=win_rate,
        trade_count=len(trades),
        robust_score=robust_score,
        equity_curve=equity_values,
    )


def split_train_test(
    data_df: pl.DataFrame,
    train_ratio: float = 0.7,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """Split data into training (IS) and testing (OOS) sets.

    Args:
        data_df: Full dataset as Polars DataFrame.
        train_ratio: Ratio of data to use for training (default 0.7).

    Returns:
        Tuple of (train_df, test_df).
    """
    n = len(data_df)
    split_idx = int(n * train_ratio)
    train_df = data_df[:split_idx]
    test_df = data_df[split_idx:]
    return train_df, test_df


def evaluate_parameter_plateau(
    results: List[BacktestResult],
    top_n: int = 10,
) -> Dict[str, Any]:
    """Evaluate if top parameter combinations form a robust plateau.

    This function analyzes the top N parameter combinations to determine
    if they are clustered together (robust) or isolated (potentially
    overfit to noise).

    Args:
        results: List of BacktestResult from grid search.
        top_n: Number of top results to analyze (default 10).

    Returns:
        Dictionary containing plateau analysis.
    """
    if len(results) < top_n:
        top_n = len(results)

    sorted_results = sorted(results, key=lambda x: x.robust_score, reverse=True)
    top_results = sorted_results[:top_n]

    param_keys = list(top_results[0].params.keys())
    param_ranges = {}

    for key in param_keys:
        values = [r.params[key] for r in top_results]
        param_ranges[key] = {
            "min": min(values),
            "max": max(values),
            "spread": max(values) - min(values),
        }

    neighborhood_sharpes = []
    for i, result in enumerate(top_results):
        neighbor_count = 0
        neighbor_sharpes = []
        for j, other in enumerate(top_results):
            if i == j:
                continue
            is_adjacent = True
            for key in param_keys:
                diff = abs(result.params[key] - other.params[key])
                spread = param_ranges[key]["spread"]
                if spread > 0 and diff > spread:
                    is_adjacent = False
                    break
            if is_adjacent:
                neighbor_count += 1
                neighbor_sharpes.append(other.sharpe_ratio)
        neighborhood_sharpes.append(neighbor_sharpes)

    avg_neighborhood_sharpe = []
    for ns in neighborhood_sharpes:
        if ns:
            avg_neighborhood_sharpe.append(np.mean(ns))
        else:
            avg_neighborhood_sharpe.append(0.0)

    best_result = top_results[0]
    best_avg_neighbor_sharpe = avg_neighborhood_sharpe[0]

    is_island = best_avg_neighbor_sharpe < 0

    return {
        "top_results": top_results,
        "best_params": best_result.params,
        "best_sharpe": best_result.sharpe_ratio,
        "best_robust_score": best_result.robust_score,
        "is_island": is_island,
        "island_warning": (
            "OVERFITTING WARNING: Best parameters appear to be an island! "
            "All neighboring parameter combinations have significantly lower Sharpe ratios. "
            "This suggests the optimal parameters may be overfit to noise in the in-sample data."
        ) if is_island else None,
        "param_ranges": param_ranges,
        "avg_neighborhood_sharpes": avg_neighborhood_sharpe,
        "neighborhood_coherence": np.std(avg_neighborhood_sharpe) < 0.5,
    }


def run_grid_search(
    csv_path: str,
    symbol: str,
    initial_capital: float,
    param_grid: ParameterGrid,
    train_ratio: float = 0.7,
    max_workers: int = 4,
    min_trades: int = 5,
) -> Dict[str, Any]:
    """Run grid search optimization with plateau evaluation.

    Args:
        csv_path: Path to CSV data file.
        symbol: Trading symbol.
        initial_capital: Starting capital.
        param_grid: ParameterGrid defining search space.
        train_ratio: Ratio for train/test split (default 0.7).
        max_workers: Maximum parallel workers (default 4).
        min_trades: Minimum trades required for valid result (default 5).

    Returns:
        Dictionary containing optimization results and analysis.
    """
    print("\n" + "=" * 60)
    print("GRID SEARCH OPTIMIZATION")
    print("=" * 60)

    full_df = pl.read_csv(csv_path, try_parse_dates=True, infer_schema_length=10000)
    if "timestamp" in full_df.columns:
        full_df = full_df.sort("timestamp")
    elif "datetime" in full_df.columns:
        full_df = full_df.rename({"datetime": "timestamp"}).sort("timestamp")

    train_df, test_df = split_train_test(full_df, train_ratio)

    print(f"Total data points:  {len(full_df)}")
    print(f"Training (IS) set: {len(train_df)} ({train_ratio*100:.0f}%)")
    print(f"Testing (OOS) set:  {len(test_df)} ({(1-train_ratio)*100:.0f}%)")

    param_combinations = param_grid.generate_combinations()
    total_combinations = len(param_combinations)

    print(f"Parameter combinations to evaluate: {total_combinations}")
    print(f"Minimum trades required: {min_trades}")
    print("-" * 60)

    is_results: List[Optional[BacktestResult]] = []

    for i, params in enumerate(param_combinations):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  Progress: {i+1}/{total_combinations} combinations evaluated...")

        result = run_single_backtest(
            csv_path=csv_path,
            symbol=symbol,
            initial_capital=initial_capital,
            params=params,
            data_df=train_df,
        )

        if result is not None and result.trade_count >= min_trades:
            is_results.append(result)
        else:
            is_results.append(None)

    valid_results = [r for r in is_results if r is not None]
    print(f"\nValid results (>= {min_trades} trades): {len(valid_results)}/{total_combinations}")

    if not valid_results:
        print("ERROR: No valid results found. Try relaxing constraints.")
        return {"error": "No valid results"}

    sorted_by_score = sorted(valid_results, key=lambda x: x.robust_score, reverse=True)

    STATISTICAL_SIGNIFICANCE_THRESHOLD = 50

    print("\n" + "-" * 60)
    print("TOP 10 PARAMETER COMBINATIONS (by Robust Score):")
    print("-" * 60)
    for i, result in enumerate(sorted_by_score[:10]):
        trade_status = ""
        if result.trade_count < STATISTICAL_SIGNIFICANCE_THRESHOLD:
            trade_status = " [INSUFFICIENT SAMPLE - Trades < 50]"

        print(f"\nRank {i+1}:{trade_status}")
        print(f"  Parameters: {result.params}")
        print(f"  Robust:     {result.robust_score:.4f}")
        print(f"  Sharpe:     {result.sharpe_ratio:.4f}")
        print(f"  Return:     {result.total_return*100:.2f}%")
        print(f"  Max DD:     {result.max_drawdown*100:.2f}%")
        print(f"  Trades:     {result.trade_count}")

    sufficient_sample_results = [r for r in valid_results if r.trade_count >= STATISTICAL_SIGNIFICANCE_THRESHOLD]
    insufficient_sample_results = [r for r in valid_results if r.trade_count < STATISTICAL_SIGNIFICANCE_THRESHOLD]

    print(f"\n[STATISTICAL SIGNIFICANCE SUMMARY]")
    print(f"  Results with >= {STATISTICAL_SIGNIFICANCE_THRESHOLD} trades: {len(sufficient_sample_results)}")
    print(f"  Results with < {STATISTICAL_SIGNIFICANCE_THRESHOLD} trades (excluded from top ranking): {len(insufficient_sample_results)}")

    plateau_analysis = evaluate_parameter_plateau(valid_results, top_n=10)

    print("\n" + "-" * 60)
    print("PARAMETER PLATEAU ANALYSIS:")
    print("-" * 60)
    print(f"Best Robust Score:     {plateau_analysis['best_robust_score']:.4f}")
    print(f"Best Sharpe Ratio:     {plateau_analysis['best_sharpe']:.4f}")
    print(f"Best Parameters:       {plateau_analysis['best_params']}")

    if plateau_analysis['is_island_warning']:
        print(f"\n*** {plateau_analysis['is_island_warning']} ***\n")

    param_ranges = plateau_analysis['param_ranges']
    print("Parameter Ranges in Top 10:")
    for key, range_info in param_ranges.items():
        print(f"  {key}: {range_info['min']:.2f} to {range_info['max']:.2f} (spread: {range_info['spread']:.2f})")

    best_params = plateau_analysis["best_params"]

    print("\n" + "-" * 60)
    print("OUT-OF-SAMPLE (OOS) VALIDATION:")
    print("-" * 60)

    oos_result = run_single_backtest(
        csv_path=csv_path,
        symbol=symbol,
        initial_capital=initial_capital,
        params=best_params,
        data_df=test_df,
    )

    if oos_result is None:
        print("ERROR: OOS backtest failed.")
        return {
            "error": "OOS backtest failed",
            "is_results": valid_results,
            "plateau_analysis": plateau_analysis,
        }

    is_best = sorted_by_score[0]

    print(f"\nBest IS Performance:")
    print(f"  Sharpe Ratio:        {is_best.sharpe_ratio:.4f}")
    print(f"  Total Return:        {is_best.total_return*100:.2f}%")
    print(f"  Annualized Return:   {is_best.annualized_return*100:.2f}%")
    print(f"  Max Drawdown:        {is_best.max_drawdown*100:.2f}%")
    print(f"  Trade Count:         {is_best.trade_count}")

    print(f"\nOOS Performance (same parameters):")
    print(f"  Sharpe Ratio:        {oos_result.sharpe_ratio:.4f}")
    print(f"  Total Return:        {oos_result.total_return*100:.2f}%")
    print(f"  Annualized Return:   {oos_result.annualized_return*100:.2f}%")
    print(f"  Max Drawdown:        {oos_result.max_drawdown*100:.2f}%")
    print(f"  Trade Count:         {oos_result.trade_count}")

    is_return = is_best.total_return
    oos_return = oos_result.total_return

    return_retention = oos_return / is_return if is_return != 0 else 0.0
    sharpe_retention = oos_result.sharpe_ratio / is_best.sharpe_ratio if is_best.sharpe_ratio != 0 else 0.0

    print(f"\nIS vs OOS Comparison:")
    print(f"  Return Retention:    {return_retention*100:.1f}%")
    print(f"  Sharpe Retention:   {sharpe_retention*100:.1f}%")

    overfitting_flag = False
    overfitting_message = None

    if return_retention < 0.5 and is_return > 0:
        overfitting_flag = True
        overfitting_message = (
            "OVERFITTING RISK DETECTED: OOS return is less than 50% of IS return. "
            "The strategy may be overfit to in-sample noise."
        )
    elif oos_return < 0 and is_return > 0:
        overfitting_flag = True
        overfitting_message = (
            "OVERFITTING RISK DETECTED: OOS is negative while IS is positive. "
            "Strategy performance does not generalize."
        )

    if overfitting_flag:
        print(f"\n*** {overfitting_message} ***")

    print("\n" + "=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)

    return {
        "is_results": valid_results,
        "oos_result": oos_result,
        "best_is_result": is_best,
        "best_params": best_params,
        "plateau_analysis": plateau_analysis,
        "return_retention": return_retention,
        "sharpe_retention": sharpe_retention,
        "overfitting_detected": overfitting_flag,
        "overfitting_message": overfitting_message,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "total_combinations": total_combinations,
        "valid_combinations": len(valid_results),
    }


def plot_equity_comparison(
    is_result: BacktestResult,
    oos_result: BacktestResult,
) -> None:
    """Plot equity curves for IS and OOS comparison.

    Args:
        is_result: In-sample backtest result.
        oos_result: Out-of-sample backtest result.
    """
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        axes[0].plot(is_result.equity_curve, label="IS Equity", color="blue")
        axes[0].set_title(f"In-Sample Performance (Sharpe: {is_result.sharpe_ratio:.4f})")
        axes[0].set_ylabel("Equity ($)")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(oos_result.equity_curve, label="OOS Equity", color="orange")
        axes[1].set_title(f"Out-of-Sample Performance (Sharpe: {oos_result.sharpe_ratio:.4f})")
        axes[1].set_xlabel("Time")
        axes[1].set_ylabel("Equity ($)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("equity_comparison.png", dpi=150)
        print("\nEquity comparison plot saved to: equity_comparison.png")

    except ImportError:
        print("\nNote: matplotlib not available for plotting.")


def run_wake_up_scan(
    csv_path: str,
    symbol: str,
    initial_capital: float,
    min_trades: int = 10,
) -> Dict[str, Any]:
    """Run a wake-up scan with loose parameters to find parameter plateaus with sufficient trades.

    This function uses a looser parameter grid to quickly identify which parameter
    combinations can generate statistically significant trade counts. Results are
    sorted by Total Trades (descending) rather than Sharpe Ratio.

    Args:
        csv_path: Path to CSV data file.
        symbol: Trading symbol.
        initial_capital: Starting capital.
        min_trades: Minimum trades threshold for display (default 10).

    Returns:
        Dictionary containing scan results sorted by trade count.
    """
    print("\n" + "=" * 60)
    print("WAKE-UP SCAN - Finding Parameter Plateaus With Sufficient Trades")
    print("=" * 60)

    loose_grid = ParameterGrid(
        lookback_period=[100, 150, 200],
        bbw_percentile=[0.30, 0.40, 0.50],
        donchian_period=[10, 20],
        volume_multiplier=[1.1, 1.2, 1.3],
        atr_multiplier=[2.0, 3.0],
        atr_period=[14, 22],
    )

    full_df = pl.read_csv(csv_path, try_parse_dates=True, infer_schema_length=10000)
    if "timestamp" in full_df.columns:
        full_df = full_df.sort("timestamp")
    elif "datetime" in full_df.columns:
        full_df = full_df.rename({"datetime": "timestamp"}).sort("timestamp")

    param_combinations = loose_grid.generate_combinations()
    total_combinations = len(param_combinations)

    print(f"Total parameter combinations: {total_combinations}")
    print(f"Loose parameter grid:")
    print(f"  lookback_period: {loose_grid.lookback_period}")
    print(f"  bbw_percentile: {loose_grid.bbw_percentile}")
    print(f"  donchian_period: {loose_grid.donchian_period}")
    print(f"  volume_multiplier: {loose_grid.volume_multiplier}")
    print(f"  atr_multiplier: {loose_grid.atr_multiplier}")
    print(f"  atr_period: {loose_grid.atr_period}")
    print("-" * 60)

    all_results: List[Optional[BacktestResult]] = []

    for i, params in enumerate(param_combinations):
        if (i + 1) % 20 == 0 or i == 0:
            print(f"  Progress: {i+1}/{total_combinations} combinations evaluated...")

        result = run_single_backtest(
            csv_path=csv_path,
            symbol=symbol,
            initial_capital=initial_capital,
            params=params,
            data_df=full_df,
        )
        all_results.append(result)

    valid_results = [r for r in all_results if r is not None]
    print(f"\nTotal valid backtests: {len(valid_results)}/{total_combinations}")

    sorted_by_trades = sorted(valid_results, key=lambda x: x.trade_count, reverse=True)

    print("\n" + "=" * 60)
    print("TOP 10 PARAMETER COMBINATIONS (by Total Trades)")
    print("=" * 60)
    print(f"{'Rank':<5} {'Trades':<8} {'Sharpe':<10} {'Return %':<12} {'Max DD %':<12} {'Params':<50}")
    print("-" * 60)

    top_10_by_trades = [r for r in sorted_by_trades if r.trade_count >= min_trades][:10]

    for i, result in enumerate(top_10_by_trades):
        params_str = str(result.params)[:47] + "..." if len(str(result.params)) > 50 else str(result.params)
        print(f"{i+1:<5} {result.trade_count:<8} {result.sharpe_ratio:<10.4f} "
              f"{result.total_return*100:<12.2f} {result.max_drawdown*100:<12.2f} {params_str}")

    if not top_10_by_trades:
        print("No parameter combinations produced >= {min_trades} trades.")
        print("\n[INFO] Try running with lower min_trades threshold or using more aggressive parameters.")

    sufficient_trade_results = [r for r in valid_results if r.trade_count >= 50]
    moderate_trade_results = [r for r in valid_results if 20 <= r.trade_count < 50]
    low_trade_results = [r for r in valid_results if r.trade_count < 20]

    print("\n" + "=" * 60)
    print("TRADE COUNT DISTRIBUTION")
    print("=" * 60)
    print(f"  >= 50 trades (Statistically Significant): {len(sufficient_trade_results)}")
    print(f"  20-49 trades (Moderate Sample):           {len(moderate_trade_results)}")
    print(f"  < 20 trades (Low Sample):                 {len(low_trade_results)}")

    if sufficient_trade_results:
        best_significant = max(sufficient_trade_results, key=lambda x: x.sharpe_ratio)
        print(f"\n  Best Sharpe among statistically significant (>=50 trades):")
        print(f"    Sharpe: {best_significant.sharpe_ratio:.4f}, Trades: {best_significant.trade_count}")
        print(f"    Params: {best_significant.params}")

    print("=" * 60)

    return {
        "all_results": valid_results,
        "sorted_by_trades": sorted_by_trades,
        "top_10_by_trades": top_10_by_trades,
        "sufficient_trade_results": sufficient_trade_results,
        "moderate_trade_results": moderate_trade_results,
        "low_trade_results": low_trade_results,
    }


def run_walk_forward_for_symbol(
    csv_path: str,
    symbol: str,
    initial_capital: float,
    param_combinations: List[Dict[str, Any]],
    train_size: int = 3000,
    test_size: int = 1000,
    step_size: int = 1000,
    min_train_trades: int = 10,
    min_test_trades: int = 1,
    source_df: Optional[pl.DataFrame] = None,
) -> Optional[WalkForwardSymbolSummary]:
    """Run rolling walk-forward optimization for one symbol.

    Each window selects the best parameter set on the training segment and
    immediately evaluates that selected set on the following test segment.
    """
    full_df = source_df if source_df is not None else _read_csv_with_symbol(csv_path)
    symbol_df = _filter_symbol_df(full_df, symbol)
    windows = _window_slices(symbol_df, train_size, test_size, step_size)

    if not windows:
        print(f"[{symbol}] Not enough rows for walk-forward windows.")
        return None

    window_results: List[WalkForwardWindowResult] = []

    print(f"\n[{symbol}] Walk-forward windows: {len(windows)}")
    for window_index, train_df, test_df in windows:
        train_results: List[BacktestResult] = []

        for params in param_combinations:
            result = run_single_backtest(
                csv_path=csv_path,
                symbol=symbol,
                initial_capital=initial_capital,
                params=params,
                data_df=train_df,
            )
            if result is not None and result.trade_count >= min_train_trades:
                train_results.append(result)

        if not train_results:
            print(f"  Window {window_index}: no valid train results.")
            continue

        best_train = max(train_results, key=lambda r: r.robust_score)
        test_result = run_single_backtest(
            csv_path=csv_path,
            symbol=symbol,
            initial_capital=initial_capital,
            params=best_train.params,
            data_df=test_df,
        )

        if test_result is None or test_result.trade_count < min_test_trades:
            print(f"  Window {window_index}: selected params had no valid OOS trades.")
            continue

        start = window_index * step_size
        row = WalkForwardWindowResult(
            symbol=symbol,
            window_index=window_index,
            train_start=start,
            train_end=start + train_size,
            test_start=start + train_size,
            test_end=start + train_size + test_size,
            selected_params=best_train.params,
            train_return=best_train.total_return,
            train_sharpe=best_train.sharpe_ratio,
            train_max_drawdown=best_train.max_drawdown,
            train_trades=best_train.trade_count,
            train_robust_score=best_train.robust_score,
            test_return=test_result.total_return,
            test_sharpe=test_result.sharpe_ratio,
            test_max_drawdown=test_result.max_drawdown,
            test_trades=test_result.trade_count,
            test_robust_score=test_result.robust_score,
        )
        window_results.append(row)

        mode = best_train.params.get("mode", "custom")
        participation_mode = best_train.params.get("participation_mode", "off")
        print(
            f"  Window {window_index}: mode={mode}/{participation_mode} "
            f"train={best_train.total_return*100:.2f}% "
            f"test={test_result.total_return*100:.2f}% "
            f"test_dd={test_result.max_drawdown*100:.2f}% "
            f"trades={test_result.trade_count}"
        )

    if not window_results:
        return None

    compounded = 1.0
    for row in window_results:
        compounded *= (1.0 + row.test_return)
    compounded_oos_return = compounded - 1.0

    test_returns = [row.test_return for row in window_results]
    test_sharpes = [row.test_sharpe for row in window_results]
    test_drawdowns = [row.test_max_drawdown for row in window_results]
    total_trades = sum(row.test_trades for row in window_results)
    positive_rate = sum(1 for value in test_returns if value > 0) / len(test_returns)
    average_return = float(np.mean(test_returns))
    average_sharpe = float(np.mean(test_sharpes))
    worst_drawdown = float(min(test_drawdowns))
    trade_factor = min(1.0, total_trades / (50.0 * len(window_results)))
    stability_score = trade_factor * (
        compounded_oos_return
        + average_sharpe
        + positive_rate
        - abs(worst_drawdown) * 2.0
    )

    return WalkForwardSymbolSummary(
        symbol=symbol,
        window_count=len(window_results),
        positive_window_rate=positive_rate,
        compounded_oos_return=compounded_oos_return,
        average_oos_return=average_return,
        average_oos_sharpe=average_sharpe,
        worst_oos_drawdown=worst_drawdown,
        total_oos_trades=total_trades,
        stability_score=stability_score,
        windows=window_results,
    )


def export_walk_forward_report(
    summaries: List[WalkForwardSymbolSummary],
    report_dir: str = "reports",
) -> Dict[str, str]:
    """Write walk-forward summaries and windows to JSON and CSV files."""
    output_dir = Path(report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = output_dir / f"walk_forward_{stamp}.json"
    csv_path = output_dir / f"walk_forward_summary_{stamp}.csv"
    windows_csv_path = output_dir / f"walk_forward_windows_{stamp}.csv"

    payload = []
    for summary in summaries:
        item = asdict(summary)
        payload.append(item)

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "symbol",
                "window_count",
                "positive_window_rate",
                "compounded_oos_return",
                "average_oos_return",
                "average_oos_sharpe",
                "worst_oos_drawdown",
                "total_oos_trades",
                "stability_score",
            ],
        )
        writer.writeheader()
        for summary in summaries:
            row = asdict(summary)
            row.pop("windows", None)
            writer.writerow(row)

    with windows_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "symbol",
                "window_index",
                "train_start",
                "train_end",
                "test_start",
                "test_end",
                "selected_params",
                "train_return",
                "train_sharpe",
                "train_max_drawdown",
                "train_trades",
                "train_robust_score",
                "test_return",
                "test_sharpe",
                "test_max_drawdown",
                "test_trades",
                "test_robust_score",
            ],
        )
        writer.writeheader()
        for summary in summaries:
            for window in summary.windows:
                row = asdict(window)
                row["selected_params"] = json.dumps(row["selected_params"], ensure_ascii=False)
                writer.writerow(row)

    return {
        "json": str(json_path),
        "summary_csv": str(csv_path),
        "windows_csv": str(windows_csv_path),
    }


def find_latest_report(pattern: str = "walk_forward_*.json", report_dir: str = "reports") -> Optional[Path]:
    """Find the newest report file matching a glob pattern."""
    paths = sorted(Path(report_dir).glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True)
    return paths[0] if paths else None


def _params_hash(params: Dict[str, Any]) -> str:
    """Create a short stable hash for comparing parameter sets across runs."""
    payload = json.dumps(params, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:12]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _recommended_params_from_summary(item: Dict[str, Any]) -> Dict[str, Any]:
    """Pick the most recent walk-forward parameter set for the next live window."""
    windows = sorted(item.get("windows", []), key=lambda row: int(row.get("window_index", 0)))
    if windows:
        params = dict(windows[-1].get("selected_params") or {})
    else:
        params = recommended_oi_participation_params(item.get("symbol"))

    params.setdefault("analysis_timeframe", "1h")
    return params


def _load_ai_batch_rows(ai_batch_report_path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    if not ai_batch_report_path:
        return {}
    payload = json.loads(Path(ai_batch_report_path).read_text(encoding="utf-8"))
    return {
        str(row.get("symbol")): row
        for row in payload.get("results", [])
        if row.get("symbol")
    }


def _directionalize_participation_params(params: Dict[str, Any], side: str) -> Dict[str, Any]:
    updated = dict(params)
    direction = str(side).upper()
    if direction == "SHORT":
        updated["allow_long"] = False
        updated["allow_short"] = True
        updated["mode"] = "short-only"
        updated["participation_mode"] = "volume-price-oi-short"
        updated.setdefault("participation_uptrend_threshold", 0.02)
    else:
        updated["allow_long"] = True
        updated["allow_short"] = False
        updated["mode"] = "long-only"
        updated["participation_mode"] = "volume-price-oi"
        updated.setdefault("participation_downtrend_threshold", -0.02)
    return updated


def _infer_ai_side(
    ai_row: Dict[str, Any],
    ai_side_mode: str,
) -> str:
    if ai_side_mode in {"long", "short"}:
        return ai_side_mode.upper()
    p_up = _safe_float(ai_row.get("p_up"), 0.5)
    p_down = _safe_float(ai_row.get("p_down"), 0.5)
    return "SHORT" if p_down > p_up else "LONG"


def _compute_ai_watchlist_score(ai_row: Dict[str, Any], side: str = "LONG") -> Optional[float]:
    if not ai_row:
        return None
    model_score = _safe_float(ai_row.get("score"))
    confidence = _safe_float(ai_row.get("confidence"))
    direction = str(side).upper()
    signed_edge = _safe_float(ai_row.get("edge_score"))
    edge_score = max(0.0, -signed_edge if direction == "SHORT" else signed_edge)
    probability = _safe_float(ai_row.get("p_down" if direction == "SHORT" else "p_up"), 0.5)
    risk_score = _safe_float(ai_row.get("risk_score"), 1.0)
    probability_edge = max(0.0, (probability - 0.5) * 2.0)
    return _clamp(
        model_score * 0.45
        + confidence * 0.20
        + edge_score * 0.20
        + probability_edge * 0.20
        - risk_score * 0.25,
        -1.0,
        1.5,
    )


def append_watchlist_history(
    watchlist: Dict[str, Any],
    history_path: str = "reports/watchlist_history.csv",
) -> str:
    """Append watchlist candidates to a flat history CSV for stability tracking."""
    output = Path(history_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "generated_at",
        "source_report",
        "symbol",
        "strategy_side",
        "stability_score",
        "watchlist_score",
        "compounded_oos_return",
        "positive_window_rate",
        "average_oos_sharpe",
        "worst_oos_drawdown",
        "total_oos_trades",
        "ai_model_score",
        "ai_p_up",
        "ai_risk_score",
        "params_hash",
        "params_json",
    ]
    write_header = not output.exists()
    with output.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in watchlist.get("candidates", []):
            params = row.get("recommended_params", {})
            writer.writerow({
                "generated_at": watchlist.get("generated_at"),
                "source_report": watchlist.get("source_report"),
                "symbol": row.get("symbol"),
                "strategy_side": row.get("strategy_side", "LONG"),
                "stability_score": row.get("stability_score"),
                "watchlist_score": row.get("watchlist_score", row.get("stability_score")),
                "compounded_oos_return": row.get("compounded_oos_return"),
                "positive_window_rate": row.get("positive_window_rate"),
                "average_oos_sharpe": row.get("average_oos_sharpe"),
                "worst_oos_drawdown": row.get("worst_oos_drawdown"),
                "total_oos_trades": row.get("total_oos_trades"),
                "ai_model_score": row.get("ai_model_score"),
                "ai_p_up": row.get("ai_p_up"),
                "ai_risk_score": row.get("ai_risk_score"),
                "params_hash": _params_hash(params),
                "params_json": json.dumps(params, ensure_ascii=False, sort_keys=True),
            })

    return str(output)


def generate_watchlist_from_report(
    report_path: str,
    output_path: Optional[str] = None,
    min_positive_rate: float = 1.0,
    min_compounded_return: float = 0.03,
    min_trades: int = 8,
    max_worst_drawdown: float = 0.06,
    append_history: bool = True,
    history_path: str = "reports/watchlist_history.csv",
    ai_batch_report_path: Optional[str] = None,
    ai_weight: float = 0.35,
    min_ai_prob: float = 0.0,
    max_ai_risk: float = 1.0,
    ai_side_mode: str = "long",
) -> Dict[str, Any]:
    """Generate a tradable research watchlist from a walk-forward JSON report."""
    path = Path(report_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    ai_by_symbol = _load_ai_batch_rows(ai_batch_report_path)
    ai_weight = _clamp(ai_weight, 0.0, 0.9)
    ai_side_mode = str(ai_side_mode).lower()
    if ai_side_mode not in {"long", "short", "auto"}:
        raise ValueError("ai_side_mode must be one of: long, short, auto")

    candidates = []
    for item in payload:
        worst_dd = abs(float(item["worst_oos_drawdown"]))
        if (
            float(item["positive_window_rate"]) >= min_positive_rate
            and float(item["compounded_oos_return"]) >= min_compounded_return
            and int(item["total_oos_trades"]) >= min_trades
            and worst_dd <= max_worst_drawdown
        ):
            symbol = item["symbol"]
            ai_row = ai_by_symbol.get(symbol, {})
            strategy_side = _infer_ai_side(ai_row, ai_side_mode) if ai_row else "LONG"
            params = _directionalize_participation_params(
                _recommended_params_from_summary(item),
                strategy_side,
            )
            ai_p_up = _safe_float(ai_row.get("p_up"), 0.5) if ai_row else None
            ai_p_down = _safe_float(ai_row.get("p_down"), 0.5) if ai_row else None
            ai_risk_score = _safe_float(ai_row.get("risk_score"), 1.0) if ai_row else None
            ai_trade_prob = ai_p_down if strategy_side == "SHORT" else ai_p_up
            if ai_row and (ai_trade_prob < min_ai_prob or ai_risk_score > max_ai_risk):
                continue

            stability_score = _safe_float(item["stability_score"])
            ai_watchlist_score = _compute_ai_watchlist_score(ai_row, side=strategy_side)
            watchlist_score = stability_score
            if ai_watchlist_score is not None:
                watchlist_score = (1.0 - ai_weight) * stability_score + ai_weight * ai_watchlist_score

            candidates.append({
                "symbol": symbol,
                "strategy_side": strategy_side,
                "stability_score": stability_score,
                "watchlist_score": watchlist_score,
                "compounded_oos_return": item["compounded_oos_return"],
                "positive_window_rate": item["positive_window_rate"],
                "average_oos_sharpe": item["average_oos_sharpe"],
                "worst_oos_drawdown": item["worst_oos_drawdown"],
                "total_oos_trades": item["total_oos_trades"],
                "params_hash": _params_hash(params),
                "recommended_params": params,
                "ai_model_score": _safe_float(ai_row.get("score")) if ai_row else None,
                "ai_run_id": ai_row.get("run_id") if ai_row else None,
                "ai_registry_path": ai_row.get("registry_path") if ai_row else None,
                "ai_prediction_report_path": ai_row.get("prediction_report_path") if ai_row else None,
                "ai_p_up": ai_p_up,
                "ai_p_down": ai_p_down,
                "ai_trade_prob": ai_trade_prob if ai_row else None,
                "ai_edge_score": _safe_float(ai_row.get("edge_score")) if ai_row else None,
                "ai_confidence": _safe_float(ai_row.get("confidence")) if ai_row else None,
                "ai_risk_score": ai_risk_score,
                "ai_watchlist_score": ai_watchlist_score,
            })

    candidates.sort(key=lambda row: row.get("watchlist_score", row["stability_score"]), reverse=True)
    result = {
        "source_report": str(path),
        "generated_at": datetime.now().isoformat(),
        "filters": {
            "min_positive_rate": min_positive_rate,
            "min_compounded_return": min_compounded_return,
            "min_trades": min_trades,
            "max_worst_drawdown": max_worst_drawdown,
            "ai_batch_report_path": ai_batch_report_path,
            "ai_weight": ai_weight,
            "min_ai_prob": min_ai_prob,
            "max_ai_risk": max_ai_risk,
            "ai_side_mode": ai_side_mode,
        },
        "candidates": candidates,
    }

    if output_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = str(Path("reports") / f"watchlist_{stamp}.json")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if append_history:
        result["history_path"] = append_watchlist_history(result, history_path=history_path)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run_walk_forward_batch(
    csv_path: str,
    symbols: Optional[List[str]],
    initial_capital: float,
    param_grid: Optional[ParameterGrid] = None,
    train_size: int = 3000,
    test_size: int = 1000,
    step_size: int = 1000,
    min_train_trades: int = 10,
    min_test_trades: int = 1,
    include_direction_modes: bool = True,
    report_dir: str = "reports",
) -> Dict[str, Any]:
    """Run walk-forward optimization across multiple symbols."""
    full_df = _read_csv_with_symbol(csv_path)
    available_symbols = _available_symbols_from_df(full_df)
    selected_symbols = symbols or available_symbols

    unknown = [symbol for symbol in selected_symbols if symbol not in available_symbols]
    if unknown:
        raise ValueError(f"Unknown symbols: {unknown}. Available symbols: {available_symbols}")

    grid = param_grid or compact_walk_forward_grid()
    param_combinations = generate_walk_forward_grid(grid, include_direction_modes=include_direction_modes)

    print("\n" + "=" * 70)
    print("WALK-FORWARD MULTI-SYMBOL OPTIMIZATION")
    print("=" * 70)
    print(f"CSV:               {csv_path}")
    print(f"Symbols:           {', '.join(selected_symbols)}")
    print(f"Parameter combos:  {len(param_combinations)}")
    print(f"Train/Test/Step:   {train_size}/{test_size}/{step_size} rows")
    print("=" * 70)

    summaries: List[WalkForwardSymbolSummary] = []
    for symbol in selected_symbols:
        summary = run_walk_forward_for_symbol(
            csv_path=csv_path,
            symbol=symbol,
            initial_capital=initial_capital,
            param_combinations=param_combinations,
            train_size=train_size,
            test_size=test_size,
            step_size=step_size,
            min_train_trades=min_train_trades,
            min_test_trades=min_test_trades,
            source_df=full_df,
        )
        if summary is not None:
            summaries.append(summary)

    summaries.sort(key=lambda item: item.stability_score, reverse=True)
    report_paths = export_walk_forward_report(summaries, report_dir=report_dir) if summaries else {}

    print("\n" + "=" * 70)
    print("WALK-FORWARD SUMMARY")
    print("=" * 70)
    for summary in summaries:
        print(
            f"{summary.symbol:<18} "
            f"score={summary.stability_score:>8.4f} "
            f"comp_oos={summary.compounded_oos_return*100:>8.2f}% "
            f"pos_rate={summary.positive_window_rate*100:>6.1f}% "
            f"avg_sharpe={summary.average_oos_sharpe:>7.3f} "
            f"worst_dd={summary.worst_oos_drawdown*100:>8.2f}% "
            f"trades={summary.total_oos_trades}"
        )

    if report_paths:
        print("\nReports:")
        for name, path in report_paths.items():
            print(f"  {name}: {path}")
    print("=" * 70)

    return {
        "summaries": summaries,
        "report_paths": report_paths,
        "available_symbols": available_symbols,
        "selected_symbols": selected_symbols,
    }


def run_walk_forward_batch_with_params(
    csv_path: str,
    symbols: Optional[List[str]],
    initial_capital: float,
    param_combinations: List[Dict[str, Any]],
    train_size: int,
    test_size: int,
    step_size: int,
    min_train_trades: int,
    min_test_trades: int = 1,
    report_dir: str = "reports",
) -> Dict[str, Any]:
    """Run walk-forward with an explicit parameter combination list."""
    full_df = _read_csv_with_symbol(csv_path)
    available_symbols = _available_symbols_from_df(full_df)
    selected_symbols = symbols or available_symbols

    unknown = [symbol for symbol in selected_symbols if symbol not in available_symbols]
    if unknown:
        raise ValueError(f"Unknown symbols: {unknown}. Available symbols: {available_symbols}")

    print("\n" + "=" * 70)
    print("WALK-FORWARD EXPLICIT PARAMETER OPTIMIZATION")
    print("=" * 70)
    print(f"CSV:               {csv_path}")
    print(f"Symbols:           {', '.join(selected_symbols)}")
    print(f"Parameter combos:  {len(param_combinations)}")
    print(f"Train/Test/Step:   {train_size}/{test_size}/{step_size} rows")
    print("=" * 70)

    summaries: List[WalkForwardSymbolSummary] = []
    for symbol in selected_symbols:
        summary = run_walk_forward_for_symbol(
            csv_path=csv_path,
            symbol=symbol,
            initial_capital=initial_capital,
            param_combinations=param_combinations,
            train_size=train_size,
            test_size=test_size,
            step_size=step_size,
            min_train_trades=min_train_trades,
            min_test_trades=min_test_trades,
            source_df=full_df,
        )
        if summary is not None:
            summaries.append(summary)

    summaries.sort(key=lambda item: item.stability_score, reverse=True)
    report_paths = export_walk_forward_report(summaries, report_dir=report_dir) if summaries else {}

    print("\n" + "=" * 70)
    print("EXPLICIT WALK-FORWARD SUMMARY")
    print("=" * 70)
    for summary in summaries:
        print(
            f"{summary.symbol:<18} "
            f"score={summary.stability_score:>8.4f} "
            f"comp_oos={summary.compounded_oos_return*100:>8.2f}% "
            f"pos_rate={summary.positive_window_rate*100:>6.1f}% "
            f"avg_sharpe={summary.average_oos_sharpe:>7.3f} "
            f"worst_dd={summary.worst_oos_drawdown*100:>8.2f}% "
            f"trades={summary.total_oos_trades}"
        )

    if report_paths:
        print("\nReports:")
        for name, path in report_paths.items():
            print(f"  {name}: {path}")
    print("=" * 70)

    return {
        "summaries": summaries,
        "report_paths": report_paths,
        "available_symbols": available_symbols,
        "selected_symbols": selected_symbols,
    }


def main() -> None:
    """Main entry point for running optimization."""
    import argparse

    parser = argparse.ArgumentParser(description="Strategy Optimizer with Grid Search")
    parser.add_argument("--csv", type=str, default="data/crypto_bars.csv", help="Path to CSV data")
    parser.add_argument("--symbol", type=str, default="DEFAULT", help="Trading symbol")
    parser.add_argument("--capital", type=float, default=10000.0, help="Initial capital")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Train/test split ratio")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers")
    parser.add_argument("--min-trades", type=int, default=5, help="Minimum trades per backtest")
    parser.add_argument("--walk-forward", action="store_true", help="Run multi-symbol walk-forward optimization")
    parser.add_argument("--symbols", type=str, default=None, help="Comma-separated symbols, or ALL")
    parser.add_argument("--train-size", type=int, default=3000, help="Walk-forward train rows per window")
    parser.add_argument("--test-size", type=int, default=1000, help="Walk-forward test rows per window")
    parser.add_argument("--step-size", type=int, default=1000, help="Walk-forward step rows")
    parser.add_argument("--report-dir", type=str, default="reports", help="Directory for walk-forward reports")
    parser.add_argument("--compact-grid", action="store_true", help="Use compact parameter grid")
    parser.add_argument("--quick-grid", action="store_true", help="Use tiny walk-forward grid for smoke tests")
    parser.add_argument("--oi-grid", action="store_true", help="Use focused long-only volume/price/OI participation grid")
    parser.add_argument("--oi-short-grid", action="store_true", help="Use focused short-only volume/price/OI participation grid")
    parser.add_argument("--make-watchlist", action="store_true", help="Create watchlist from a walk-forward JSON report")
    parser.add_argument("--report", type=str, default=None, help="Walk-forward JSON report path for watchlist generation")
    parser.add_argument("--min-positive-rate", type=float, default=1.0, help="Watchlist minimum positive OOS window rate")
    parser.add_argument("--min-oos-return", type=float, default=0.03, help="Watchlist minimum compounded OOS return")
    parser.add_argument("--max-oos-dd", type=float, default=0.06, help="Watchlist maximum absolute worst OOS drawdown")
    parser.add_argument("--watchlist-history", type=str, default="reports/watchlist_history.csv", help="CSV path for watchlist history")
    parser.add_argument("--ai-batch-report", type=str, default=None, help="Optional AI batch JSON to blend into watchlist ranking")
    parser.add_argument("--ai-weight", type=float, default=0.35, help="Blend weight for AI score in watchlist ranking")
    parser.add_argument("--min-ai-prob", type=float, default=0.0, help="Minimum AI p_up required for watchlist admission")
    parser.add_argument("--max-ai-risk", type=float, default=1.0, help="Maximum AI risk score allowed for watchlist admission")
    parser.add_argument("--ai-side-mode", type=str, choices=["long", "short", "auto"], default="long", help="Use AI to build long, short, or auto-direction watchlist")

    args = parser.parse_args()

    if args.make_watchlist:
        report = Path(args.report) if args.report else find_latest_report()
        if report is None:
            print("No walk-forward JSON report found.")
            return
        watchlist = generate_watchlist_from_report(
            str(report),
            min_positive_rate=args.min_positive_rate,
            min_compounded_return=args.min_oos_return,
            min_trades=args.min_trades,
            max_worst_drawdown=args.max_oos_dd,
            history_path=args.watchlist_history,
            ai_batch_report_path=args.ai_batch_report,
            ai_weight=args.ai_weight,
            min_ai_prob=args.min_ai_prob,
            max_ai_risk=args.max_ai_risk,
            ai_side_mode=args.ai_side_mode,
        )
        print("\nWATCHLIST")
        print("=" * 70)
        print(f"Source: {watchlist['source_report']}")
        for row in watchlist["candidates"]:
            print(
                f"{row['symbol']:<18} "
                f"score={row.get('watchlist_score', row['stability_score']):.4f} "
                f"oos={row['compounded_oos_return']*100:.2f}% "
                f"pos={row['positive_window_rate']*100:.1f}% "
                f"dd={row['worst_oos_drawdown']*100:.2f}% "
                f"trades={row['total_oos_trades']} "
                f"params={row.get('params_hash', '')}"
            )
        if not watchlist["candidates"]:
            print("No candidates passed the watchlist filters.")
        if watchlist.get("history_path"):
            print(f"History: {watchlist['history_path']}")
        print("=" * 70)
        return

    if args.quick_grid:
        param_grid = quick_walk_forward_grid()
    elif args.compact_grid or args.walk_forward:
        param_grid = compact_walk_forward_grid()
    else:
        param_grid = ParameterGrid(
            lookback_period=[100, 150, 200],
            bbw_percentile=[0.10, 0.15, 0.20],
            donchian_period=[15, 20, 25],
            volume_multiplier=[1.2, 1.5, 1.8],
            atr_multiplier=[2.0, 3.0, 4.0],
            atr_period=[14, 22],
        )

    if args.walk_forward:
        if args.symbols is None or args.symbols.upper() == "ALL":
            selected_symbols = None
        else:
            selected_symbols = [item.strip() for item in args.symbols.split(",") if item.strip()]

        if args.oi_grid or args.oi_short_grid:
            run_walk_forward_batch_with_params(
                csv_path=args.csv,
                symbols=selected_symbols,
                initial_capital=args.capital,
                param_combinations=(
                    generate_oi_short_participation_grid()
                    if args.oi_short_grid
                    else generate_oi_participation_grid()
                ),
                train_size=args.train_size,
                test_size=args.test_size,
                step_size=args.step_size,
                min_train_trades=args.min_trades,
                report_dir=args.report_dir,
            )
            return

        run_walk_forward_batch(
            csv_path=args.csv,
            symbols=selected_symbols,
            initial_capital=args.capital,
            param_grid=param_grid,
            train_size=args.train_size,
            test_size=args.test_size,
            step_size=args.step_size,
            min_train_trades=args.min_trades,
            report_dir=args.report_dir,
        )
        return

    results = run_grid_search(
        csv_path=args.csv,
        symbol=args.symbol,
        initial_capital=args.capital,
        param_grid=param_grid,
        train_ratio=args.train_ratio,
        max_workers=args.workers,
        min_trades=args.min_trades,
    )

    if "error" not in results:
        is_result = results["best_is_result"]
        oos_result = results["oos_result"]
        plot_equity_comparison(is_result, oos_result)


if __name__ == "__main__":
    main()
