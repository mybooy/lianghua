"""Diagnostic runner for MacroTrendStrategy.

This script runs three independent backtests to isolate the effects of
BBW filter and Volume filter on trade generation.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from optimizer import run_single_backtest


def run_diagnostic_test(test_name: str, config: dict) -> dict:
    """Run a single diagnostic test with given config.

    Args:
        test_name: Name of the test (A, B, or C).
        config: Strategy configuration dictionary.

    Returns:
        Dictionary with test results.
    """
    print(f"\n{'#' * 70}")
    print(f"# TEST {test_name}")
    print(f"# Configuration:")
    for key, value in config["GLOBAL"].items():
        print(f"#   {key}: {value}")
    print(f"{'#' * 70}\n")

    result = run_single_backtest(
        csv_path="data/crypto_bars.csv",
        symbol="DEFAULT",
        initial_capital=10000.0,
        params={
            "lookback_period": config["GLOBAL"]["lookback_period"],
            "bbw_percentile": config["GLOBAL"]["bbw_percentile_threshold"],
            "donchian_period": config["GLOBAL"]["donchian_period"],
            "volume_multiplier": config["GLOBAL"]["volume_multiplier"],
            "atr_multiplier": config["GLOBAL"]["atr_multiplier"],
            "atr_period": config["GLOBAL"]["atr_period"],
            "exit_period": config["GLOBAL"]["exit_period"],
            "enable_bbw_filter": config["GLOBAL"]["enable_bbw_filter"],
            "enable_volume_filter": config["GLOBAL"]["enable_volume_filter"],
        },
    )

    if result:
        return {
            "test": test_name,
            "trade_count": result.trade_count,
            "sharpe_ratio": result.sharpe_ratio,
            "total_return": result.total_return,
            "final_equity": result.final_equity,
            "max_drawdown": result.max_drawdown,
            "equity_curve": result.equity_curve,
        }
    else:
        return {
            "test": test_name,
            "trade_count": 0,
            "sharpe_ratio": 0.0,
            "total_return": 0.0,
            "final_equity": 10000.0,
            "max_drawdown": 0.0,
            "equity_curve": [],
        }


def main():
    print("\n" + "=" * 70)
    print("MACRO TREND STRATEGY - DIAGNOSTIC SUITE")
    print("=" * 70)

    config_a = {
        "GLOBAL": {
            "lookback_period": 100,
            "bbw_percentile_threshold": 0.30,
            "donchian_period": 10,
            "volume_multiplier": 1.0,
            "atr_multiplier": 3.0,
            "atr_period": 14,
            "exit_period": 14,
            "enable_bbw_filter": False,
            "enable_volume_filter": False,
        }
    }

    config_b = {
        "GLOBAL": {
            "lookback_period": 100,
            "bbw_percentile_threshold": 0.30,
            "donchian_period": 10,
            "volume_multiplier": 1.0,
            "atr_multiplier": 3.0,
            "atr_period": 14,
            "exit_period": 14,
            "enable_bbw_filter": True,
            "enable_volume_filter": False,
        }
    }

    config_c = {
        "GLOBAL": {
            "lookback_period": 100,
            "bbw_percentile_threshold": 0.30,
            "donchian_period": 10,
            "volume_multiplier": 1.0,
            "atr_multiplier": 3.0,
            "atr_period": 14,
            "exit_period": 14,
            "enable_bbw_filter": False,
            "enable_volume_filter": True,
        }
    }

    results = {}

    print("\n[Running Test A: NAKED MODE - All Filters Disabled]")
    results["A"] = run_diagnostic_test("A", config_a)

    print("\n[Running Test B: BBW ISOLATION - BBW Filter ON, Volume OFF]")
    results["B"] = run_diagnostic_test("B", config_b)

    print("\n[Running Test C: VOLUME ISOLATION - BBW Filter OFF, Volume ON]")
    results["C"] = run_diagnostic_test("C", config_c)

    print("\n" + "=" * 70)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 70)
    print(f"{'Test':<10} {'BBW Filter':<15} {'Vol Filter':<15} {'Trades':<10} {'Sharpe':<10} {'Return %':<12}")
    print("-" * 70)

    test_labels = {
        "A": "NAKED MODE",
        "B": "BBW ISOLATION",
        "C": "VOL ISOLATION",
    }

    for test_id in ["A", "B", "C"]:
        r = results[test_id]
        bbw = "OFF" if test_id == "A" or test_id == "C" else "ON"
        vol = "OFF" if test_id == "A" or test_id == "B" else "ON"
        print(f"{test_labels[test_id]:<10} {bbw:<15} {vol:<15} {r['trade_count']:<10} "
              f"{r['sharpe_ratio']:<10.4f} {r['total_return']*100:<12.2f}")

    print("=" * 70)

    print("\n" + "=" * 70)
    print("DIAGNOSIS")
    print("=" * 70)

    trades_a = results["A"]["trade_count"]
    trades_b = results["B"]["trade_count"]
    trades_c = results["C"]["trade_count"]

    print(f"\nTest A (Naked) Trades:       {trades_a}")
    print(f"Test B (BBW ON) Trades:       {trades_b}")
    print(f"Test C (Volume ON) Trades:    {trades_c}")

    if trades_a > 0:
        print(f"\n>> Test A produced {trades_a} trades - Donchian breakout logic is WORKING")
    else:
        print(f"\n>> Test A produced 0 trades - Donchian breakout may not be triggering")

    if trades_b == 0 and trades_a > 0:
        print(f">> BBW filter is BLOCKING trades (B=0, A={trades_a})")
    elif trades_b > 0:
        print(f">> BBW filter is PASSING some trades")

    if trades_c == 0 and trades_a > 0:
        print(f">> Volume filter is BLOCKING trades (C=0, A={trades_a})")
    elif trades_c > 0:
        print(f">> Volume filter is PASSING some trades")

    if trades_a == trades_b == trades_c:
        print("\n>> All tests produced same result - filters may not be the issue")

    print("=" * 70)

    return results


if __name__ == "__main__":
    results = main()
