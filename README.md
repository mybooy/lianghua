# Quant Crypto Strategy Lab

This project is a Python research and trading sandbox for a crypto futures trend strategy.

The core workflow is:

1. Load historical OHLCV bars from `data/crypto_bars.csv`.
2. Generate strategy signals with `MacroTrendStrategy`.
3. Backtest with commissions, slippage, risk-based sizing, and equity tracking.
4. Search for robust parameters with in-sample and out-of-sample validation.
5. Use the same strategy configuration shape in live/testnet trading.

No backtest can guarantee live profit. Treat every parameter set as a hypothesis that must survive out-of-sample testing, paper trading, and small-size live validation.

## Setup

```powershell
pip install -r requirements.txt
```

## Run A Backtest

```powershell
python main.py
```

The default backtest uses `data/crypto_bars.csv` and starts with 10000 USDT.
If the CSV has no `symbol` column it is treated as one instrument named `DEFAULT`.
If the CSV has a `symbol` column, the research tools can select any listed symbol.

## Run The Local GUI

```powershell
python gui_app.py
```

The GUI lets you:

1. Select a local CSV file.
2. Pick a symbol from the CSV.
3. Tune core strategy parameters.
4. Run a backtest and view the equity curve.
5. Run a small local parameter search across direction modes and nearby settings.
6. Run the filter diagnostic suite.

The GUI also includes a `量价持仓共振` setup. It looks for a market that was
falling or moving sideways, then starts rising with stronger volume and rising
open interest. Supported analysis intervals are `15m` and `1h`; the CSV itself
must contain bars for the interval you want to test.

## Run Diagnostics

```powershell
python diagnostic_runner.py
```

This compares the base Donchian breakout logic against the BBW and volume filters so you can see which filter is blocking or allowing trades.

## Run Parameter Optimization

```powershell
python optimizer.py --csv data/crypto_bars.csv --symbol DEFAULT --capital 10000 --min-trades 5
```

The optimizer now reports a robust score that penalizes shallow samples and large drawdowns. Prefer parameter regions that stay reasonable across nearby settings and out-of-sample data.

## Run Walk-Forward Multi-Symbol Search

```powershell
python optimizer.py --walk-forward --quick-grid --csv data/crypto_bars.csv --symbols ALL --capital 10000
```

Use the compact grid when you are ready for a slower, broader local run:

```powershell
python optimizer.py --walk-forward --compact-grid --csv data/crypto_bars.csv --symbols ALL --capital 10000
```

Useful options:

```powershell
python optimizer.py --walk-forward --csv data/crypto_bars.csv --symbols BTC/USDT:USDT,ETH/USDT:USDT --train-size 3000 --test-size 1000 --step-size 1000 --min-trades 10
```

Walk-forward search works like this:

1. Split each symbol's history into rolling train/test windows.
2. Search parameters on the train segment only.
3. Immediately test the selected parameters on the next unseen segment.
4. Aggregate out-of-sample returns, drawdowns, trade counts, and positive-window rate.
5. Save JSON and CSV reports under `reports/`.

This is stricter than a single backtest. A parameter set is more interesting when it survives multiple symbols and multiple unseen windows.

## Live/Testnet Trading

```powershell
python live_main.py
```

Live mode expects API keys in `.env`:

```text
TESTNET_API_KEY=...
TESTNET_API_SECRET=...
```

Optional proxy:

```text
LOCAL_PROXY=http://127.0.0.1:7897
```

Optional live symbol:

```text
TRADING_SYMBOL=ETH/USDT:USDT
```

Optional live analysis timeframe:

```text
ANALYSIS_TIMEFRAME=15m
```

The participation setup can use open interest columns when your CSV includes
one of these names:

```text
open_interest, openInterest, oi, OI, sumOpenInterest, sum_open_interest
```

If open interest is missing and `participation_require_open_interest` is false,
the setup gracefully falls back to price and volume only. For stricter research,
turn on the GUI option `必须有持仓量OI`.

## Download Binance Klines And Open Interest

Use the downloader to create CSV files that include OHLCV and OI:

```powershell
python binance_data_downloader.py --symbols BTCUSDT,ETHUSDT,SOLUSDT --interval 1h --days 90 --output data/binance_1h_oi_bars.csv
```

For 15-minute research:

```powershell
python binance_data_downloader.py --symbols BTCUSDT,ETHUSDT,SOLUSDT --interval 15m --days 30 --output data/binance_15m_oi_bars.csv
```

The output columns are:

```text
symbol,datetime,timestamp,open,high,low,close,volume,open_interest,open_interest_value
```

Then run walk-forward on the downloaded file:

```powershell
python optimizer.py --walk-forward --quick-grid --csv data/binance_1h_oi_bars.csv --symbols ALL --capital 10000
```

For a focused OI-participation search:

```powershell
python optimizer.py --walk-forward --oi-grid --csv data/binance_1h_oi_bars.csv --symbols ALL --capital 10000 --train-size 300 --test-size 200 --step-size 200 --min-trades 1
```

For the bearish mirror strategy, where OI and volume expand while price falls:

```powershell
python optimizer.py --walk-forward --oi-short-grid --csv data/binance_1h_oi_bars.csv --symbols ALL --capital 10000 --train-size 300 --test-size 200 --step-size 200 --min-trades 1
```

Generate a research watchlist from a walk-forward report:

```powershell
python optimizer.py --make-watchlist --report reports/walk_forward_YYYYMMDD_HHMMSS.json --min-trades 8 --min-oos-return 0.03 --min-positive-rate 1.0 --max-oos-dd 0.06
```

The watchlist stores the latest walk-forward parameter set for each selected symbol,
plus a short `params_hash` so repeated runs can show whether the chosen parameters
are stable. Each generation is also appended to `reports/watchlist_history.csv`.

Scan the latest watchlist against the newest local OI bars:

```powershell
python signal_scanner.py --csv data/binance_1h_oi_expanded.csv
```

The scanner writes `reports/signal_scan_*.csv` and `reports/signal_scan_*.json`.
Rows include the signal state plus diagnostic fields such as `price_is_rising`,
`volume_ratio`, `oi_ratio`, and `participation_setup`.

Track what happened after emitted scan signals:

```powershell
python signal_tracker.py --csv data/binance_1h_oi_expanded.csv --scan reports/signal_scan_YYYYMMDD_HHMMSS.json
```

The tracker writes `reports/signal_tracking_*.csv` and
`reports/signal_tracking_*.json`, with 1/3/6/12 bar returns, maximum favorable
move, maximum adverse move, and first stop-hit bar when a stop price is present.

Check whether current watchlist strategies are weakening and should be
re-optimized:

```powershell
python strategy_health.py --watchlist reports/watchlist_YYYYMMDD_HHMMSS.json
```

Run one complete paper-trading monitor cycle:

```powershell
python paper_trading_monitor.py --csv data/binance_1h_oi_expanded.csv --watchlist reports/watchlist_YYYYMMDD_HHMMSS.json
```

This scans the watchlist, re-tracks recent scan reports, runs the strategy
health check, and writes `reports/paper_monitor_*.json` plus
`reports/paper_monitor_*.md`.

Run a repeated monitor loop every hour:

```powershell
python paper_trading_monitor.py --loop --interval-seconds 3600 --csv data/binance_1h_oi_watchlist.csv --watchlist reports/watchlist_YYYYMMDD_HHMMSS.json
```

Optionally refresh Binance OI data before each cycle:

```powershell
python paper_trading_monitor.py --loop --interval-seconds 3600 --csv data/binance_1h_oi_watchlist.csv --watchlist reports/watchlist_YYYYMMDD_HHMMSS.json --download-symbols INJUSDT,OPUSDT,SOLUSDT,LINKUSDT,ETHUSDT,DOTUSDT,APTUSDT,HYPEUSDT,WIFUSDT,IPUSDT --download-interval 1h --download-days 180
```

Run one Binance USDT-M testnet trading cycle in dry-run mode:

```powershell
python testnet_trader.py --csv data/binance_1h_oi_expanded.csv --watchlist reports/watchlist_YYYYMMDD_HHMMSS.json
```

Useful execution risk controls:

```powershell
python testnet_trader.py --csv data/binance_1h_oi_repository.csv --watchlist reports/watchlist_YYYYMMDD_HHMMSS.json --max-open-positions 5 --max-long-positions 4 --max-short-positions 2 --max-new-positions-per-cycle 2 --max-total-notional 800
```

The execution layer now supports:

1. Partial take profit.
2. Break-even stop adjustment after price moves in your favor.
3. Portfolio-level position caps and total notional limits.

Actually place Binance demo orders only when you explicitly add `--execute`.
For a tiny connectivity test order that opens and immediately closes on
demo trading:

```powershell
python testnet_trader.py --execute --self-test-order --self-test-symbol BTC/USDT:USDT --self-test-quantity 0.001 --watchlist reports/watchlist_YYYYMMDD_HHMMSS.json --trading-mode demo
```

Run a read-only demo network and proxy health check:

```powershell
python network_diagnostics.py --output-dir reports\network
```

The demo broker now prefers existing system proxy settings and will
conservatively auto-detect common local HTTP proxy ports such as `7890` and
`7897` when explicit proxy env vars are missing.

Maintain the local OI repository by downloading recent 1h bars and merging by
`symbol + timestamp`:

```powershell
python oi_data_repository.py --history data/binance_1h_oi_repository.csv --latest data/binance_1h_oi_latest.csv --symbols INJUSDT,OPUSDT,SOLUSDT,LINKUSDT,ETHUSDT,DOTUSDT,APTUSDT,HYPEUSDT,WIFUSDT,IPUSDT --interval 1h --days 2
```

Run the long-lived demo bot in dry-run mode:

```powershell
python testnet_trading_bot.py --history-csv data/binance_1h_oi_repository.csv --watchlist reports/watchlist_YYYYMMDD_HHMMSS.json --cycles 1 --skip-download
```

Run the long-lived demo bot with automatic data refresh and Binance
paper-trading orders:

```powershell
python testnet_trading_bot.py --execute --trading-mode demo --history-csv data/binance_1h_oi_repository.csv --latest-csv data/binance_1h_oi_latest.csv --watchlist reports/watchlist_YYYYMMDD_HHMMSS.json --symbols INJUSDT,OPUSDT,SOLUSDT,LINKUSDT,ETHUSDT,DOTUSDT,APTUSDT,HYPEUSDT,WIFUSDT,IPUSDT --interval 1h --download-days 2 --sleep-seconds 3600 --risk-usdt 20 --max-notional 200 --max-open-positions 5 --max-new-positions-per-cycle 2 --max-total-notional 800
```

Inspect local bot state versus exchange positions:

```powershell
python testnet_trader.py --watchlist reports/watchlist_YYYYMMDD_HHMMSS.json --inspect-positions
```

Close every locally managed bot position in one command:

```powershell
python testnet_trader.py --watchlist reports/watchlist_YYYYMMDD_HHMMSS.json --state reports/testnet_positions.json --close-all-managed --execute
```

Build a trading result dashboard from bot history:

```powershell
python trading_stats.py --reports-dir reports --state reports/testnet_positions.json --csv data/binance_1h_oi_repository.csv
```

This writes `reports/trading_dashboard_*.json`, `*.md`, and a per-symbol CSV
summary so you can review realized PnL, unrealized PnL, close reasons, and
current open positions.

Optimize a larger symbol universe using the local repository:

```powershell
python optimize_universe.py --csv data/binance_1h_oi_repository.csv --symbols ALL --base-watchlist reports/watchlist_YYYYMMDD_HHMMSS.json --make-watchlist
```

Open the local GUI workbench:

```powershell
python gui_app.py
```

The GUI can download Binance OI data, refresh available symbols, run long or
short OI walk-forward searches, generate a watchlist, scan the latest signals,
and visualize close, volume, and open interest for the selected symbol.

## AI Adaptive Workflow

Build an AI feature store from the local OI repository:

```powershell
python ai_features.py --csv data/binance_1h_oi_repository.csv --symbols ETH/USDT:USDT --sequence-length 24 --prediction-horizon 6 --return-threshold 0.004
```

Train a PyTorch LSTM baseline from a prepared dataset:

```powershell
python lstm_model.py --dataset reports/ai/ai_dataset_YYYYMMDD_HHMMSS.pt --epochs 8 --hidden-size 32 --num-layers 1
```

Run the end-to-end AI baseline workflow with champion/challenger registry updates:

```powershell
python ai_workflow.py --mode baseline --csv data/binance_1h_oi_repository.csv --symbols ETH/USDT:USDT --output-dir reports/ai
```

Run a small genetic search across feature and LSTM hyperparameters:

```powershell
python ai_workflow.py --mode search --csv data/binance_1h_oi_repository.csv --symbols ETH/USDT:USDT --population-size 4 --generations 2 --output-dir reports/ai
```

Run multi-symbol AI batch training:

```powershell
python ai_batch_runner.py --mode baseline --csv data/binance_1h_oi_repository.csv --symbols ETH/USDT:USDT,INJ/USDT:USDT,HYPE/USDT:USDT --output-dir reports/ai_batch --epochs 4
```

Run a small multi-symbol AI search with latest `p_up / risk_score` attached to each symbol:

```powershell
python ai_batch_runner.py --mode search --csv data/binance_1h_oi_repository.csv --symbols ETH/USDT:USDT,INJ/USDT:USDT,SOL/USDT:USDT,LINK/USDT:USDT,HYPE/USDT:USDT --output-dir reports/ai_batch_search --population-size 2 --generations 1
```

Run champion inference on the latest local market data:

```powershell
python ai_inference.py --csv data/binance_1h_oi_repository.csv --symbols ETH/USDT:USDT,INJ/USDT:USDT --registry reports/ai/registry.json
```

Use the champion model as an entry filter for testnet execution:

```powershell
python testnet_trader.py --csv data/binance_1h_oi_repository.csv --watchlist reports/watchlist_YYYYMMDD_HHMMSS.json --use-ai-filter --ai-registry reports/ai/registry.json --ai-min-long-prob 0.55 --ai-max-risk-score 0.75
```

The long-running bot also supports the same AI gate:

```powershell
python testnet_trading_bot.py --execute --history-csv data/binance_1h_oi_repository.csv --watchlist reports/watchlist_YYYYMMDD_HHMMSS.json --use-ai-filter --ai-registry reports/ai/registry.json
```

Blend AI batch scores into watchlist generation so pool admission also depends on
`p_up` and `risk_score`:

```powershell
python optimize_universe.py --csv data/binance_1h_oi_repository.csv --symbols ALL --base-watchlist reports/watchlist_YYYYMMDD_HHMMSS.json --make-watchlist --ai-batch-report reports/ai_batch_search/ai_batch_search_YYYYMMDD_HHMMSS.json --ai-weight 0.35 --min-ai-prob 0.55 --max-ai-risk 0.75
```

Build an AI-led short watchlist when the latest model output is biased to the downside:

```powershell
python optimizer.py --make-watchlist --report reports/walk_forward_YYYYMMDD_HHMMSS.json --ai-batch-report reports/ai_batch_search_YYYYMMDD_HHMMSS.json --ai-side-mode short --min-positive-rate 0 --min-oos-return -0.10 --min-trades 1 --max-oos-dd 0.10 --min-ai-prob 0.60 --max-ai-risk 0.30
```

Fetch the current Binance USDT-M perpetual top-50 universe by 24h quote volume:

```powershell
python binance_universe.py --limit 50 --sort-by quoteVolume --output reports/binance_top50_usdt_perpetuals_live.json
```

Build a new 1h + 15m + 5m local repository for the live top-50 universe:

```powershell
python multi_timeframe_repository.py --intervals 1h,15m,5m --top 50 --output-dir data/repository --days-map 1h:30,15m:10,5m:5 --universe-output reports/binance_top50_usdt_perpetuals_live.json
```

Build unified 1h + 15m + 5m features on top of the new repository:

```powershell
python multi_timeframe_features.py --csv-1h data/repository/binance_1h_top50_repository.csv --csv-15m data/repository/binance_15m_top50_repository.csv --csv-5m data/repository/binance_5m_top50_repository.csv --output-dir reports/multi_tf
```

Run the new 15m main signal + 5m execution confirmation scanner:

```powershell
python multi_timeframe_strategy.py --csv-1h data/repository/binance_1h_top50_repository.csv --csv-15m data/repository/binance_15m_top50_repository.csv --csv-5m data/repository/binance_5m_top50_repository.csv --output-dir reports/multi_tf
```

Filter the live top-50 into a steadier research universe:

```powershell
python binance_universe_filter.py --universe-report reports/binance_top50_usdt_perpetuals_live.json --repository-csv data/repository/binance_1h_top50_repository.csv --min-quote-volume 75000000 --min-trade-count 200000 --min-repo-rows 500 --top 30 --output reports/binance_filtered_universe_top30.json
```

Run walk-forward optimization for the 15m main signal + 5m execution strategy:

```powershell
python multi_timeframe_optimizer.py --csv-1h data/repository/binance_1h_top50_repository.csv --csv-15m data/repository/binance_15m_top50_repository.csv --csv-5m data/repository/binance_5m_top50_repository.csv --symbols BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT,LINK/USDT:USDT,DOGE/USDT:USDT --output-dir reports/multi_tf --grid-mode quick --train-size 320 --test-size 120 --step-size 120 --min-trades 2
```

Run the retained mainline in one command:

```powershell
python mainline_pipeline.py --force-dry-run --diagnose-network
```

The retained mainline keeps only:

1. Stable Binance USDT-M universe with listing-age filtering
2. `1h + 15m + 5m` multi-timeframe walk-forward
3. Conservative watchlist generation
4. Binance demo execution with health-based downgrade to dry-run
5. AI as a filter layer rather than the primary strategy engine

Run the retained mainline in realtime tick mode:

```powershell
python run_realtime_tick.py --execute --diagnose-network
```

The current production-like workflow is bar-close driven:

1. `5m` close: fast execution and position management
2. `15m` close: signal refresh plus fast execution
3. `1h` close: full research, governance, watchlist rebuild, and execution

To run it continuously with local scheduling, use Windows Task Scheduler or any
external supervisor to call the same command on a 5-minute cadence. The project
no longer relies on the older `mainline_trading_bot.py` helper scripts.

The mainline now keeps a lightweight governance state in:

```text
reports/mainline_governance_state.json
```

When governance switches to `managed_only`, the bot will still manage and close
positions, but it will stop opening new ones until the blocking reason is cleared.

The AI workflow writes:

1. `reports/ai/ai_dataset_*.pt` feature datasets
2. `reports/ai/lstm_run_*.json` training reports
3. `reports/ai/ga_search_*.json` search reports
4. `reports/ai/registry.json` champion/challenger model registry
5. `reports/ai/ai_predictions_*.json` latest champion inference output
6. `reports/ai_batch/*` per-symbol batch workflow results

The GUI now includes `AI Baseline`, `AI GA Search`, and `AI Batch Baseline`
buttons for the current
CSV and selected symbol list.

Keep `.env` private. If a key has ever been shared, rotate it at the exchange before trading.
