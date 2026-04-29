"""Local GUI workbench for OI participation strategy research.

Run with:
    python gui_app.py
"""

import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Dict, List, Optional

import polars as pl

from data import HistoricCSVDataHandler
from optimizer import (
    find_latest_report,
    generate_oi_participation_grid,
    generate_oi_short_participation_grid,
    generate_watchlist_from_report,
    quick_walk_forward_grid,
    run_single_backtest,
    run_walk_forward_batch,
    run_walk_forward_batch_with_params,
)
from paper_trading_monitor import run_monitor_loop, run_monitor_once
from signal_scanner import scan_watchlist
from signal_tracker import track_signal_scan
from strategy_health import assess_strategy_health, export_health_report
from trading_stats import build_dashboard


DEFAULT_CSV = "data/binance_1h_oi_expanded.csv"


class QuantWorkbench(tk.Tk):
    """Desktop GUI for data download, optimization, watchlists, scans, and charts."""

    def __init__(self) -> None:
        super().__init__()
        self.title("OI Quant Strategy Lab")
        self.geometry("1280x820")
        self.minsize(1100, 720)

        self._messages: "queue.Queue[str]" = queue.Queue()
        self._chart_rows: List[Dict[str, Any]] = []

        self._build_vars()
        self._build_layout()
        self._refresh_symbols()
        self.after(100, self._drain_messages)

    def _build_vars(self) -> None:
        self.csv_path = tk.StringVar(value=DEFAULT_CSV)
        self.symbol = tk.StringVar(value="ALL")
        self.initial_capital = tk.DoubleVar(value=10000.0)

        self.download_symbols = tk.StringVar(
            value="BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT,DOGEUSDT,AVAXUSDT,LINKUSDT"
        )
        self.download_interval = tk.StringVar(value="1h")
        self.download_days = tk.IntVar(value=180)
        self.download_output = tk.StringVar(value=DEFAULT_CSV)

        self.train_size = tk.IntVar(value=300)
        self.test_size = tk.IntVar(value=200)
        self.step_size = tk.IntVar(value=200)
        self.min_trades = tk.IntVar(value=1)
        self.grid_mode = tk.StringVar(value="OI做多")

        self.min_positive_rate = tk.DoubleVar(value=1.0)
        self.min_oos_return = tk.DoubleVar(value=0.03)
        self.max_oos_dd = tk.DoubleVar(value=0.06)
        self.report_path = tk.StringVar(value="")
        self.watchlist_path = tk.StringVar(value="")
        self.scan_path = tk.StringVar(value="")

    def _build_layout(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill=tk.BOTH, expand=True)

        left_container = ttk.Frame(root, width=390)
        left_container.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_container.pack_propagate(False)

        left_canvas = tk.Canvas(left_container, highlightthickness=0)
        left_scroll = ttk.Scrollbar(left_container, orient=tk.VERTICAL, command=left_canvas.yview)
        left_canvas.configure(yscrollcommand=left_scroll.set)
        left_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        left_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        left = ttk.Frame(left_canvas)
        left_window = left_canvas.create_window((0, 0), window=left, anchor=tk.NW)
        left.bind(
            "<Configure>",
            lambda _event: left_canvas.configure(scrollregion=left_canvas.bbox("all")),
        )
        left_canvas.bind(
            "<Configure>",
            lambda event: left_canvas.itemconfigure(left_window, width=event.width),
        )
        left_canvas.bind_all("<MouseWheel>", lambda event: left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units"))

        self._build_data_panel(left)
        self._build_scan_panel(left)
        self._build_research_panel(left)

        right = ttk.Frame(root)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        chart_box = ttk.LabelFrame(right, text="数据可视化", padding=8)
        chart_box.pack(fill=tk.BOTH, expand=True)
        self.chart_canvas = tk.Canvas(chart_box, bg="#ffffff", highlightthickness=1, highlightbackground="#c9c9c9")
        self.chart_canvas.pack(fill=tk.BOTH, expand=True)
        self.chart_canvas.bind("<Configure>", lambda _event: self._draw_market_chart())

        table_box = ttk.LabelFrame(right, text="观察池 / 扫描结果", padding=8)
        table_box.pack(fill=tk.BOTH, expand=True, pady=10)
        columns = ("symbol", "signal", "score", "oos", "dd", "trades", "price", "volume", "oi")
        self.result_table = ttk.Treeview(table_box, columns=columns, show="headings", height=9)
        headings = {
            "symbol": "交易对",
            "signal": "信号",
            "score": "评分",
            "oos": "OOS收益",
            "dd": "回撤",
            "trades": "交易数",
            "price": "价格变化",
            "volume": "量能倍数",
            "oi": "OI倍数",
        }
        widths = {
            "symbol": 150,
            "signal": 70,
            "score": 80,
            "oos": 90,
            "dd": 80,
            "trades": 70,
            "price": 90,
            "volume": 90,
            "oi": 90,
        }
        for col in columns:
            self.result_table.heading(col, text=headings[col])
            self.result_table.column(col, width=widths[col], anchor=tk.CENTER)
        self.result_table.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(table_box, command=self.result_table.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.result_table.configure(yscrollcommand=scroll.set)

        log_box = ttk.LabelFrame(right, text="运行日志", padding=8)
        log_box.pack(fill=tk.BOTH, expand=True)
        self.log_text = tk.Text(log_box, height=10, wrap=tk.WORD)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll = ttk.Scrollbar(log_box, command=self.log_text.yview)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.configure(yscrollcommand=log_scroll.set)

    def _build_data_panel(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="1. 数据", padding=10)
        box.pack(fill=tk.X, pady=(0, 8))

        self._path_row(box, "CSV文件", self.csv_path, self._browse_csv)
        self._combo_row(box, "当前交易对", self.symbol, ["ALL"])
        ttk.Button(box, text="刷新交易对", command=self._refresh_symbols).pack(fill=tk.X, pady=3)
        ttk.Button(box, text="绘制当前数据", command=self._load_chart_data).pack(fill=tk.X, pady=3)

        ttk.Separator(box).pack(fill=tk.X, pady=8)
        self._entry_row(box, "下载交易对", self.download_symbols)
        self._combo_row(box, "周期", self.download_interval, ["15m", "1h"])
        self._entry_row(box, "天数", self.download_days)
        self._path_row(box, "输出CSV", self.download_output, self._browse_output)
        ttk.Button(box, text="拉取 Binance OI 数据", command=self._start_download).pack(fill=tk.X, pady=3)

    def _build_research_panel(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="2. 批量寻参 / 入池", padding=10)
        box.pack(fill=tk.X, pady=(0, 8))

        self._entry_row(box, "初始资金", self.initial_capital)
        self._combo_row(box, "网格模式", self.grid_mode, ["OI做多", "OI做空", "快速"])
        self._entry_row(box, "训练K线", self.train_size)
        self._entry_row(box, "测试K线", self.test_size)
        self._entry_row(box, "步长K线", self.step_size)
        self._entry_row(box, "最少交易", self.min_trades)
        ttk.Button(box, text="开始 walk-forward 寻参", command=self._start_walk_forward).pack(fill=tk.X, pady=3)

        ttk.Separator(box).pack(fill=tk.X, pady=8)
        self._entry_row(box, "正窗口率", self.min_positive_rate)
        self._entry_row(box, "最小OOS", self.min_oos_return)
        self._entry_row(box, "最大回撤", self.max_oos_dd)
        self._path_row(box, "报告JSON", self.report_path, self._browse_report)
        ttk.Button(box, text="生成观察池", command=self._start_watchlist).pack(fill=tk.X, pady=3)

    def _build_scan_panel(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="3. 扫描 / 单币回测", padding=10)
        box.pack(fill=tk.X)

        self._path_row(box, "观察池", self.watchlist_path, self._browse_watchlist)
        ttk.Button(box, text="扫描最新信号", command=self._start_scan).pack(fill=tk.X, pady=3)
        self._path_row(box, "扫描报告", self.scan_path, self._browse_scan)
        ttk.Button(box, text="追踪触发后表现", command=self._start_tracking).pack(fill=tk.X, pady=3)
        ttk.Button(box, text="策略健康检查", command=self._start_health_check).pack(fill=tk.X, pady=3)
        ttk.Button(box, text="准实盘监控一次", command=self._start_monitor_once).pack(fill=tk.X, pady=3)
        ttk.Button(box, text="监控循环测试1次", command=self._start_monitor_loop_test).pack(fill=tk.X, pady=3)
        ttk.Button(box, text="单币当前参数回测", command=self._start_backtest).pack(fill=tk.X, pady=3)

        ttk.Button(box, text="Mainline Pipeline", command=self._start_mainline_pipeline).pack(fill=tk.X, pady=3)
        ttk.Button(box, text="Mainline Bot", command=self._start_mainline_bot).pack(fill=tk.X, pady=3)
        ttk.Button(box, text="Trading Dashboard", command=self._start_trade_dashboard).pack(fill=tk.X, pady=3)
        ttk.Button(box, text="Demo Network Check", command=self._start_network_diagnostics).pack(fill=tk.X, pady=3)
        ttk.Button(box, text="AI Baseline", command=self._start_ai_baseline).pack(fill=tk.X, pady=3)
        ttk.Button(box, text="AI GA Search", command=self._start_ai_search).pack(fill=tk.X, pady=3)
        ttk.Button(box, text="AI Batch Baseline", command=self._start_ai_batch_baseline).pack(fill=tk.X, pady=3)

    def _path_row(self, parent: ttk.Frame, label: str, var: tk.StringVar, command: Callable[[], None]) -> None:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=3)
        ttk.Label(row, text=label, width=10).pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=var, width=30).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(row, text="选择", command=command).pack(side=tk.LEFT, padx=(4, 0))

    def _entry_row(self, parent: ttk.Frame, label: str, var: tk.Variable) -> None:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=3)
        ttk.Label(row, text=label, width=10).pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=var, width=30).pack(side=tk.LEFT, fill=tk.X, expand=True)

    def _combo_row(self, parent: ttk.Frame, label: str, var: tk.StringVar, values: List[str]) -> None:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=3)
        ttk.Label(row, text=label, width=10).pack(side=tk.LEFT)
        combo = ttk.Combobox(row, textvariable=var, values=values, state="readonly")
        combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        if label == "当前交易对":
            self.symbol_combo = combo

    def _browse_csv(self) -> None:
        path = filedialog.askopenfilename(title="选择行情CSV", filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if path:
            self.csv_path.set(path)
            self._refresh_symbols()

    def _browse_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="保存下载CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if path:
            self.download_output.set(path)

    def _browse_watchlist(self) -> None:
        path = filedialog.askopenfilename(
            title="选择观察池JSON",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            initialdir="reports",
        )
        if path:
            self.watchlist_path.set(path)

    def _browse_report(self) -> None:
        path = filedialog.askopenfilename(
            title="选择 walk-forward 报告",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            initialdir="reports",
        )
        if path:
            self.report_path.set(path)

    def _browse_scan(self) -> None:
        path = filedialog.askopenfilename(
            title="选择信号扫描报告",
            filetypes=[("Scan reports", "signal_scan_*.json signal_scan_*.csv"), ("All files", "*.*")],
            initialdir="reports",
        )
        if path:
            self.scan_path.set(path)

    def _start_worker(self, name: str, target: Callable[[], None]) -> None:
        self._log(f"开始：{name}")
        threading.Thread(target=target, daemon=True).start()

    def _refresh_symbols(self) -> None:
        try:
            symbols = HistoricCSVDataHandler.list_symbols(self.csv_path.get())
        except Exception as exc:
            self._log(f"读取交易对失败：{exc}")
            symbols = ["DEFAULT"]

        values = ["ALL"] + symbols if len(symbols) > 1 else symbols
        self.symbol_combo.configure(values=values)
        if self.symbol.get() not in values:
            self.symbol.set(values[0])
        self._log(f"可用交易对：{', '.join(symbols)}")

    def _selected_symbols(self) -> Optional[List[str]]:
        selected = self.symbol.get()
        return None if selected == "ALL" else [selected]

    def _start_download(self) -> None:
        symbols = self.download_symbols.get()
        interval = self.download_interval.get()
        days = self.download_days.get()
        output = self.download_output.get()

        def work() -> None:
            command = [
                sys.executable,
                "binance_data_downloader.py",
                "--symbols",
                symbols,
                "--interval",
                interval,
                "--days",
                str(days),
                "--output",
                output,
            ]
            try:
                completed = subprocess.run(command, cwd=Path.cwd(), text=True, capture_output=True, check=False)
                if completed.stdout:
                    self._messages.put(completed.stdout)
                if completed.stderr:
                    self._messages.put(completed.stderr)
                if completed.returncode != 0:
                    self._messages.put(f"数据下载失败，退出码：{completed.returncode}\n")
                    return
                self._messages.put(f"数据下载完成：{output}\n")
                self.after(0, lambda: self._after_download(output))
            except Exception as exc:
                self._messages.put(f"数据下载异常：{exc}\n")

        self._start_worker("拉取 Binance OI 数据", work)

    def _start_walk_forward(self) -> None:
        csv_path = self.csv_path.get()
        symbols = self._selected_symbols()
        capital = self.initial_capital.get()
        mode = self.grid_mode.get()
        train_size = self.train_size.get()
        test_size = self.test_size.get()
        step_size = self.step_size.get()
        min_trades = self.min_trades.get()

        def work() -> None:
            try:
                if mode == "OI做多":
                    result = run_walk_forward_batch_with_params(
                        csv_path=csv_path,
                        symbols=symbols,
                        initial_capital=capital,
                        param_combinations=generate_oi_participation_grid(),
                        train_size=train_size,
                        test_size=test_size,
                        step_size=step_size,
                        min_train_trades=min_trades,
                    )
                elif mode == "OI做空":
                    result = run_walk_forward_batch_with_params(
                        csv_path=csv_path,
                        symbols=symbols,
                        initial_capital=capital,
                        param_combinations=generate_oi_short_participation_grid(),
                        train_size=train_size,
                        test_size=test_size,
                        step_size=step_size,
                        min_train_trades=min_trades,
                    )
                else:
                    result = run_walk_forward_batch(
                        csv_path=csv_path,
                        symbols=symbols,
                        initial_capital=capital,
                        param_grid=quick_walk_forward_grid(),
                        train_size=train_size,
                        test_size=test_size,
                        step_size=step_size,
                        min_train_trades=min_trades,
                    )
                self._messages.put(self._format_summaries("Walk-forward 完成", result.get("summaries", [])))
                for name, path in result.get("report_paths", {}).items():
                    self._messages.put(f"{name}: {path}\n")
                self.after(0, lambda: self._populate_summary_table(result.get("summaries", [])))
            except Exception as exc:
                self._messages.put(f"Walk-forward 失败：{exc}\n")

        self._start_worker("walk-forward 批量寻参", work)

    def _start_watchlist(self) -> None:
        min_positive_rate = self.min_positive_rate.get()
        min_oos_return = self.min_oos_return.get()
        min_trades = self.min_trades.get()
        max_oos_dd = self.max_oos_dd.get()
        selected_report = self.report_path.get().strip()

        def work() -> None:
            try:
                report = Path(selected_report) if selected_report else find_latest_report(pattern="walk_forward_*.json")
                if report is None:
                    self._messages.put("没有找到 walk-forward JSON 报告。\n")
                    return
                watchlist = generate_watchlist_from_report(
                    str(report),
                    min_positive_rate=min_positive_rate,
                    min_compounded_return=min_oos_return,
                    min_trades=min_trades,
                    max_worst_drawdown=max_oos_dd,
                )
                latest = find_latest_report(pattern="watchlist_*.json")
                self._messages.put(f"观察池生成完成：{latest or report}\n")
                if latest is not None:
                    self.after(0, lambda: self.watchlist_path.set(str(latest)))
                self.after(0, lambda: self._populate_watchlist_table(watchlist.get("candidates", [])))
            except Exception as exc:
                self._messages.put(f"生成观察池失败：{exc}\n")

        self._start_worker("生成观察池", work)

    def _start_scan(self) -> None:
        csv_path = self.csv_path.get()
        watchlist = self.watchlist_path.get().strip() or None
        symbols = self._selected_symbols()

        def work() -> None:
            try:
                result = scan_watchlist(
                    csv_path=csv_path,
                    watchlist_path=watchlist,
                    symbols=symbols,
                )
                self._messages.put(
                    f"扫描完成：{result['symbols_scanned']} 个交易对，"
                    f"触发 {len(result['signals'])} 个信号。\n"
                    f"CSV: {result['scan_csv']}\nJSON: {result['scan_json']}\n"
                )
                self.after(0, lambda: self.scan_path.set(result["scan_json"]))
                self.after(0, lambda: self._populate_scan_table(result.get("rows", [])))
            except Exception as exc:
                self._messages.put(f"扫描失败：{exc}\n")

        self._start_worker("扫描最新信号", work)

    def _start_tracking(self) -> None:
        csv_path = self.csv_path.get()
        scan_path = self.scan_path.get().strip()
        if not scan_path:
            latest = find_latest_report(pattern="signal_scan_*.json")
            scan_path = str(latest) if latest is not None else ""
        if not scan_path:
            self._log("没有找到信号扫描报告，请先运行“扫描最新信号”。")
            return

        def work() -> None:
            try:
                result = track_signal_scan(csv_path=csv_path, scan_path=scan_path)
                self._messages.put(
                    f"信号追踪完成：{result['signals_tracked']} 个信号。\n"
                    f"CSV: {result['tracking_csv']}\nJSON: {result['tracking_json']}\n"
                    f"History: {result['history_path']}\n"
                )
                self.after(0, lambda: self._populate_tracking_table(result.get("rows", [])))
            except Exception as exc:
                self._messages.put(f"信号追踪失败：{exc}\n")

        self._start_worker("追踪触发后表现", work)

    def _start_health_check(self) -> None:
        watchlist_path = self.watchlist_path.get().strip() or None

        def work() -> None:
            try:
                report = assess_strategy_health(watchlist_path=watchlist_path)
                paths = export_health_report(report)
                symbols = ", ".join(report.get("reoptimize_symbols", [])) or "无"
                self._messages.put(
                    f"策略健康检查完成：检查 {report['symbols_checked']} 个交易对。\n"
                    f"建议重新寻参：{symbols}\n"
                    f"CSV: {paths['csv']}\nJSON: {paths['json']}\n"
                )
                self.after(0, lambda: self._populate_health_table(report.get("rows", [])))
            except Exception as exc:
                self._messages.put(f"策略健康检查失败：{exc}\n")

        self._start_worker("策略健康检查", work)

    def _start_monitor_once(self) -> None:
        csv_path = self.csv_path.get()
        watchlist_path = self.watchlist_path.get().strip() or None

        def work() -> None:
            try:
                result = run_monitor_once(csv_path=csv_path, watchlist_path=watchlist_path)
                self._messages.put(
                    f"准实盘监控完成。\n"
                    f"新信号：{len(result['scan'].get('signals', []))}\n"
                    f"追踪扫描数：{len(result.get('tracking_reports', []))}\n"
                    f"建议重新寻参：{', '.join(result['health'].get('reoptimize_symbols', [])) or '无'}\n"
                    f"报告: {result['monitor_markdown']}\n"
                )
                self.after(0, lambda: self.scan_path.set(result["scan"]["scan_json"]))
                self.after(0, lambda: self._populate_scan_table(result["scan"].get("rows", [])))
            except Exception as exc:
                self._messages.put(f"准实盘监控失败：{exc}\n")

        self._start_worker("准实盘监控一次", work)

    def _start_monitor_loop_test(self) -> None:
        csv_path = self.csv_path.get()
        watchlist_path = self.watchlist_path.get().strip() or None

        def work() -> None:
            try:
                results = run_monitor_loop(
                    csv_path=csv_path,
                    watchlist_path=watchlist_path,
                    output_dir="reports",
                    track_recent_scans=3,
                    interval_seconds=1,
                    cycles=1,
                )
                result = results[-1] if results else {}
                self._messages.put(
                    f"监控循环测试完成。\n"
                    f"新信号：{len(result.get('scan', {}).get('signals', []))}\n"
                    f"报告: {result.get('monitor_markdown', '')}\n"
                )
                if result:
                    self.after(0, lambda: self.scan_path.set(result["scan"]["scan_json"]))
                    self.after(0, lambda: self._populate_scan_table(result["scan"].get("rows", [])))
            except Exception as exc:
                self._messages.put(f"监控循环测试失败：{exc}\n")

        self._start_worker("监控循环测试1次", work)

    def _start_backtest(self) -> None:
        csv_path = self.csv_path.get()
        symbol = self.symbol.get()
        capital = self.initial_capital.get()
        short_mode = self.grid_mode.get() == "OI做空"

        def work() -> None:
            if symbol == "ALL":
                self._messages.put("单币回测请先选择一个具体交易对。\n")
                return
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
                "allow_long": not short_mode,
                "allow_short": short_mode,
                "enable_participation_setup": True,
                "participation_as_entry": True,
                "participation_require_open_interest": True,
                "participation_lookback": 16,
                "participation_volume_multiplier": 1.2,
                "participation_oi_multiplier": 1.0,
                "participation_min_price_change": 0.0005,
                "enable_take_profit": True,
                "take_profit_r": 2.0,
                "enable_break_even_stop": True,
                "break_even_r": 1.0,
                "max_holding_bars": 24,
                "enable_oi_fade_exit": True,
                "oi_fade_lookback": 3,
            }
            try:
                result = run_single_backtest(
                    csv_path=csv_path,
                    symbol=symbol,
                    initial_capital=capital,
                    params=params,
                )
                if result is None:
                    self._messages.put("回测没有有效结果。\n")
                    return
                self._messages.put(
                    f"回测完成：{symbol} return={result.total_return*100:.2f}% "
                    f"dd={result.max_drawdown*100:.2f}% trades={result.trade_count} "
                    f"sharpe={result.sharpe_ratio:.3f}\n"
                )
                self.after(0, lambda: self._draw_equity_curve(result.equity_curve))
            except Exception as exc:
                self._messages.put(f"回测失败：{exc}\n")

        self._start_worker("单币回测", work)

    def _start_trade_dashboard(self) -> None:
        csv_path = self.csv_path.get()

        def work() -> None:
            try:
                dashboard = build_dashboard(
                    reports_dir="reports",
                    state_path="reports/testnet_positions.json",
                    csv_path=csv_path,
                    output_dir="reports",
                )
                summary = dashboard.get("summary", {})
                report_paths = dashboard.get("report_paths", {})
                self._messages.put(
                    "Trading dashboard ready.\n"
                    f"Cycles: {summary.get('cycle_count', 0)}\n"
                    f"Realized PnL: {float(summary.get('realized_pnl', 0)):.4f} USDT\n"
                    f"Unrealized PnL: {float(summary.get('unrealized_pnl', 0)):.4f} USDT\n"
                    f"Open Positions: {summary.get('open_position_count', 0)}\n"
                    f"JSON: {report_paths.get('json', '')}\n"
                )
                self.after(0, lambda: self._populate_dashboard_table(dashboard))
            except Exception as exc:
                self._messages.put(f"Trading dashboard failed: {exc}\n")

        self._start_worker("Trading Dashboard", work)

    def _start_mainline_pipeline(self) -> None:
        def work() -> None:
            command = [
                sys.executable,
                "mainline_pipeline.py",
                "--force-dry-run",
                "--diagnose-network",
            ]
            try:
                completed = subprocess.run(command, cwd=Path.cwd(), text=True, capture_output=True, check=False)
                if completed.stdout:
                    self._messages.put(completed.stdout)
                if completed.stderr:
                    self._messages.put(completed.stderr)
                if completed.returncode != 0:
                    self._messages.put(f"Mainline pipeline failed: exit={completed.returncode}\n")
                    return
                self._messages.put("Mainline pipeline completed.\n")
            except Exception as exc:
                self._messages.put(f"Mainline pipeline exception: {exc}\n")

        self._start_worker("Mainline Pipeline", work)

    def _start_mainline_bot(self) -> None:
        def work() -> None:
            command = [
                sys.executable,
                "mainline_trading_bot.py",
                "--execute",
                "--diagnose-network",
                "--sleep-seconds",
                "300",
                "--research-every",
                "12",
            ]
            try:
                completed = subprocess.run(command, cwd=Path.cwd(), text=True, capture_output=True, check=False)
                if completed.stdout:
                    self._messages.put(completed.stdout)
                if completed.stderr:
                    self._messages.put(completed.stderr)
                if completed.returncode != 0:
                    self._messages.put(f"Mainline bot failed: exit={completed.returncode}\n")
                    return
                self._messages.put("Mainline bot completed.\n")
            except Exception as exc:
                self._messages.put(f"Mainline bot exception: {exc}\n")

        self._start_worker("Mainline Bot", work)

    def _start_network_diagnostics(self) -> None:
        def work() -> None:
            command = [
                sys.executable,
                "network_diagnostics.py",
                "--output-dir",
                "reports/network",
            ]
            try:
                completed = subprocess.run(command, cwd=Path.cwd(), text=True, capture_output=True, check=False)
                if completed.stdout:
                    self._messages.put(completed.stdout)
                if completed.stderr:
                    self._messages.put(completed.stderr)
                if completed.returncode != 0:
                    self._messages.put(f"Demo network diagnostics failed: exit={completed.returncode}\n")
                    return
                self._messages.put("Demo network diagnostics completed.\n")
            except Exception as exc:
                self._messages.put(f"Demo network diagnostics exception: {exc}\n")

        self._start_worker("Demo Network Check", work)

    def _start_ai_baseline(self) -> None:
        csv_path = self.csv_path.get()
        selected = self._selected_symbols()
        symbols_arg = "ALL" if selected is None else ",".join(selected)

        def work() -> None:
            command = [
                sys.executable,
                "ai_workflow.py",
                "--mode",
                "baseline",
                "--csv",
                csv_path,
                "--symbols",
                symbols_arg,
                "--output-dir",
                "reports/ai",
                "--epochs",
                "6",
            ]
            try:
                completed = subprocess.run(command, cwd=Path.cwd(), text=True, capture_output=True, check=False)
                if completed.stdout:
                    self._messages.put(completed.stdout)
                if completed.stderr:
                    self._messages.put(completed.stderr)
                if completed.returncode != 0:
                    self._messages.put(f"AI baseline failed: exit={completed.returncode}\n")
            except Exception as exc:
                self._messages.put(f"AI baseline exception: {exc}\n")

        self._start_worker("AI Baseline", work)

    def _start_ai_search(self) -> None:
        csv_path = self.csv_path.get()
        selected = self._selected_symbols()
        symbols_arg = "ALL" if selected is None else ",".join(selected)

        def work() -> None:
            command = [
                sys.executable,
                "ai_workflow.py",
                "--mode",
                "search",
                "--csv",
                csv_path,
                "--symbols",
                symbols_arg,
                "--output-dir",
                "reports/ai",
                "--population-size",
                "4",
                "--generations",
                "2",
            ]
            try:
                completed = subprocess.run(command, cwd=Path.cwd(), text=True, capture_output=True, check=False)
                if completed.stdout:
                    self._messages.put(completed.stdout)
                if completed.stderr:
                    self._messages.put(completed.stderr)
                if completed.returncode != 0:
                    self._messages.put(f"AI search failed: exit={completed.returncode}\n")
            except Exception as exc:
                self._messages.put(f"AI search exception: {exc}\n")

        self._start_worker("AI GA Search", work)

    def _start_ai_batch_baseline(self) -> None:
        csv_path = self.csv_path.get()
        selected = self._selected_symbols()
        symbols_arg = "ALL" if selected is None else ",".join(selected)

        def work() -> None:
            command = [
                sys.executable,
                "ai_batch_runner.py",
                "--mode",
                "baseline",
                "--csv",
                csv_path,
                "--symbols",
                symbols_arg,
                "--output-dir",
                "reports/ai_batch",
                "--epochs",
                "2",
                "--limit",
                "5",
            ]
            try:
                completed = subprocess.run(command, cwd=Path.cwd(), text=True, capture_output=True, check=False)
                if completed.stdout:
                    self._messages.put(completed.stdout)
                if completed.stderr:
                    self._messages.put(completed.stderr)
                if completed.returncode != 0:
                    self._messages.put(f"AI batch baseline failed: exit={completed.returncode}\n")
            except Exception as exc:
                self._messages.put(f"AI batch baseline exception: {exc}\n")

        self._start_worker("AI Batch Baseline", work)

    def _after_download(self, output: str) -> None:
        self.csv_path.set(output)
        self._refresh_symbols()

    def _load_chart_data(self) -> None:
        try:
            df = pl.read_csv(self.csv_path.get(), try_parse_dates=True, infer_schema_length=10000)
            if "symbol" not in df.columns:
                df = df.with_columns(pl.lit("DEFAULT").alias("symbol"))
            if "datetime" in df.columns and "timestamp" not in df.columns:
                df = df.rename({"datetime": "timestamp"})
            symbol = self.symbol.get()
            if symbol == "ALL":
                symbol = str(df["symbol"].unique().sort()[0])
            rows = df.filter(pl.col("symbol") == symbol).sort("timestamp").tail(180).to_dicts()
            self._chart_rows = rows
            self._draw_market_chart()
            self._log(f"已载入图表数据：{symbol}，{len(rows)} 根K线")
        except Exception as exc:
            self._log(f"绘图失败：{exc}")

    def _draw_market_chart(self) -> None:
        self.chart_canvas.delete("all")
        rows = self._chart_rows
        if len(rows) < 2:
            self.chart_canvas.create_text(20, 20, anchor=tk.W, text="点击“绘制当前数据”显示价格、成交量和OI。")
            return

        width = max(300, self.chart_canvas.winfo_width())
        height = max(240, self.chart_canvas.winfo_height())
        pad = 44
        price_h = int(height * 0.52)
        volume_top = price_h + 22
        oi_top = int(height * 0.76)

        closes = [float(row.get("close", 0.0)) for row in rows]
        volumes = [float(row.get("volume", 0.0)) for row in rows]
        ois = [float(row.get("open_interest", row.get("oi", 0.0)) or 0.0) for row in rows]

        def scale(values: List[float], top: int, bottom: int) -> List[float]:
            lo = min(values)
            hi = max(values)
            span = hi - lo or 1.0
            return [bottom - (value - lo) * (bottom - top) / span for value in values]

        x_step = (width - 2 * pad) / (len(rows) - 1)
        xs = [pad + idx * x_step for idx in range(len(rows))]

        price_points: List[float] = []
        for x, y in zip(xs, scale(closes, pad, price_h)):
            price_points.extend([x, y])
        self.chart_canvas.create_line(*price_points, fill="#1f7a5a", width=2)
        self.chart_canvas.create_text(pad, 18, anchor=tk.W, text=f"Close {closes[-1]:.6g}")

        max_volume = max(volumes) or 1.0
        for x, volume in zip(xs, volumes):
            bar_h = (volume / max_volume) * (oi_top - volume_top - 8)
            self.chart_canvas.create_rectangle(x - 1, oi_top - bar_h, x + 1, oi_top, fill="#9aa7b2", outline="")
        self.chart_canvas.create_text(pad, volume_top, anchor=tk.W, text=f"Volume ratio {volumes[-1] / (sum(volumes[-24:-1]) / max(1, len(volumes[-24:-1])) or 1):.2f}")

        if any(value > 0 for value in ois):
            oi_points: List[float] = []
            for x, y in zip(xs, scale(ois, oi_top + 18, height - pad)):
                oi_points.extend([x, y])
            self.chart_canvas.create_line(*oi_points, fill="#7b3f98", width=2)
            self.chart_canvas.create_text(pad, oi_top + 12, anchor=tk.W, text=f"OI {ois[-1]:.4g}")

        self.chart_canvas.create_line(pad, price_h, width - pad, price_h, fill="#dddddd")
        self.chart_canvas.create_line(pad, oi_top, width - pad, oi_top, fill="#dddddd")

    def _draw_equity_curve(self, equity: List[float]) -> None:
        self.chart_canvas.delete("all")
        if len(equity) < 2:
            return
        width = max(300, self.chart_canvas.winfo_width())
        height = max(240, self.chart_canvas.winfo_height())
        pad = 44
        lo = min(equity)
        hi = max(equity)
        span = hi - lo or 1.0
        points: List[float] = []
        for idx, value in enumerate(equity):
            x = pad + idx * (width - 2 * pad) / (len(equity) - 1)
            y = height - pad - (value - lo) * (height - 2 * pad) / span
            points.extend([x, y])
        self.chart_canvas.create_line(*points, fill="#1f7a5a", width=2)
        self.chart_canvas.create_text(pad, 20, anchor=tk.W, text=f"Equity {equity[-1]:.2f}, high {hi:.2f}, low {lo:.2f}")

    def _populate_summary_table(self, summaries: List[Any]) -> None:
        self._clear_table()
        for item in summaries:
            self.result_table.insert("", tk.END, values=(
                item.symbol,
                "",
                f"{item.stability_score:.4f}",
                f"{item.compounded_oos_return*100:.2f}%",
                f"{item.worst_oos_drawdown*100:.2f}%",
                item.total_oos_trades,
                "",
                "",
                "",
            ))

    def _populate_watchlist_table(self, rows: List[Dict[str, Any]]) -> None:
        self._clear_table()
        for row in rows:
            self.result_table.insert("", tk.END, values=(
                row.get("symbol", ""),
                "入池",
                f"{float(row.get('watchlist_score', row.get('stability_score', 0))):.4f}",
                f"{float(row.get('compounded_oos_return', 0))*100:.2f}%",
                f"{float(row.get('worst_oos_drawdown', 0))*100:.2f}%",
                row.get("total_oos_trades", ""),
                "",
                "",
                row.get("params_hash", ""),
            ))

    def _populate_scan_table(self, rows: List[Dict[str, Any]]) -> None:
        self._clear_table()
        for row in rows:
            self.result_table.insert("", tk.END, values=(
                row.get("symbol", ""),
                row.get("signal", "NONE"),
                f"{float(row.get('watchlist_score') or 0):.4f}",
                f"{float(row.get('watchlist_oos_return') or 0)*100:.2f}%",
                "",
                "",
                f"{float(row.get('price_change') or 0)*100:.2f}%",
                f"{float(row.get('volume_ratio') or 0):.2f}",
                f"{float(row.get('oi_ratio') or 0):.2f}",
            ))

    def _populate_tracking_table(self, rows: List[Dict[str, Any]]) -> None:
        self._clear_table()
        for row in rows:
            self.result_table.insert("", tk.END, values=(
                row.get("symbol", ""),
                row.get("signal", ""),
                row.get("status", ""),
                f"{float(row.get('max_favorable') or 0)*100:.2f}%",
                f"{float(row.get('max_adverse') or 0)*100:.2f}%",
                row.get("available_future_bars", ""),
                f"{float(row.get('return_3b') or 0)*100:.2f}%" if row.get("return_3b") != "" else "pending",
                f"{float(row.get('return_6b') or 0)*100:.2f}%" if row.get("return_6b") != "" else "pending",
                row.get("first_stop_bar", ""),
            ))

    def _populate_health_table(self, rows: List[Dict[str, Any]]) -> None:
        self._clear_table()
        for row in rows:
            self.result_table.insert("", tk.END, values=(
                row.get("symbol", ""),
                row.get("action", ""),
                f"{float(row.get('latest_score') or 0):.4f}",
                f"{float(row.get('avg_recent_return') or 0)*100:.2f}%" if row.get("avg_recent_return") != "" else "无信号",
                row.get("reasons", ""),
                row.get("tracked_signals", ""),
                "",
                "",
                "",
            ))

    def _populate_dashboard_table(self, dashboard: Dict[str, Any]) -> None:
        self._clear_table()
        for row in dashboard.get("open_positions", []):
            self.result_table.insert("", tk.END, values=(
                row.get("symbol", ""),
                row.get("side", ""),
                f"{float(row.get('unrealized_pnl') or 0):.4f}",
                "",
                "",
                row.get("bars_held", 0),
                f"{float(row.get('last_close') or 0):.6g}",
                f"{float(row.get('unrealized_pct') or 0):.2f}%",
                "BE" if row.get("break_even_armed") else "",
            ))

    def _clear_table(self) -> None:
        for item in self.result_table.get_children():
            self.result_table.delete(item)

    def _format_summaries(self, title: str, summaries: List[Any]) -> str:
        lines = [title]
        for item in summaries[:30]:
            lines.append(
                f"{item.symbol}: score={item.stability_score:.4f}, "
                f"OOS={item.compounded_oos_return*100:.2f}%, "
                f"正窗口={item.positive_window_rate*100:.1f}%, "
                f"回撤={item.worst_oos_drawdown*100:.2f}%, "
                f"交易={item.total_oos_trades}"
            )
        if not summaries:
            lines.append("没有产生有效结果。")
        return "\n".join(lines) + "\n"

    def _drain_messages(self) -> None:
        while True:
            try:
                message = self._messages.get_nowait()
            except queue.Empty:
                break
            self._log(message.rstrip())
        self.after(100, self._drain_messages)

    def _log(self, message: str) -> None:
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)


def main() -> None:
    if not Path(DEFAULT_CSV).exists():
        messagebox.showwarning("提示", f"默认数据文件不存在：{DEFAULT_CSV}")
    app = QuantWorkbench()
    app.mainloop()


if __name__ == "__main__":
    main()
