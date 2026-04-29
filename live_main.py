"""Live Trading Main Module (Integrated Version).

修复内容：
1. 修正了 Strategy 未初始化的 Bug。
2. 适配了异步版本的 StateManager，重新加入了 await 关键字。
3. 优化了代理注入与环境变量加载逻辑。
"""
import os
import asyncio
import logging
import signal
import sys
import traceback
import queue
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional
from dotenv import load_dotenv

# 1. 加载 .env 配置文件
load_dotenv()

# 2. Optional local proxy. Set LOCAL_PROXY=http://127.0.0.1:7897 in .env if needed.
LOCAL_PROXY = os.getenv("LOCAL_PROXY")
if LOCAL_PROXY:
    os.environ['http_proxy'] = LOCAL_PROXY
    os.environ['https_proxy'] = LOCAL_PROXY
    os.environ['HTTP_PROXY'] = LOCAL_PROXY
    os.environ['HTTPS_PROXY'] = LOCAL_PROXY

# 从刚才写的模块中导入零件
from live_broker import LiveBroker
from live_data_feeder import LiveDataFeeder, Kline
from state_manager import StateManager, TradingState as PersistedState
from strategy import MacroTrendStrategy, SignalEvent, SignalType

logger = logging.getLogger(__name__)

class TradingState(Enum):
    """交易引擎状态机"""
    INITIALIZING = "initializing"
    WARMING_UP = "warming_up"
    LOADING_PERSISTED_STATE = "loading_persisted_state"
    READY = "ready"
    TRADING = "trading"
    EMERGENCY = "emergency"
    SHUTDOWN = "shutdown"

@dataclass
class ActiveTrade:
    """活跃仓位追踪器"""
    symbol: str
    side: SignalType
    entry_price: float
    entry_time: int
    quantity: float
    stop_loss_type: str = "initial"
    stop_loss_price: float = 0.0
    
    def update_stop(self, stop_price: float, stop_type: str) -> None:
        self.stop_loss_price = stop_price
        self.stop_loss_type = stop_type
    
    def should_trigger(self, current_price: float) -> bool:
        if self.side == SignalType.LONG:
            return current_price < self.stop_loss_price
        elif self.side == SignalType.SHORT:
            return current_price > self.stop_loss_price
        return False

@dataclass
class LiveTradingConfig:
    """实盘参数配置（已预置最优装甲参数）"""
    symbol: str = os.getenv("TRADING_SYMBOL", "BTC/USDT:USDT")
    
    # 策略核心参数
    donchian_period: int = 20
    bbw_percentile: float = 0.2
    volume_multiplier: float = 1.5
    atr_multiplier: float = 2.0
    
    # 滤镜开关
    enable_bbw_filter: bool = True
    enable_volume_filter: bool = True
    enable_macro_filter: bool = True
    macro_ema_period: int = 200
    enable_participation_setup: bool = False
    participation_as_entry: bool = True
    participation_lookback: int = 48
    participation_volume_multiplier: float = 1.5
    participation_oi_multiplier: float = 1.02
    participation_require_open_interest: bool = False
    participation_downtrend_threshold: float = -0.02
    participation_uptrend_threshold: float = 0.02
    participation_choppy_threshold: float = 0.015
    participation_min_price_change: float = 0.001
    enable_take_profit: bool = True
    take_profit_r: float = 2.0
    enable_break_even_stop: bool = True
    break_even_r: float = 1.0
    max_holding_bars: int = 24
    enable_oi_fade_exit: bool = True
    oi_fade_lookback: int = 3
    analysis_timeframe: str = os.getenv("ANALYSIS_TIMEFRAME", "1h")
    
    lookback_period: int = 250
    initial_capital: float = 10000.0
    
    # API 密钥（从 .env 读取）
    api_key: Optional[str] = os.getenv('TESTNET_API_KEY')
    api_secret: Optional[str] = os.getenv('TESTNET_API_SECRET')
    testnet: bool = True
    state_file: str = "bot_state.json"

class LiveTradingEngine:
    """实盘交易引擎核心"""
    
    def __init__(self, config: LiveTradingConfig) -> None:
        self._config = config
        self._state = TradingState.INITIALIZING
        
        self._feeder: Optional[LiveDataFeeder] = None
        self._broker: Optional[LiveBroker] = None
        self._strategy: Optional[MacroTrendStrategy] = None
        self._state_manager: Optional[StateManager] = None
        
        self._active_trades: Dict[str, ActiveTrade] = {}
        self._running = False
        self._setup_logging()
        self._register_signal_handlers()

    def _setup_logging(self) -> None:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler(f"live_trading_{datetime.now():%Y%m%d}.log"),
            ],
        )
        self._logger = logging.getLogger(self.__class__.__name__)

    def _register_signal_handlers(self) -> None:
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, lambda s, f: asyncio.create_task(self.shutdown(f"Signal {sig.name}")))
            except Exception: pass

    async def initialize(self) -> None:
        self._state = TradingState.INITIALIZING
        self._logger.info("=" * 60)
        self._logger.info("Initializing Live Trading Engine (Async Mode)")
        self._logger.info("=" * 60)
        
        self._logger.info("Initializing StateManager...")
        self._state_manager = StateManager(self._config.state_file)
        
        self._logger.info("Initializing LiveDataFeeder...")
        self._feeder = LiveDataFeeder(symbol=self._config.symbol, interval=self._config.analysis_timeframe)
        
        self._logger.info("Initializing LiveBroker...")
        self._broker = LiveBroker(
            api_key=self._config.api_key,
            api_secret=self._config.api_secret,
            testnet=self._config.testnet
        )
        await self._broker.initialize()
        
        # 修复处：初始化策略大脑并注入 GLOBAL 配置
        self._logger.info("Initializing MacroTrendStrategy Engine...")
        strategy_config = {
            "GLOBAL": {
                "lookback_period": self._config.lookback_period,
                "bbw_period": 20,
                "bbw_percentile_threshold": self._config.bbw_percentile,
                "donchian_period": self._config.donchian_period,
                "volume_multiplier": self._config.volume_multiplier,
                "atr_multiplier": self._config.atr_multiplier,
                "atr_period": 14,
                "exit_period": 20,
                "enable_bbw_filter": self._config.enable_bbw_filter,
                "enable_volume_filter": self._config.enable_volume_filter,
                "enable_macro_filter": self._config.enable_macro_filter,
                "macro_ema_period": self._config.macro_ema_period,
                "allow_long": True,
                "allow_short": True,
                "enable_participation_setup": self._config.enable_participation_setup,
                "participation_as_entry": self._config.participation_as_entry,
                "participation_lookback": self._config.participation_lookback,
                "participation_volume_multiplier": self._config.participation_volume_multiplier,
                "participation_oi_multiplier": self._config.participation_oi_multiplier,
                "participation_require_open_interest": self._config.participation_require_open_interest,
                "participation_downtrend_threshold": self._config.participation_downtrend_threshold,
                "participation_uptrend_threshold": self._config.participation_uptrend_threshold,
                "participation_choppy_threshold": self._config.participation_choppy_threshold,
                "participation_min_price_change": self._config.participation_min_price_change,
                "enable_take_profit": self._config.enable_take_profit,
                "take_profit_r": self._config.take_profit_r,
                "enable_break_even_stop": self._config.enable_break_even_stop,
                "break_even_r": self._config.break_even_r,
                "max_holding_bars": self._config.max_holding_bars,
                "enable_oi_fade_exit": self._config.enable_oi_fade_exit,
                "oi_fade_lookback": self._config.oi_fade_lookback,
                "analysis_timeframe": self._config.analysis_timeframe,
            }
        }
        # 修改为：满足回测策略的参数签名
        self._strategy = MacroTrendStrategy(
            name="Live_BTC_Macro", 
            events_queue=queue.Queue(), 
            config=strategy_config
        )
        self._strategy.set_data_handler(self._feeder)
        self._strategy.set_position_provider(self._get_strategy_position)
        
        self._logger.info("Initialization complete.")

    def _get_strategy_position(self, symbol: str) -> float:
        trade = self._active_trades.get(symbol)
        if trade is None:
            return 0.0
        return trade.quantity if trade.side == SignalType.LONG else -trade.quantity

    async def _warm_up(self) -> None:
        self._state = TradingState.WARMING_UP
        self._logger.info("Warming up data feeder (Fetching REST historical data)...")
        await self._feeder.start()
        
        while not self._feeder.is_ready:
            await asyncio.sleep(1)
        
        self._logger.info(
            f"Warmup complete: EMA200={self._feeder.current_ema:.2f}, "
            f"BBW={self._feeder.current_bbw:.6f}"
        )

    async def _load_and_restore_persisted_state(self) -> None:
        """从本地 JSON 恢复记忆 (需要 await)"""
        self._state = TradingState.LOADING_PERSISTED_STATE
        self._logger.info("Reading state from local disk...")
        
        # 适配异步版本 StateManager
        persisted = await self._state_manager.load_state()
        
        if not persisted.is_in_position:
            self._logger.info("No active position found in memory.")
            return
        
        self._logger.warning("=" * 60)
        self._logger.warning("  !!! 检测到历史持仓状态，正在恢复追踪止损线... !!!")
        self._logger.warning("=" * 60)
        
        side = SignalType.LONG if persisted.current_direction == "LONG" else SignalType.SHORT
        trade = ActiveTrade(
            symbol=self._config.symbol,
            side=side,
            entry_price=persisted.entry_price,
            entry_time=persisted.entry_time or 0,
            quantity=persisted.position_size,
            stop_loss_type=persisted.stop_loss_type or "initial",
            stop_loss_price=persisted.dynamic_stop_loss
        )
        self._active_trades[self._config.symbol] = trade
        self._logger.info(f"Restored {side.name} position at ${persisted.entry_price:.2f}")

    async def _persist_state(self) -> None:
        """异步存档"""
        symbol = self._config.symbol
        if symbol not in self._active_trades:
            await self._state_manager.clear_state()
            return
        
        trade = self._active_trades[symbol]
        await self._state_manager.update_position(
            is_in_position=True,
            direction="LONG" if trade.side == SignalType.LONG else "SHORT",
            entry_price=trade.entry_price,
            position_size=trade.quantity,
            dynamic_stop_loss=trade.stop_loss_price,
            stop_loss_type=trade.stop_loss_type,
            entry_time=trade.entry_time
        )

    async def _handle_signal(self, signal_event: SignalEvent) -> None:
        """下单执行与持久化"""
        symbol = signal_event.symbol
        side = signal_event.signal_type
        
        # 计算下单量 (固定风险 2%)
        current_close = self._feeder.get_latest_bars(1)[0].close
        atr = self._feeder.current_indicators.atr
        stop_loss_price = (current_close - 2.0 * atr) if side == SignalType.LONG else (current_close + 2.0 * atr)
        
        risk_amount = self._config.initial_capital * 0.02
        price_risk = abs(current_close - stop_loss_price)
        quantity = round(risk_amount / price_risk, 3)
        
        self._logger.info(f"SIGNAL: {side.name} | Qty: {quantity} | Stop: ${stop_loss_price:.2f}")
        
        order_result = await self._broker.place_order(
            symbol=symbol,
            order_type="market",
            side="buy" if side == SignalType.LONG else "sell",
            quantity=quantity
        )
        
        if order_result.is_success:
            trade = ActiveTrade(
                symbol=symbol,
                side=side,
                entry_price=current_close,
                entry_time=int(datetime.now().timestamp() * 1000),
                quantity=quantity,
                stop_loss_price=stop_loss_price
            )
            self._active_trades[symbol] = trade
            await self._persist_state()
            self._logger.info(f"Position opened successfully.")
        else:
            self._logger.error(f"Order failed: {order_result.error}")

    async def _check_stop_losses(self, current_price: float) -> None:
        """检查止损逻辑"""
        for symbol, trade in list(self._active_trades.items()):
            if trade.should_trigger(current_price):
                self._logger.warning(f"STOP TRIGGERED at ${current_price:.2f}")
                
                res = await self._broker.place_order(
                    symbol=symbol,
                    order_type="market",
                    side="sell" if trade.side == SignalType.LONG else "buy",
                    quantity=trade.quantity,
                    reduce_only=True
                )
                
                if res.is_success:
                    del self._active_trades[symbol]
                    await self._state_manager.clear_state()
                    self._logger.info("Position closed by stop loss.")

    async def _update_trailing_stops(self) -> None:
        """更新吊灯止损"""
        klines = self._feeder.get_latest_bars(20)
        atr = self._feeder.current_indicators.atr
        
        updated = False
        for symbol, trade in self._active_trades.items():
            if trade.side == SignalType.LONG:
                recent_high = max(k.high for k in klines)
                new_stop = recent_high - 3.0 * atr
                if new_stop > trade.stop_loss_price:
                    trade.update_stop(new_stop, "chandelier")
                    updated = True
            elif trade.side == SignalType.SHORT:
                recent_low = min(k.low for k in klines)
                new_stop = recent_low + 3.0 * atr
                if new_stop < trade.stop_loss_price:
                    trade.update_stop(new_stop, "chandelier")
                    updated = True
        
        if updated:
            await self._persist_state()

    async def _main_loop(self) -> None:
        """主监听循环"""
        self._state = TradingState.TRADING
        self._running = True
        self._logger.info("=" * 60)
        self._logger.info("MAIN LOOP STARTED - System Active")
        self._logger.info("=" * 60)
        
        async for kline in self._feeder.stream():
            if not self._running: break
            
            # 1. 检查离场
            await self._check_stop_losses(kline.close)
            await self._update_trailing_stops()
            
            # 2. 检查策略入场信号
            signal_event = self._strategy.on_market_event(kline)
            
            # 兼容回测队列：如果没 return，就去队列里拿
            if signal_event is None and not self._strategy.events_queue.empty():
                signal_event = self._strategy.events_queue.get_nowait()
                
            if signal_event and signal_event.signal_type in (SignalType.LONG, SignalType.SHORT):
                await self._handle_signal(signal_event)

    async def shutdown(self, reason: str = "User exit") -> None:
        self._running = False
        self._logger.info(f"Shutting down... Reason: {reason}")
        if self._feeder: await self._feeder.stop()
        if self._broker: await self._broker.close()
        sys.exit(0)

    async def run(self) -> None:
        try:
            await self.initialize()
            await self._warm_up()
            await self._load_and_restore_persisted_state()
            await self._main_loop()
        except Exception as e:
            self._logger.error(f"Fatal error: {e}")
            traceback.print_exc()
            await self.shutdown("Exception occurred")

if __name__ == "__main__":
    config = LiveTradingConfig()
    engine = LiveTradingEngine(config)
    asyncio.run(engine.run())
