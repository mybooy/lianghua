"""State Manager Module for Persistent Trading State (Repaired Version).

此版本保留了原版的原子化写入与强风控数据结构，
彻底修复了 'await outside async function' 的致命语法错误。
"""

import asyncio
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

DEFAULT_STATE_FILE = "bot_state.json"
STATE_VERSION = 1


@dataclass
class TradingState:
    """Trading state data structure."""
    version: int = STATE_VERSION
    timestamp: str = ""
    is_in_position: bool = False
    current_direction: Optional[str] = None
    entry_price: float = 0.0
    position_size: float = 0.0
    dynamic_stop_loss: float = 0.0
    stop_loss_type: Optional[str] = None
    entry_time: Optional[int] = None
    trade_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "timestamp": self.timestamp,
            "is_in_position": self.is_in_position,
            "current_direction": self.current_direction,
            "entry_price": self.entry_price,
            "position_size": self.position_size,
            "dynamic_stop_loss": self.dynamic_stop_loss,
            "stop_loss_type": self.stop_loss_type,
            "entry_time": self.entry_time,
            "trade_id": self.trade_id,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TradingState":
        return cls(
            version=data.get("version", STATE_VERSION),
            timestamp=data.get("timestamp", ""),
            is_in_position=data.get("is_in_position", False),
            current_direction=data.get("current_direction"),
            entry_price=float(data.get("entry_price", 0.0)),
            position_size=float(data.get("position_size", 0.0)),
            dynamic_stop_loss=float(data.get("dynamic_stop_loss", 0.0)),
            stop_loss_type=data.get("stop_loss_type"),
            entry_time=data.get("entry_time"),
            trade_id=data.get("trade_id"),
        )
    
    def is_valid(self) -> bool:
        if not self.is_in_position:
            return True
        return (
            self.current_direction in ("LONG", "SHORT")
            and self.entry_price > 0
            and self.position_size > 0
            and self.dynamic_stop_loss > 0
        )


class StateManager:
    """Manages persistent trading state with atomic writes."""
    
    def __init__(
        self,
        state_file: str = DEFAULT_STATE_FILE,
        log_level: int = logging.INFO,
    ) -> None:
        self._state_file = Path(state_file)
        self._lock = asyncio.Lock()
        
        logging.basicConfig(
            level=log_level,
            format="%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self._logger = logging.getLogger(self.__class__.__name__)
    
    def _get_temp_path(self) -> Path:
        return self._state_file.parent / f".{self._state_file.name}.tmp"
    
    async def load_state(self) -> TradingState:
        """异步接口：加载状态"""
        async with self._lock:
            return self._load_state_sync()
    
    def _load_state_sync(self) -> TradingState:
        """纯同步逻辑：不允许有任何 await"""
        if not self._state_file.exists():
            self._logger.info("State file not found, returning empty state")
            return TradingState()
        
        try:
            with open(self._state_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            state = TradingState.from_dict(data)
            return state
            
        except json.JSONDecodeError as e:
            self._logger.error(f"Invalid JSON in state file: {e}")
            self._backup_corrupt_file()  # <--- 致命 Bug 修复点：去掉了无效的 await
            return TradingState()
            
        except Exception as e:
            self._logger.error(f"Failed to load state: {e}")
            return TradingState()
    
    async def save_state(self, state: TradingState) -> bool:
        """异步接口：保存状态"""
        async with self._lock:
            return self._save_state_sync(state)
    
    def _save_state_sync(self, state: TradingState) -> bool:
        """纯同步原子化写入：不允许有任何 await"""
        state.timestamp = datetime.now(timezone.utc).isoformat()
        temp_path = self._get_temp_path()
        
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=self._state_file.parent,
                prefix=f".{self._state_file.name}.",
                suffix=".tmp",
                delete=False,
                encoding="utf-8",
            ) as f:
                temp_path = Path(f.name)
                json.dump(state.to_dict(), f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            
            os.replace(temp_path, self._state_file)
            self._logger.debug(f"State saved atomically: {self._state_file}")
            return True
            
        except Exception as e:
            self._logger.error(f"Failed to save state: {e}")
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception:
                    pass
            return False
    
    def _backup_corrupt_file(self) -> None:
        """纯同步逻辑：备份损坏文件"""
        if not self._state_file.exists():
            return
        
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_path = self._state_file.parent / f"{self._state_file.name}.corrupt_{timestamp}"
        
        try:
            self._state_file.rename(backup_path)
            self._logger.warning(f"Corrupt state file backed up to: {backup_path}")
        except Exception as e:
            self._logger.error(f"Failed to backup corrupt file: {e}")
    
    async def update_position(
        self,
        is_in_position: bool,
        direction: Optional[str] = None,
        entry_price: float = 0.0,
        position_size: float = 0.0,
        dynamic_stop_loss: float = 0.0,
        stop_loss_type: Optional[str] = None,
        entry_time: Optional[int] = None,
        trade_id: Optional[str] = None,
    ) -> bool:
        """更新并存档持仓状态"""
        state = TradingState(
            is_in_position=is_in_position,
            current_direction=direction,
            entry_price=entry_price,
            position_size=position_size,
            dynamic_stop_loss=dynamic_stop_loss,
            stop_loss_type=stop_loss_type,
            entry_time=entry_time,
            trade_id=trade_id,
        )
        
        success = await self.save_state(state)
        if success:
            self._logger.info(
                f"Position updated: in_position={is_in_position}, "
                f"direction={direction}, entry={entry_price}"
            )
        return success
    
    async def clear_state(self) -> bool:
        """平仓后清空状态"""
        return await self.update_position(
            is_in_position=False,
            direction=None,
            entry_price=0.0,
            position_size=0.0,
            dynamic_stop_loss=0.0,
            stop_loss_type=None,
            entry_time=None,
            trade_id=None,
        )