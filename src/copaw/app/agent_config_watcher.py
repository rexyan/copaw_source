# -*- coding: utf-8 -*-
"""监听 agent.json 文件的变化并自动重载智能体组件。

该监听器监控智能体工作目录下的 agent.json 文件，一旦检测到变化，
就会自动重新加载频道、心跳等配置，而无需手动重启应用。
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Optional, TYPE_CHECKING

from ..config.config import load_agent_config
from ..config.utils import get_available_channels

if TYPE_CHECKING:
    from ..config.config import ChannelConfig, HeartbeatConfig

logger = logging.getLogger(__name__)

# 默认轮询间隔（秒）
DEFAULT_POLL_INTERVAL = 2.0


def _heartbeat_hash(hb: Optional[HeartbeatConfig]) -> int:
    """计算心跳配置的哈希值，用于检测变更。"""
    if hb is None:
        return hash("None")
    return hash(str(hb.model_dump(mode="json")))


class AgentConfigWatcher:
    """轮询 agent.json 的修改时间，并自动重载发生变更的配置。

    该监听器以智能体为作用域，监控特定智能体工作目录下的 agent.json 文件。
    """

    def __init__(
        self,
        agent_id: str,
        workspace_dir: Path,
        channel_manager: Any,
        cron_manager: Any = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
    ):
        """初始化智能体配置监听器。

        参数:
            agent_id: 智能体 ID
            workspace_dir: 智能体工作目录的路径
            channel_manager: 该智能体的 ChannelManager 实例
            cron_manager: 该智能体的 CronManager 实例（可选）
            poll_interval: 检查变更的频率（秒）
        """
        self._agent_id = agent_id
        self._workspace_dir = workspace_dir
        self._config_path = workspace_dir / "agent.json"
        self._channel_manager = channel_manager
        self._cron_manager = cron_manager
        self._poll_interval = poll_interval
        self._task: Optional[asyncio.Task] = None

        # 上次已知配置的快照（用于对比差异）
        self._last_channels: Optional[ChannelConfig] = None
        self._last_channels_hash: Optional[int] = None
        self._last_heartbeat_hash: Optional[int] = None
        # 上次检查时 agent.json 的修改时间 (mtime)
        self._last_mtime: float = 0.0

    async def start(self) -> None:
        """记录初始快照并启动轮询任务。"""
        self._snapshot()
        self._task = asyncio.create_task(
            self._poll_loop(),
            name=f"agent_config_watcher_{self._agent_id}",
        )
        logger.info(
            f"AgentConfigWatcher 已为智能体 {self._agent_id} 启动 "
            f"(轮询间隔={self._poll_interval}s, 路径={self._config_path})",
        )

    async def stop(self) -> None:
        """停止轮询任务。"""
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info(f"AgentConfigWatcher 已为智能体 {self._agent_id} 停止")

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _snapshot(self) -> None:
        """加载当前智能体配置；记录修改时间和哈希值。"""
        try:
            self._last_mtime = self._config_path.stat().st_mtime
        except FileNotFoundError:
            self._last_mtime = 0.0

        try:
            agent_config = load_agent_config(self._agent_id)
            if agent_config.channels:
                self._last_channels = agent_config.channels.model_copy(
                    deep=True,
                )
                self._last_channels_hash = self._channels_hash(
                    agent_config.channels,
                )
            else:
                self._last_channels = None
                self._last_channels_hash = None

            self._last_heartbeat_hash = _heartbeat_hash(
                agent_config.heartbeat,
            )
        except Exception:
            logger.exception(
                f"AgentConfigWatcher: 智能体 {self._agent_id} 初始配置加载失败",
            )
            self._last_channels = None
            self._last_channels_hash = None
            self._last_heartbeat_hash = None

    @staticmethod
    def _channels_hash(channels: ChannelConfig) -> int:
        """快速计算频道配置部分的哈希值，用于快速检测变更。"""
        return hash(str(channels.model_dump(mode="json")))

    @staticmethod
    def _channel_dump(ch: Any) -> Any:
        """将频道配置转换为可序列化的字典，如果为 None 则返回 None。"""
        if ch is None:
            return None
        if isinstance(ch, dict):
            return ch
        if hasattr(ch, "model_dump"):
            return ch.model_dump(mode="json")
        return None

    async def _reload_one_channel(
        self,
        name: str,
        new_ch: Any,
        new_channels: ChannelConfig,
        old_ch: Any,
    ) -> None:
        """重载单个频道；如果失败，则回滚配置项。"""
        try:
            old_channel = await self._channel_manager.get_channel(name)
            if old_channel is None:
                logger.warning(
                    f"AgentConfigWatcher ({self._agent_id}): "
                    f"未找到频道 '{name}'，跳过",
                )
                return
            # 使用新配置克隆并替换
            new_channel = old_channel.clone(new_ch)
            await self._channel_manager.replace_channel(new_channel)
            logger.info(
                f"AgentConfigWatcher ({self._agent_id}): "
                f"频道 '{name}' 已重载",
            )
        except Exception:
            logger.exception(
                f"AgentConfigWatcher ({self._agent_id}): "
                f"频道 '{name}' 重载失败",
            )
            # 失败时尝试恢复旧配置
            setattr(new_channels, name, old_ch if old_ch else new_ch)

    async def _apply_channel_changes(self, agent_config: Any) -> None:
        """对比频道差异并重载发生变更的频道；更新快照。"""
        if not agent_config.channels:
            return

        new_hash = self._channels_hash(agent_config.channels)
        if new_hash == self._last_channels_hash:
            return

        new_channels = agent_config.channels
        old_channels = self._last_channels
        extra_new = getattr(new_channels, "__pydantic_extra__", None) or {}
        extra_old = (
            getattr(old_channels, "__pydantic_extra__", None)
            if old_channels
            else {}
        )

        for name in get_available_channels():
            new_ch = getattr(new_channels, name, None) or extra_new.get(name)
            old_ch = (
                getattr(old_channels, name, None) or extra_old.get(name)
                if old_channels
                else None
            )
            if new_ch is None:
                continue
            new_dump = self._channel_dump(new_ch)
            old_dump = self._channel_dump(old_ch)
            # 如果配置内容一致，则无需重载
            if new_dump is not None and new_dump == old_dump:
                continue
            logger.info(
                f"AgentConfigWatcher ({self._agent_id}): "
                f"频道 '{name}' 配置已更改，正在重载",
            )
            await self._reload_one_channel(name, new_ch, new_channels, old_ch)

        # 更新快照
        self._last_channels = new_channels.model_copy(deep=True)
        self._last_channels_hash = self._channels_hash(new_channels)

    async def _apply_heartbeat_change(self, agent_config: Any) -> None:
        """更新心跳哈希，如果发生变化则重新调度心跳。"""
        new_hb_hash = _heartbeat_hash(agent_config.heartbeat)
        if (
            self._cron_manager is not None
            and new_hb_hash != self._last_heartbeat_hash
        ):
            self._last_heartbeat_hash = new_hb_hash
            try:
                await self._cron_manager.reschedule_heartbeat()
                logger.info(
                    f"AgentConfigWatcher ({self._agent_id}): "
                    f"心跳已重新调度",
                )
            except Exception:
                logger.exception(
                    f"AgentConfigWatcher ({self._agent_id}): "
                    f"重新调度心跳失败",
                )
        else:
            self._last_heartbeat_hash = new_hb_hash

    async def _poll_loop(self) -> None:
        """主轮询循环。"""
        while True:
            try:
                await asyncio.sleep(self._poll_interval)
                await self._check()
            except Exception:
                logger.exception(
                    f"AgentConfigWatcher ({self._agent_id}): "
                    f"轮询迭代失败",
                )

    async def _check(self) -> None:
        """检查配置变更并在需要时重载。"""
        try:
            mtime = self._config_path.stat().st_mtime
        except FileNotFoundError:
            return

        # 如果文件修改时间没变，则直接返回
        if mtime == self._last_mtime:
            return

        self._last_mtime = mtime

        try:
            agent_config = load_agent_config(self._agent_id)
        except Exception:
            logger.exception(
                f"AgentConfigWatcher ({self._agent_id}): "
                f"解析 agent.json 失败",
            )
            return

        # 应用变更
        if self._channel_manager:
            await self._apply_channel_changes(agent_config)
        if self._cron_manager:
            await self._apply_heartbeat_change(agent_config)
