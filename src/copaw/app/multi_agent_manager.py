# -*- coding: utf-8 -*-
"""MultiAgentManager: 使用延迟加载机制管理多个 Agent 工作区。

提供对多个 Workspace 对象的集中管理，包括延迟加载（Lazy Loading）、
生命周期管理（启动/停止）以及热重载（Hot Reloading）。
"""
import asyncio
import logging
from typing import Dict

from .workspace import Workspace
from ..config.utils import load_config

logger = logging.getLogger(__name__)


class MultiAgentManager:
    """管理多个 Agent 工作区的核心类。

    主要特性：
    - 延迟加载（Lazy Loading）：只有在第一次请求某个 Agent 时才创建其实例。
    - 生命周期管理：提供启动、停止、重载具体 Agent 的接口。
    - 线程安全：使用 asyncio.Lock 确保并发访问时的实例唯一性。
    - 独立热重载：重载单个 Agent 而不影响其他正在运行的 Agent。
    """

    def __init__(self):
        """初始化多 Agent 管理器。"""
        # 存储已加载的 Agent 实例，Key 为 agent_id，Value 为 Workspace 对象
        self.agents: Dict[str, Workspace] = {}
        # 异步锁，防止多个请求同时创建同一个 Agent 实例
        self._lock = asyncio.Lock()
        logger.debug("MultiAgentManager initialized")

    async def get_agent(self, agent_id: str) -> Workspace:
        """根据 ID 获取 Agent 工作区（支持延迟加载）。

        如果该 Agent 尚未加载到内存中，则会创建其实例并启动。
        该方法是线程安全的。

        Args:
            agent_id: 要检索的 Agent ID。

        Returns:
            Workspace: 请求的 Agent 工作区实例。

        Raises:
            ValueError: 如果在配置中找不到该 Agent ID。
        """
        async with self._lock:
            # 如果 Agent 已经加载，直接返回缓存的实例
            if agent_id in self.agents:
                logger.debug(f"Returning cached agent: {agent_id}")
                return self.agents[agent_id]

            # 加载全局配置以获取 Agent 的引用信息
            config = load_config()

            if agent_id not in config.agents.profiles:
                raise ValueError(
                    f"Agent '{agent_id}' not found in configuration. "
                    f"Available agents: {list(config.agents.profiles.keys())}",
                )

            agent_ref = config.agents.profiles[agent_id]

            # 创建并启动新的工作区实例
            logger.info(f"Creating new workspace: {agent_id}")
            instance = Workspace(
                agent_id=agent_id,
                workspace_dir=agent_ref.workspace_dir,
            )

            try:
                # 调用 Workspace.start() 初始化所有组件（Runner, Memory, MCP 等）
                await instance.start()
                # 存入内存缓存
                self.agents[agent_id] = instance
                logger.info(f"Workspace created and started: {agent_id}")
                return instance
            except Exception as e:
                logger.error(f"Failed to start workspace {agent_id}: {e}")
                raise

    async def stop_agent(self, agent_id: str) -> bool:
        """停止特定的 Agent 实例。

        Args:
            agent_id: 要停止的 Agent ID。

        Returns:
            bool: 如果 Agent 已停止则返回 True；如果该 Agent 未在运行则返回 False。
        """
        async with self._lock:
            if agent_id not in self.agents:
                logger.warning(f"Agent not running: {agent_id}")
                return False

            instance = self.agents[agent_id]
            # 调用 Workspace.stop() 清理资源
            await instance.stop()
            # 从内存缓存中移除
            del self.agents[agent_id]
            logger.info(f"Agent stopped and removed: {agent_id}")
            return True

    async def reload_agent(self, agent_id: str) -> bool:
        """重载特定的 Agent 实例。

        这会停止该 Agent 并将其从缓存中移除，以便在下次访问时
        使用最新的配置重新创建。

        Args:
            agent_id: 要重载的 Agent ID。

        Returns:
            bool: 如果 Agent 已触发重载逻辑则返回 True；如果未在运行则返回 False。
        """
        async with self._lock:
            if agent_id not in self.agents:
                logger.debug(
                    f"Agent not running, will be loaded on next "
                    f"request: {agent_id}",
                )
                return False

            logger.info(f"Reloading agent: {agent_id}")
            instance = self.agents[agent_id]
            # 停止当前实例
            await instance.stop()
            # 移除缓存，强制触发下次 get_agent 时的重新创建
            del self.agents[agent_id]
            logger.info(
                f"Agent stopped and removed from cache "
                f"(will be reloaded on next request): {agent_id}",
            )
            return True

    async def stop_all(self):
        """停止所有正在运行的 Agent 实例。

        通常在应用关闭（lifespan cleanup）时调用，以确保所有资源（如定时任务、MCP 连接）被正确释放。
        """
        logger.info(f"Stopping all agents ({len(self.agents)} running)...")

        # 提前获取 ID 列表，避免在遍历字典时修改它（因为 stop_agent 会修改字典）
        agent_ids = list(self.agents.keys())

        for agent_id in agent_ids:
            try:
                instance = self.agents[agent_id]
                await instance.stop()
                logger.debug(f"Agent stopped: {agent_id}")
            except Exception as e:
                logger.error(f"Error stopping agent {agent_id}: {e}")

        self.agents.clear()
        logger.info("All agents stopped")

    def list_loaded_agents(self) -> list[str]:
        """获取当前已加载到内存中的 Agent ID 列表。

        Returns:
            list[str]: 已加载的 Agent ID 列表。
        """
        return list(self.agents.keys())

    def is_agent_loaded(self, agent_id: str) -> bool:
        """检查特定 Agent 是否当前已加载。

        Args:
            agent_id: 要检查的 Agent ID。

        Returns:
            bool: 如果 Agent 已加载且正在运行则返回 True。
        """
        return agent_id in self.agents

    async def preload_agent(self, agent_id: str) -> bool:
        """在应用启动时预加载 Agent 实例。

        Args:
            agent_id: 要预加载的 Agent ID。

        Returns:
            bool: 如果预加载成功则返回 True；如果失败则返回 False。
        """
        try:
            await self.get_agent(agent_id)
            logger.info(f"Successfully preloaded agent: {agent_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to preload agent {agent_id}: {e}")
            return False

    async def start_all_configured_agents(self) -> dict[str, bool]:
        """并发启动配置中定义的所有 Agent。

        此方法加载当前配置，并并行启动所有配置的 Agent，以优化启动速度。

        Returns:
            dict[str, bool]: Agent ID 到启动成功状态的映射。
        """
        config = load_config()
        agent_ids = list(config.agents.profiles.keys())

        if not agent_ids:
            logger.warning("No agents configured in config")
            return {}

        logger.info(f"Starting {len(agent_ids)} configured agent(s)")

        async def start_single_agent(agent_id: str) -> tuple[str, bool]:
            """启动单个 Agent 并处理错误，确保不影响其他 Agent 的启动。"""
            try:
                logger.info(f"Starting agent: {agent_id}")
                await self.preload_agent(agent_id)
                logger.info(f"Agent started successfully: {agent_id}")
                return (agent_id, True)
            except Exception as e:
                logger.error(
                    f"Failed to start agent {agent_id}: {e}. "
                    f"Continuing with other agents...",
                )
                return (agent_id, False)

        # 使用 asyncio.gather 并发执行所有启动任务
        results = await asyncio.gather(
            *[start_single_agent(agent_id) for agent_id in agent_ids],
            return_exceptions=False,
        )

        # 构建结果映射表
        result_map = dict(results)
        success_count = sum(1 for success in result_map.values() if success)
        logger.info(
            f"Agent startup complete: {success_count}/{len(agent_ids)} "
            f"agents started successfully",
        )

        return result_map

    def __repr__(self) -> str:
        """返回管理器的字符串表示形式。"""
        loaded = list(self.agents.keys())
        return f"MultiAgentManager(loaded_agents={loaded})"
