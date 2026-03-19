# -*- coding: utf-8 -*-
"""Workspace: 封装一个完整的独立 Agent 运行时环境。

每个 Workspace 代表一个独立的 Agent 工作区，拥有自己专属的：
- Runner (请求处理核心)
- ChannelManager (通信通道，如 Web, Voice)
- MemoryManager (对话记忆管理)
- MCPClientManager (MCP 工具客户端管理)
- CronManager (定时任务管理)

通过将这些组件封装在 Workspace 中，实现了多 Agent 之间的彻底隔离。
"""
import asyncio
import logging
from pathlib import Path
from typing import Optional, TYPE_CHECKING

from .runner import AgentRunner
from .channels.utils import make_process_from_runner
from .mcp import MCPClientManager
from .crons.manager import CronManager
from .crons.repo.json_repo import JsonJobRepository
from ..agents.memory import MemoryManager
from ..config.config import load_agent_config, AgentsRunningConfig

if TYPE_CHECKING:
    from .channels.base import BaseChannel

logger = logging.getLogger(__name__)


class Workspace:
    """单个 Agent 的工作区类，封装了完整的运行时组件。

    每个 Workspace 都是一个独立的 Agent 实例，确保不同 Agent 之间的状态、
    内存和配置互不干扰。
    """

    def __init__(self, agent_id: str, workspace_dir: str):
        """初始化 Agent 实例。

        Args:
            agent_id: Agent 的唯一标识符。
            workspace_dir: Agent 工作区目录的路径。
        """
        self.agent_id = agent_id
        # 将工作区路径转为 Path 对象并确保目录存在
        self.workspace_dir = Path(workspace_dir).expanduser()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

        # 所有组件初始为 None，直到调用 start() 时才延迟初始化
        self._runner: Optional[AgentRunner] = None
        self._channel_manager: Optional["BaseChannel"] = None
        self._memory_manager: Optional[MemoryManager] = None
        self._mcp_manager: Optional[MCPClientManager] = None
        self._cron_manager: Optional["CronManager"] = None
        self._chat_manager = None
        self._config = None
        self._config_watcher = None
        self._mcp_config_watcher = None
        self._started = False

        logger.debug(
            f"Created Workspace: {agent_id} at {self.workspace_dir}",
        )

    @property
    def runner(self) -> Optional[AgentRunner]:
        """获取 Runner 实例。"""
        return self._runner

    @property
    def channel_manager(self) -> Optional["BaseChannel"]:
        """获取通道管理器实例。"""
        return self._channel_manager

    @property
    def memory_manager(self) -> Optional[MemoryManager]:
        """获取内存管理器实例。"""
        return self._memory_manager

    @property
    def mcp_manager(self) -> Optional[MCPClientManager]:
        """获取 MCP 客户端管理器实例。"""
        return self._mcp_manager

    @property
    def cron_manager(self) -> Optional["CronManager"]:
        """获取定时任务管理器实例。"""
        return self._cron_manager

    @property
    def chat_manager(self):
        """获取聊天记录管理器实例。"""
        return self._chat_manager

    @property
    def config(self):
        """获取该 Agent 的配置信息。"""
        if self._config is None:
            self._config = load_agent_config(self.agent_id)
        return self._config

    async def start(self):  # pylint: disable=too-many-statements
        """启动工作区，并并发初始化所有内部组件。"""
        if self._started:
            logger.debug(f"Workspace already started: {self.agent_id}")
            return

        logger.info(f"Starting workspace: {self.agent_id}")

        try:
            # 1. 从工作区中的 agent.json 加载 Agent 配置
            self._config = load_agent_config(self.agent_id)
            agent_config = self._config
            logger.debug(f"Loaded config for agent: {self.agent_id}")

            # 2. 创建 Runner（请求处理核心）
            self._runner = AgentRunner(
                agent_id=self.agent_id,
                workspace_dir=self.workspace_dir,
            )

            # 3. 并发初始化 MemoryManager, MCPManager 和 ChatManager
            # 重要提示：必须在 runner.start() 之前创建 MemoryManager，
            # 以防止 runner 内部默认初始化创建重复的 MemoryManager。
            
            async def init_memory():
                """初始化对话记忆管理器。"""
                running_config = agent_config.running
                if running_config is None:
                    running_config = AgentsRunningConfig()

                self._memory_manager = MemoryManager(
                    working_dir=str(self.workspace_dir),
                    max_input_length=running_config.max_input_length,
                    memory_compact_ratio=running_config.memory_compact_ratio,
                    memory_reserve_ratio=running_config.memory_reserve_ratio,
                    language=agent_config.language,
                )
                # 在启动 Runner 之前注入 MemoryManager
                self._runner.memory_manager = self._memory_manager
                await self._memory_manager.start()
                logger.debug(
                    f"MemoryManager started for agent: {self.agent_id}",
                )

            async def init_mcp():
                """初始化 MCP 工具客户端管理器。"""
                self._mcp_manager = MCPClientManager()
                if agent_config.mcp:
                    try:
                        await self._mcp_manager.init_from_config(
                            agent_config.mcp,
                        )
                        logger.debug(
                            f"MCP clients initialized for agent: "
                            f"{self.agent_id}",
                        )
                    except Exception as e:
                        logger.warning(
                            f"Failed to initialize MCP for agent "
                            f"{self.agent_id}: {e}",
                        )
                # 注入 MCP 管理器到 Runner
                self._runner.set_mcp_manager(self._mcp_manager)

            async def init_chat():
                """初始化本地聊天历史管理器。"""
                from .runner.manager import ChatManager
                from .runner.repo.json_repo import JsonChatRepository

                chats_path = str(self.workspace_dir / "chats.json")
                chat_repo = JsonChatRepository(chats_path)
                self._chat_manager = ChatManager(repo=chat_repo)
                # 注入 Chat 管理器到 Runner
                self._runner.set_chat_manager(self._chat_manager)
                logger.info(
                    f"ChatManager started for agent {self.agent_id}: "
                    f"chats.json={chats_path}",
                )

            # 使用 gather 并发执行上述三个初始化任务
            await asyncio.gather(init_memory(), init_mcp(), init_chat())

            # 现在启动 Runner（此时 MemoryManager 已设置完毕）
            await self._runner.start()
            logger.debug(f"Runner started for agent: {self.agent_id}")

            # 设置 /daemon restart 指令的回调，支持从对话中重启 Agent
            from .workspace_restart import create_restart_callback

            setattr(
                self._runner,
                "_restart_callback",
                create_restart_callback(self),
            )

            # 4. 启动 ChannelManager（依赖于 Runner）
            if agent_config.channels:
                from ..config import Config, update_last_dispatch
                from .channels.manager import ChannelManager

                temp_config = Config(channels=agent_config.channels)

                # 将 Runner 包装成 ProcessHandler 并注入给通道
                self._channel_manager = ChannelManager.from_config(
                    process=make_process_from_runner(self._runner),
                    config=temp_config,
                    on_last_dispatch=update_last_dispatch,
                    workspace_dir=self.workspace_dir,
                )
                await self._channel_manager.start_all()
                logger.debug(
                    f"ChannelManager started for agent: {self.agent_id}",
                )

            # 5. 启动定时任务管理器 (CronManager)
            job_repo = JsonJobRepository(
                str(self.workspace_dir / "jobs.json"),
            )
            self._cron_manager = CronManager(
                repo=job_repo,
                runner=self._runner,
                channel_manager=self._channel_manager,
                timezone="UTC",
            )
            # 只有在配置中启用了 heartbeat 时才启动后台调度任务
            if agent_config.heartbeat and agent_config.heartbeat.enabled:
                await self._cron_manager.start()
                logger.debug(
                    f"CronManager started with heartbeat: {self.agent_id}",
                )
            else:
                logger.debug(
                    f"CronManager created (heartbeat disabled): "
                    f"{self.agent_id}",
                )

            # 6. 启动配置监听器（实现 agent.json 修改后的热加载）
            await self._start_config_watchers()

            self._started = True
            logger.info(
                f"Workspace started successfully: {self.agent_id}",
            )

        except Exception as e:
            logger.error(
                f"Failed to start agent instance {self.agent_id}: {e}",
            )
            # 如果启动过程中报错，执行清理操作，防止资源泄漏
            await self.stop()
            raise

    async def stop(self):
        """停止 Agent 实例并清理所有关联资源。"""
        if not self._started:
            logger.debug(f"Workspace not started: {self.agent_id}")
            return

        logger.info(f"Stopping agent instance: {self.agent_id}")

        # 按照启动顺序的逆序停止组件

        # 0. 首先停止配置监听
        await self._stop_config_watchers()

        # 1. 停止定时任务
        if self._cron_manager:
            try:
                await self._cron_manager.stop()
                logger.debug(
                    f"CronManager stopped for agent: {self.agent_id}",
                )
            except Exception as e:
                logger.warning(
                    f"Error stopping CronManager for agent "
                    f"{self.agent_id}: {e}",
                )

        # 2. 停止所有通信通道
        if self._channel_manager:
            try:
                await self._channel_manager.stop_all()
                logger.debug(
                    f"ChannelManager stopped for agent: {self.agent_id}",
                )
            except Exception as e:
                logger.warning(
                    f"Error stopping ChannelManager for agent "
                    f"{self.agent_id}: {e}",
                )

        # 3. 关闭 MCP 客户端连接
        if self._mcp_manager:
            try:
                await self._mcp_manager.close_all()
                logger.debug(
                    f"MCPClientManager stopped for agent: " f"{self.agent_id}",
                )
            except Exception as e:
                logger.warning(
                    f"Error stopping MCPClientManager for agent "
                    f"{self.agent_id}: {e}",
                )

        # 4. 关闭内存管理器
        if self._memory_manager:
            try:
                await self._memory_manager.close()
                logger.debug(
                    f"MemoryManager stopped for agent: " f"{self.agent_id}",
                )
            except Exception as e:
                logger.warning(
                    f"Error stopping MemoryManager for agent "
                    f"{self.agent_id}: {e}",
                )

        # 5. 清除聊天记录管理器引用
        if self._chat_manager:
            self._chat_manager = None
            logger.debug(
                f"ChatManager cleared for agent: {self.agent_id}",
            )

        # 6. 停止核心 Runner
        if self._runner:
            try:
                await self._runner.stop()
                logger.debug(f"Runner stopped for agent: {self.agent_id}")
            except Exception as e:
                logger.warning(
                    f"Error stopping Runner for agent {self.agent_id}: {e}",
                )

        self._started = False
        logger.info(f"Workspace stopped: {self.agent_id}")

    async def reload(self):
        """重载 Agent 实例（停止并使用新配置重启）。"""
        logger.info(f"Reloading agent instance: {self.agent_id}")
        self._config = None  # 清除缓存的配置对象
        await self.stop()
        await self.start()
        logger.info(f"Agent instance reloaded: {self.agent_id}")

    async def _start_config_watchers(self):
        """启动配置文件监听器，用于热加载 agent.json 的更改。"""
        try:
            # 启动针对通道和心跳配置的监听
            if self._channel_manager or self._cron_manager:
                from .agent_config_watcher import AgentConfigWatcher

                self._config_watcher = AgentConfigWatcher(
                    agent_id=self.agent_id,
                    workspace_dir=self.workspace_dir,
                    channel_manager=self._channel_manager,
                    cron_manager=self._cron_manager,
                )
                await self._config_watcher.start()

            # 启动针对 MCP 客户端配置的监听
            if self._mcp_manager:
                from .mcp.watcher import MCPConfigWatcher

                def mcp_config_loader():
                    """从 agent.json 中加载 MCP 配置的回调函数。"""
                    agent_config = load_agent_config(self.agent_id)
                    return agent_config.mcp

                self._mcp_config_watcher = MCPConfigWatcher(
                    mcp_manager=self._mcp_manager,
                    config_loader=mcp_config_loader,
                    config_path=self.workspace_dir / "agent.json",
                )
                await self._mcp_config_watcher.start()

        except Exception as e:
            logger.warning(
                f"Failed to start config watchers for agent "
                f"{self.agent_id}: {e}",
            )

    async def _stop_config_watchers(self):
        """停止配置监听器。"""
        if self._config_watcher:
            try:
                await self._config_watcher.stop()
            except Exception as e:
                logger.warning(
                    f"Error stopping AgentConfigWatcher for agent "
                    f"{self.agent_id}: {e}",
                )
            self._config_watcher = None

        if self._mcp_config_watcher:
            try:
                await self._mcp_config_watcher.stop()
            except Exception as e:
                logger.warning(
                    f"Error stopping MCPConfigWatcher for agent "
                    f"{self.agent_id}: {e}",
                )
            self._mcp_config_watcher = None

    def __repr__(self) -> str:
        """返回工作区的字符串表示。"""
        status = "started" if self._started else "stopped"
        return (
            f"Workspace(id={self.agent_id}, "
            f"workspace={self.workspace_dir}, "
            f"status={status})"
        )
