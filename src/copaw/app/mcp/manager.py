# -*- coding: utf-8 -*-
"""MCP 客户端管理器，用于支持热重载的客户端生命周期管理。

该模块提供了 MCP 客户端的集中管理功能，支持在不重启应用程序的情况下
进行运行时更新。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, TYPE_CHECKING

from agentscope.mcp import HttpStatefulClient, StdIOStatefulClient

if TYPE_CHECKING:
    from ...config.config import MCPClientConfig, MCPConfig

logger = logging.getLogger(__name__)


class MCPClientManager:
    """管理支持热重载的 MCP 客户端。

    该管理器负责 MCP 客户端的生命周期，包括：
    - 从配置中进行初始加载
    - 配置更改时的运行时替换
    - 停机时的资源清理

    设计模式借鉴了 ChannelManager，以保持代码一致性。
    """

    def __init__(self) -> None:
        """初始化一个空的 MCP 客户端管理器。"""
        self._clients: Dict[str, Any] = {}
        self._lock = asyncio.Lock()  # 用于确保客户端操作线程安全的锁

    async def init_from_config(self, config: "MCPConfig") -> None:
        """根据配置初始化客户端。

        参数:
            config: 包含客户端定义的 MCP 配置
        """
        logger.debug("正在从配置初始化 MCP 客户端")
        for key, client_config in config.clients.items():
            if not client_config.enabled:
                logger.debug(f"MCP 客户端 '{key}' 已禁用，跳过")
                continue

            try:
                await self._add_client(key, client_config)
                logger.debug(f"MCP 客户端 '{key}' 初始化成功")
            except BaseException as e:
                # 确保关键系统信号能够正常抛出
                if isinstance(e, (KeyboardInterrupt, SystemExit)):
                    raise
                logger.warning(
                    f"初始化 MCP 客户端 '{key}' 失败: {e}",
                    exc_info=True,
                )

    async def get_clients(self) -> List[Any]:
        """获取所有活跃的 MCP 客户端列表。

        Runner 在处理每个查询时都会调用此方法，以获取最新的客户端集合。

        返回:
            已连接的 MCP 客户端实例列表
        """
        async with self._lock:
            return [
                client
                for client in self._clients.values()
                if client is not None
            ]

    async def replace_client(
        self,
        key: str,
        client_config: "MCPClientConfig",
        timeout: float = 60.0,
    ) -> None:
        """使用新配置替换或添加客户端。

        流程：在锁外连接新客户端（可能较慢） → 在锁内切换并关闭旧客户端。
        这样可以确保持有锁的时间尽可能短。

        参数:
            key: 客户端标识符（来自配置）
            client_config: 新的客户端配置
            timeout: 连接超时时间（单位：秒，默认 60s）
        """
        # 1. 在锁外创建并连接新客户端（连接操作可能耗时较长）
        logger.debug(f"正在连接新的 MCP 客户端: {key}")
        new_client = self._build_client(client_config)

        try:
            # 添加超时处理，防止无限期阻塞
            await asyncio.wait_for(new_client.connect(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning(
                f"连接 MCP 客户端 '{key}' 在 {timeout}s 后超时",
            )
            try:
                await new_client.close()
            except Exception:
                pass
            raise
        except Exception as e:
            logger.warning(f"连接 MCP 客户端 '{key}' 失败: {e}")
            try:
                await new_client.close()
            except Exception:
                pass
            raise

        # 2. 在锁内进行切换并关闭旧客户端
        async with self._lock:
            old_client = self._clients.get(key)
            self._clients[key] = new_client

            if old_client is not None:
                logger.debug(f"正在关闭旧的 MCP 客户端: {key}")
                try:
                    await old_client.close()
                except Exception as e:
                    logger.warning(
                        f"关闭旧 MCP 客户端 '{key}' 时发生错误: {e}",
                    )
            else:
                logger.debug(f"已添加新 MCP 客户端: {key}")

    async def remove_client(self, key: str) -> None:
        """移除并关闭指定的客户端。

        参数:
            key: 要移除的客户端标识符
        """
        async with self._lock:
            old_client = self._clients.pop(key, None)

        if old_client is not None:
            logger.debug(f"正在移除 MCP 客户端: {key}")
            try:
                await old_client.close()
            except Exception as e:
                logger.warning(f"关闭 MCP 客户端 '{key}' 时发生错误: {e}")

    async def close_all(self) -> None:
        """关闭所有 MCP 客户端。

        通常在应用程序关闭时调用。
        """
        async with self._lock:
            clients_snapshot = list(self._clients.items())
            self._clients.clear()

        logger.debug("正在关闭所有 MCP 客户端")
        for key, client in clients_snapshot:
            if client is not None:
                try:
                    await client.close()
                except Exception as e:
                    logger.warning(f"关闭 MCP 客户端 '{key}' 时发生错误: {e}")

    async def _add_client(
        self,
        key: str,
        client_config: "MCPClientConfig",
        timeout: float = 60.0,
    ) -> None:
        """添加新客户端（在初始设置期间使用）。

        参数:
            key: 客户端标识符
            client_config: 客户端配置
            timeout: 连接超时时间（单位：秒，默认 60s）
        """
        client = self._build_client(client_config)

        # 添加超时处理，防止无限期阻塞
        await asyncio.wait_for(client.connect(), timeout=timeout)

        async with self._lock:
            self._clients[key] = client

    @staticmethod
    def _build_client(client_config: "MCPClientConfig") -> Any:
        """根据配置的传输方式构建 MCP 客户端实例。"""
        # 保存重建信息，用于会话中断后的自动恢复
        rebuild_info = {
            "name": client_config.name,
            "transport": client_config.transport,
            "url": client_config.url,
            "headers": client_config.headers or None,
            "command": client_config.command,
            "args": list(client_config.args),
            "env": dict(client_config.env),
            "cwd": client_config.cwd or None,
        }

        if client_config.transport == "stdio":
            # 构建标准输入输出 (StdIO) 传输的客户端
            client = StdIOStatefulClient(
                name=client_config.name,
                command=client_config.command,
                args=client_config.args,
                env=client_config.env,
                cwd=client_config.cwd or None,
            )
            setattr(client, "_copaw_rebuild_info", rebuild_info)
            return client

        # 构建基于 HTTP 传输的客户端
        client = HttpStatefulClient(
            name=client_config.name,
            transport=client_config.transport,
            url=client_config.url,
            headers=client_config.headers or None,
        )
        setattr(client, "_copaw_rebuild_info", rebuild_info)
        return client
