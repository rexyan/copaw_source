# -*- coding: utf-8 -*-
"""聊天管理器，用于管理聊天规范（Chat Specification）。"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

from ..channels.schema import DEFAULT_CHANNEL
from .models import ChatSpec
from .repo import BaseChatRepository

logger = logging.getLogger(__name__)


class ChatManager:
    """在仓库中管理聊天规范（ChatSpec）。

    仅处理 ChatSpec 的增删改查（CRUD）操作。
    不管理 Redis 会话状态——那是执行器（runner）会话的任务。

    类似于 crons 模块中 CronManager 的角色。
    """

    def __init__(
        self,
        *,
        repo: BaseChatRepository,
    ):
        """初始化聊天管理器。

        参数:
            repo: 用于持久化存储的聊天规范仓库
        """
        self._repo = repo
        self._lock = asyncio.Lock()  # 用于并发控制的锁
        logger.info(
            f"ChatManager 已创建，仓库路径: {repo.path}",
        )

    # ----- 读取操作 -----

    async def list_chats(
        self,
        user_id: Optional[str] = None,
        channel: Optional[str] = None,
    ) -> list[ChatSpec]:
        """列出聊天规范，支持可选的过滤条件。

        参数:
            user_id: 可选的用户 ID 过滤
            channel: 可选的频道过滤

        返回:
            聊天规范列表
        """
        async with self._lock:
            logger.debug(
                f"list_chats: 仓库路径={self._repo.path}, "
                f"过滤器: user_id={user_id}, channel={channel}",
            )
            return await self._repo.filter_chats(
                user_id=user_id,
                channel=channel,
            )

    async def get_chat(self, chat_id: str) -> Optional[ChatSpec]:
        """根据 chat_id (UUID) 获取聊天规范。

        参数:
            chat_id: 聊天的 UUID

        返回:
            聊天规范，如果未找到则返回 None
        """
        async with self._lock:
            return await self._repo.get_chat(chat_id)

    async def get_or_create_chat(
        self,
        session_id: str,
        user_id: str,
        channel: str = DEFAULT_CHANNEL,
        name: str = "New Chat",
    ) -> ChatSpec:
        """获取现有聊天或创建新聊天。

        常用于处理来自频道的聊天时的自动注册逻辑。

        参数:
            session_id: 会话标识符 (通常为 channel:user_id)
            user_id: 用户标识符
            channel: 频道名称
            name: 聊天名称

        返回:
            聊天规范（现有的或新创建的）
        """
        async with self._lock:
            # 尝试根据 session_id 查找现有聊天
            logger.debug(
                f"get_or_create_chat: 正在查找现有聊天: "
                f"session_id={session_id}, user_id={user_id}, "
                f"channel={channel}",
            )
            existing = await self._repo.get_chat_by_id(
                session_id,
                user_id,
                channel,
            )
            if existing:
                logger.debug(
                    f"get_or_create_chat: 找到现有聊天: {existing.id}",
                )
                return existing

            # 创建新聊天
            logger.debug(
                f"get_or_create_chat: 正在为 session_id={session_id} 创建新聊天",
            )
            spec = ChatSpec(
                session_id=session_id,
                user_id=user_id,
                channel=channel,
                name=name,
            )
            # 在已持锁的情况下调用内部更新/插入方法
            await self._repo.upsert_chat(spec)
            logger.debug(
                f"已自动注册新聊天: {spec.id} -> {session_id}",
            )
            return spec

    async def create_chat(self, spec: ChatSpec) -> ChatSpec:
        """创建一个新聊天。

        参数:
            spec: 聊天规范（如果未设置 chat_id，则会自动生成）

        返回:
            创建的聊天规范
        """
        async with self._lock:
            await self._repo.upsert_chat(spec)
            return spec

    async def update_chat(self, spec: ChatSpec) -> ChatSpec:
        """更新现有的聊天规范。

        参数:
            spec: 已更新的聊天规范

        返回:
            更新后的聊天规范
        """
        async with self._lock:
            spec.updated_at = datetime.now(timezone.utc)
            await self._repo.upsert_chat(spec)
            return spec

    async def delete_chats(self, chat_ids: list[str]) -> bool:
        """删除聊天规范。

        注意：此操作仅删除规范定义。Redis 中的会话状态不会被删除。

        参数:
            chat_ids: 聊天 ID 列表

        返回:
            如果删除成功返回 True，如果未找到返回 False
        """
        async with self._lock:
            deleted = await self._repo.delete_chats(chat_ids)

            if deleted:
                logger.debug(f"已删除聊天: {chat_ids}")

            return deleted

    async def count_chats(
        self,
        user_id: Optional[str] = None,
        channel: Optional[str] = None,
    ) -> int:
        """统计匹配过滤条件的聊天数量。

        参数:
            user_id: 可选的用户 ID 过滤
            channel: 可选的频道过滤

        返回:
            匹配的聊天数量
        """
        async with self._lock:
            chats = await self._repo.filter_chats(
                user_id=user_id,
                channel=channel,
            )
            return len(chats)
