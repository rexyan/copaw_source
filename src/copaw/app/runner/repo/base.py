# -*- coding: utf-8 -*-
"""聊天仓库模块，用于存储聊天/会话规范（Chat/Session Specs）。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from ..models import ChatSpec, ChatsFile
from ...channels.schema import DEFAULT_CHANNEL


class BaseChatRepository(ABC):
    """聊天规范持久化的抽象基类仓库。"""

    @abstractmethod
    async def load(self) -> ChatsFile:
        """从存储中加载所有聊天规范。"""
        raise NotImplementedError

    @abstractmethod
    async def save(self, chats_file: ChatsFile) -> None:
        """将所有聊天规范持久化到存储中（如果可能，应确保原子性）。"""
        raise NotImplementedError

    # ---- 便捷操作方法 ----

    async def list_chats(self) -> list[ChatSpec]:
        """列出所有聊天规范。"""
        cf = await self.load()
        return cf.chats

    async def get_chat(self, chat_id: str) -> Optional[ChatSpec]:
        """根据 chat_id (UUID) 获取聊天规范。

        参数:
            chat_id: 聊天的 UUID

        返回:
            ChatSpec 实例，如果未找到则返回 None
        """
        cf = await self.load()
        for chat in cf.chats:
            if chat.id == chat_id:
                return chat
        return None

    async def get_chat_by_id(
        self,
        session_id: str,
        user_id: str,
        channel: str = DEFAULT_CHANNEL,
    ) -> Optional[ChatSpec]:
        """根据 session_id、user_id 和 channel 获取聊天规范。

        参数:
            session_id: 会话标识符（例如 "discord:alice"）
            user_id: 用户标识符
            channel: 频道标识符

        返回:
            ChatSpec 实例，如果未找到则返回 None
        """
        import logging

        logger = logging.getLogger(__name__)

        cf = await self.load()

        logger.debug(
            f"get_chat_by_id: 正在从 {len(cf.chats)} 个聊天中查找 "
            f"session_id={session_id}, user_id={user_id}, "
            f"channel={channel}",
        )

        for chat in cf.chats:
            if (
                chat.session_id == session_id
                and chat.user_id == user_id
                and chat.channel == channel
            ):
                logger.debug(f"get_chat_by_id: 找到匹配项: {chat.id}")
                return chat

        logger.debug("get_chat_by_id: 未找到匹配项")
        return None

    async def upsert_chat(self, spec: ChatSpec) -> None:
        """插入或更新聊天规范。

        参数:
            spec: 要更新或插入的聊天规范实例
        """
        cf = await self.load()
        for i, c in enumerate(cf.chats):
            if c.id == spec.id:
                cf.chats[i] = spec
                break
        else:
            cf.chats.append(spec)
        await self.save(cf)

    async def delete_chats(self, chat_ids: list[str]) -> bool:
        """根据 chat_id (UUID) 列表删除聊天规范。

        参数:
            chat_ids: 聊天 ID 列表

        返回:
            如果成功删除了任何项则返回 True，如果未找到匹配项则返回 False
        """
        if not chat_ids:
            return False

        cf = await self.load()
        before = len(cf.chats)
        cf.chats = [c for c in cf.chats if c.id not in chat_ids]
        if len(cf.chats) == before:
            return False
        await self.save(cf)
        return True

    async def filter_chats(
        self,
        user_id: Optional[str] = None,
        channel: Optional[str] = None,
    ) -> list[ChatSpec]:
        """根据 user_id 和/或 channel 过滤聊天规范。

        参数:
            user_id: 可选的用户 ID 过滤器
            channel: 可选的频道过滤器

        返回:
            过滤后的聊天规范列表
        """
        cf = await self.load()
        results = cf.chats

        if user_id is not None:
            results = [c for c in results if c.user_id == user_id]

        if channel is not None:
            results = [c for c in results if c.channel == channel]

        return results
