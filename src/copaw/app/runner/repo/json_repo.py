# -*- coding: utf-8 -*-
"""基于 JSON 的聊天仓库实现。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from ..models import ChatsFile
from .base import BaseChatRepository


class JsonChatRepository(BaseChatRepository):
    """基于 chats.json 的仓库（单文件存储）。

    在一个 JSON 文件中存储 chat_id (UUID) 到 session_id 的映射关系。
    类似于 crons 模块中的 JsonJobRepository 模式。

    注意：
    - 仅适用于单机环境，未实现跨进程锁。
    - 原子化写入：先写入临时文件，然后进行替换。
    """

    def __init__(self, path: Path | str):
        """初始化 JSON 聊天仓库。

        参数:
            path: chats.json 文件的路径
        """
        if isinstance(path, str):
            path = Path(path)
        self._path = path.expanduser()  # 展开用户目录（~）

    @property
    def path(self) -> Path:
        """获取仓库文件路径。"""
        return self._path

    async def load(self) -> ChatsFile:
        """从 JSON 文件加载聊天规范。

        返回:
            包含所有聊天规范的 ChatsFile 对象
        """
        if not self._path.exists():
            # 如果文件不存在，返回初始版本的空对象
            return ChatsFile(version=1, chats=[])

        # 读取并解析 JSON 数据
        data = json.loads(self._path.read_text(encoding="utf-8"))
        # 使用 Pydantic 模型进行校验和实例化
        return ChatsFile.model_validate(data)

    async def save(self, chats_file: ChatsFile) -> None:
        """原子化地将聊天规范保存到 JSON 文件。

        参数:
            chats_file: 要持久化的 ChatsFile 对象
        """
        # 如果父目录不存在则创建
        self._path.parent.mkdir(parents=True, exist_ok=True)

        # 先写入临时文件（确保原子性写入，防止写入过程中断导致原文件损坏）
        tmp_path = self._path.with_suffix(self._path.suffix + ".tmp")
        payload = chats_file.model_dump(mode="json")

        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        # 原子化替换（shutil.move 在 Windows 上也能很好地处理跨磁盘移动）
        shutil.move(str(tmp_path), str(self._path))
