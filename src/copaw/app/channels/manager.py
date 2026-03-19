# -*- coding: utf-8 -*-
# pylint: disable=protected-access
# ChannelManager 是 BaseChannel 的框架所有者，必须作为协议的一部分调用
# _is_native_payload 和 _consume_one_request。

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Set,
    Tuple,
)

from ...config import get_available_channels
from .base import BaseChannel, ContentType, ProcessHandler, TextContent
from .registry import get_channel_registry

if TYPE_CHECKING:
    from ....config.config import Config

logger = logging.getLogger(__name__)

# 用户回复发送后的回调函数类型定义：(channel, user_id, session_id)
OnLastDispatch = Optional[Callable[[str, str, str], None]]

# 每个频道队列的默认最大容量
_CHANNEL_QUEUE_MAXSIZE = 1000

# 每个频道的消费者工作协程数量：从队列中排空相同会话的消息并并行处理
_CONSUMER_WORKERS_PER_CHANNEL = 4


def _drain_same_key(
    q: asyncio.Queue,
    ch: BaseChannel,
    key: str,
    first_payload: Any,
) -> List[Any]:
    """从队列中排空具有相同防抖键（debounce key）的载荷；返回批处理列表。"""
    batch = [first_payload]
    put_back: List[Any] = []
    while True:
        try:
            p = q.get_nowait()
        except asyncio.QueueEmpty:
            break
        # 如果新取出的消息与当前处理的消息属于同一会话，则加入批处理
        if ch.get_debounce_key(p) == key:
            batch.append(p)
        else:
            # 否则放回待处理列表，稍后重新入队
            put_back.append(p)
    # 将不属于当前批次的消息按原样放回队列前端（模拟 peek）
    for p in put_back:
        q.put_nowait(p)
    return batch


async def _process_batch(ch: BaseChannel, batch: List[Any]) -> None:
    """根据需要合并并处理一批载荷（原生载荷或请求对象）。"""
    if ch.channel == "dingtalk" and batch and ch._is_native_payload(batch[0]):
        first = batch[0] if isinstance(batch[0], dict) else {}
        logger.info(
            "manager _process_batch dingtalk: batch_len=%s first_has_sw=%s",
            len(batch),
            bool(first.get("session_webhook")),
        )

    # 如果有多个消息且是原生载荷，进行合并处理（例如合并连续的文字或图片）
    if len(batch) > 1 and ch._is_native_payload(batch[0]):
        merged = ch.merge_native_items(batch)
        if ch.channel == "dingtalk" and isinstance(merged, dict):
            logger.info(
                "manager _process_batch dingtalk merged: has_sw=%s",
                bool(merged.get("session_webhook")),
            )
        await ch._consume_one_request(merged)
    elif len(batch) > 1:
        # 如果是多个请求对象，合并请求
        merged = ch.merge_requests(batch)
        if merged is not None:
            await ch._consume_one_request(merged)
        else:
            # 无法合并时处理第一条
            await ch.consume_one(batch[0])
    elif ch._is_native_payload(batch[0]):
        # 单个原生载荷
        await ch._consume_one_request(batch[0])
    else:
        # 单个普通载荷
        await ch.consume_one(batch[0])


def _put_pending_merged(
    ch: BaseChannel,
    q: asyncio.Queue,
    pending: List[Any],
) -> None:
    """如果存在多个待处理项，则合并它们并放入队列。"""
    if not pending:
        return
    merged = None
    if len(pending) > 1 and ch._is_native_payload(pending[0]):
        merged = ch.merge_native_items(pending)
    elif len(pending) > 1:
        merged = ch.merge_requests(pending)

    if merged is not None:
        q.put_nowait(merged)
    else:
        for p in pending:
            q.put_nowait(p)


class ChannelManager:
    """管理频道队列和消费者循环；频道通过 consume_one() 定义如何消费数据。

    通过 enqueue(channel_id, payload) 进行入队（线程安全）。
    """

    def __init__(self, channels: List[BaseChannel]):
        """初始化频道管理器。

        参数:
            channels: 初始频道列表
        """
        self.channels = channels
        self._lock = asyncio.Lock()
        self._queues: Dict[str, asyncio.Queue] = {}
        self._consumer_tasks: List[asyncio.Task[None]] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        # 正在处理中的会话：(channel_id, debounce_key) -> 在工作协程处理时为 True。
        # 期间到达的新载荷会进入 _pending，在工作协程完成后合并。
        self._in_progress: Set[Tuple[str, str]] = set()
        self._pending: Dict[Tuple[str, str], List[Any]] = {}

        # 按键锁：确保同一会话的消息被同一个工作协程按顺序处理，
        # 避免 [图片1, 文字] 被分配给不同协程导致顺序错乱或 AgentRequest 内容重复。
        self._key_locks: Dict[Tuple[str, str], asyncio.Lock] = {}

    @classmethod
    def from_env(
        cls,
        process: ProcessHandler,
        on_last_dispatch: OnLastDispatch = None,
    ) -> "ChannelManager":
        """从环境变量创建频道并注入统一的处理函数。

        参数:
            process: 处理 AgentRequest 生成 Event 流的函数（通常为 runner.stream_query）
            on_last_dispatch: 用户发送+回复完成后调用的回调
        """
        available = get_available_channels()
        registry = get_channel_registry()
        channels: list[BaseChannel] = [
            ch_cls.from_env(process, on_reply_sent=on_last_dispatch)
            for key, ch_cls in registry.items()
            if key in available
        ]
        return cls(channels)

    @classmethod
    def from_config(
        cls,
        process: ProcessHandler,
        config: "Config",
        on_last_dispatch: OnLastDispatch = None,
        workspace_dir: Path | None = None,
    ) -> "ChannelManager":
        """从配置（config.json 或 agent.json）创建频道。

        参数:
            process: 智能体通信处理函数
            config: 包含频道配置的对象
            on_last_dispatch: 分发事件的回调
            workspace_dir: 智能体工作目录，用于存储频道状态文件
        """
        available = get_available_channels()
        ch = config.channels
        show_tool_details = getattr(config, "show_tool_details", True)
        extra = getattr(ch, "__pydantic_extra__", None) or {}

        channels: list[BaseChannel] = []
        for key, ch_cls in get_channel_registry().items():
            if key not in available:
                continue
            ch_cfg = getattr(ch, key, None)
            if ch_cfg is None and key in extra:
                from types import SimpleNamespace

                raw = extra[key]
                ch_cfg = SimpleNamespace(**raw) if isinstance(raw, dict) else raw
            if ch_cfg is None:
                continue

            # 检查频道是否已启用
            enabled = getattr(ch_cfg, "enabled", False)
            if not enabled:
                continue

            filter_tool_messages = getattr(
                ch_cfg,
                "filter_tool_messages",
                False,
            )
            filter_thinking = getattr(
                ch_cfg,
                "filter_thinking",
                False,
            )

            # 构建频道初始化参数
            from_config_kwargs = {
                "process": process,
                "config": ch_cfg,
                "on_reply_sent": on_last_dispatch,
                "show_tool_details": show_tool_details,
                "filter_tool_messages": filter_tool_messages,
                "filter_thinking": filter_thinking,
            }

            # 仅向支持 workspace_dir 的频道传递该参数
            import inspect

            sig = inspect.signature(ch_cls.from_config)
            if "workspace_dir" in sig.parameters:
                from_config_kwargs["workspace_dir"] = workspace_dir

            channels.append(ch_cls.from_config(**from_config_kwargs))

        return cls(channels)

    def _make_enqueue_cb(self, channel_id: str) -> Callable[[Any], None]:
        """返回一个将载荷入队到指定频道的匿名回调函数。"""

        def cb(payload: Any) -> None:
            self.enqueue(channel_id, payload)

        return cb

    def _enqueue_one(self, channel_id: str, payload: Any) -> None:
        """在事件循环中运行：入队，或者在会话处理中时追加到待处理列表。"""
        q = self._queues.get(channel_id)
        if not q:
            logger.debug("enqueue: channel=%s 没有对应的队列", channel_id)
            return
        ch = next(
            (c for c in self.channels if c.channel == channel_id),
            None,
        )
        if not ch:
            q.put_nowait(payload)
            return

        # 获取防抖键，用于判断是否属于同一对话
        key = ch.get_debounce_key(payload)
        if channel_id == "dingtalk" and isinstance(payload, dict):
            logger.info(
                "manager _enqueue_one dingtalk: key=%s in_progress=%s "
                "payload_has_sw=%s -> %s",
                key,
                (channel_id, key) in self._in_progress,
                bool(payload.get("session_webhook")),
                "pending" if (channel_id, key) in self._in_progress else "queue",
            )

        # 如果该会话正在被某个工作协程处理，则暂存到 pending
        if (channel_id, key) in self._in_progress:
            self._pending.setdefault((channel_id, key), []).append(payload)
            return

        # 否则直接入队
        q.put_nowait(payload)

    def enqueue(self, channel_id: str, payload: Any) -> None:
        """将载荷入队到频道。

        线程安全（例如从同步 WebSocket 或轮询线程调用）。
        如果此会话已在处理中，载荷将被持有在 pending 中，并在工作协程完成时合并。
        请在调用 start_all() 后使用。
        """
        if not self._queues.get(channel_id):
            logger.debug("enqueue: channel=%s 没有对应的队列", channel_id)
            return
        if self._loop is None:
            logger.warning("enqueue: channel=%s 的事件循环未设置", channel_id)
            return
        # 线程安全地在事件循环中调度入队操作
        self._loop.call_soon_threadsafe(
            self._enqueue_one,
            channel_id,
            payload,
        )

    async def _consume_channel_loop(
        self,
        channel_id: str,
        worker_index: int,
    ) -> None:
        """运行一个消费者工作协程。

        流程：取出载荷 -> 排空队列中相同会话的后续消息 -> 标记会话处理中 -> 批处理合并
        -> 执行一次处理 -> 将期间产生的 pending 消息（已合并）重新入队。
        每个频道多个工作协程允许并行处理不同的会话。
        """
        q = self._queues.get(channel_id)
        if not q:
            return
        while True:
            try:
                # 等待并获取队列中的下一个任务
                payload = await q.get()
                ch = await self.get_channel(channel_id)
                if not ch:
                    continue

                key = ch.get_debounce_key(payload)
                # 获取该会话的锁，确保同一时间只有一个协程在处理该会话
                key_lock = self._key_locks.setdefault(
                    (channel_id, key),
                    asyncio.Lock(),
                )
                async with key_lock:
                    self._in_progress.add((channel_id, key))
                    # 尝试一次性取出队列中所有属于该会话的消息进行批处理
                    batch = _drain_same_key(q, ch, key, payload)

                try:
                    await _process_batch(ch, batch)
                finally:
                    # 处理结束，标记完成并清理 pending
                    self._in_progress.discard((channel_id, key))
                    pending = self._pending.pop((channel_id, key), [])
                    # 将处理期间新产生的消息合并后放回队列前端，以便下次循环立即处理
                    _put_pending_merged(ch, q, pending)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception(
                    "频道 consume_one 失败: channel=%s worker=%s",
                    channel_id,
                    worker_index,
                )

    async def start_all(self) -> None:
        """启动所有频道的队列和消费者工作协程。"""
        self._loop = asyncio.get_running_loop()
        async with self._lock:
            snapshot = list(self.channels)

        # 1. 为每个频道创建异步队列并设置入队回调
        for ch in snapshot:
            if getattr(ch, "uses_manager_queue", True):
                self._queues[ch.channel] = asyncio.Queue(
                    maxsize=_CHANNEL_QUEUE_MAXSIZE,
                )
                ch.set_enqueue(self._make_enqueue_cb(ch.channel))

        # 2. 为每个频道启动消费者工作协程
        for ch in snapshot:
            if ch.channel in self._queues:
                for w in range(_CONSUMER_WORKERS_PER_CHANNEL):
                    task = asyncio.create_task(
                        self._consume_channel_loop(ch.channel, w),
                        name=f"channel_consumer_{ch.channel}_{w}",
                    )
                    self._consumer_tasks.append(task)

        logger.debug(
            "正在启动频道=%s 队列=%s",
            [g.channel for g in snapshot],
            list(self._queues.keys()),
        )

        # 3. 启动频道底层的轮询或连接
        for g in snapshot:
            try:
                await g.start()
            except Exception:
                logger.exception(f"启动频道失败: {g.channel}")

    async def stop_all(self) -> None:
        """停止所有频道和消费者协程。"""
        self._in_progress.clear()
        self._pending.clear()
        # 取消所有消费者任务
        for task in self._consumer_tasks:
            task.cancel()

        if self._consumer_tasks:
            _, pending = await asyncio.wait(
                self._consumer_tasks,
                timeout=5.0,
                return_when=asyncio.ALL_COMPLETED,
            )
            if pending:
                logger.warning(
                    "stop_all: 5秒后仍有 %s 个消费者任务未完成",
                    len(pending),
                )

        self._consumer_tasks.clear()
        self._queues.clear()

        async with self._lock:
            snapshot = list(self.channels)
        for ch in snapshot:
            ch.set_enqueue(None)

        async def _stop(ch):
            try:
                await ch.stop()
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception(f"停止频道失败: {ch.channel}")

        # 逆序停止频道
        await asyncio.gather(*[_stop(g) for g in reversed(snapshot)])

    async def get_channel(self, channel: str) -> Optional[BaseChannel]:
        """根据名称获取频道实例。"""
        async with self._lock:
            for ch in self.channels:
                if ch.channel == channel:
                    return ch
            return None

    async def replace_channel(
        self,
        new_channel: BaseChannel,
    ) -> None:
        """根据名称替换单个频道。

        流程：确保新频道的队列/入队回调 -> 启动新频道（在锁外，可能较慢）
        -> 替换并停止旧频道（在锁内）。
        """
        new_channel_name = new_channel.channel
        # 1) 启动前确保队列和入队回调已准备好，以便频道（如钉钉）注册合法的回调句柄。
        if new_channel_name not in self._queues:
            if getattr(new_channel, "uses_manager_queue", True):
                self._queues[new_channel_name] = asyncio.Queue(
                    maxsize=_CHANNEL_QUEUE_MAXSIZE,
                )
                for w in range(_CONSUMER_WORKERS_PER_CHANNEL):
                    task = asyncio.create_task(
                        self._consume_channel_loop(new_channel_name, w),
                        name=f"channel_consumer_{new_channel_name}_{w}",
                    )
                    self._consumer_tasks.append(task)
        new_channel.set_enqueue(self._make_enqueue_cb(new_channel_name))

        # 2) 在锁外预启动新频道（可能涉及耗时的流式连接建立等）
        logger.info(f"正在预启动新频道: {new_channel_name}")
        try:
            await new_channel.start()
        except Exception:
            logger.exception(
                f"启动新频道失败: {new_channel_name}",
            )
            try:
                await new_channel.stop()
            except Exception:
                pass
            raise

        # 3) 在锁内执行切换并停止旧频道
        async with self._lock:
            old_channel = None
            for i, ch in enumerate(self.channels):
                if ch.channel == new_channel_name:
                    old_channel = ch
                    self.channels[i] = new_channel
                    break

            if old_channel is None:
                logger.info(f"正在添加新频道: {new_channel_name}")
                self.channels.append(new_channel)
            else:
                logger.info(f"正在停止旧频道: {old_channel.channel}")
                try:
                    await old_channel.stop()
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.exception(
                        f"停止旧频道失败: {old_channel.channel}",
                    )

    async def send_event(
        self,
        *,
        channel: str,
        user_id: str,
        session_id: str,
        event: Any,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """向特定频道发送 Runner 事件（非流式）。"""
        ch = await self.get_channel(channel)
        if not ch:
            raise KeyError(f"未找到频道: {channel}")

        merged_meta = dict(meta or {})
        merged_meta["session_id"] = session_id
        merged_meta["user_id"] = user_id

        # 合并机器人前缀配置
        bot_prefix = getattr(ch, "bot_prefix", None) or getattr(
            ch,
            "_bot_prefix",
            None,
        )
        if bot_prefix and "bot_prefix" not in merged_meta:
            merged_meta["bot_prefix"] = bot_prefix

        await ch.send_event(
            user_id=user_id,
            session_id=session_id,
            event=event,
            meta=merged_meta,
        )

    async def send_text(
        self,
        *,
        channel: str,
        user_id: str,
        session_id: str,
        text: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """向特定频道发送纯文本消息（用于定时任务等场景）。"""
        ch = await self.get_channel(channel.lower())
        if not ch:
            raise KeyError(f"未找到频道: {channel}")

        # 将 (user_id, session_id) 映射为频道特定的目标标识（to_handle）
        to_handle = ch.to_handle_from_target(
            user_id=user_id,
            session_id=session_id,
        )
        ch_name = getattr(ch, "channel", channel)
        logger.info(
            "频道 send_text: channel=%s user_id=%s session_id=%s " "to_handle=%s",
            ch_name,
            (user_id or "")[:40],
            (session_id or "")[:40],
            (to_handle or "")[:60],
        )

        # 保持与智能体流水线一致的行为：如果有固定前缀，则合并到元数据
        merged_meta = dict(meta or {})
        bot_prefix = getattr(ch, "bot_prefix", None) or getattr(
            ch,
            "_bot_prefix",
            None,
        )
        if bot_prefix and "bot_prefix" not in merged_meta:
            merged_meta["bot_prefix"] = bot_prefix
        merged_meta["session_id"] = session_id
        merged_meta["user_id"] = user_id

        # 作为内容部分发送（单个文本部分；使用 TextContent 以确保频道的方法能正常获取类型和文本）
        await ch.send_content_parts(
            to_handle,
            [TextContent(type=ContentType.TEXT, text=text)],
            merged_meta,
        )
