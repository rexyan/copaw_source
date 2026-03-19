# -*- coding: utf-8 -*-
# pylint: disable=too-many-branches,too-many-statements,unused-argument
# pylint: disable=too-many-public-methods,unnecessary-pass
"""
基础频道模块：绑定到 AgentRequest/AgentResponse，通过统一流程处理不同平台的通信。
"""
from __future__ import annotations

import asyncio
import logging
from abc import ABC
from typing import (
    Optional,
    Dict,
    Any,
    List,
    Union,
    AsyncIterator,
    Callable,
    TYPE_CHECKING,
)

from agentscope_runtime.engine.schemas.agent_schemas import (
    RunStatus,
    ContentType,
    TextContent,
    ImageContent,
    VideoContent,
    AudioContent,
    FileContent,
    RefusalContent,
    MessageType,
)

from .renderer import MessageRenderer, RenderStyle
from .schema import ChannelType
from ...config.utils import load_config

# 用于入队载荷的可选回调（由管理器设置）
EnqueueCallback = Optional[Callable[[Any], None]]

# 当发送了由用户发起的回复时调用 (channel, user_id, session_id)
OnReplySent = Optional[Callable[[str, str, str], None]]

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from agentscope_runtime.engine.schemas.agent_schemas import (
        AgentRequest,
        AgentResponse,
        Event,
    )

# 处理函数：接受 AgentRequest，生成 Event 流
# (包括状态为 completed 的消息事件)
ProcessHandler = Callable[[Any], AsyncIterator["Event"]]

# 传出内容部分 = 运行时内容类型 (不包含 Dict[str, Any])
OutgoingContentPart = Union[
    TextContent,
    ImageContent,
    VideoContent,
    AudioContent,
    FileContent,
    RefusalContent,
]


class BaseChannel(ABC):
    """所有频道的基类。队列由 ChannelManager 管理；频道定义如何通过 consume_one() 消费数据。"""

    channel: ChannelType

    # 如果为 True，管理器会为该频道创建队列和消费者循环。
    uses_manager_queue: bool = True

    def __init__(
        self,
        process: ProcessHandler,
        on_reply_sent: OnReplySent = None,
        show_tool_details: bool = True,
        filter_tool_messages: bool = False,
        filter_thinking: bool = False,
        dm_policy: str = "open",
        group_policy: str = "open",
        allow_from: Optional[list] = None,
        deny_message: str = "",
        require_mention: bool = False,
    ):
        """
        初始化基础频道。

        参数:
            process: 智能体处理函数。
            on_reply_sent: 发送回复后的回调函数。
            show_tool_details: 是否显示工具执行细节。
            filter_tool_messages: 是否过滤掉工具消息。
            filter_thinking: 是否过滤掉思考过程。
            dm_policy: 私聊策略 ("open" 或 "restricted")。
            group_policy: 群聊策略 ("open" 或 "restricted")。
            allow_from: 允许使用的用户/群组 ID 列表。
            deny_message: 拒绝访问时发送的消息。
            require_mention: 群聊中是否需要被提及（@）才响应。
        """
        self._process = process
        self._on_reply_sent = on_reply_sent
        self._show_tool_details = show_tool_details
        self._filter_tool_messages = filter_tool_messages
        self._filter_thinking = filter_thinking
        self.dm_policy = dm_policy or "open"
        self.group_policy = group_policy or "open"
        self.allow_from = set(allow_from or [])
        self.deny_message = deny_message or ""
        self.require_mention = require_mention
        self._enqueue: EnqueueCallback = None
        cfg = load_config()
        # 内部工具：不显示给用户的内置工具列表
        internal_tools = frozenset(
            name
            for name, tc in cfg.tools.builtin_tools.items()
            if not tc.display_to_user
        )
        self._render_style = RenderStyle(
            show_tool_details=show_tool_details,
            filter_tool_messages=filter_tool_messages,
            filter_thinking=filter_thinking,
            internal_tools=internal_tools,
        )
        self._renderer = MessageRenderer(self._render_style)
        self._http: Optional[Any] = None

        # 没带文本的消息内容：如果没有文本，先缓存，等文本到了再合并。Key = session_id。
        self._pending_content_by_session: Dict[str, List[Any]] = {}

        # 时间防抖：合并指定秒数内的原生载荷。
        # 在子类中设置为 > 0 (例如 0.3)。Key = get_debounce_key(payload)。
        self._debounce_seconds: float = 0.0
        self._debounce_pending: Dict[str, List[Any]] = {}
        self._debounce_timers: Dict[str, asyncio.Task[None]] = {}

    def _is_native_payload(self, payload: Any) -> bool:
        """如果载荷是可以进行时间防抖的原生字典，则返回 True。"""
        return isinstance(payload, dict) and "content_parts" in payload

    def get_debounce_key(self, payload: Any) -> str:
        """
        获取时间防抖的 Key (相同的 Key = 同一段对话)。
        委托给 ``resolve_session_id``，使每个频道自动获得会话范围的隔离。
        """
        if isinstance(payload, dict):
            sender_id = payload.get("sender_id") or ""
            meta = payload.get("meta") or {}
            return payload.get("session_id") or self.resolve_session_id(
                sender_id,
                meta,
            )
        return getattr(payload, "session_id", "") or ""

    def merge_native_items(self, items: List[Any]) -> Any:
        """
        将多个原生载荷合并为一个。可以在子类中重写以处理特定频道的合并（如 meta 键）。
        默认逻辑：拼接 content_parts，合并 meta (reply_future, reply_loop 等)。
        """
        if not items:
            return None
        first = items[0] if isinstance(items[0], dict) else {}
        merged_parts: List[Any] = []
        merged_meta: Dict[str, Any] = dict(first.get("meta") or {})
        for it in items:
            p = it if isinstance(it, dict) else {}
            merged_parts.extend(p.get("content_parts") or [])
            m = p.get("meta") or {}
            for k in (
                "reply_future",
                "reply_loop",
                "incoming_message",
                "conversation_id",
                "message_id",
            ):
                if k in m:
                    merged_meta[k] = m[k]
        return {
            "channel_id": first.get("channel_id") or self.channel,
            "sender_id": first.get("sender_id") or "",
            "content_parts": merged_parts,
            "meta": merged_meta,
        }

    def merge_requests(self, requests: List[Any]) -> Any:
        """
        将多个 AgentRequest 载荷（同一会话）合并为一个。
        用于管理器排空同会话队列时：连接所有内容的 input[0].content，保留第一个请求的元数据/会话。
        返回一个请求；如果请求列表为空则返回 None。
        """
        if not requests:
            return None
        first = requests[0]
        if len(requests) == 1:
            return first
        all_contents: List[Any] = []
        for req in requests:
            inp = getattr(req, "input", None) or []
            if inp and hasattr(inp[0], "content"):
                all_contents.extend(getattr(inp[0], "content") or [])
        if not all_contents:
            return first
        msg = first.input[0]
        if hasattr(msg, "model_copy"):
            new_msg = msg.model_copy(update={"content": all_contents})
        else:
            new_msg = msg
            setattr(new_msg, "content", all_contents)
        if hasattr(first, "model_copy"):
            return first.model_copy(
                update={"input": [new_msg]},
            )
        first.input[0] = new_msg
        return first

    def _on_debounce_buffer_append(
        self,
        key: str,
        payload: Any,
        existing_items: List[Any],
    ) -> None:
        """
        向防抖缓冲区追加内容时的钩子（existing_items 不为空）。
        例如用于解除前一个 reply_future 的阻塞。
        """
        del key
        del payload
        del existing_items

    def _content_has_text(self, contents: List[Any]) -> bool:
        """如果内容中包含至少一个非空的 TEXT 或 REFUSAL，则返回 True。"""
        if not contents:
            return False
        for c in contents:
            t = getattr(c, "type", None)
            if (
                t == ContentType.TEXT
                and (getattr(c, "text", None) or "").strip()
            ):
                return True
            if (
                t == ContentType.REFUSAL
                and (getattr(c, "refusal", None) or "").strip()
            ):
                return True
        return False

    def _apply_no_text_debounce(
        self,
        session_id: str,
        content_parts: List[Any],
    ) -> tuple[bool, List[Any]]:
        """
        防抖：如果内容没有文本，则进行缓冲并返回 (False, [])。
        如果有文本，则返回 (True, merged)，其中包含了之前缓冲的内容。
        """
        if not self._content_has_text(content_parts):
            self._pending_content_by_session.setdefault(
                session_id,
                [],
            ).extend(content_parts)
            logger.debug(
                "频道防抖：没有文本，已缓冲 session_id=%s",
                session_id[:24] if session_id else "",
            )
            return (False, [])
        pending = self._pending_content_by_session.pop(session_id, [])
        merged = pending + list(content_parts)
        return (True, merged)

    def _check_allowlist(
        self,
        sender_id: str,
        is_group: bool,
    ) -> tuple[bool, Optional[str]]:
        """检查发送者是否符合白名单策略。"""
        policy = self.group_policy if is_group else self.dm_policy
        if policy == "open":
            return True, None
        if sender_id in self.allow_from:
            return True, None
        if self.deny_message:
            return False, self.deny_message
        if is_group:
            return (
                False,
                "抱歉，此机器人仅对授权用户开放。",
            )
        return False, (
            "抱歉，您未获得使用此机器人的授权。 "
            "请联系管理员将您的 ID 添加到白名单。 "
            f"您的 ID: {sender_id}"
        )

    def _check_group_mention(
        self,
        is_group: bool,
        meta: dict,
    ) -> bool:
        """在提及（mention）策略下，返回该消息是否应该被处理。"""
        if not is_group or not self.require_mention:
            return True
        return bool(
            meta.get("bot_mentioned") or meta.get("has_bot_command"),
        )

    def set_enqueue(self, cb: EnqueueCallback) -> None:
        """设置入队回调（由 ChannelManager 调用）。"""
        self._enqueue = cb

    @classmethod
    def from_env(
        cls,
        process: ProcessHandler,
        on_reply_sent: OnReplySent = None,
    ) -> "BaseChannel":
        """从环境变量创建频道。"""
        raise NotImplementedError

    @classmethod
    def from_config(
        cls,
        process: ProcessHandler,
        config: Any,
        on_reply_sent: OnReplySent = None,
        show_tool_details: bool = True,
        filter_tool_messages: bool = False,
        filter_thinking: bool = False,
    ) -> "BaseChannel":
        """从配置对象创建频道。"""
        raise NotImplementedError

    def resolve_session_id(
        self,
        sender_id: str,
        channel_meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        将发送者和可选的频道元数据映射为 session_id。
        子类中可以重写以实现特定频道的会话键（例如用于 Cron 查找的会话 ID 短后缀）。
        """
        return f"{self.channel}:{sender_id}"

    def build_agent_request_from_user_content(
        self,
        channel_id: str,
        sender_id: str,
        session_id: str,
        content_parts: List[Any],
        channel_meta: Optional[Dict[str, Any]] = None,
    ) -> "AgentRequest":
        """
        从运行时内容部分（消息内容列表）构建 AgentRequest。
        直接使用 agentscope_runtime 的 Message/Content 类型。
        子类在将原生载荷解析为 content_parts 后调用此方法。
        """
        from agentscope_runtime.engine.schemas.agent_schemas import (
            AgentRequest,
            Message,
            Role,
        )

        if not content_parts:
            content_parts = [
                TextContent(type=ContentType.TEXT, text=" "),
            ]
        msg = Message(
            type=MessageType.MESSAGE,
            role=Role.USER,
            content=content_parts,
        )
        return AgentRequest(
            session_id=session_id,
            user_id=sender_id,
            input=[msg],
            channel=channel_id,
        )

    def build_agent_request_from_native(
        self,
        native_payload: Any,
    ) -> "AgentRequest":
        """
        将频道原生的消息载荷转换为 AgentRequest。
        子类必须实现：解析原生数据 -> content_parts，获取 session_id，然后调用 build_agent_request_from_user_content。
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 必须实现 "
            "build_agent_request_from_native(native_payload)",
        )

    def _payload_to_request(self, payload: Any) -> "AgentRequest":
        """
        将队列载荷转换为 AgentRequest。
        默认逻辑：如果载荷看起来像 AgentRequest，则直接返回；
        否则调用 build_agent_request_from_native(payload)。
        """
        if payload is None:
            raise ValueError("payload is None")
        if hasattr(payload, "session_id") and hasattr(payload, "input"):
            return payload
        return self.build_agent_request_from_native(payload)

    def get_to_handle_from_request(self, request: "AgentRequest") -> str:
        """
        从 AgentRequest 中解析发送目标 (to_handle)。默认使用 user_id。
        对于通过 session_id 发送的频道（如飞书）需要重写此方法。
        """
        return getattr(request, "user_id", "") or ""

    def get_on_reply_sent_args(
        self,
        request: "AgentRequest",
        to_handle: str,
    ) -> tuple:
        """
        获取 _on_reply_sent(channel, *args) 的参数。
        默认返回 (to_handle, session_id)。
        """
        session_id = (
            getattr(request, "session_id", "") or f"{self.channel}:{to_handle}"
        )
        return (to_handle, session_id)

    async def refresh_webhook_or_token(self) -> None:
        """
        可选：刷新 webhook URL 或 API 令牌。
        对于需要定期刷新或在 401 时刷新的频道，需要重写此方法。
        """

    async def consume_one(self, payload: Any) -> None:
        """
        处理来自管理器所属队列的一个载荷。
        如果 _debounce_seconds > 0 且载荷是原生的，则追加到缓冲区并在延迟后刷新；
        否则直接调用 _consume_one_request(payload)。
        不带文本的消息会被缓冲，直到文本消息到达。
        """
        if self._debounce_seconds > 0 and self._is_native_payload(payload):
            key = self.get_debounce_key(payload)
            if key in self._debounce_pending and self._debounce_pending[key]:
                self._on_debounce_buffer_append(
                    key,
                    payload,
                    self._debounce_pending[key],
                )
            self._debounce_pending.setdefault(key, []).append(payload)
            old = self._debounce_timers.pop(key, None)
            if old and not old.done():
                old.cancel()

            async def flush(k: str) -> None:
                await asyncio.sleep(self._debounce_seconds)
                items = self._debounce_pending.pop(k, [])
                self._debounce_timers.pop(k, None)
                if not items:
                    return
                merged = self.merge_native_items(items)
                if not merged:
                    return
                await self._consume_one_request(merged)

            self._debounce_timers[key] = asyncio.create_task(flush(key))
            return
        await self._consume_one_request(payload)

    async def _consume_one_request(self, payload: Any) -> None:
        """
        将载荷转换为请求，应用无文本防抖，运行 _process，
        发送消息，处理错误以及 on_reply_sent 回调。
        """
        request = self._payload_to_request(payload)
        # 从载荷构建元数据，确保 session_webhook 不会因为 AgentRequest 缺少字段而丢失。
        if isinstance(payload, dict):
            meta_from_payload = dict(payload.get("meta") or {})
            if payload.get("session_webhook"):
                meta_from_payload["session_webhook"] = payload[
                    "session_webhook"
                ]
            # 始终附加，以便频道处理过程可以使用它（例如飞书保存 receive_id 用于后续发送）。
            setattr(request, "channel_meta", meta_from_payload)
        session_id = getattr(request, "session_id", "") or ""
        if request.input:
            contents = list(getattr(request.input[0], "content", None) or [])
            should_process, merged = self._apply_no_text_debounce(
                session_id,
                contents,
            )
            if not should_process:
                return
            if merged and (
                hasattr(request.input[0], "model_copy")
                or hasattr(request.input[0], "content")
            ):
                if hasattr(request.input[0], "model_copy"):
                    request.input[0] = request.input[0].model_copy(
                        update={"content": merged},
                    )
                else:
                    request.input[0].content = merged
        to_handle = self.get_to_handle_from_request(request)
        await self._before_consume_process(request)

        if isinstance(payload, dict):
            send_meta = dict(payload.get("meta") or {})
            if payload.get("session_webhook"):
                send_meta["session_webhook"] = payload["session_webhook"]
        else:
            send_meta = getattr(request, "channel_meta", None) or {}

        bot_prefix = getattr(self, "bot_prefix", None) or getattr(
            self,
            "_bot_prefix",
            "",
        )
        if bot_prefix and "bot_prefix" not in send_meta:
            send_meta = {**send_meta, "bot_prefix": bot_prefix}

        logger.info(
            "基础频道 _consume_one_request: send_meta 包含 session_webhook=%s",
            bool((send_meta or {}).get("session_webhook")),
        )
        await self._run_process_loop(request, to_handle, send_meta)

    async def _run_process_loop(
        self,
        request: "AgentRequest",
        to_handle: str,
        send_meta: Dict[str, Any],
    ) -> None:
        """
        运行 _process 并发送事件。可以重写以使用特定频道的循环（如钉钉）。
        """
        last_response = None
        try:
            async for event in self._process(request):
                obj = getattr(event, "object", None)
                status = getattr(event, "status", None)
                if obj == "message" and status == RunStatus.Completed:
                    await self.on_event_message_completed(
                        request,
                        to_handle,
                        event,
                        send_meta,
                    )
                elif obj == "response":
                    last_response = event
                    await self.on_event_response(request, event)
            err_msg = self._get_response_error_message(last_response)
            if err_msg:
                await self._on_consume_error(
                    request,
                    to_handle,
                    f"错误: {err_msg}",
                )
            if self._on_reply_sent:
                args = self.get_on_reply_sent_args(request, to_handle)
                self._on_reply_sent(self.channel, *args)
        except Exception:
            logger.exception("频道 consume_one 失败")
            await self._on_consume_error(
                request,
                to_handle,
                "处理您的请求时发生了错误。",
            )

    def _get_response_error_message(self, last_response: Any) -> Optional[str]:
        """
        从运行时响应事件中提取错误消息。
        """
        if not last_response:
            return None
        resp = last_response
        if getattr(last_response, "data", None) is not None:
            resp = last_response.data
        elif getattr(last_response, "response", None) is not None:
            resp = last_response.response
        err = getattr(resp, "error", None)
        if not err:
            return None
        if hasattr(err, "message"):
            return getattr(err, "message", None) or str(err)
        if isinstance(err, dict):
            return err.get("message") or str(err)
        return str(err)

    async def _before_consume_process(self, request: "AgentRequest") -> None:
        """
        在运行 _process 之前每个 consume_one 调用一次的钩子。
        例如在飞书中保存 receive_id 以便后续发送。
        """

    async def on_event_message_completed(
        self,
        request: "AgentRequest",
        to_handle: str,
        event: Any,
        send_meta: Dict[str, Any],
    ) -> None:
        """
        钩子：一个消息事件已完成。默认行为：发送该消息内容。
        可以重写以支持批量/防抖处理（例如钉钉）。
        """
        await self.send_message_content(to_handle, event, send_meta)

    async def on_event_response(
        self,
        request: "AgentRequest",
        event: Any,
    ) -> None:
        """钩子：收到响应事件。默认无操作。"""

    async def _on_consume_error(
        self,
        request: Any,
        to_handle: str,
        err_text: str,
    ) -> None:
        """
        当发生错误时调用。默认通过 send_content_parts 发送错误文本。
        """
        await self.send_content_parts(
            to_handle,
            [TextContent(type=ContentType.TEXT, text=err_text)],
            getattr(request, "channel_meta", None) or {},
        )

    async def send_response(
        self,
        to_handle: str,
        response: "AgentResponse",
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        将 AgentResponse 转换为该频道的回复并发送。
        默认行为：从输出中获取最后一条消息文本并调用 send()。
        子类可以重写以支持图片、视频附件。
        """
        text = self._response_to_text(response)
        await self.send(to_handle, text or "", meta)

    def _message_to_content_parts(
        self,
        message: Any,
    ) -> List[OutgoingContentPart]:
        """
        将 Message 对象转换为可发送的内容部分列表。
        委托给渲染器渲染；可以重写 _renderer 或 _render_style 实现特定格式。
        """
        return self._renderer.message_to_parts(message)

    async def send_message_content(
        self,
        to_handle: str,
        message: Any,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        发送消息的所有内容（文本、图片、视频、音频、文件、拒绝）。
        子类可以重写 send_content_parts 以支持频道特定的分部分发送逻辑。
        """
        parts = self._message_to_content_parts(message)
        if not parts:
            logger.debug(
                f"频道发送消息内容：没有可发送部分 to_handle={to_handle}，跳过发送",
            )
            return
        logger.debug(
            f"频道发送消息内容：to_handle={to_handle} "
            f"部分数量={len(parts)} "
            f"类型列表={[getattr(p, 'type', None) for p in parts]}",
        )
        await self.send_content_parts(to_handle, parts, meta)

    async def send_content_parts(
        self,
        to_handle: str,
        parts: List[OutgoingContentPart],
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        发送一系列内容部分。
        默认逻辑：将文本合并发送，媒体 URL 作为回退文字追加，并逐一调用 send_media。
        """
        text_parts: List[str] = []
        media_parts: List[OutgoingContentPart] = []
        for p in parts:
            t = getattr(p, "type", None)
            if t == ContentType.TEXT and getattr(p, "text", None):
                text_parts.append(p.text or "")
            elif t == ContentType.REFUSAL and getattr(p, "refusal", None):
                text_parts.append(p.refusal or "")
            elif t in (
                ContentType.IMAGE,
                ContentType.VIDEO,
                ContentType.AUDIO,
                ContentType.FILE,
            ):
                media_parts.append(p)
        body = "\n".join(text_parts) if text_parts else ""
        prefix = (meta or {}).get("bot_prefix", "") or ""
        if prefix and body:
            body = prefix + body
        for m in media_parts:
            t = getattr(m, "type", None)
            if t == ContentType.IMAGE and getattr(m, "image_url", None):
                body += f"\n[图片: {m.image_url}]"
            elif t == ContentType.VIDEO and getattr(m, "video_url", None):
                body += f"\n[视频: {m.video_url}]"
            elif t == ContentType.FILE and (
                getattr(m, "file_url", None) or getattr(m, "file_id", None)
            ):
                body += f"\n[文件: {m.file_url or m.file_id}]"
            elif t == ContentType.AUDIO and getattr(m, "data", None):
                body += "\n[音频]"
        if body.strip():
            logger.debug(
                f"频道发送内容部分：to_handle={to_handle} "
                f"正文长度={len(body)} 预览="
                f"{body[:120] + '...' if len(body) > 120 else body}",
            )
            await self.send(to_handle, body.strip(), meta)
        for m in media_parts:
            await self.send_media(to_handle, m, meta)

    async def send_media(
        self,
        to_handle: str,
        part: OutgoingContentPart,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        发送单个媒体部分（图片、视频、音频、文件）。
        默认无操作（已在 send_content_parts 中作为文本追加）。
        子类应重写此方法以支持真实的附件发送。
        """
        pass

    def _response_to_text(self, response: "AgentResponse") -> str:
        """从 AgentResponse 中提取回复文本（输出中的最后一条消息）。"""
        if not response.output:
            return ""
        last_msg = response.output[-1]
        if last_msg.type != MessageType.MESSAGE or not last_msg.content:
            return ""
        parts = []
        for c in last_msg.content:
            if getattr(c, "type", None) == ContentType.TEXT and getattr(
                c,
                "text",
                None,
            ):
                parts.append(c.text)
            elif getattr(c, "type", None) == ContentType.REFUSAL and getattr(
                c,
                "refusal",
                None,
            ):
                parts.append(c.refusal)
        return "".join(parts)

    def clone(self, config) -> "BaseChannel":
        """使用更新的配置克隆一个新的频道实例。"""
        return self.__class__.from_config(
            process=self._process,
            config=config,
            on_reply_sent=self._on_reply_sent,
            show_tool_details=getattr(self, "_show_tool_details", True),
            filter_tool_messages=getattr(
                config,
                "filter_tool_messages",
                False,
            ),
            filter_thinking=getattr(
                config,
                "filter_thinking",
                False,
            ),
        )

    async def start(self) -> None:
        """启动频道。"""
        raise NotImplementedError

    async def stop(self) -> None:
        """停止频道。"""
        raise NotImplementedError

    async def send(
        self,
        to_handle: str,
        text: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """子类实现：向 to_handle 发送文本（及可选附件）。"""
        raise NotImplementedError

    def to_handle_from_target(self, *, user_id: str, session_id: str) -> str:
        """将定时任务调度目标映射为特定频道的 to_handle。"""
        return user_id

    async def send_event(
        self,
        *,
        user_id: str,
        session_id: str,
        event: "Event",
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """向此频道发送 Runner Event (非流式)。"""
        obj = getattr(event, "object", None)
        status = getattr(event, "status", None)

        if obj != "message" or status != RunStatus.Completed:
            return

        to_handle = self.to_handle_from_target(
            user_id=user_id,
            session_id=session_id,
        )
        await self.send_message_content(to_handle, event, meta)
