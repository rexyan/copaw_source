# -*- coding: utf-8 -*-
# pylint: disable=unused-argument too-many-branches too-many-statements
from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path

from agentscope.message import Msg, TextBlock
from agentscope.pipeline import stream_printing_messages
from agentscope_runtime.engine.runner import Runner
from agentscope_runtime.engine.schemas.agent_schemas import AgentRequest
from dotenv import load_dotenv

from .command_dispatch import (
    _get_last_user_text,
    _is_command,
    run_command_path,
)
from .query_error_dump import write_query_error_dump
from .session import SafeJSONSession
from .utils import build_env_context
from ..channels.schema import DEFAULT_CHANNEL
from ...agents.memory import MemoryManager
from ...agents.react_agent import CoPawAgent
from ...security.tool_guard.models import TOOL_GUARD_DENIED_MARK
from ...config.config import load_agent_config, AgentsRunningConfig
from ...constant import (
    TOOL_GUARD_APPROVAL_TIMEOUT_SECONDS,
    WORKING_DIR,
)
from ...security.tool_guard.approval import ApprovalDecision

logger = logging.getLogger(__name__)


class AgentRunner(Runner):
    """Agent 执行器类，负责处理单个 Agent 的所有查询请求。

    它是 API/通道与底层 Agent 逻辑之间的桥梁，管理会话、内存、工具权限和错误处理。
    """

    def __init__(
        self,
        agent_id: str = "default",
        workspace_dir: Path | None = None,
    ) -> None:
        """初始化 Runner。

        Args:
            agent_id: 该 Runner 所属的 Agent ID。
            workspace_dir: 该 Agent 的工作区目录。
        """
        super().__init__()
        self.framework_type = "agentscope"
        self.agent_id = agent_id
        self.workspace_dir = workspace_dir
        self._chat_manager = None  # 聊天记录管理器
        self._mcp_manager = None   # MCP 客户端管理器
        self.memory_manager: MemoryManager | None = None  # 对话记忆管理器

    def set_chat_manager(self, chat_manager):
        """设置聊天管理器，用于自动注册和更新会话信息。"""
        self._chat_manager = chat_manager

    def set_mcp_manager(self, mcp_manager):
        """设置 MCP 客户端管理器，支持工具的热重载。"""
        self._mcp_manager = mcp_manager

    _APPROVAL_TIMEOUT_SECONDS = TOOL_GUARD_APPROVAL_TIMEOUT_SECONDS

    async def _resolve_pending_approval(
        self,
        session_id: str,
        query: str | None,
    ) -> tuple[Msg | None, bool]:
        """检查并处理该会话中是否存在待审批的工具调用请求。

        返回 ``(response_msg, was_consumed)``:
        - ``(None, False)`` — 没有待审批请求，继续正常处理流程。
        - ``(Msg, True)``   — 请求被拒绝或超时；返回提示消息并停止处理。
        - ``(None, True)``  — 请求被批准；跳过指令路径，让消息到达 Agent 以便 LLM 重新调用工具。
        """
        if not session_id:
            return None, False

        from ..approvals import get_approval_service

        svc = get_approval_service()
        # 查找该会话是否有处于 PENDING 状态的审批请求
        pending = await svc.get_pending_by_session(session_id)
        if pending is None:
            return None, False

        # 检查是否超时
        elapsed = time.time() - pending.created_at
        if elapsed > self._APPROVAL_TIMEOUT_SECONDS:
            await svc.resolve_request(
                pending.request_id,
                ApprovalDecision.TIMEOUT,
            )
            return (
                Msg(
                    name="Friday",
                    role="assistant",
                    content=[
                        TextBlock(
                            type="text",
                            text=(
                                f"⏰ Tool `{pending.tool_name}` approval "
                                f"timed out ({int(elapsed)}s) — denied.\n"
                                f"工具 `{pending.tool_name}` 审批超时"
                                f"（{int(elapsed)}s），已拒绝执行。"
                            ),
                        ),
                    ],
                ),
                True,
            )

        # 检查用户当前输入是否为审批指令
        normalized = (query or "").strip().lower()
        if normalized in ("/daemon approve", "/approve"):
            # 标记为批准，后续流程会让 Agent 重新生成调用
            await svc.resolve_request(
                pending.request_id,
                ApprovalDecision.APPROVED,
            )
            return None, True

        # 如果有待审批请求但输入不是批准指令，则视为拒绝
        await svc.resolve_request(
            pending.request_id,
            ApprovalDecision.DENIED,
        )
        return (
            Msg(
                name="Friday",
                role="assistant",
                content=[
                    TextBlock(
                        type="text",
                        text=(
                            f"❌ Tool `{pending.tool_name}` denied.\n"
                            f"工具 `{pending.tool_name}` 已拒绝执行。"
                        ),
                    ),
                ],
            ),
            True,
        )

    async def query_handler(
        self,
        msgs,
        request: AgentRequest = None,
        **kwargs,
    ):
        """
        核心查询处理函数，处理用户发送给 Agent 的每一条消息。
        """
        logger.debug(
            f"AgentRunner.query_handler called: agent_id={self.agent_id}, "
            f"msgs={msgs}, request={request}",
        )
        query = _get_last_user_text(msgs)
        session_id = getattr(request, "session_id", "") or ""

        # 1. 优先处理工具审批逻辑
        (
            approval_response,
            approval_consumed,
        ) = await self._resolve_pending_approval(session_id, query)
        if approval_response is not None:
            yield approval_response, True
            # 如果被拒绝，需要清理掉会话中导致拒绝的“错误诱因”记忆，防止 Agent 陷入循环
            user_id = getattr(request, "user_id", "") or ""
            await self._cleanup_denied_session_memory(
                session_id,
                user_id,
                denial_response=approval_response,
            )
            return

        # 2. 检查是否为内置指令路径（以 / 开头，如 /daemon, /reset 等）
        if not approval_consumed and query and _is_command(query):
            logger.info("Command path: %s", query.strip()[:50])
            async for msg, last in run_command_path(request, msgs, self):
                yield msg, last
            return

        # 3. 正常 Agent 推理路径
        from ..agent_context import set_current_agent_id
        set_current_agent_id(self.agent_id)

        agent = None
        chat = None
        session_state_loaded = False
        try:
            session_id = request.session_id
            user_id = request.user_id
            channel = getattr(request, "channel", DEFAULT_CHANNEL)

            logger.info(
                "Handle agent query:\n%s",
                json.dumps(
                    {
                        "session_id": session_id,
                        "user_id": user_id,
                        "channel": channel,
                        "msgs_len": len(msgs) if msgs else 0,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            )

            # 构建环境变量上下文（包括工作目录、会话 ID 等）
            env_context = build_env_context(
                session_id=session_id,
                user_id=user_id,
                channel=channel,
                working_dir=(
                    str(self.workspace_dir)
                    if self.workspace_dir
                    else str(WORKING_DIR)
                ),
            )

            # 获取当前可用的 MCP 工具客户端
            mcp_clients = []
            if self._mcp_manager is not None:
                mcp_clients = await self._mcp_manager.get_clients()

            # 加载 Agent 运行配置
            agent_config = load_agent_config(self.agent_id)
            running_config = agent_config.running or AgentsRunningConfig()

            # 实例化真正的推理 Agent (CoPawAgent)
            agent = CoPawAgent(
                env_context=env_context,
                mcp_clients=mcp_clients,
                memory_manager=self.memory_manager,
                request_context={
                    "session_id": session_id,
                    "user_id": user_id,
                    "channel": channel,
                    "agent_id": self.agent_id,
                },
                max_iters=running_config.max_iters,
                max_input_length=running_config.max_input_length,
                memory_compact_threshold=running_config.memory_compact_threshold,
                memory_compact_reserve=running_config.memory_compact_reserve,
                enable_tool_result_compact=running_config.enable_tool_result_compact,
                tool_result_compact_keep_n=running_config.tool_result_compact_keep_n,
                language=agent_config.language,
                workspace_dir=self.workspace_dir,
            )
            # 注册工具并关闭 AgentScope 默认的终端打印（由 Runner 统一管理输出）
            await agent.register_mcp_clients()
            agent.set_console_output_enabled(enabled=False)

            # 如果开启了聊天管理，自动创建或获取聊天记录
            if self._chat_manager is not None:
                name = (msgs[0].get_text_content()[:10] if msgs and msgs[0].get_text_content() else "New Chat")
                chat = await self._chat_manager.get_or_create_chat(session_id, user_id, channel, name=name)

            # 4. 恢复会话状态（从文件加载之前的记忆、变量等）
            try:
                await self.session.load_session_state(session_id=session_id, user_id=user_id, agent=agent)
            except KeyError as e:
                logger.warning("load_session_state skipped: %s", e)
            session_state_loaded = True

            # 每次运行前强制重建系统提示词，确保 reflect 最新的 AGENTS.md / SOUL.md 修改
            agent.rebuild_sys_prompt()

            # 5. 执行流式生成循环
            async for msg, last in stream_printing_messages(
                agents=[agent],
                coroutine_task=agent(msgs),
            ):
                yield msg, last

        except asyncio.CancelledError as exc:
            logger.info(f"query_handler: {session_id} cancelled!")
            if agent is not None:
                await agent.interrupt()
            raise RuntimeError("Task has been cancelled!") from exc
        except Exception as e:
            # 发生异常时，生成详细的调试信息（Dump），方便开发者排查
            debug_dump_path = write_query_error_dump(request=request, exc=e, locals_=locals())
            logger.exception(f"Error in query handler: {e}")
            raise
        finally:
            # 6. 保存会话状态（持久化记忆）
            if agent is not None and session_state_loaded:
                await self.session.save_session_state(session_id=session_id, user_id=user_id, agent=agent)

            if self._chat_manager is not None and chat is not None:
                await self._chat_manager.update_chat(chat)

    async def _cleanup_denied_session_memory(
        self,
        session_id: str,
        user_id: str,
        denial_response: "Msg | None" = None,
    ) -> None:
        """在工具调用被拒绝后清理会话记忆。

        为了防止 LLM 在下一次对话中对“刚刚那个没能运行的工具”感到困惑或产生幻觉，
        该方法会：
        1. 移除 LLM 生成的对拒绝行为的预期解释（如果存在）。
        2. 移除记忆中导致此次拒绝的特殊标记（TOOL_GUARD_DENIED_MARK）。
        3. 将拒绝结果（如“❌ 工具已拒绝”）作为最后的回复追加到记忆中。
        """
        if not hasattr(self, "session") or self.session is None:
            return

        path = self.session._get_save_path(session_id, user_id)
        if not Path(path).exists():
            return

        try:
            with open(path, "r", encoding="utf-8", errors="surrogatepass") as f:
                states = json.load(f)

            agent_state = states.get("agent", {})
            memory_state = agent_state.get("memory", {})
            content = memory_state.get("content", [])

            if not content:
                return

            def _is_marked(entry):
                return (isinstance(entry, list) and len(entry) >= 2 and 
                        isinstance(entry[1], list) and TOOL_GUARD_DENIED_MARK in entry[1])

            # 寻找最后一条被标记为拒绝的工具调用
            last_marked_idx = -1
            for i, entry in enumerate(content):
                if _is_marked(entry):
                    last_marked_idx = i

            modified = False
            # 移除标记后的冗余回复
            if last_marked_idx >= 0 and last_marked_idx + 1 < len(content):
                next_entry = content[last_marked_idx + 1]
                if (isinstance(next_entry, list) and len(next_entry) >= 1 and 
                    isinstance(next_entry[0], dict) and next_entry[0].get("role") == "assistant"):
                    del content[last_marked_idx + 1]
                    modified = True

            # 移除所有拒绝标记，使条目回归正常格式
            for entry in content:
                if _is_marked(entry):
                    entry[1].remove(TOOL_GUARD_DENIED_MARK)
                    modified = True

            # 追加拒绝结果消息
            if denial_response is not None:
                ts = getattr(denial_response, "timestamp", None)
                msg_dict = {
                    "id": getattr(denial_response, "id", ""),
                    "name": getattr(denial_response, "name", "Friday"),
                    "role": getattr(denial_response, "role", "assistant"),
                    "content": denial_response.content,
                    "metadata": getattr(denial_response, "metadata", None),
                    "timestamp": str(ts) if ts is not None else "",
                }
                content.append([msg_dict, []])
                modified = True

            if modified:
                with open(path, "w", encoding="utf-8", errors="surrogatepass") as f:
                    json.dump(states, f, ensure_ascii=False)
                logger.info("Tool guard: cleaned up denied session memory in %s", path)
        except Exception:
            logger.warning("Failed to clean up denied messages from session %s", session_id, exc_info=True)

    async def init_handler(self, *args, **kwargs):
        """
        Runner 初始化回调，用于加载环境变量和设置会话存储。
        """
        # 加载项目根目录下的 .env 文件
        env_path = Path(__file__).resolve().parents[4] / ".env"
        if env_path.exists():
            load_dotenv(env_path)
            logger.debug(f"Loaded environment variables from {env_path}")
        
        # 设置会话状态保存目录
        session_dir = str((self.workspace_dir if self.workspace_dir else WORKING_DIR) / "sessions")
        self.session = SafeJSONSession(save_dir=session_dir)

        # 延迟初始化 MemoryManager
        try:
            if self.memory_manager is None:
                self.memory_manager = MemoryManager(
                    working_dir=str(self.workspace_dir) if self.workspace_dir else str(WORKING_DIR),
                )
                await self.memory_manager.start()
        except Exception as e:
            logger.exception(f"MemoryManager start failed: {e}")

    async def shutdown_handler(self, *args, **kwargs):
        """
        应用关闭时的回调，确保释放资源。
        """
        try:
            if self.memory_manager is not None:
                await self.memory_manager.close()
        except Exception as e:
            logger.warning(f"MemoryManager stop failed: {e}")
