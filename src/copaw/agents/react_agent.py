# -*- coding: utf-8 -*-
"""CoPaw Agent - 主智能体实现。

该模块提供了基于 ReActAgent 的 CoPawAgent 主类，
集成了工具、技能和记忆管理功能。
"""

import asyncio
import logging
import os
from pathlib import Path
from typing import Any, List, Literal, Optional, Type

from agentscope.agent import ReActAgent
from agentscope.mcp import HttpStatefulClient, StdIOStatefulClient
from agentscope.memory import InMemoryMemory
from agentscope.message import Msg
from agentscope.tool import Toolkit
from anyio import ClosedResourceError
from pydantic import BaseModel

from ..agents.memory import MemoryManager
from ..config.config import load_agent_config
from ..constant import (
    MEMORY_COMPACT_RATIO,
    WORKING_DIR,
)
from .command_handler import CommandHandler
from .hooks import BootstrapHook, MemoryCompactionHook
from .model_factory import create_model_and_formatter
from .prompt import build_system_prompt_from_working_dir
from .skills_manager import (
    ensure_skills_initialized,
    get_working_skills_dir,
    list_available_skills,
)
from .tool_guard_mixin import ToolGuardMixin
from .tools import (
    browser_use,
    create_memory_search_tool,
    desktop_screenshot,
    edit_file,
    execute_shell_command,
    get_current_time,
    get_token_usage,
    read_file,
    send_file_to_user,
    set_user_timezone,
    view_image,
    write_file,
)
from .utils import process_file_and_media_blocks_in_message

logger = logging.getLogger(__name__)

# 工具注册时重名处理策略
NamesakeStrategy = Literal["override", "skip", "raise", "rename"]


class CoPawAgent(ToolGuardMixin, ReActAgent):
    """集成工具、技能和记忆管理的 CoPaw 智能体。

    该智能体扩展了 ReActAgent，具备以下特性：
    - 内置工具（Shell 脚本、文件操作、浏览器等）
    - 从工作目录动态加载技能
    - 带有自动压缩功能的记忆管理
    - 针对首次设置的引导流程（Bootstrap）
    - 系统命令处理（如 /compact, /new 等）
    - 工具安全防护拦截（通过 ToolGuardMixin）

    MRO 说明
    ~~~~~~~~
    ``ToolGuardMixin`` 通过 Python 的方法解析顺序（MRO）重写了 ``_acting`` 和 ``_reasoning``：
    CoPawAgent → ToolGuardMixin → ReActAgent。如果在该类中重写了这些方法，
    **必须**调用 ``super()._acting(...)`` / ``super()._reasoning(...)``，
    以确保安全拦截功能保持激活状态。
    """

    def __init__(
        self,
        env_context: Optional[str] = None,
        enable_memory_manager: bool = True,
        mcp_clients: Optional[List[Any]] = None,
        memory_manager: MemoryManager | None = None,
        request_context: Optional[dict[str, str]] = None,
        max_iters: int = 50,
        max_input_length: int = 128 * 1024,  # 128K = 131072 tokens
        namesake_strategy: NamesakeStrategy = "skip",
        memory_compact_threshold: int | None = None,
        memory_compact_reserve: int | None = None,
        enable_tool_result_compact: bool = False,
        tool_result_compact_keep_n: int = 5,
        language: str = "zh",
        workspace_dir: Path | None = None,
    ):
        """初始化 CoPawAgent。

        参数:
            env_context: 可选的环境上下文，将置于系统提示词（system prompt）之前
            enable_memory_manager: 是否启用记忆管理器
            mcp_clients: 可选的用于工具集成的 MCP 客户端列表
            memory_manager: 可选的记忆管理器实例
            max_iters: 推理-执行（reasoning-acting）迭代的最大次数（默认：50）
            max_input_length: 模型上下文窗口的最大输入长度（单位：token，默认：128K）
            namesake_strategy: 处理重名工具函数的策略。
                选项："override" (覆盖), "skip" (跳过), "raise" (抛出异常), "rename" (重命名)
                （默认："skip"）
            memory_compact_threshold: 触发记忆压缩的 token 阈值（可选，未设置则使用默认比例）
            memory_compact_reserve: 为最近消息预留的 token 数量
            enable_tool_result_compact: 是否启用工具结果压缩
            tool_result_compact_keep_n: 压缩时保留的工具结果数量
            language: 智能体的语言设置（默认："zh"）
            workspace_dir: 用于读取提示词文件的工作目录
                （如果为 None，则使用全局的 WORKING_DIR）
        """
        self._env_context = env_context
        self._request_context = dict(request_context or {})
        self._max_input_length = max_input_length
        self._mcp_clients = mcp_clients or []
        self._namesake_strategy = namesake_strategy
        self._language = language
        self._workspace_dir = workspace_dir

        # 记忆压缩设置：使用提供的值或计算默认值
        self._memory_compact_threshold = (
            memory_compact_threshold
            if memory_compact_threshold is not None
            else int(max_input_length * MEMORY_COMPACT_RATIO)
        )
        # 如果未提供，则将预留值设置为最大输入长度的 40%
        self._memory_compact_reserve = (
            memory_compact_reserve
            if memory_compact_reserve is not None
            else int(max_input_length * 0.4)
        )
        self._enable_tool_result_compact = enable_tool_result_compact
        self._tool_result_compact_keep_n = tool_result_compact_keep_n

        # 初始化包含内置工具的工具箱
        toolkit = self._create_toolkit(namesake_strategy=namesake_strategy)

        # 加载并注册技能
        self._register_skills(toolkit)

        # 构建系统提示词
        sys_prompt = self._build_sys_prompt()

        # 使用工厂方法创建模型和格式化器
        model, formatter = create_model_and_formatter()

        # 初始化父类 ReActAgent
        super().__init__(
            name="Friday",
            model=model,
            sys_prompt=sys_prompt,
            toolkit=toolkit,
            memory=InMemoryMemory(),
            formatter=formatter,
            max_iters=max_iters,
        )

        # 设置记忆管理器
        self._setup_memory_manager(
            enable_memory_manager,
            memory_manager,
            namesake_strategy,
        )

        # 设置命令处理器（处理以 / 开头的系统命令）
        self.command_handler = CommandHandler(
            agent_name=self.name,
            memory=self.memory,
            memory_manager=self.memory_manager,
            enable_memory_manager=self._enable_memory_manager,
            max_input_length=max_input_length,
        )

        # 注册钩子（hooks）
        self._register_hooks()

    def _create_toolkit(
        self,
        namesake_strategy: NamesakeStrategy = "skip",
    ) -> Toolkit:
        """创建并填充包含内置工具的工具箱。

        参数:
            namesake_strategy: 处理重名工具函数的策略。
                选项："override", "skip", "raise", "rename"
                （默认："skip"）

        返回:
            配置好的工具箱实例
        """
        toolkit = Toolkit()

        # 检查哪些工具已启用（工具配置是特定于智能体的）
        enabled_tools = {}
        try:
            # 从请求上下文中获取 agent_id
            agent_id = (
                self._request_context.get("agent_id", "default")
                if self._request_context
                else "default"
            )
            agent_config = load_agent_config(agent_id)
            if hasattr(agent_config, "tools") and hasattr(
                agent_config.tools,
                "builtin_tools",
            ):
                enabled_tools = {
                    name: tool.enabled
                    for name, tool in agent_config.tools.builtin_tools.items()
                }
        except Exception as e:
            logger.warning(
                f"加载智能体工具配置失败: {e}，所有工具将被禁用",
            )

        # 工具函数映射表
        tool_functions = {
            "execute_shell_command": execute_shell_command,
            "read_file": read_file,
            "write_file": write_file,
            "edit_file": edit_file,
            "browser_use": browser_use,
            "desktop_screenshot": desktop_screenshot,
            "view_image": view_image,
            "send_file_to_user": send_file_to_user,
            "get_current_time": get_current_time,
            "set_user_timezone": set_user_timezone,
            "get_token_usage": get_token_usage,
        }

        # 仅注册已启用的工具
        for tool_name, tool_func in tool_functions.items():
            # 如果配置中未指定该工具，则默认启用（为了向后兼容）
            if enabled_tools.get(tool_name, True):
                toolkit.register_tool_function(
                    tool_func,
                    namesake_strategy=namesake_strategy,
                )
                logger.debug("已注册工具: %s", tool_name)
            else:
                logger.debug("跳过已禁用的工具: %s", tool_name)

        return toolkit

    def _register_skills(self, toolkit: Toolkit) -> None:
        """从工作目录加载并注册技能。

        参数:
            toolkit: 要注册技能的工具箱
        """
        workspace_dir = self._workspace_dir or WORKING_DIR

        # 检查技能初始化状态
        ensure_skills_initialized(workspace_dir)

        working_skills_dir = get_working_skills_dir(workspace_dir)
        available_skills = list_available_skills(workspace_dir)

        for skill_name in available_skills:
            skill_dir = working_skills_dir / skill_name
            if skill_dir.exists():
                try:
                    toolkit.register_agent_skill(str(skill_dir))
                    logger.debug("已注册技能: %s", skill_name)
                except Exception as e:
                    logger.error(
                        "注册技能 '%s' 失败: %s",
                        skill_name,
                        e,
                    )

    def _build_sys_prompt(self) -> str:
        """根据工作目录文件和环境上下文构建系统提示词。

        返回:
            完整的系统提示词字符串
        """
        # 从请求上下文中获取 agent_id
        agent_id = (
            self._request_context.get("agent_id") if self._request_context else None
        )

        sys_prompt = build_system_prompt_from_working_dir(
            working_dir=self._workspace_dir,
            agent_id=agent_id,
        )
        if self._env_context is not None:
            sys_prompt = sys_prompt + "\n\n" + self._env_context
        return sys_prompt

    def _setup_memory_manager(
        self,
        enable_memory_manager: bool,
        memory_manager: MemoryManager | None,
        namesake_strategy: NamesakeStrategy,
    ) -> None:
        """设置记忆管理器，并在启用时注册记忆搜索工具。

        参数:
            enable_memory_manager: 是否启用记忆管理器
            memory_manager: 可选的记忆管理器实例
            namesake_strategy: 处理重名工具函数的策略
        """
        # 检查环境变量：如果 ENABLE_MEMORY_MANAGER=false，则禁用记忆管理器
        env_enable_mm = os.getenv("ENABLE_MEMORY_MANAGER", "")
        if env_enable_mm.lower() == "false":
            enable_memory_manager = False

        self._enable_memory_manager: bool = enable_memory_manager
        self.memory_manager = memory_manager

        # 如果启用且记忆管理器可用，则注册 memory_search 工具
        if self._enable_memory_manager and self.memory_manager is not None:
            # 更新记忆管理器相关配置
            self.memory = self.memory_manager.get_in_memory_memory()
            self.memory_manager.chat_model = self.model
            self.memory_manager.formatter = self.formatter

            # 将 memory_search 注册为工具函数
            self.toolkit.register_tool_function(
                create_memory_search_tool(self.memory_manager),
                namesake_strategy=namesake_strategy,
            )
            logger.debug("已注册 memory_search 工具")

    def _register_hooks(self) -> None:
        """注册推理前和执行前的钩子。"""
        # Bootstrap 钩子 - 在首次交互时检查 BOOTSTRAP.md
        # 优先使用 workspace_dir，否则回退到 WORKING_DIR
        working_dir = self._workspace_dir if self._workspace_dir else WORKING_DIR
        bootstrap_hook = BootstrapHook(
            working_dir=working_dir,
            language=self._language,
        )
        self.register_instance_hook(
            hook_type="pre_reasoning",
            hook_name="bootstrap_hook",
            hook=bootstrap_hook.__call__,
        )
        logger.debug("已注册引导钩子 (bootstrap hook)")

        # 记忆压缩钩子 - 当上下文满时自动进行压缩
        if self._enable_memory_manager and self.memory_manager is not None:
            memory_compact_hook = MemoryCompactionHook(
                memory_manager=self.memory_manager,
                memory_compact_threshold=self._memory_compact_threshold,
                memory_compact_reserve=self._memory_compact_reserve,
                enable_tool_result_compact=self._enable_tool_result_compact,
                tool_result_compact_keep_n=self._tool_result_compact_keep_n,
            )
            self.register_instance_hook(
                hook_type="pre_reasoning",
                hook_name="memory_compact_hook",
                hook=memory_compact_hook.__call__,
            )
            logger.debug("已注册记忆压缩钩子 (memory compaction hook)")

    def rebuild_sys_prompt(self) -> None:
        """重新构建并替换系统提示词。

        在 load_session_state 之后非常有用，可以确保提示词反映磁盘上最新的
        AGENTS.md / SOUL.md / PROFILE.md 内容。

        同时更新 self._sys_prompt 和存储在 self.memory.content 中
        的第一个 system 角色消息（如果存在）。
        """
        self._sys_prompt = self._build_sys_prompt()

        for msg, _marks in self.memory.content:
            if msg.role == "system":
                msg.content = self.sys_prompt
            break

    async def register_mcp_clients(
        self,
        namesake_strategy: NamesakeStrategy = "skip",
    ) -> None:
        """在构造完成后将 MCP 客户端注册到智能体的工具箱中。

        参数:
            namesake_strategy: 处理重名工具函数的策略。
                选项："override", "skip", "raise", "rename"
                （默认："skip"）
        """
        for i, client in enumerate(self._mcp_clients):
            client_name = getattr(client, "name", repr(client))
            try:
                await self.toolkit.register_mcp_client(
                    client,
                    namesake_strategy=namesake_strategy,
                )
            except (ClosedResourceError, asyncio.CancelledError) as error:
                if self._should_propagate_cancelled_error(error):
                    raise
                logger.warning(
                    "MCP 客户端 '%s' 会话在列出工具时中断；正在尝试恢复",
                    client_name,
                )
                recovered_client = await self._recover_mcp_client(client)
                if recovered_client is not None:
                    self._mcp_clients[i] = recovered_client
                    try:
                        await self.toolkit.register_mcp_client(
                            recovered_client,
                            namesake_strategy=namesake_strategy,
                        )
                        continue
                    except asyncio.CancelledError as recover_error:
                        if self._should_propagate_cancelled_error(
                            recover_error,
                        ):
                            raise
                        logger.warning(
                            "MCP 客户端 '%s' 恢复后注册被取消，跳过",
                            client_name,
                        )
                    except Exception as e:  # pylint: disable=broad-except
                        logger.warning(
                            "MCP 客户端 '%s' 恢复后仍不可用，跳过: %s",
                            client_name,
                            e,
                        )
                else:
                    logger.warning(
                        "MCP 客户端 '%s' 恢复失败，跳过",
                        client_name,
                    )
            except Exception as e:  # pylint: disable=broad-except
                logger.exception(
                    "注册 MCP 客户端 '%s' 时发生意外错误: %s",
                    client_name,
                    e,
                )
                raise

    async def _recover_mcp_client(self, client: Any) -> Any | None:
        """从断开的会话中恢复 MCP 客户端并返回正常的客户端。"""
        if await self._reconnect_mcp_client(client):
            return client

        rebuilt_client = self._rebuild_mcp_client(client)
        if rebuilt_client is None:
            return None

        if await self._reconnect_mcp_client(rebuilt_client):
            return self._reuse_shared_client_reference(
                original_client=client,
                rebuilt_client=rebuilt_client,
            )

        return None

    @staticmethod
    def _reuse_shared_client_reference(
        original_client: Any,
        rebuilt_client: Any,
    ) -> Any:
        """重建后保持由管理器共享的客户端引用稳定。"""
        original_dict = getattr(original_client, "__dict__", None)
        rebuilt_dict = getattr(rebuilt_client, "__dict__", None)
        if isinstance(original_dict, dict) and isinstance(rebuilt_dict, dict):
            original_dict.update(rebuilt_dict)
            return original_client
        return rebuilt_client

    @staticmethod
    def _should_propagate_cancelled_error(error: BaseException) -> bool:
        """仅吞掉 MCP 内部的取消错误，而不影响任务取消。"""
        if not isinstance(error, asyncio.CancelledError):
            return False

        task = asyncio.current_task()
        if task is None:
            return False

        cancelling = getattr(task, "cancelling", None)
        if callable(cancelling):
            return cancelling() > 0

        # Python < 3.11: Task.cancelling() 不可用。
        # 当无法检查状态时，回退到传播 CancelledError，以避免吞掉真实的任务取消。
        return True

    @staticmethod
    async def _reconnect_mcp_client(
        client: Any,
        timeout: float = 60.0,
    ) -> bool:
        """对有状态的 MCP 客户端尝试尽力重连。"""
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            try:
                await close_fn()
            except asyncio.CancelledError:  # pylint: disable=try-except-raise
                raise
            except Exception:  # pylint: disable=broad-except
                pass

        connect_fn = getattr(client, "connect", None)
        if not callable(connect_fn):
            return False

        try:
            await asyncio.wait_for(connect_fn(), timeout=timeout)
            return True
        except asyncio.CancelledError:  # pylint: disable=try-except-raise
            raise
        except asyncio.TimeoutError:
            return False
        except Exception:  # pylint: disable=broad-except
            return False

    @staticmethod
    def _rebuild_mcp_client(client: Any) -> Any | None:
        """根据存储的配置元数据重建一个新的 MCP 客户端实例。"""
        rebuild_info = getattr(client, "_copaw_rebuild_info", None)
        if not isinstance(rebuild_info, dict):
            return None

        transport = rebuild_info.get("transport")
        name = rebuild_info.get("name")

        try:
            if transport == "stdio":
                rebuilt_client = StdIOStatefulClient(
                    name=name,
                    command=rebuild_info.get("command"),
                    args=rebuild_info.get("args", []),
                    env=rebuild_info.get("env", {}),
                    cwd=rebuild_info.get("cwd"),
                )
                setattr(rebuilt_client, "_copaw_rebuild_info", rebuild_info)
                return rebuilt_client

            rebuilt_client = HttpStatefulClient(
                name=name,
                transport=transport,
                url=rebuild_info.get("url"),
                headers=rebuild_info.get("headers"),
            )
            setattr(rebuilt_client, "_copaw_rebuild_info", rebuild_info)
            return rebuilt_client
        except Exception:  # pylint: disable=broad-except
            return None

    async def reply(
        self,
        msg: Msg | list[Msg] | None = None,
        structured_model: Type[BaseModel] | None = None,
    ) -> Msg:
        """重写回复方法以处理文件块并处理系统命令。

        参数:
            msg: 来自用户的输入消息
            structured_model: 可选的用于结构化输出的 pydantic 模型

        返回:
            响应消息
        """
        # 为工具函数在上下文中设置 workspace_dir
        from ..config.context import set_current_workspace_dir

        set_current_workspace_dir(self._workspace_dir)

        # 处理消息中的文件和媒体块
        if msg is not None:
            await process_file_and_media_blocks_in_message(msg)

        # 检查消息是否为系统命令（如 /compact, /new 等）
        last_msg = msg[-1] if isinstance(msg, list) else msg
        query = last_msg.get_text_content() if isinstance(last_msg, Msg) else None

        if self.command_handler.is_command(query):
            logger.info(f"收到命令: {query}")
            msg = await self.command_handler.handle_command(query)
            await self.print(msg)
            return msg

        # 正常消息处理
        return await super().reply(msg=msg, structured_model=structured_model)

    async def interrupt(self, msg: Msg | list[Msg] | None = None) -> None:
        """中断当前的回复过程并等待清理工作完成。"""
        if self._reply_task and not self._reply_task.done():
            task = self._reply_task
            task.cancel(msg)
            try:
                await task
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise
            except Exception:
                logger.warning(
                    "中断清理期间发生异常",
                    exc_info=True,
                )
