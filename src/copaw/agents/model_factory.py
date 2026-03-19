# -*- coding: utf-8 -*-
"""用于创建聊天模型和格式化器（Formatter）的工厂模块。

该模块提供了一个统一的工厂方法，用于根据配置创建聊天模型实例及其对应的格式化器。

示例：
    >>> from copaw.agents.model_factory import create_model_and_formatter
    >>> model, formatter = create_model_and_formatter()
"""


import logging
from typing import Any, Optional, Sequence, Tuple, Type
from functools import wraps

from agentscope.formatter import FormatterBase, OpenAIChatFormatter
from agentscope.model import ChatModelBase, OpenAIChatModel
from agentscope.message import Msg
import agentscope

# 尝试导入不同平台的格式化器和模型，处理可选依赖
try:
    from agentscope.formatter import AnthropicChatFormatter
    from agentscope.model import AnthropicChatModel
except ImportError:  # pragma: no cover - 兼容性回退
    AnthropicChatFormatter = None
    AnthropicChatModel = None

try:
    from agentscope.formatter import GeminiChatFormatter
    from agentscope.model import GeminiChatModel
except ImportError:  # pragma: no cover - 兼容性回退
    GeminiChatFormatter = None
    GeminiChatModel = None

from .utils.tool_message_utils import _sanitize_tool_messages
from ..providers import ProviderManager
from ..providers.retry_chat_model import RetryChatModel
from ..token_usage import TokenRecordingModelWrapper


def _file_url_to_path(url: str) -> str:
    """
    将 file:// 协议的 URL 转换为本地路径。
    在 Windows 上，file:///C:/path 会转换为 C:/path 而不是 /C:/path。
    """
    s = url.removeprefix("file://")
    # Windows 路径处理：如果以 / 开头且紧跟盘符（如 /C:），则移除领先的斜杠
    if len(s) >= 3 and s.startswith("/") and s[1].isalpha() and s[2] == ":":
        s = s[1:]
    return s


def _monkey_patch(func):
    """针对 agentscope <= 1.0.16dev 的 Monkey Patch 包装器。
    
    主要用于处理消息内容中 file:// 协议的路径转换问题。
    """

    @wraps(func)
    async def wrapper(
        self,
        msgs: list[Msg],
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        for msg in msgs:
            if isinstance(msg.content, str):
                continue
            if isinstance(msg.content, list):
                for block in msg.content:
                    # 将音视频和图片的本地文件 URL 转换为系统路径
                    if (
                        block["type"] in ["audio", "image", "video"]
                        and block.get("source", {}).get("type") == "url"
                    ):
                        url = block["source"]["url"]
                        if url.startswith("file://"):
                            block["source"]["url"] = _file_url_to_path(url)
        return await func(self, msgs, **kwargs)

    return wrapper


# 如果版本匹配，应用 Monkey Patch
if agentscope.__version__ in ["1.0.16dev", "1.0.16"]:
    OpenAIChatFormatter.format = _monkey_patch(OpenAIChatFormatter.format)


logger = logging.getLogger(__name__)


# 聊天模型类到其对应格式化器类的映射
_CHAT_MODEL_FORMATTER_MAP: dict[Type[ChatModelBase], Type[FormatterBase]] = {
    OpenAIChatModel: OpenAIChatFormatter,
}
if AnthropicChatModel is not None and AnthropicChatFormatter is not None:
    _CHAT_MODEL_FORMATTER_MAP[AnthropicChatModel] = AnthropicChatFormatter
if GeminiChatModel is not None and GeminiChatFormatter is not None:
    _CHAT_MODEL_FORMATTER_MAP[GeminiChatModel] = GeminiChatFormatter


def _get_formatter_for_chat_model(
    chat_model_class: Type[ChatModelBase],
) -> Type[FormatterBase]:
    """获取聊天模型对应的格式化器类。

    参数:
        chat_model_class: 聊天模型类

    返回:
        对应的格式化器类，默认为 OpenAIChatFormatter
    """
    return _CHAT_MODEL_FORMATTER_MAP.get(
        chat_model_class,
        OpenAIChatFormatter,
    )


def _create_file_block_support_formatter(
    base_formatter_class: Type[FormatterBase],
) -> Type[FormatterBase]:
    """创建一个支持文件块（file block）的格式化器类。

    该工厂方法扩展了现有的格式化器类，以支持工具结果中的文件块，
    这在 AgentScope 原生版本中尚未完全支持。

    参数:
        base_formatter_class: 要扩展的基础格式化器类

    返回:
        增强后的、支持文件块的格式化器类
    """

    class FileBlockSupportFormatter(base_formatter_class):
        """支持工具结果文件块的格式化器。"""

        # pylint: disable=too-many-branches
        async def _format(self, msgs):
            """重写格式化方法，以清理工具消息、处理思考块（thinking blocks）
            并透传 extra_content（如 Gemini 的思考签名）。

            这可以防止由于工具消息配对不当导致的 OpenAI API 错误，
            保留被基础格式化器跳过的“思考”块中的推理内容，
            并确保工具调用块上的 extra_content 能够传递到 API 请求中。
            """
            # 清理工具消息序列
            msgs = _sanitize_tool_messages(msgs)

            reasoning_contents = {}
            extra_contents: dict[str, Any] = {}
            for msg in msgs:
                if msg.role != "assistant":
                    continue
                # 提取思考块中的内容
                for block in msg.get_content_blocks():
                    if block.get("type") == "thinking":
                        thinking = block.get("thinking", "")
                        if thinking:
                            reasoning_contents[id(msg)] = thinking
                        break
                # 提取工具调用中的额外内容（如 Gemini 签名）
                for block in msg.get_content_blocks():
                    if (
                        block.get("type") == "tool_use"
                        and "extra_content" in block
                    ):
                        extra_contents[block["id"]] = block["extra_content"]

            # 调用父类格式化逻辑
            messages = await super()._format(msgs)

            # 将 extra_content 回填到工具调用中
            if extra_contents:
                for message in messages:
                    for tc in message.get("tool_calls", []):
                        ec = extra_contents.get(tc.get("id"))
                        if ec:
                            tc["extra_content"] = ec

            # 注入推理内容（reasoning_content）
            if reasoning_contents:
                in_assistant = [m for m in msgs if m.role == "assistant"]
                out_assistant = [
                    m for m in messages if m.get("role") == "assistant"
                ]
                if len(in_assistant) != len(out_assistant):
                    logger.warning(
                        "格式化后助手消息数量不匹配 (格式化前 %d, 格式化后 %d)。"
                        "跳过推理内容注入。",
                        len(in_assistant),
                        len(out_assistant),
                    )
                else:
                    for in_msg, out_msg in zip(
                        in_assistant,
                        out_assistant,
                    ):
                        reasoning = reasoning_contents.get(id(in_msg))
                        if reasoning:
                            out_msg["reasoning_content"] = reasoning

            # 移除 OpenAI 兼容 API 可能不接受的消息层级 name 字段
            return _strip_top_level_message_name(messages)

        @staticmethod
        def convert_tool_result_to_string(
            output: str | list[dict],
        ) -> tuple[str, Sequence[Tuple[str, dict]]]:
            """扩展父类方法以支持文件块。

            采用“先尝试”策略以保持与父类的兼容性。

            参数:
                output: 工具执行结果（字符串或内容块列表）

            返回:
                (文本表示, 多模态数据) 的元组
            """
            if isinstance(output, str):
                return output, []

            # 首先尝试使用父类的方法
            try:
                return base_formatter_class.convert_tool_result_to_string(
                    output,
                )
            except ValueError as e:
                # 如果是由于不支持文件类型导致的错误，则进入自定义处理逻辑
                if "Unsupported block type: file" not in str(e):
                    raise

                textual_output = []
                multimodal_data = []

                for block in output:
                    if not isinstance(block, dict) or "type" not in block:
                        raise ValueError(
                            f"无效的内容块: {block}，预期包含 'type' 键的字典",
                        ) from e

                    if block["type"] == "file":
                        # 处理文件块，生成文本提示并记录多模态引用
                        file_path = block.get("path", "") or block.get(
                            "url",
                            "",
                        )
                        file_name = block.get("name", file_path)

                        textual_output.append(
                            f"返回的文件 '{file_name}' "
                            f"可以在此处找到: {file_path}",
                        )
                        multimodal_data.append((file_path, block))
                    else:
                        # 对于其他块类型，委托给父类处理
                        (
                            text,
                            data,
                        ) = base_formatter_class.convert_tool_result_to_string(
                            [block],
                        )
                        textual_output.append(text)
                        multimodal_data.extend(data)

                if len(textual_output) == 0:
                    return "", multimodal_data
                elif len(textual_output) == 1:
                    return textual_output[0], multimodal_data
                else:
                    return (
                        "\n".join("- " + _ for _ in textual_output),
                        multimodal_data,
                    )

    # 动态设置类名
    FileBlockSupportFormatter.__name__ = (
        f"FileBlockSupport{base_formatter_class.__name__}"
    )
    return FileBlockSupportFormatter


def _strip_top_level_message_name(
    messages: list[dict],
) -> list[dict]:
    """从 OpenAI 聊天消息中移除顶层的 `name` 字段。

    一些严格兼容 OpenAI 的后端会拒绝 `messages[*].name`（特别是对于助理或工具角色），
    并可能在后续轮次中返回 500/400 错误。函数/工具名称字段应保持不变。
    """
    for message in messages:
        message.pop("name", None)
    return messages


def create_model_and_formatter(
    agent_id: Optional[str] = None,
) -> Tuple[ChatModelBase, FormatterBase]:
    """创建聊天模型和格式化器实例的工厂方法。

    该方法处理本地和远程模型，并根据配置选择合适的模型类和格式化器。

    参数:
        agent_id: 可选的智能体 ID，用于加载特定于智能体的模型配置。
            如果为 None，则尝试从上下文中获取，最后回退到全局配置。

    返回:
        (模型实例, 格式化器实例) 的元组

    示例:
        >>> model, formatter = create_model_and_formatter()
    """
    from ..app.agent_context import get_current_agent_id
    from ..config.config import load_agent_config

    # 确定 agent_id（优先级：参数 > 上下文 > None）
    if agent_id is None:
        try:
            agent_id = get_current_agent_id()
        except Exception:
            pass

    # 优先尝试获取特定于智能体的模型配置
    model_slot = None
    if agent_id:
        try:
            agent_config = load_agent_config(agent_id)
            model_slot = agent_config.active_model
        except Exception:
            pass

    # 根据配置创建聊天模型
    if model_slot and model_slot.provider_id and model_slot.model:
        # 使用特定于智能体的模型
        manager = ProviderManager.get_instance()
        provider = manager.get_provider(model_slot.provider_id)
        if provider is None:
            raise ValueError(
                f"找不到供应商 '{model_slot.provider_id}'。",
            )
        if provider.is_local:
            # 创建本地模型实例
            from agentscope.model import create_local_chat_model

            model = create_local_chat_model(
                model_id=model_slot.model,
                stream=True,
                generate_kwargs={"max_tokens": None},
            )
        else:
            # 获取远程模型实例
            model = provider.get_chat_model_instance(model_slot.model)
        provider_id = model_slot.provider_id
    else:
        # 回退到全局激活的模型
        model = ProviderManager.get_active_chat_model()
        provider_id = (
            ProviderManager.get_instance().get_active_model().provider_id
        )

    # 根据实际的模型类创建格式化器
    formatter = _create_formatter_instance(model.__class__)

    # 包装模型，添加 Token 记录和重试逻辑（处理瞬时网络/API 错误）
    wrapped_model = TokenRecordingModelWrapper(provider_id, model)
    wrapped_model = RetryChatModel(wrapped_model)

    return wrapped_model, formatter


def _create_formatter_instance(
    chat_model_class: Type[ChatModelBase],
) -> FormatterBase:
    """为给定的聊天模型类创建格式化器实例。

    该格式化器已增强了对文件块的支持，以便处理工具结果中的文件输出。

    参数:
        chat_model_class: 聊天模型类

    返回:
        支持文件块的格式化器实例
    """
    base_formatter_class = _get_formatter_for_chat_model(chat_model_class)
    formatter_class = _create_file_block_support_formatter(
        base_formatter_class,
    )
    kwargs: dict[str, Any] = {}
    # OpenAI 格式化器特有的参数
    if issubclass(base_formatter_class, OpenAIChatFormatter):
        kwargs["promote_tool_result_images"] = True
    return formatter_class(**kwargs)


__all__ = [
    "create_model_and_formatter",
]
