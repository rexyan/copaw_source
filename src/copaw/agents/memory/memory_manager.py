# -*- coding: utf-8 -*-
# pylint: disable=too-many-branches
"""CoPaw 智能体的记忆管理器。

扩展了 ReMeLight，提供记忆管理功能，包括：
- 具有可配置比例的消息压缩
- 带有工具支持的记忆总结
- 向量搜索和全文本搜索集成
- 从环境变量配置嵌入（Embedding）
"""
import logging
import os
import platform

from agentscope.formatter import FormatterBase
from agentscope.message import Msg
from agentscope.model import ChatModelBase
from agentscope.tool import Toolkit
from copaw.agents.model_factory import create_model_and_formatter
from copaw.agents.tools import read_file, write_file, edit_file
from copaw.agents.utils import _get_token_counter

logger = logging.getLogger(__name__)

# 尝试导入 reme，如果失败则记录警告
try:
    from reme.reme_light import ReMeLight

    _REME_AVAILABLE = True

except ImportError as e:
    _REME_AVAILABLE = False
    logger.warning(f"reme 包未安装。{e}")

    class ReMeLight:  # type: ignore
        """当 reme 不可用时的占位类。"""

        async def start(self) -> None:
            """当 reme 不可用时的空操作。"""


class MemoryManager(ReMeLight):
    """为 CoPaw 智能体扩展 ReMeLight 的记忆管理器。

    该类提供以下记忆管理能力：
    - 通过 compact_memory() 对长对话进行记忆压缩
    - 通过 summary_memory() 使用文件操作工具进行记忆总结
    - 通过 get_in_memory_memory() 获取内存中的记忆
    - 可配置的向量搜索和全文本搜索后端
    """

    def __init__(
        self,
        working_dir: str,
        max_input_length: int = 128 * 1024,
        memory_compact_ratio: float = 0.7,
        memory_reserve_ratio: float = 0.1,
        language: str = "zh",
    ):
        """使用 ReMeLight 配置初始化 MemoryManager。

        参数:
            working_dir: 记忆存储的工作目录路径
            max_input_length: 上下文窗口的最大输入 token 长度（默认：128K = 131072）
            memory_compact_ratio: 记忆压缩比例（默认：0.7）
            memory_reserve_ratio: 记忆预留比例（默认：0.1）
            language: 记忆操作使用的语言（默认："zh"）

        环境变量:
            EMBEDDING_API_KEY: 嵌入服务的 API 密钥
            EMBEDDING_BASE_URL: 嵌入 API 的基础 URL（默认：dashscope）
            EMBEDDING_MODEL_NAME: 嵌入模型的名称
            EMBEDDING_DIMENSIONS: 嵌入向量的维度（默认：1024）
            EMBEDDING_CACHE_ENABLED: 是否启用嵌入缓存（默认：true）
            EMBEDDING_MAX_CACHE_SIZE: 最大缓存大小（默认：2000）
            EMBEDDING_MAX_INPUT_LENGTH: 最大输入长度（默认：8192）
            EMBEDDING_MAX_BATCH_SIZE: 最大批处理大小（默认：10）
            FTS_ENABLED: 是否启用全文本搜索（默认：true）
            MEMORY_STORE_BACKEND: 记忆存储后端 - auto/local/chroma（默认：auto）

        注意:
            仅当同时配置了 EMBEDDING_API_KEY 和 EMBEDDING_MODEL_NAME 时，才会启用向量搜索。
        """
        # 存储配置参数
        self._max_input_length = max_input_length
        self._memory_compact_ratio = memory_compact_ratio
        self._memory_reserve_ratio = memory_reserve_ratio
        self._language = language

        if not _REME_AVAILABLE:
            logger.warning(
                "reme 包不可用，记忆功能将受到限制",
            )
            return

        embedding_api_key = self._safe_str("EMBEDDING_API_KEY", "")
        embedding_base_url = self._safe_str(
            "EMBEDDING_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        embedding_model_name = self._safe_str("EMBEDDING_MODEL_NAME", "")
        embedding_dimensions = self._safe_int("EMBEDDING_DIMENSIONS", 1024)
        embedding_cache_enabled = (
            self._safe_str("EMBEDDING_CACHE_ENABLED", "true").lower() == "true"
        )
        embedding_max_cache_size = self._safe_int(
            "EMBEDDING_MAX_CACHE_SIZE",
            2000,
        )
        embedding_max_input_length = self._safe_int(
            "EMBEDDING_MAX_INPUT_LENGTH",
            8192,
        )
        embedding_max_batch_size = self._safe_int(
            "EMBEDDING_MAX_BATCH_SIZE",
            10,
        )

        # 根据配置确定是否应启用向量搜索
        # 向量搜索需要 API 密钥或本地模型名称
        vector_enabled = bool(embedding_api_key) and bool(embedding_model_name)
        if vector_enabled:
            logger.info("向量搜索已启用。")
        else:
            logger.warning(
                "向量搜索已禁用。记忆搜索功能将受到限制。"
                "如需启用，请配置：EMBEDDING_API_KEY, "
                "EMBEDDING_BASE_URL, EMBEDDING_MODEL_NAME。",
            )

        # 检查是否通过环境变量启用了全文本搜索 (FTS)
        fts_enabled = os.environ.get("FTS_ENABLED", "true").lower() == "true"

        # 确定要使用的记忆存储后端
        # "auto" 会根据平台自动选择（Windows 使用 local，否则使用 chroma）
        memory_store_backend = os.environ.get("MEMORY_STORE_BACKEND", "auto")
        if memory_store_backend == "auto":
            memory_backend = (
                "local" if platform.system() == "Windows" else "chroma"
            )
        else:
            memory_backend = memory_store_backend

        # 初始化父类 ReMeLight 类
        super().__init__(
            embedding_api_key=embedding_api_key,
            embedding_base_url=embedding_base_url,
            working_dir=working_dir,
            default_embedding_model_config={
                "model_name": embedding_model_name,
                "dimensions": embedding_dimensions,
                "enable_cache": embedding_cache_enabled,
                "use_dimensions": False,
                "max_cache_size": embedding_max_cache_size,
                "max_input_length": embedding_max_input_length,
                "max_batch_size": embedding_max_batch_size,
            },
            default_file_store_config={
                "backend": memory_backend,
                "store_name": "copaw",
                "vector_enabled": vector_enabled,
                "fts_enabled": fts_enabled,
            },
        )

        self.summary_toolkit = Toolkit()
        self.summary_toolkit.register_tool_function(read_file)
        self.summary_toolkit.register_tool_function(write_file)
        self.summary_toolkit.register_tool_function(edit_file)

        self.chat_model: ChatModelBase | None = None
        self.formatter: FormatterBase | None = None
        self.token_counter = _get_token_counter()

    @staticmethod
    def _safe_str(key: str, default: str) -> str:
        """
        从环境变量中安全地检索字符串值。

        参数:
            key (str): 要检索的环境变量名称
            default (str): 如果变量未设置，则返回的默认值

        返回:
            str: 环境变量的值，如果未设置则返回默认值
        """
        return os.environ.get(key, default)

    @staticmethod
    def _safe_int(key: str, default: int) -> int:
        """
        从环境变量中安全地检索整数值。

        如果环境变量未设置或包含非整数值，则返回指定的默认值。

        参数:
            key (str): 要检索的环境变量名称
            default (int): 失败或未设置时返回的默认值

        返回:
            int: 环境变量的整数值，或默认值

        注意:
            如果值存在但无法解析为整数，将记录一条警告信息
        """
        value = os.environ.get(key)
        if value is None:
            return default

        try:
            return int(value)
        except ValueError:
            logger.warning(
                "键 '%s' 的整数值 '%s' 无效，使用默认值 %s",
                key,
                value,
                default,
            )
            return default

    def prepare_model_formatter(self):
        """准备模型和格式化器。"""
        if self.chat_model is None or self.formatter is None:
            logger.warning("模型和格式化器未初始化。")
            chat_model, formatter = create_model_and_formatter()
            if self.chat_model is None:
                self.chat_model = chat_model
            if self.formatter is None:
                self.formatter = formatter

    async def compact_memory(
        self,
        messages: list[Msg],
        previous_summary: str = "",
        **_kwargs,
    ) -> str:
        """将消息列表压缩为简短的摘要。

        参数:
            messages: 要压缩的消息 (Msg 对象) 列表
            previous_summary: 可选的先前摘要，用于合并
            **_kwargs: 其他关键字参数（忽略）

        返回:
            str: 消息的浓缩摘要
        """
        self.prepare_model_formatter()

        return await super().compact_memory(
            messages=messages,
            as_llm=self.chat_model,
            as_llm_formatter=self.formatter,
            token_counter=self.token_counter,
            language=self._language,
            max_input_length=self._max_input_length,
            compact_ratio=self._memory_compact_ratio,
            previous_summary=previous_summary,
        )

    async def summary_memory(self, messages: list[Msg], **_kwargs) -> str:
        """生成给定消息的全面摘要。

        使用文件操作工具 (read_file, write_file, edit_file) 来支持总结过程。

        参数:
            messages: 要总结的消息 (Msg 对象) 列表
            **_kwargs: 其他关键字参数（忽略）

        返回:
            str: 消息的全面摘要
        """
        return await super().summary_memory(
            messages=messages,
            as_llm=self.chat_model,
            as_llm_formatter=self.formatter,
            token_counter=self.token_counter,
            toolkit=self.summary_toolkit,
            language=self._language,
            max_input_length=self._max_input_length,
            compact_ratio=self._memory_compact_ratio,
        )

    def get_in_memory_memory(self, **_kwargs):
        """检索内存中的记忆内容。

        参数:
            **kwargs: 其他关键字参数（传递给父类）

        返回:
            支持 token 计数功能的内存中记忆内容
        """
        return super().get_in_memory_memory(token_counter=self.token_counter)
