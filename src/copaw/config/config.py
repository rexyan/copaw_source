# -*- coding: utf-8 -*-
"""CoPaw 配置模型。

该模块定义了多 Agent 架构下的所有配置模式（Schemas），使用 Pydantic 进行
数据校验和序列化。配置分为两个层级：
1. 全局配置：管理 Agent 列表、激活状态等。
2. Agent 专属配置：存储在每个 Agent 工作区的 agent.json 中。
"""
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# --- 第一部分：运行时与组件配置模型 ---

class AgentsRunningConfig(BaseModel):
    """Agent 运行时配置。

    控制推理循环的深度、上下文窗口大小、记忆压缩策略等核心参数。
    """

    max_iters: int = Field(50, description="推理-执行循环的最大迭代次数")
    max_input_length: int = Field(
        128 * 1024,
        description="模型上下文窗口的最大 Token 长度",
    )
    memory_compact_threshold: Optional[int] = Field(
        None,
        description="触发记忆压缩的 Token 阈值；若未设置则按比例自动计算",
    )
    memory_compact_reserve: Optional[int] = Field(
        None,
        description="压缩后保留的最近消息 Token 数量",
    )
    memory_compact_ratio: float = Field(
        0.8,
        description="触发压缩的上下文占比（如 0.8 表示上下文占用 80% 时压缩）",
    )
    memory_reserve_ratio: float = Field(
        0.4,
        description="压缩后保留消息占总长度的比例",
    )
    enable_tool_result_compact: bool = Field(
        True,
        description="是否启用工具执行结果的自动压缩",
    )
    tool_result_compact_keep_n: int = Field(
        5,
        description="压缩工具结果时保留的最近条目数",
    )


class ChannelConfig(BaseModel):
    """通信通道配置。

    管理 Agent 的不同输入输出方式。
    """

    console: bool = Field(True, description="是否启用控制台（终端）通道")
    voice: bool = Field(False, description="是否启用语音通道（如 Twilio）")
    voice_config: Dict[str, Any] = Field(
        default_factory=dict,
        description="语音通道的具体参数（Provider, TTS, STT 等）",
    )


class MCPConfig(BaseModel):
    """Model Context Protocol (MCP) 配置。

    允许 Agent 通过标准协议调用外部工具服务器。
    """

    mcpServers: Dict[str, Any] = Field(
        default_factory=dict,
        description="MCP 服务器列表，Key 为服务器名，Value 为连接参数（stdio/http）",
    )


class HeartbeatConfig(BaseModel):
    """心跳与定时任务配置。"""

    enabled: bool = Field(False, description="是否启用心跳检测（Heartbeat）")
    interval: int = Field(3600, description="心跳检查的时间间隔（秒）")


class ToolItemConfig(BaseModel):
    """单个工具项配置。"""

    enabled: bool = Field(True, description="该工具是否可用")


class ToolsConfig(BaseModel):
    """工具系统配置。"""

    builtin_tools: Dict[str, ToolItemConfig] = Field(
        default_factory=dict,
        description="内置工具（如 shell, file_edit）的开关状态",
    )


# --- 第二部分：Agent 专属配置模型 (agent.json) ---

class AgentProfileConfig(BaseModel):
    """单个 Agent 的完整配置定义。

    该模型对应每个 Agent 工作区目录下的 agent.json 文件。
    """

    id: str = Field(..., description="Agent 的唯一标识符")
    name: str = Field(..., description="Agent 的名称")
    description: str = Field("", description="Agent 的描述信息")
    workspace_dir: str = Field(..., description="该 Agent 专属的工作区目录路径")
    language: str = Field("zh", description="Agent 的语言偏好 (zh/en/ru)")

    # 组件子配置
    running: AgentsRunningConfig = Field(
        default_factory=AgentsRunningConfig,
        description="运行时/推理引擎配置",
    )
    channels: ChannelConfig = Field(
        default_factory=ChannelConfig,
        description="通信通道配置",
    )
    mcp: MCPConfig = Field(default_factory=MCPConfig, description="MCP 服务器配置")
    heartbeat: HeartbeatConfig = Field(
        default_factory=HeartbeatConfig,
        description="心跳/定时任务配置",
    )
    tools: ToolsConfig = Field(
        default_factory=ToolsConfig,
        description="工具开关配置",
    )
    system_prompt_files: List[str] = Field(
        default_factory=list,
        description="需要加载到系统提示词中的 Markdown 文件名列表",
    )


# --- 第三部分：全局 Agent 管理配置模型 ---

class AgentProfileRef(BaseModel):
    """Agent 引用信息（存储在全局配置中）。"""

    id: str = Field(..., description="Agent ID")
    workspace_dir: str = Field(..., description="工作区目录路径")


class AgentsConfig(BaseModel):
    """全局多 Agent 管理配置。"""

    active_agent: str = Field("default", description="当前激活/默认使用的 Agent ID")
    language: str = Field("zh", description="全局默认语言")
    # 安装 MD 文件时使用的语言标记
    installed_md_files_language: Optional[str] = None

    # 所有已注册 Agent 的引用列表，Key 为 agent_id
    profiles: Dict[str, AgentProfileRef] = Field(
        default_factory=dict,
        description="所有已注册 Agent 的索引映射",
    )


# --- 第四部分：配置加载与保存辅助函数 ---

def load_agent_config(agent_id: str) -> AgentProfileConfig:
    """从 Agent 工作区加载 agent.json 配置。

    Args:
        agent_id: 要加载的 Agent ID。

    Returns:
        AgentProfileConfig: 加载并校验后的配置对象。

    Raises:
        ValueError: 如果在全局配置中找不到该 ID 或工作区不存在。
    """
    from .utils import load_config as load_global_config

    global_config = load_global_config()

    if agent_id not in global_config.agents.profiles:
        raise ValueError(f"Agent '{agent_id}' not found in global configuration")

    agent_ref = global_config.agents.profiles[agent_id]
    workspace_path = Path(agent_ref.workspace_dir).expanduser()
    config_path = workspace_path / "agent.json"

    if not config_path.exists():
        # 如果文件不存在，根据基本信息创建一个默认配置
        logger.info(f"Config file not found, creating default for {agent_id}")
        return AgentProfileConfig(
            id=agent_id,
            name=agent_id.title(),
            workspace_dir=str(workspace_path),
        )

    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        # 使用 Pydantic 进行数据解析和类型校验
        return AgentProfileConfig.model_validate(data)


def save_agent_config(agent_id: str, config: AgentProfileConfig) -> None:
    """将 Agent 配置保存到其工作区的 agent.json 中。

    Args:
        agent_id: 要保存的 Agent ID。
        config: 配置对象。
    """
    workspace_path = Path(config.workspace_dir).expanduser()
    config_path = workspace_path / "agent.json"

    # 确保目录存在
    config_path.parent.mkdir(parents=True, exist_ok=True)

    with open(config_path, "w", encoding="utf-8") as f:
        # 序列化为美化后的 JSON 字符串
        json.dump(
            config.model_dump(),
            f,
            ensure_ascii=False,
            indent=2,
        )
    logger.debug(f"Saved agent config for {agent_id} to {config_path}")


def generate_short_agent_id() -> str:
    """生成一个短的随机 Agent ID（取 UUID 的前 6 位）。"""
    return str(uuid.uuid4())[:6]
