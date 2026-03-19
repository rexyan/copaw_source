# -*- coding: utf-8 -*-
# pylint: disable=redefined-outer-name,unused-argument
import mimetypes
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from agentscope_runtime.engine.app import AgentApp

from ..config import load_config  # pylint: disable=no-name-in-module
from ..config.utils import get_config_path
from ..constant import DOCS_ENABLED, LOG_LEVEL_ENV, CORS_ORIGINS, WORKING_DIR
from ..__version__ import __version__
from ..utils.logging import setup_logger, add_copaw_file_handler
from .routers import router as api_router, create_agent_scoped_router
from .routers.agent_scoped import AgentContextMiddleware
from .routers.voice import voice_router
from ..envs import load_envs_into_environ
from ..providers.provider_manager import ProviderManager
from .multi_agent_manager import MultiAgentManager
from .migration import (
    migrate_legacy_workspace_to_default_agent,
    ensure_default_agent_exists,
)

# 初始化日志配置。从环境变量中读取日志级别，默认为 "info"。
logger = setup_logger(os.environ.get(LOG_LEVEL_ENV, "info"))

# 确保静态资源以兼容浏览器的 MIME 类型提供服务。
# 特别是在 Windows 上，某些环境可能缺少 .js/.mjs 的映射，导致前端无法加载。
mimetypes.init()
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("application/wasm", ".wasm")

# 在模块导入时加载持久化的环境变量到 os.environ 中。
# 这样这些变量在应用生命周期（lifespan）开始前就已可用。
load_envs_into_environ()


# 动态 Runner：根据请求动态选择正确的工作区 Runner。
class DynamicMultiAgentRunner:
    """Runner 包装器，根据请求动态路由到对应的工作区 Runner。

    这使得 AgentApp 能够支持多 Agent，通过检查每个请求中的 X-Agent-Id 请求头来识别目标 Agent。
    """

    def __init__(self):
        self.framework_type = "agentscope"
        self._multi_agent_manager = None

    def set_multi_agent_manager(self, manager):
        """初始化后设置 MultiAgentManager 实例。"""
        self._multi_agent_manager = manager

    async def _get_workspace_runner(self, request):
        """根据请求获取对应的具体工作区 Runner。"""
        from .agent_context import get_current_agent_id

        # 从上下文中获取 agent_id（由中间件或请求头设置）
        agent_id = get_current_agent_id()

        logger.debug(f"_get_workspace_runner: agent_id={agent_id}")

        if not self._multi_agent_manager:
            raise RuntimeError("MultiAgentManager not initialized")

        try:
            # 获取对应的工作区实例
            workspace = await self._multi_agent_manager.get_agent(agent_id)
            logger.debug(
                f"Got workspace: {workspace.agent_id}, "
                f"runner: {workspace.runner}",
            )
            return workspace.runner
        except ValueError as e:
            logger.error(f"Agent not found: {e}")
            raise
        except Exception as e:
            logger.error(
                f"Error getting workspace runner: {e}",
                exc_info=True,
            )
            raise

    async def stream_query(self, request, *args, **kwargs):
        """动态路由到具体 Runner 的流式查询接口。"""
        logger.debug("DynamicMultiAgentRunner.stream_query called")
        try:
            runner = await self._get_workspace_runner(request)
            logger.debug(f"Got runner: {runner}, type: {type(runner)}")
            # 委托给实际 Runner 的 stream_query 生成器
            count = 0
            async for item in runner.stream_query(request, *args, **kwargs):
                count += 1
                logger.debug(f"Yielding item #{count}: {type(item)}")
                yield item
            logger.debug(f"stream_query completed, yielded {count} items")
        except Exception as e:
            logger.error(
                f"Error in stream_query: {e}",
                exc_info=True,
            )
            # 向客户端返回错误消息
            yield {
                "error": str(e),
                "type": "error",
            }

    async def query_handler(self, request, *args, **kwargs):
        """动态路由到具体 Runner 的普通查询接口。"""
        runner = await self._get_workspace_runner(request)
        # 委托给实际 Runner 的 query_handler 生成器
        async for item in runner.query_handler(request, *args, **kwargs):
            yield item

    # 支持 AgentApp 生命周期调用的异步上下文管理器接口
    async def __aenter__(self):
        """进入上下文（No-op，因为工作区会自行管理其 Runner）。"""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """退出上下文（No-op）。"""
        return None


# 为 AgentApp 创建动态 Runner 实例
runner = DynamicMultiAgentRunner()

# 初始化 AgentApp（来自 agentscope_runtime）
agent_app = AgentApp(
    app_name="Friday",
    app_description="A helpful assistant",
    runner=runner,
)


@asynccontextmanager
async def lifespan(
    app: FastAPI,
):  # pylint: disable=too-many-statements,too-many-branches
    """FastAPI 生命周期管理器，处理应用启动和关闭逻辑。"""
    startup_start_time = time.time()
    # 添加日志文件处理器
    add_copaw_file_handler(WORKING_DIR / "copaw.log")

    # --- 多 Agent 迁移与初始化 ---
    logger.info("Checking for legacy config migration...")
    # 将旧版单 Agent 配置迁移到 "default" Agent
    migrate_legacy_workspace_to_default_agent()
    # 确保至少存在一个 "default" Agent
    ensure_default_agent_exists()

    # --- 初始化多 Agent 管理器 ---
    logger.info("Initializing MultiAgentManager...")
    multi_agent_manager = MultiAgentManager()

    # 启动所有已配置的 Agent（由管理器内部处理）
    await multi_agent_manager.start_all_configured_agents()

    # --- 模型提供者管理器（不可重载，仅内存存储） ---
    provider_manager = ProviderManager.get_instance()

    # 将管理器挂载到 FastAPI 的 app.state 中，以便在路由处理函数中通过 request.app.state 访问
    app.state.multi_agent_manager = multi_agent_manager

    # 将 DynamicMultiAgentRunner 链接到 MultiAgentManager
    if isinstance(runner, DynamicMultiAgentRunner):
        runner.set_multi_agent_manager(multi_agent_manager)

    # 辅助函数：通过 ID 获取 Agent 实例
    async def _get_agent_by_id(agent_id: str = None):
        """通过 ID 获取 Agent 实例；若未指定，则获取当前激活的 Agent。"""
        if agent_id is None:
            config = load_config(get_config_path())
            agent_id = config.agents.active_agent or "default"
        return await multi_agent_manager.get_agent(agent_id)

    app.state.get_agent_by_id = _get_agent_by_id

    # 全局管理器（所有 Agent 共享）
    app.state.provider_manager = provider_manager

    # 使用默认 Agent 的通道管理器设置审批服务
    default_agent = await multi_agent_manager.get_agent("default")
    if default_agent.channel_manager:
        from .approvals import get_approval_service

        get_approval_service().set_channel_manager(
            default_agent.channel_manager,
        )

    startup_elapsed = time.time() - startup_start_time
    logger.debug(
        f"Application startup completed in {startup_elapsed:.3f} seconds",
    )

    try:
        # 应用启动完成，开始服务请求
        yield
    finally:
        # 应用关闭时，停止所有 Agent 及其关联组件
        multi_agent_mgr = getattr(app.state, "multi_agent_manager", None)
        if multi_agent_mgr is not None:
            logger.info("Stopping MultiAgentManager...")
            try:
                await multi_agent_mgr.stop_all()
            except Exception as e:
                logger.error(f"Error stopping MultiAgentManager: {e}")

        logger.info("Application shutdown complete")


# 创建 FastAPI 应用实例
app = FastAPI(
    lifespan=lifespan,
    docs_url="/docs" if DOCS_ENABLED else None,
    redoc_url="/redoc" if DOCS_ENABLED else None,
    openapi_url="/openapi.json" if DOCS_ENABLED else None,
)

# 为需要 Agent 范围限制的路由添加上下文中间件
app.add_middleware(AgentContextMiddleware)

# 如果配置了 CORS_ORIGINS，则应用 CORS 中间件
if CORS_ORIGINS:
    origins = [o.strip() for o in CORS_ORIGINS.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


# Web 控制台静态目录解析逻辑。优先级：环境变量 > copaw 包内数据目录 > 当前工作目录。
_CONSOLE_STATIC_ENV = "COPAW_CONSOLE_STATIC_DIR"


def _resolve_console_static_dir() -> str:
    """解析控制台静态文件的存放路径。"""
    if os.environ.get(_CONSOLE_STATIC_ENV):
        return os.environ[_CONSOLE_STATIC_ENV]
    # 如果是打包安装，静态文件通常位于 copaw 包下的 console 目录。
    pkg_dir = Path(__file__).resolve().parent.parent
    candidate = pkg_dir / "console"
    if candidate.is_dir() and (candidate / "index.html").exists():
        return str(candidate)
    
    # 兼容源码运行时的路径
    cwd = Path(os.getcwd())
    for subdir in ("console/dist", "console_dist"):
        candidate = cwd / subdir
        if candidate.is_dir() and (candidate / "index.html").exists():
            return str(candidate)
    return str(cwd / "console" / "dist")


_CONSOLE_STATIC_DIR = _resolve_console_static_dir()
_CONSOLE_INDEX = (
    Path(_CONSOLE_STATIC_DIR) / "index.html" if _CONSOLE_STATIC_DIR else None
)
logger.info(f"STATIC_DIR: {_CONSOLE_STATIC_DIR}")


@app.get("/")
def read_root():
    """根路径：返回 Web 控制台入口文件。"""
    if _CONSOLE_INDEX and _CONSOLE_INDEX.exists():
        return FileResponse(_CONSOLE_INDEX)
    return {
        "message": (
            "CoPaw Web Console is not available. "
            "If you installed CoPaw from source code, please run "
            "`npm ci && npm run build` in CoPaw's `console/` "
            "directory, and restart CoPaw to enable the "
            "web console."
        ),
    }


@app.get("/api/version")
def get_version():
    """返回当前 CoPaw 版本。"""
    return {"version": __version__}


# 挂载通用的 API 路由（配置管理、模型提供商等）
app.include_router(api_router, prefix="/api")

# 挂载 Agent 范围的路由：/api/agents/{agentId}/chats 等
agent_scoped_router = create_agent_scoped_router()
app.include_router(agent_scoped_router, prefix="/api")

# 挂载核心 Agent 处理路由：/api/agent/process
app.include_router(
    agent_app.router,
    prefix="/api/agent",
    tags=["agent"],
)

# 挂载语音通道路由：Twilio 回调通常位于根级别，而非 /api/ 下
app.include_router(voice_router, tags=["voice"])

# 挂载 Web 控制台资源
if os.path.isdir(_CONSOLE_STATIC_DIR):
    _console_path = Path(_CONSOLE_STATIC_DIR)

    def _serve_console_index():
        """返回 SPA 入口文件。"""
        if _CONSOLE_INDEX and _CONSOLE_INDEX.exists():
            return FileResponse(_CONSOLE_INDEX)

        raise HTTPException(status_code=404, detail="Not Found")

    @app.get("/logo.png")
    def _console_logo():
        """提供 logo.png。"""
        f = _console_path / "logo.png"
        if f.is_file():
            return FileResponse(f, media_type="image/png")

        raise HTTPException(status_code=404, detail="Not Found")

    @app.get("/copaw-symbol.svg")
    def _console_icon():
        """提供 copaw-symbol.svg。"""
        f = _console_path / "copaw-symbol.svg"
        if f.is_file():
            return FileResponse(f, media_type="image/svg+xml")

        raise HTTPException(status_code=404, detail="Not Found")

    _assets_dir = _console_path / "assets"
    if _assets_dir.is_dir():
        # 挂载静态资源子目录
        app.mount(
            "/assets",
            StaticFiles(directory=str(_assets_dir)),
            name="assets",
        )

    @app.get("/console")
    @app.get("/console/")
    @app.get("/console/{full_path:path}")
    def _console_spa_alias(full_path: str = ""):
        """支持 SPA 的别名路由。"""
        _ = full_path
        return _serve_console_index()

    @app.get("/{full_path:path}")
    def _console_spa(full_path: str):
        """SPA 回退路由：任何未匹配的路径都返回 index.html，由前端路由处理。"""
        _ = full_path
        return _serve_console_index()
