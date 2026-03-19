# -*- coding: utf-8 -*-
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from ...config import get_heartbeat_config

from ..console_push_store import append as push_store_append
from .executor import CronExecutor
from .heartbeat import parse_heartbeat_every, run_heartbeat_once
from .models import CronJobSpec, CronJobState
from .repo.base import BaseJobRepository

# 心跳任务的固定 ID
HEARTBEAT_JOB_ID = "_heartbeat"

logger = logging.getLogger(__name__)


@dataclass
class _Runtime:
    """运行时信息，如并发控制信号量。"""
    sem: asyncio.Semaphore


class CronManager:
    """定时任务管理器，负责 Cron 任务的调度、生命周期管理和心跳执行。"""

    def __init__(
        self,
        *,
        repo: BaseJobRepository,
        runner: Any,
        channel_manager: Any,
        timezone: str = "UTC",  # pylint: disable=redefined-outer-name
    ):
        """初始化 Cron 管理器。

        参数:
            repo: 任务仓库，用于持久化存储任务规格
            runner: 执行器，用于运行智能体请求
            channel_manager: 频道管理器，用于消息推送
            timezone: 调度器使用的时区（默认 UTC）
        """
        self._repo = repo
        self._runner = runner
        self._channel_manager = channel_manager
        # 使用 APScheduler 的 AsyncIOScheduler 进行异步调度
        self._scheduler = AsyncIOScheduler(timezone=timezone)
        # Cron 执行器，封装了具体的运行逻辑
        self._executor = CronExecutor(
            runner=runner,
            channel_manager=channel_manager,
        )

        self._lock = asyncio.Lock()
        # 存储每个任务的运行时状态（如最后运行时间、状态等）
        self._states: Dict[str, CronJobState] = {}
        # 存储每个任务的运行时控制信息（如并发信号量）
        self._rt: Dict[str, _Runtime] = {}
        self._started = False

    async def start(self) -> None:
        """启动定时任务管理器，加载并注册所有已存在的任务。"""
        async with self._lock:
            if self._started:
                return
            
            # 从仓库加载所有任务规格
            jobs_file = await self._repo.load()

            self._scheduler.start()
            for job in jobs_file.jobs:
                await self._register_or_update(job)

            # 配置心跳：如果在配置中启用，则添加一个定时间隔任务
            hb = get_heartbeat_config()
            if getattr(hb, "enabled", True):
                interval_seconds = parse_heartbeat_every(hb.every)
                self._scheduler.add_job(
                    self._heartbeat_callback,
                    trigger=IntervalTrigger(seconds=interval_seconds),
                    id=HEARTBEAT_JOB_ID,
                    replace_existing=True,
                )

            self._started = True

    async def stop(self) -> None:
        """停止定时任务管理器并关闭调度器。"""
        async with self._lock:
            if not self._started:
                return
            self._scheduler.shutdown(wait=False)
            self._started = False

    # ----- 读取/状态接口 -----

    async def list_jobs(self) -> list[CronJobSpec]:
        """列出仓库中的所有任务规格。"""
        return await self._repo.list_jobs()

    async def get_job(self, job_id: str) -> Optional[CronJobSpec]:
        """根据 ID 获取任务规格。"""
        return await self._repo.get_job(job_id)

    def get_state(self, job_id: str) -> CronJobState:
        """获取任务的当前运行时状态。"""
        return self._states.get(job_id, CronJobState())

    # ----- 写入/控制接口 -----

    async def create_or_replace_job(self, spec: CronJobSpec) -> None:
        """创建或替换一个任务规格，并同步更新调度器。"""
        async with self._lock:
            await self._repo.upsert_job(spec)
            if self._started:
                await self._register_or_update(spec)

    async def delete_job(self, job_id: str) -> bool:
        """删除任务规格，并从调度器中移除。"""
        async with self._lock:
            if self._started and self._scheduler.get_job(job_id):
                self._scheduler.remove_job(job_id)
            self._states.pop(job_id, None)
            self._rt.pop(job_id, None)
            return await self._repo.delete_job(job_id)

    async def pause_job(self, job_id: str) -> None:
        """暂停指定的 Cron 任务。"""
        async with self._lock:
            self._scheduler.pause_job(job_id)

    async def resume_job(self, job_id: str) -> None:
        """恢复执行已暂停的 Cron 任务。"""
        async with self._lock:
            self._scheduler.resume_job(job_id)

    async def reschedule_heartbeat(self) -> None:
        """重新加载心跳配置，并更新或移除心跳任务。"""
        async with self._lock:
            if not self._started:
                return
            hb = get_heartbeat_config()
            if self._scheduler.get_job(HEARTBEAT_JOB_ID):
                self._scheduler.remove_job(HEARTBEAT_JOB_ID)
            if getattr(hb, "enabled", True):
                interval_seconds = parse_heartbeat_every(hb.every)
                self._scheduler.add_job(
                    self._heartbeat_callback,
                    trigger=IntervalTrigger(seconds=interval_seconds),
                    id=HEARTBEAT_JOB_ID,
                    replace_existing=True,
                )
                logger.info(
                    "心跳任务已重新调度：每 %s (间隔=%ss)",
                    hb.every,
                    interval_seconds,
                )
            else:
                logger.info("心跳已禁用，任务已移除")

    async def run_job(self, job_id: str) -> None:
        """立即在后台手动触发一次任务运行（即发即弃）。

        如果任务不存在，抛出 KeyError。
        实际执行是异步进行的；错误会被记录在任务状态中，但不会传播给调用者。
        """
        job = await self._repo.get_job(job_id)
        if not job:
            raise KeyError(f"任务未找到: {job_id}")
        logger.info(
            "cron 手动触发 (异步): job_id=%s channel=%s task_type=%s "
            "target_user_id=%s target_session_id=%s",
            job_id,
            job.dispatch.channel,
            job.task_type,
            (job.dispatch.target.user_id or "")[:40],
            (job.dispatch.target.session_id or "")[:40],
        )
        # 创建后台任务执行一次
        task = asyncio.create_task(
            self._execute_once(job),
            name=f"cron-run-{job_id}",
        )
        task.add_done_callback(lambda t: self._task_done_cb(t, job))

    # ----- 回调函数 -----

    def _task_done_cb(self, task: asyncio.Task, job: CronJobSpec) -> None:
        """处理即发即弃任务的完成回调，记录日志并处理异常。

        如果任务执行失败，会将错误消息推送到控制台 push 存储，以便前端显示。
        """
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error(
                "cron 后台任务 %s 失败: %s",
                task.get_name(),
                repr(exc),
            )
            # 将错误推送到控制台供前端展示
            session_id = job.dispatch.target.session_id
            if session_id:
                error_text = f"❌ 定时任务 [{job.name}] 执行失败: {exc}"
                asyncio.ensure_future(
                    push_store_append(session_id, error_text),
                )

    # ----- 内部辅助方法 -----

    async def _register_or_update(self, spec: CronJobSpec) -> None:
        """在调度器中注册或更新一个 Cron 任务。"""
        # 为每个任务初始化并发控制信号量
        self._rt[spec.id] = _Runtime(
            sem=asyncio.Semaphore(spec.runtime.max_concurrency),
        )

        trigger = self._build_trigger(spec)

        # 如果已存在，先移除旧任务
        if self._scheduler.get_job(spec.id):
            self._scheduler.remove_job(spec.id)

        # 添加到调度器
        self._scheduler.add_job(
            self._scheduled_callback,
            trigger=trigger,
            id=spec.id,
            args=[spec.id],
            misfire_grace_time=spec.runtime.misfire_grace_seconds,
            replace_existing=True,
        )

        # 如果任务被禁用，则立即暂停
        if not spec.enabled:
            self._scheduler.pause_job(spec.id)

        # 更新下一次运行时间
        aps_job = self._scheduler.get_job(spec.id)
        st = self._states.get(spec.id, CronJobState())
        st.next_run_at = aps_job.next_run_time if aps_job else None
        self._states[spec.id] = st

    def _build_trigger(self, spec: CronJobSpec) -> CronTrigger:
        """根据任务规格构建 APScheduler 的 CronTrigger。"""
        # 强制要求 5 个字段（不包含秒）
        parts = [p for p in spec.schedule.cron.split() if p]
        if len(parts) != 5:
            raise ValueError(
                f"cron 表达式必须包含 5 个字段，实际得到 {len(parts)} 个:"
                f" {spec.schedule.cron}",
            )

        minute, hour, day, month, day_of_week = parts
        return CronTrigger(
            minute=minute,
            hour=hour,
            day=day,
            month=month,
            day_of_week=day_of_week,
            timezone=spec.schedule.timezone,
        )

    async def _scheduled_callback(self, job_id: str) -> None:
        """调度器触发时的回调函数。"""
        job = await self._repo.get_job(job_id)
        if not job:
            return

        await self._execute_once(job)

        # 刷新下一次运行时间状态
        aps_job = self._scheduler.get_job(job_id)
        st = self._states.get(job_id, CronJobState())
        st.next_run_at = aps_job.next_run_time if aps_job else None
        self._states[job_id] = st

    async def _heartbeat_callback(self) -> None:
        """执行一次心跳逻辑（读取 HEARTBEAT.md 作为查询，并可选进行分发）。"""
        try:
            await run_heartbeat_once(
                runner=self._runner,
                channel_manager=self._channel_manager,
            )
        except Exception:  # pylint: disable=broad-except
            logger.exception("心跳运行失败")

    async def _execute_once(self, job: CronJobSpec) -> None:
        """执行一次指定的任务，带有并发控制和状态跟踪。"""
        rt = self._rt.get(job.id)
        if not rt:
            rt = _Runtime(sem=asyncio.Semaphore(job.runtime.max_concurrency))
            self._rt[job.id] = rt

        # 使用信号量限制并发数
        async with rt.sem:
            st = self._states.get(job.id, CronJobState())
            st.last_status = "running"
            self._states[job.id] = st

            try:
                # 调用执行器执行任务
                await self._executor.execute(job)
                st.last_status = "success"
                st.last_error = None
                logger.info(
                    "cron _execute_once: job_id=%s 状态=成功",
                    job.id,
                )
            except Exception as e:  # pylint: disable=broad-except
                st.last_status = "error"
                st.last_error = repr(e)
                logger.warning(
                    "cron _execute_once: job_id=%s 状态=错误 异常=%s",
                    job.id,
                    repr(e),
                )
                raise
            finally:
                # 记录最后运行时间
                st.last_run_at = datetime.now(timezone.utc)
                self._states[job.id] = st
