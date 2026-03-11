"""Agent 主循环：系统核心编排器。"""

from __future__ import annotations

import asyncio
import json
import re
import weakref
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from loguru import logger

from nanobot.agent.context import ContextBuilder
from nanobot.agent.memory import MemoryStore
from nanobot.agent.subagent import SubagentManager
from nanobot.agent.tools.cron import CronTool
from nanobot.agent.tools.filesystem import EditFileTool, ListDirTool, ReadFileTool, WriteFileTool
from nanobot.agent.tools.message import MessageTool
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.agent.tools.shell import ExecTool
from nanobot.agent.tools.spawn import SpawnTool
from nanobot.agent.tools.web import WebFetchTool, WebSearchTool
from nanobot.bus.events import InboundMessage, OutboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.providers.base import LLMProvider
from nanobot.session.manager import Session, SessionManager

if TYPE_CHECKING:
    from nanobot.config.schema import ChannelsConfig, ExecToolConfig
    from nanobot.cron.service import CronService


class AgentLoop:
    """
    The agent loop is the core processing engine.

    It:
    1. Receives messages from the bus
    2. Builds context with history, memory, skills
    3. Calls the LLM
    4. Executes tool calls
    5. Sends responses back
    """

    _TOOL_RESULT_MAX_CHARS = 500

    def __init__(
        self,
        bus: MessageBus,
        provider: LLMProvider,
        workspace: Path,
        model: str | None = None,
        max_iterations: int = 40,
        temperature: float = 0.1,
        max_tokens: int = 4096,
        memory_window: int = 100,
        reasoning_effort: str | None = None,
        brave_api_key: str | None = None,
        exec_config: ExecToolConfig | None = None,
        cron_service: CronService | None = None,
        restrict_to_workspace: bool = False,
        session_manager: SessionManager | None = None,
        mcp_servers: dict | None = None,
        channels_config: ChannelsConfig | None = None,
    ):
        from nanobot.config.schema import ExecToolConfig
        # bus: 收发消息总线（inbound/outbound）
        self.bus = bus
        self.channels_config = channels_config
        # provider: 实际 LLM 提供方（OpenAI/兼容实现等）
        self.provider = provider
        self.workspace = workspace
        # model: 未指定时使用 provider 默认模型
        self.model = model or provider.get_default_model()
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.max_tokens = max_tokens
        # memory_window: 会话历史窗口大小；也用于触发归档阈值
        self.memory_window = memory_window
        self.reasoning_effort = reasoning_effort
        self.brave_api_key = brave_api_key
        self.exec_config = exec_config or ExecToolConfig()
        self.cron_service = cron_service
        self.restrict_to_workspace = restrict_to_workspace

        # context: 构造 LLM 输入上下文
        self.context = ContextBuilder(workspace)
        # sessions: 会话存取与持久化
        self.sessions = session_manager or SessionManager(workspace)
        # tools: 主代理可调用工具注册表
        self.tools = ToolRegistry()
        # subagents: 后台子代理管理器（spawn/cancel）
        self.subagents = SubagentManager(
            provider=provider,
            workspace=workspace,
            bus=bus,
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            reasoning_effort=reasoning_effort,
            brave_api_key=brave_api_key,
            exec_config=self.exec_config,
            restrict_to_workspace=restrict_to_workspace,
        )

        self._running = False
        # MCP 连接状态：惰性连接、失败可重试
        self._mcp_servers = mcp_servers or {}
        self._mcp_stack: AsyncExitStack | None = None
        self._mcp_connected = False
        self._mcp_connecting = False
        # 正在做“记忆归档”的会话，避免重复触发
        self._consolidating: set[str] = set()  # Session keys with consolidation in progress
        # 强引用保存后台归档任务，防止任务被 GC
        self._consolidation_tasks: set[asyncio.Task] = set()  # Strong refs to in-flight tasks
        # 每会话一把锁，保证归档串行执行
        self._consolidation_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        # 当前活跃处理任务：session_key -> tasks
        self._active_tasks: dict[str, list[asyncio.Task]] = {}  # session_key -> tasks
        # 全局处理锁：确保同一时刻只处理一个 message
        self._processing_lock = asyncio.Lock()
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        """注册主代理默认工具集合。"""
        # restrict_to_workspace=True 时限制读写与执行路径
        allowed_dir = self.workspace if self.restrict_to_workspace else None
        for cls in (ReadFileTool, WriteFileTool, EditFileTool, ListDirTool):
            self.tools.register(cls(workspace=self.workspace, allowed_dir=allowed_dir))
        self.tools.register(ExecTool(
            working_dir=str(self.workspace),
            timeout=self.exec_config.timeout,
            restrict_to_workspace=self.restrict_to_workspace,
            path_append=self.exec_config.path_append,
        ))
        self.tools.register(WebSearchTool(api_key=self.brave_api_key))
        self.tools.register(WebFetchTool())
        self.tools.register(MessageTool(send_callback=self.bus.publish_outbound))
        self.tools.register(SpawnTool(manager=self.subagents))
        if self.cron_service:
            self.tools.register(CronTool(self.cron_service))

    async def _connect_mcp(self) -> None:
        """连接配置的 MCP 服务器（惰性一次性连接，失败可重试）。"""
        if self._mcp_connected or self._mcp_connecting or not self._mcp_servers:
            return
        self._mcp_connecting = True
        from nanobot.agent.tools.mcp import connect_mcp_servers
        try:
            self._mcp_stack = AsyncExitStack()
            await self._mcp_stack.__aenter__()
            await connect_mcp_servers(self._mcp_servers, self.tools, self._mcp_stack)
            self._mcp_connected = True
        except Exception as e:
            logger.error("Failed to connect MCP servers (will retry next message): {}", e)
            if self._mcp_stack:
                try:
                    await self._mcp_stack.aclose()
                except Exception:
                    pass
                self._mcp_stack = None
        finally:
            self._mcp_connecting = False

    def _set_tool_context(self, channel: str, chat_id: str, message_id: str | None = None) -> None:
        """给需要路由信息的工具注入上下文（channel/chat_id/message_id）。"""
        for name in ("message", "spawn", "cron"):
            if tool := self.tools.get(name):
                setter = getattr(tool, "set_context", None)
                if callable(setter):
                    setter(channel, chat_id, *([message_id] if name == "message" else []))
                # if hasattr(tool, "set_context"):

    @staticmethod
    def _strip_think(text: str | None) -> str | None:
        """移除模型可能输出的 `<think>...</think>` 思维块。"""
        if not text:
            return None
        return re.sub(r"<think>[\s\S]*?</think>", "", text).strip() or None

    @staticmethod
    def _tool_hint(tool_calls: list) -> str:
        """把工具调用格式化成简短提示（用于前端进度播报）。"""
        def _fmt(tc):
            args = (tc.arguments[0] if isinstance(tc.arguments, list) else tc.arguments) or {}
            val = next(iter(args.values()), None) if isinstance(args, dict) else None
            if not isinstance(val, str):
                return tc.name
            return f'{tc.name}("{val[:40]}…")' if len(val) > 40 else f'{tc.name}("{val}")'
        return ", ".join(_fmt(tc) for tc in tool_calls)

    @staticmethod
    def _stringify_context_content(content: Any) -> str:
        """将任意消息内容转成文本（用于 debug 文件落盘）。"""
        if isinstance(content, str):
            return content
        try:
            return json.dumps(content, ensure_ascii=False, indent=2)
        except Exception:
            return str(content)

    def _context_debug_files(self) -> dict[str, Path]:
        """返回单轮调试文件路径集合。"""
        return {
            "system": self.workspace / "context_system.txt",
            "history": self.workspace / "context_history.json",
            "runtime": self.workspace / "context_runtime.txt",
            "user": self.workspace / "context_user.txt",
            "llm": self.workspace / "context_llm_responses.json",
        }

    def _reset_context_debug_files(self) -> None:
        """每轮开始时清空上下文调试文件。"""
        files = self._context_debug_files()
        for path in files.values():
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("", encoding="utf-8")
            except Exception as e:
                logger.warning("Failed to reset debug file {}: {}", path, e)

    def _append_context_parts(
        self,
        messages: list[dict[str, Any]],
        session_key: str,
        turn_id: str,
        iteration: int,
    ) -> None:
        """将一次迭代的 4 个上下文片段追加写入调试文件。

        4 个片段分别是 system/history/runtime/user。
        """
        if not messages:
            return

        # system_content: system 提示词正文
        system_content = self._stringify_context_content(messages[0].get("content", ""))
        # history: 去掉 system、runtime、current user，仅保留历史消息段
        history = messages[1:-2] if len(messages) >= 3 else []
        runtime_content = self._stringify_context_content(messages[-2].get("content", "")) if len(messages) >= 2 else ""
        user_content = self._stringify_context_content(messages[-1].get("content", "")) if messages else ""
        debug_files = self._context_debug_files()
        separator = (
            f"\n\n========== TURN {turn_id} | SESSION {session_key} | ITERATION {iteration} ==========\n"
        )

        try:
            with open(debug_files["system"], "a", encoding="utf-8") as f:
                f.write(separator + system_content + "\n")
            with open(debug_files["history"], "a", encoding="utf-8") as f:
                f.write(separator + json.dumps(history, ensure_ascii=False, indent=2) + "\n")
            with open(debug_files["runtime"], "a", encoding="utf-8") as f:
                f.write(separator + runtime_content + "\n")
            with open(debug_files["user"], "a", encoding="utf-8") as f:
                f.write(separator + user_content + "\n")
        except Exception as e:
            logger.warning("Failed to write context debug files: {}", e)

    def _append_llm_response(
        self,
        response: Any,
        session_key: str,
        turn_id: str,
        iteration: int,
    ) -> None:
        """把一次 LLM 返回结果写入调试文件。"""
        debug_files = self._context_debug_files()
        separator = (
            f"\n\n========== TURN {turn_id} | SESSION {session_key} | ITERATION {iteration} ==========\n"
        )
        # payload: 结构化记录 finish_reason/content/tool_calls/usage 等关键字段
        payload = {
            "finish_reason": getattr(response, "finish_reason", None),
            "content": getattr(response, "content", None),
            "tool_calls": [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                for tc in getattr(response, "tool_calls", []) or []
            ],
            "reasoning_content": getattr(response, "reasoning_content", None),
            "thinking_blocks": getattr(response, "thinking_blocks", None),
            "usage": getattr(response, "usage", {}),
        }
        try:
            with open(debug_files["llm"], "a", encoding="utf-8") as f:
                f.write(separator + json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        except Exception as e:
            logger.warning("Failed to write LLM response debug file: {}", e)

    async def _run_agent_loop(
        self,
        initial_messages: list[dict],
        on_progress: Callable[..., Awaitable[None]] | None = None,
        session_key: str = "",
        turn_id: str = "",
    ) -> tuple[str | None, list[str], list[dict]]:
        """执行“模型回复 -> 工具调用 -> 再次提问”的迭代主循环。

        返回值：
        - final_content: 最终输出文本（无则为 None）
        - tools_used: 本轮使用过的工具名列表
        - messages: 完整消息轨迹（含工具回执）
        """
        # messages: 当前迭代上下文，随着 assistant/tool 消息持续增长
        messages = initial_messages
        iteration = 0
        final_content = None
        # tools_used: 记录本轮所有工具调用，便于后续存档/分析
        tools_used: list[str] = []

        while iteration < self.max_iterations:
            iteration += 1
            self._append_context_parts(
                messages=messages,
                session_key=session_key or "unknown",
                turn_id=turn_id or "unknown",
                iteration=iteration,
            )

            # 调用模型：携带当前消息 + 全量工具定义
            response = await self.provider.chat(
                messages=messages,
                tools=self.tools.get_definitions(),
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                reasoning_effort=self.reasoning_effort,
            )
            self._append_llm_response(
                response=response,
                session_key=session_key or "unknown",
                turn_id=turn_id or "unknown",
                iteration=iteration,
            )

            if response.has_tool_calls:
                if on_progress:
                    # clean: 去掉 think 块后的可展示文本
                    clean = self._strip_think(response.content)
                    if clean:
                        await on_progress(clean)
                    await on_progress(self._tool_hint(response.tool_calls), tool_hint=True)

                tool_call_dicts = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False)
                        }
                    }
                    for tc in response.tool_calls
                ]
                messages = self.context.add_assistant_message(
                    messages, response.content, tool_call_dicts,
                    reasoning_content=response.reasoning_content,
                    thinking_blocks=response.thinking_blocks,
                )

                for tool_call in response.tool_calls:
                    tools_used.append(tool_call.name)
                    args_str = json.dumps(tool_call.arguments, ensure_ascii=False)
                    logger.info("Tool call: {}({})", tool_call.name, args_str[:200])
                    # 真正执行工具，并把结果作为 role=tool 继续喂回模型
                    result = await self.tools.execute(tool_call.name, tool_call.arguments)
                    messages = self.context.add_tool_result(
                        messages, tool_call.id, tool_call.name, result
                    )
            else:
                clean = self._strip_think(response.content)
                # Don't persist error responses to session history — they can
                # poison the context and cause permanent 400 loops (#1303).
                if response.finish_reason == "error":
                    logger.error("LLM returned error: {}", (clean or "")[:200])
                    final_content = clean or "Sorry, I encountered an error calling the AI model."
                    break
                messages = self.context.add_assistant_message(
                    messages, clean, reasoning_content=response.reasoning_content,
                    thinking_blocks=response.thinking_blocks,
                )
                final_content = clean
                break

        if final_content is None and iteration >= self.max_iterations:
            logger.warning("Max iterations ({}) reached", self.max_iterations)
            final_content = (
                f"I reached the maximum number of tool call iterations ({self.max_iterations}) "
                "without completing the task. You can try breaking the task into smaller steps."
            )

        return final_content, tools_used, messages

    async def run(self) -> None:
        """启动主循环，不断消费入站消息并分发任务。"""
        self._running = True
        await self._connect_mcp()
        logger.info("Agent loop started")

        while self._running:
            try:
                msg = await asyncio.wait_for(self.bus.consume_inbound(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

            # /stop 不走普通流程，直接触发取消
            if msg.content.strip().lower() == "/stop":
                await self._handle_stop(msg)
            else:
                task = asyncio.create_task(self._dispatch(msg))
                self._active_tasks.setdefault(msg.session_key, []).append(task)
                task.add_done_callback(lambda t, k=msg.session_key: self._active_tasks.get(k, []) and self._active_tasks[k].remove(t) if t in self._active_tasks.get(k, []) else None)

    async def _handle_stop(self, msg: InboundMessage) -> None:
        """停止指定会话的所有前台任务与子代理。"""
        tasks = self._active_tasks.pop(msg.session_key, [])
        cancelled = sum(1 for t in tasks if not t.done() and t.cancel())
        for t in tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        sub_cancelled = await self.subagents.cancel_by_session(msg.session_key)
        total = cancelled + sub_cancelled
        content = f"⏹ Stopped {total} task(s)." if total else "No active task to stop."
        await self.bus.publish_outbound(OutboundMessage(
            channel=msg.channel, chat_id=msg.chat_id, content=content,
        ))

    async def _dispatch(self, msg: InboundMessage) -> None:
        """在全局锁下处理一条消息，保证流程串行。"""
        async with self._processing_lock:
            try:
                response = await self._process_message(msg)
                if response is not None:
                    await self.bus.publish_outbound(response)
                elif msg.channel == "cli":
                    await self.bus.publish_outbound(OutboundMessage(
                        channel=msg.channel, chat_id=msg.chat_id,
                        content="", metadata=msg.metadata or {},
                    ))
            except asyncio.CancelledError:
                logger.info("Task cancelled for session {}", msg.session_key)
                raise
            except Exception:
                logger.exception("Error processing message for session {}", msg.session_key)
                await self.bus.publish_outbound(OutboundMessage(
                    channel=msg.channel, chat_id=msg.chat_id,
                    content="Sorry, I encountered an error.",
                ))

    async def close_mcp(self) -> None:
        """关闭 MCP 连接栈。"""
        if self._mcp_stack:
            try:
                await self._mcp_stack.aclose()
            except (RuntimeError, BaseExceptionGroup):
                pass  # MCP SDK cancel scope cleanup is noisy but harmless
            self._mcp_stack = None

    def stop(self) -> None:
        """请求停止主循环（由 run() 下一轮检测退出）。"""
        self._running = False
        logger.info("Agent loop stopping")

    async def _process_message(
        self,
        msg: InboundMessage,
        session_key: str | None = None,
        on_progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> OutboundMessage | None:
        """处理单条入站消息并返回对用户的出站回复。"""
        # System messages: parse origin from chat_id ("channel:chat_id")
        if msg.channel == "system":
            channel, chat_id = (msg.chat_id.split(":", 1) if ":" in msg.chat_id
                                else ("cli", msg.chat_id))
            logger.info("Processing system message from {}", msg.sender_id)
            # key: 会话唯一键，格式 channel:chat_id
            key = f"{channel}:{chat_id}"
            session = self.sessions.get_or_create(key)
            self._set_tool_context(channel, chat_id, msg.metadata.get("message_id"))
            history = session.get_history(max_messages=self.memory_window)
            messages = self.context.build_messages(
                history=history,
                current_message=msg.content, channel=channel, chat_id=chat_id,
            )
            turn_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            self._reset_context_debug_files()
            final_content, _, all_msgs = await self._run_agent_loop(
                messages, session_key=key, turn_id=turn_id
            )
            self._save_turn(session, all_msgs, 1 + len(history))
            self.sessions.save(session)
            return OutboundMessage(channel=channel, chat_id=chat_id,
                                  content=final_content or "Background task completed.")

        preview = msg.content[:80] + "..." if len(msg.content) > 80 else msg.content
        logger.info("Processing message from {}:{}: {}", msg.channel, msg.sender_id, preview)

        key = session_key or msg.session_key
        session = self.sessions.get_or_create(key)

        # Slash commands：会话级命令
        cmd = msg.content.strip().lower()
        if cmd == "/new":
            lock = self._consolidation_locks.setdefault(session.key, asyncio.Lock())
            self._consolidating.add(session.key)
            try:
                async with lock:
                    snapshot = session.messages[session.last_consolidated:]
                    if snapshot:
                        temp = Session(key=session.key)
                        temp.messages = list(snapshot)
                        if not await self._consolidate_memory(temp, archive_all=True):
                            return OutboundMessage(
                                channel=msg.channel, chat_id=msg.chat_id,
                                content="Memory archival failed, session not cleared. Please try again.",
                            )
            except Exception:
                logger.exception("/new archival failed for {}", session.key)
                return OutboundMessage(
                    channel=msg.channel, chat_id=msg.chat_id,
                    content="Memory archival failed, session not cleared. Please try again.",
                )
            finally:
                self._consolidating.discard(session.key)

            session.clear()
            self.sessions.save(session)
            self.sessions.invalidate(session.key)
            return OutboundMessage(channel=msg.channel, chat_id=msg.chat_id,
                                  content="New session started.")
        if cmd == "/help":
            return OutboundMessage(channel=msg.channel, chat_id=msg.chat_id,
                                  content="🐈 nanobot commands:\n/new — Start a new conversation\n/stop — Stop the current task\n/help — Show available commands")

        # unconsolidated: 尚未归档的消息数量
        unconsolidated = len(session.messages) - session.last_consolidated
        if (unconsolidated >= self.memory_window and session.key not in self._consolidating):
            self._consolidating.add(session.key)
            lock = self._consolidation_locks.setdefault(session.key, asyncio.Lock())

            async def _consolidate_and_unlock():
                # 后台归档任务：串行归档并在结束后解除状态标记
                try:
                    async with lock:
                        await self._consolidate_memory(session)
                finally:
                    self._consolidating.discard(session.key)
                    _task = asyncio.current_task()
                    if _task is not None:
                        self._consolidation_tasks.discard(_task)

            _task = asyncio.create_task(_consolidate_and_unlock())
            self._consolidation_tasks.add(_task)

        self._set_tool_context(msg.channel, msg.chat_id, msg.metadata.get("message_id"))
        if message_tool := self.tools.get("message"):
            if isinstance(message_tool, MessageTool):
                message_tool.start_turn()

        history = session.get_history(max_messages=self.memory_window)
        initial_messages = self.context.build_messages(
            history=history,
            current_message=msg.content,
            media=msg.media if msg.media else None,
            channel=msg.channel, chat_id=msg.chat_id,
        )
        turn_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self._reset_context_debug_files()

        async def _bus_progress(content: str, *, tool_hint: bool = False) -> None:
            # 进度消息：通过 metadata 标记，前端可识别为中间态
            meta = dict(msg.metadata or {})
            meta["_progress"] = True
            meta["_tool_hint"] = tool_hint
            await self.bus.publish_outbound(OutboundMessage(
                channel=msg.channel, chat_id=msg.chat_id, content=content, metadata=meta,
            ))

        final_content, _, all_msgs = await self._run_agent_loop(
            initial_messages, on_progress=on_progress or _bus_progress,
            session_key=key, turn_id=turn_id,
        )

        if final_content is None:
            final_content = "I've completed processing but have no response to give."

        self._save_turn(session, all_msgs, 1 + len(history))
        self.sessions.save(session)

        if (mt := self.tools.get("message")) and isinstance(mt, MessageTool) and mt._sent_in_turn:
            return None

        preview = final_content[:120] + "..." if len(final_content) > 120 else final_content
        logger.info("Response to {}:{}: {}", msg.channel, msg.sender_id, preview)
        return OutboundMessage(
            channel=msg.channel, chat_id=msg.chat_id, content=final_content,
            metadata=msg.metadata or {},
        )

    def _save_turn(self, session: Session, messages: list[dict], skip: int) -> None:
        """保存本轮新增消息到会话。

        关键策略：
        - 跳过空 assistant 消息（避免污染上下文）
        - 截断超长 tool 输出（控制历史体积）
        - 过滤 runtime 注入块与 data:image 二进制内容
        """
        from datetime import datetime
        for m in messages[skip:]:
            entry = dict(m)
            role, content = entry.get("role"), entry.get("content")
            if role == "assistant" and not content and not entry.get("tool_calls"):
                continue  # skip empty assistant messages — they poison session context
            if role == "tool" and isinstance(content, str) and len(content) > self._TOOL_RESULT_MAX_CHARS:
                entry["content"] = content[:self._TOOL_RESULT_MAX_CHARS] + "\n... (truncated)"
            elif role == "user":
                if isinstance(content, str) and content.startswith(ContextBuilder._RUNTIME_CONTEXT_TAG):
                    continue
                if isinstance(content, list):
                    entry["content"] = [
                        {"type": "text", "text": "[image]"} if (
                            c.get("type") == "image_url"
                            and c.get("image_url", {}).get("url", "").startswith("data:image/")
                        ) else c for c in content
                    ]
            entry.setdefault("timestamp", datetime.now().isoformat())
            session.messages.append(entry)
        session.updated_at = datetime.now()

    async def _consolidate_memory(self, session, archive_all: bool = False) -> bool:
        """委托 MemoryStore 执行记忆归档，返回是否成功。"""
        return await MemoryStore(self.workspace).consolidate(
            session, self.provider, self.model,
            archive_all=archive_all, memory_window=self.memory_window,
        )

    async def process_direct(
        self,
        content: str,
        session_key: str = "cli:direct",
        channel: str = "cli",
        chat_id: str = "direct",
        on_progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> str:
        """直接处理输入文本（CLI/cron 场景），返回最终文本结果。"""
        await self._connect_mcp()
        msg = InboundMessage(channel=channel, sender_id="user", chat_id=chat_id, content=content)
        response = await self._process_message(msg, session_key=session_key, on_progress=on_progress)
        return response.content if response else ""
