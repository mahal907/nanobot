import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.patch_stdout import patch_stdout
from rich.console import Console
from rich.markdown import Markdown

from nanobot import __logo__
from nanobot.bus import MessageBus, OutboundMessage
from nanobot.channels.telegram import TelegramChannel
from nanobot.config import load_config

app = typer.Typer(name="wwwdo", help=f"{__logo__} 个人助理", no_args_is_help=True)

console = Console()

history_file = Path.home() / ".nanobot" / "history" / "cli_history"
history_file.parent.mkdir(parents=True, exist_ok=True)
session = PromptSession(
    history=FileHistory(str(history_file)),
    enable_open_in_editor=False,
    multiline=False,  # Enter submits (single line mode)
)


PROMPT_HTML = HTML(
    "<b><ansicyan>╭─</ansicyan></b>"
    "<style fg='ansimagenta' italic='true'> nanobot-test </style>"
    "<b><ansicyan>─╮</ansicyan></b>\n"
    "<b><ansiyellow>│</ansiyellow></b> "
    "<u><style fg='ansibrightgreen'>请输入命令</style></u> "
    "<style fg='ansibrightblack'>(支持历史/粘贴)</style> "
    "<b><ansiyellow>│</ansiyellow></b>\n"
    "<b><ansicyan>╰─</ansicyan></b>"
    "<style fg='ansired' bold='true'>❯</style> "
)


async def worker():
    for i in range(100):
        await asyncio.sleep(1)
        print(f"[bold magenta]正在处理中...[/bold magenta] {i}")


async def _read_input() -> str:
    try:
        with patch_stdout():
            return await session.prompt_async(PROMPT_HTML)
    except EOFError as exc:
        raise KeyboardInterrupt from exc


@app.command()
def main():
    async def _run() -> None:
        worker_task = asyncio.create_task(worker())
        try:
            while True:
                user_input = (await _read_input()).strip()
                if not user_input:
                    continue
                if user_input.lower() in {"exit", "quit", ":q"}:
                    break
                console.print(f"[dim]收到输入:[/dim] {user_input}")
        finally:
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)

    console.print("[cyan]hello from do[/cyan]")
    md = Markdown("""
- **2026-02-12** 🧠 Redesigned memory system — Less code, more reliable. Join the [discussion](https://github.com/HKUDS/nanobot/discussions/566) about it!
- **2026-02-11** ✨ Enhanced CLI experience and added MiniMax support!
""")
    console.print(md)
    with console.status("[bold magenta]正在处理中...[/bold magenta]", spinner="dots"):
        console.print("[green]处理完成[/green]")

    asyncio.run(_run())


@app.command()
def telegram(
    prefix: str = typer.Option("[echo] ", "--prefix", "-p", help="前缀"),
):
    config = load_config()
    tg = config.channels.telegram
    if not tg.token:
        console.print("[red]请先配置 Telegram token[/red]")
        raise typer.Exit(1)

    # 创建bus总线
    bus = MessageBus()
    channel = TelegramChannel(config=tg, bus=bus)

    async def echo():
        """处理Telegram消息"""

        async def read_telegram_message():
            while True:
                # 默认telegram消息会放到bus总线入口队列,只需要从这里取即可
                msg = await bus.consume_inbound()
                if not msg or msg.channel != "telegram":
                    # 空消息跳过
                    continue

                # 创建回复消息, 实际的逻辑部分
                content = msg.content if msg.content else "[empty]"

                # 丢到总线里 不要管怎么发送
                await bus.publish_outbound(
                    OutboundMessage(
                        channel="telegram",
                        chat_id=msg.chat_id,
                        content=f"{prefix} {content}",
                        metadata={"message_id": msg.metadata.get("message_id")},
                    )
                )

        async def send_telegram_message():
            """发送到telegram"""
            while True:
                msg = await bus.consume_outbound()
                if msg.channel != "telegram":
                    continue
                await channel.send(msg)

        # 启动telegram changel
        channel_task = asyncio.create_task(channel.start())
        read_task = asyncio.create_task(read_telegram_message())
        send_task = asyncio.create_task(send_telegram_message())

        try:
            console.print("[bold magenta]Telegram 通道已启动[/bold magenta]")
            await channel_task
        finally:
            read_task.cancel()
            send_task.cancel()
            await channel.stop()
            # 等待上述取消的2个协程完全退出
            await asyncio.gather(read_task, send_task, return_exceptions=True)

    try:
        asyncio.run(echo())
    except KeyboardInterrupt:
        console.print("[bold magenta]已退出[/bold magenta]")


@app.command()
def kafka(
    topic: str = typer.Option("nanobot.test", "--topic", "-t", help="Kafka topic"),
):
    try:
        from kafka import KafkaProducer
        from kafka.errors import KafkaError
    except ImportError as exc:
        console.print("[red]缺少 kafka-python-ng 依赖，请先安装[/red]")
        raise typer.Exit(1) from exc

    bootstrap_servers = ["192.168.40.250:9092"]
    schema = {
        "type": "struct",
        "name": topic,
        "namespace": "nanobot.cli",
        "fields": [
            {"field": "event_id", "type": "string", "optional": False},
            {"field": "event_type", "type": "string", "optional": True},
            {"field": "content", "type": "string", "optional": True},
            {"field": "created_at", "type": "string", "optional": False},
        ],
        "optional": False,  # 声明这整个外层 Struct 本身不能为空
    }
    payload = {
        "event_id": str(uuid4()),
        "event_type": "mock.message 2",
        "content": "hello from nanobot kafka command",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    message = {
        "schema": schema,
        "payload": payload,
    }

    if not topic:
        topic = "pg_test_topic"
    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda value: json.dumps(value, ensure_ascii=False).encode("utf-8"),
    )

    try:
        future = producer.send(topic, value=message)
        metadata = future.get(timeout=10)
        producer.flush(timeout=10)
    except KafkaError as exc:
        console.print(f"[red]Kafka 消息发送失败: {exc}[/red]")
        raise typer.Exit(1) from exc
    finally:
        producer.close()

    console.print("[green]Kafka 消息发送成功[/green]")
    console.print(f"topic={metadata.topic} partition={metadata.partition} offset={metadata.offset}")
    # console.print_json(data=message)
