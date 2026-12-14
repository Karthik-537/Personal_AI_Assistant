"""Entry point: interactive chat with the multi-agent Orchestrator.

Usage:
    python -m backend.orchestration_main
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import Settings
from backend.orchestration import Orchestrator
from backend.utils.logger import setup_logging


async def main() -> None:
    setup_logging()
    settings = Settings.from_env()
    orchestrator = Orchestrator(settings)
    print("Multi-Agent Orchestrator ready. Type a request, or 'quit' to exit.\n")
    try:
        while True:
            try:
                message = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not message:
                continue
            if message.lower() in {"quit", "exit"}:
                break
            try:
                answer = await orchestrator.chat(message)
            except Exception as exc:
                raise exc
                print(f"Orchestrator error: {exc}\n")
                continue
            print(f"Agent: {answer}\n")
    finally:
        await orchestrator.close()


if __name__ == "__main__":
    asyncio.run(main())
