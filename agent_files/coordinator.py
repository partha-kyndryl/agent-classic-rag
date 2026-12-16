"""Thin harness: starts the 3 custodian MCP servers as stdio subprocesses, exposes their
tools to the model namespaced <custodian>__<tool> plus list_custodians(), ledgers every
tool call, and does no reasoning of its own.

Each client's __aenter__/__aexit__ must run in the same asyncio Task (anyio's stdio
transport ties its cancel scope to the task that opened it), so all 3 clients are opened
and held by one long-lived "lifetime" task on a background-thread event loop; synchronous
calls are handed to that loop with run_coroutine_threadsafe and block for the result.
"""
import asyncio
import json
import sys
import threading
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from common.config import ROOT

ENTRYPOINTS = {
    "knowledge_base": "agent_files.mcp.knowledge_base",
    "reports": "agent_files.mcp.reports",
    "incidents": "agent_files.mcp.incidents",
}

LIST_CUSTODIANS_SPEC = {
    "toolSpec": {
        "name": "list_custodians",
        "description": "List the names of the available knowledge custodians.",
        "inputSchema": {"json": {"type": "object", "properties": {}}},
    }
}


class Coordinator:
    def __init__(self, cfg: dict, work_corpus: Path, ledger, system: str = "holyfield",
                 compact: bool = False, catalog: bool = False):
        self.cfg = cfg
        self.ledger = ledger
        self.system = system
        self._compact = compact
        self._catalog = catalog
        self._folders = cfg["custodians"]  # folder -> custodian name
        self._work_corpus = Path(work_corpus)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._clients = {}
        self._ready = threading.Event()
        self._error = None
        self._stop_event = None
        self._lifetime_future = None

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def start(self):
        async def lifetime():
            self._stop_event = asyncio.Event()
            try:
                async with AsyncExitStack() as stack:
                    for folder, custodian in self._folders.items():
                        args = ["-m", ENTRYPOINTS[custodian], str(self._work_corpus / folder)]
                        if self._compact:
                            args.append("--compact")
                        if self._catalog:
                            args += ["--catalog", str(ROOT / self.cfg["guides"]["out"] /
                                                        custodian / "catalog.jsonl")]
                        params = StdioServerParameters(
                            command=sys.executable, args=args, cwd=str(ROOT),
                        )
                        self._clients[custodian] = await stack.enter_async_context(Client(params))
                    self._ready.set()
                    await self._stop_event.wait()
            except Exception as e:
                self._error = e
                self._ready.set()
                raise

        self._lifetime_future = asyncio.run_coroutine_threadsafe(lifetime(), self._loop)
        self._ready.wait()
        if self._error:
            raise self._error

    def stop(self):
        self._loop.call_soon_threadsafe(self._stop_event.set)
        self._lifetime_future.result()
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        self._loop.close()
        self._clients.clear()

    def list_custodians(self) -> list:
        return sorted(self._clients)

    def tool_specs(self) -> list:
        specs = [LIST_CUSTODIANS_SPEC]
        for custodian, client in self._clients.items():
            result = self._run(client.list_tools())
            for t in result.tools:
                name = f"{custodian}__{t.name}"
                specs.append({
                    "toolSpec": {
                        "name": name,
                        "description": t.description or name,
                        "inputSchema": {"json": t.input_schema},
                    }
                })
        return specs

    def call_tool(self, name: str, arguments: dict) -> str:
        if name == "list_custodians":
            with self.ledger.op(self.system, "query", "list_custodians", component="coordinator",
                                 trigger="per_question"):
                pass
            return json.dumps(self.list_custodians())

        custodian, _, tool = name.partition("__")
        client = self._clients[custodian]
        with self.ledger.op(self.system, "query", tool, component=f"mcp:{custodian}",
                             trigger="per_question"):
            result = self._run(client.call_tool(tool, arguments or {}))
        return "\n".join(getattr(c, "text", "") for c in result.content)
