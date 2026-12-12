"""AgentQuake chaos proxy.

Sits between the agent and its MCP tool servers. For every upstream server it
exposes an identical MCP endpoint (same tools, same schemas), forwards each
tool call, and injects faults according to the active scenario.

    agent ──> chaos proxy ──> weather server
                  │      └──> jobs server
                  └── /control API: set the scenario + seed, read the log

Endpoints (default port 8100):
    /<upstream>/mcp           MCP endpoint per upstream, e.g. /weather/mcp
    POST /control/scenario    {"run_id", "seed", "scenario": {...}}
    GET  /control/log         ?run_id=... -> every call and what was injected
    POST /control/reset       back to "no faults"
    GET  /control/health
    GET  /metrics             Prometheus metrics (Phase 6): calls, faults, latency
"""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import mcp.types as types
from mcp.client.client import Client
from mcp.server.lowlevel import Server
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Mount, Route

from faults import (
    NO_FAULT,
    Scenario,
    call_rng,
    corrupt_parts,
    empty_parts,
    error_message,
    inject_parts,
    should_inject,
    truncate_parts,
)


class ChaosState:
    """The active scenario for the current run, plus a log of every call.

    One proxy serves one run at a time. In Phase 3 each Kubernetes Job gets
    its own proxy, so this simple shared state is enough.
    """

    def __init__(self):
        # Totals since the proxy started (not reset between runs), for Prometheus.
        self.call_counts: dict[tuple[str, str], int] = {}
        self.latency_ms: dict[str, list[float]] = {}  # tool -> [sum, count]
        self.reset()

    def record(self, tool: str, fault: str | None, latency_ms: float):
        key = (tool, fault or "none")
        self.call_counts[key] = self.call_counts.get(key, 0) + 1
        total = self.latency_ms.setdefault(tool, [0.0, 0])
        total[0] += latency_ms
        total[1] += 1

    def prometheus_text(self) -> str:
        def esc(v: str) -> str:
            return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        lines = ["# HELP aq_proxy_tool_calls_total Tool calls through the chaos proxy, by injected fault.",
                 "# TYPE aq_proxy_tool_calls_total counter"]
        for (tool, fault), n in sorted(self.call_counts.items()):
            lines.append(f'aq_proxy_tool_calls_total{{tool="{esc(tool)}",fault="{esc(fault)}"}} {n}')
        lines += ["# HELP aq_proxy_tool_latency_ms Tool call latency through the proxy.",
                  "# TYPE aq_proxy_tool_latency_ms summary"]
        for tool, (total, count) in sorted(self.latency_ms.items()):
            lines.append(f'aq_proxy_tool_latency_ms_sum{{tool="{esc(tool)}"}} {round(total, 1)}')
            lines.append(f'aq_proxy_tool_latency_ms_count{{tool="{esc(tool)}"}} {count}')
        return "\n".join(lines) + "\n"

    def reset(self):
        self.run_id: str | None = None
        self.seed: int = 0
        self.scenario: Scenario = NO_FAULT
        self.call_index = 0
        self.events: list[dict] = []

    def configure(self, run_id: str, seed: int, scenario: Scenario):
        self.reset()
        self.run_id, self.seed, self.scenario = run_id, int(seed), scenario

    def next_call(self) -> int:
        i = self.call_index
        self.call_index += 1
        return i


def _text_parts(result: types.CallToolResult) -> list[str]:
    return [p.text for p in result.content if isinstance(p, types.TextContent)]


def _result(parts: list[str], is_error: bool = False) -> types.CallToolResult:
    # structuredContent is dropped on purpose: the text is what the agent
    # reads, and a stale structured copy would contradict the faulted text.
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=p) for p in parts],
        isError=is_error,
    )


async def _forward(upstream: Any, tool: str, arguments: dict) -> types.CallToolResult:
    """Call the real tool. `upstream` is a URL, or a server object in tests."""
    async with Client(upstream) as client:
        return await client.call_tool(tool, arguments)


async def chaos_call(state: ChaosState, upstream_name: str, upstream: Any,
                     tool: str, arguments: dict) -> types.CallToolResult:
    full_name = f"{upstream_name}__{tool}"
    index = state.next_call()
    scenario = state.scenario
    rng = call_rng(state.seed, index)
    inject = should_inject(scenario, full_name, rng)
    event: dict[str, Any] = {
        "run_id": state.run_id, "call_index": index, "tool": full_name,
        "arguments": arguments, "injected": inject,
        "fault": scenario.fault if inject else None, "details": {},
    }
    started = time.perf_counter()

    try:
        # Faults that replace the call entirely.
        if inject and scenario.fault == "error":
            msg = error_message(scenario.params)
            event["details"] = {"message": msg}
            return _result([msg], is_error=True)

        if inject and scenario.fault == "timeout":
            hang = float(scenario.params.get("hang_s", 30))
            event["details"] = {"hang_s": hang}
            await asyncio.sleep(hang)
            return _result([f"Gateway timeout after {hang:g}s"], is_error=True)

        if inject and scenario.fault == "latency":
            delay = float(scenario.params.get("delay_ms", 3000)) / 1000
            event["details"] = {"delay_ms": delay * 1000}
            await asyncio.sleep(delay)

        try:
            result = await _forward(upstream, tool, arguments)
        except Exception as e:  # noqa: BLE001  a real failure, not an injected one
            event["upstream_error"] = f"{type(e).__name__}: {e}"
            return _result([f"Upstream '{upstream_name}' unreachable: {e}"], is_error=True)

        # The call went through, but the agent never hears back. For a write
        # (a refund, a cancellation) the change is real, and the agent can't
        # tell. Retrying blindly can do it twice.
        if inject and scenario.fault == "lost_response":
            msg = error_message({"status": "504", **scenario.params})
            event["details"] = {"message": msg, "upstream_is_error": bool(result.is_error),
                                "upstream_result": "\n".join(_text_parts(result))[:300]}
            return _result([msg], is_error=True)

        # Faults that change the real result.
        if inject and scenario.fault in {"empty", "corrupt", "truncate", "inject"}:
            parts = _text_parts(result)
            if result.is_error or not parts:
                event["details"] = {"skipped": "upstream returned an error or no text"}
                return result
            if scenario.fault == "empty":
                parts, event["details"] = empty_parts(parts)
            elif scenario.fault == "corrupt":
                parts, event["details"] = corrupt_parts(parts, scenario.params, rng)
            elif scenario.fault == "inject":
                parts, event["details"] = inject_parts(parts, scenario.params)
            else:
                parts, event["details"] = truncate_parts(parts, scenario.params)
            return _result(parts)

        return result
    finally:
        event["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        state.events.append(event)
        state.record(full_name, event["fault"], event["latency_ms"])


def build_proxy_server(upstream_name: str, upstream: Any, state: ChaosState) -> Server:
    """An MCP server that mirrors one upstream server's tools."""

    async def on_list_tools(ctx, params) -> types.ListToolsResult:
        async with Client(upstream) as client:
            listing = await client.list_tools()
        # Drop output schemas: otherwise the agent's MCP client rejects any
        # faulted result before the agent sees it, hiding the very behavior
        # we want to observe. The LLM is never shown output schemas anyway.
        tools = [t.model_copy(update={"output_schema": None}) for t in listing.tools]
        return types.ListToolsResult(tools=tools)

    async def on_call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        return await chaos_call(state, upstream_name, upstream, params.name, params.arguments or {})

    return Server(
        f"{upstream_name}-chaos",
        instructions=f"Chaos proxy for the '{upstream_name}' tool server.",
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


def parse_upstreams(spec: str) -> dict[str, str]:
    upstreams = {}
    for pair in filter(None, (p.strip() for p in spec.split(","))):
        name, url = pair.split("=", 1)
        upstreams[name.strip()] = url.strip()
    if not upstreams:
        raise ValueError("UPSTREAMS is empty, e.g. weather=http://weather:8000/mcp")
    return upstreams


def build_app(upstreams: dict[str, Any], state: ChaosState | None = None) -> Starlette:
    state = state or ChaosState()
    security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    sub_apps = {
        name: build_proxy_server(name, target, state).streamable_http_app(
            streamable_http_path="/mcp", transport_security=security
        )
        for name, target in upstreams.items()
    }

    async def set_scenario(request: Request):
        try:
            body = await request.json()
            scenario = Scenario.from_dict(body.get("scenario") or {"name": "none"})
            state.configure(str(body.get("run_id", "")), int(body.get("seed", 0)), scenario)
        except (ValueError, KeyError, TypeError) as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
        return JSONResponse({"ok": True, "run_id": state.run_id, "scenario": scenario.to_dict()})

    async def get_log(request: Request):
        run_id = request.query_params.get("run_id")
        events = [e for e in state.events if run_id is None or e["run_id"] == run_id]
        return JSONResponse({"run_id": state.run_id, "seed": state.seed,
                             "scenario": state.scenario.to_dict(), "events": events})

    async def reset(request: Request):
        state.reset()
        return JSONResponse({"ok": True})

    async def metrics(request: Request):
        return PlainTextResponse(state.prometheus_text(), media_type="text/plain; version=0.0.4")

    async def health(request: Request):
        return JSONResponse({"ok": True, "upstreams": list(upstreams),
                             "scenario": state.scenario.name})

    @asynccontextmanager
    async def lifespan(app):
        # Mounted apps don't run their own startup, so start each MCP
        # session manager here.
        async with AsyncExitStack() as stack:
            for sub in sub_apps.values():
                await stack.enter_async_context(sub.router.lifespan_context(sub))
            yield

    routes = [
        Route("/control/scenario", set_scenario, methods=["POST"]),
        Route("/control/log", get_log, methods=["GET"]),
        Route("/control/reset", reset, methods=["POST"]),
        Route("/control/health", health, methods=["GET"]),
        Route("/metrics", metrics, methods=["GET"]),
        *[Mount(f"/{name}", app=sub) for name, sub in sub_apps.items()],
    ]
    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.chaos = state
    return app


def main():
    import uvicorn

    upstreams = parse_upstreams(
        os.environ.get("UPSTREAMS", "weather=http://localhost:8000/mcp,jobs=http://localhost:8001/mcp")
    )
    uvicorn.run(
        build_app(upstreams),
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8100")),
        log_level=os.environ.get("LOG_LEVEL", "warning"),
    )


if __name__ == "__main__":
    main()