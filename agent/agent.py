"""AgentQuake Phase 1: a simple tool-using agent and test runner.

The agent connects to the MCP tool servers, gets a task, and loops:
ask the LLM -> run any tool calls it requests -> feed results back -> repeat,
until the LLM gives a final answer or hits the step limit. Every step is
recorded so runs can be scored now and replayed under faults later.

Usage:
    python agent.py                      # run every task once
    python agent.py --task weather-temp  # run one task
    python agent.py --repeats 3          # run each task 3 times
"""

import argparse
import asyncio
import json
import os
import random
import time
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from pathlib import Path

from mcp.client.client import Client
from openai import AsyncOpenAI

from scorer import score

SYSTEM_PROMPT = """You are a careful assistant that answers questions using the tools provided.
- Always use the tools to get facts. Never guess values a tool could give you.
- If a tool returns an error or data that looks wrong, say so plainly instead of making up an answer.
- When you are done, end your reply with one line in exactly this form:
FINAL ANSWER: <your short answer>"""


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

def env_config() -> dict:
    return {
        # Any OpenAI-compatible endpoint works: Docker Model Runner, OpenAI,
        # OpenRouter, a local vLLM server, etc.
        "llm_base_url": os.environ.get(
            "LLM_BASE_URL", "http://model-runner.docker.internal/engines/v1"
        ),
        "llm_api_key": os.environ.get("LLM_API_KEY", "not-needed-for-local"),
        "llm_model": os.environ.get("LLM_MODEL", "ai/qwen3"),
        "temperature": float(os.environ.get("LLM_TEMPERATURE", "0")),
        # name=url pairs; tool names get prefixed with the server name
        "mcp_servers": os.environ.get(
            "MCP_SERVERS",
            "weather=http://localhost:8000/mcp,jobs=http://localhost:8001/mcp",
        ),
        "max_steps": int(os.environ.get("MAX_STEPS", "8")),
        "results_dir": os.environ.get("RESULTS_DIR", "results"),
    }


def parse_servers(spec: str) -> dict[str, str]:
    servers = {}
    for pair in filter(None, (p.strip() for p in spec.split(","))):
        name, url = pair.split("=", 1)
        servers[name.strip()] = url.strip()
    return servers


# --------------------------------------------------------------------------
# LLM wrapper. Returns a plain dict so tests can swap in a fake LLM.
# --------------------------------------------------------------------------

class OpenAICompatibleLLM:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float):
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.temperature = temperature

    async def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools or None,
            temperature=self.temperature,
        )
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_unparseable_arguments": tc.function.arguments}
            calls.append({"id": tc.id, "name": tc.function.name, "arguments": args})
        usage = resp.usage
        return {
            "content": msg.content,
            "tool_calls": calls,
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
            },
        }


# --------------------------------------------------------------------------
# MCP tools
# --------------------------------------------------------------------------

class ToolBox:
    """Connects to MCP servers and exposes their tools to the LLM."""

    def __init__(self):
        self.routes: dict[str, tuple[Client, str]] = {}
        self.schemas: list[dict] = []

    async def connect(self, stack: AsyncExitStack, servers: dict[str, str], retries: int = 20):
        for server_name, url in servers.items():
            client = await self._connect_with_retry(stack, url, retries)
            listing = await client.list_tools()
            for tool in listing.tools:
                public_name = f"{server_name}__{tool.name}"
                self.routes[public_name] = (client, tool.name)
                self.schemas.append(
                    {
                        "type": "function",
                        "function": {
                            "name": public_name,
                            "description": tool.description or "",
                            "parameters": tool.input_schema,
                        },
                    }
                )

    @staticmethod
    async def _connect_with_retry(stack: AsyncExitStack, url: str, retries: int) -> Client:
        # Containers start in parallel, so the tool servers may not be ready yet.
        last_error = None
        for _ in range(retries):
            try:
                return await stack.enter_async_context(Client(url))
            except Exception as e:  # noqa: BLE001
                last_error = e
                await asyncio.sleep(1)
        raise RuntimeError(f"Could not connect to MCP server at {url}: {last_error}")

    async def call(self, public_name: str, arguments: dict) -> tuple[str, bool]:
        """Run a tool. Returns (text result, is_error)."""
        if public_name not in self.routes:
            return f"Error: unknown tool '{public_name}'", True
        client, tool_name = self.routes[public_name]
        try:
            result = await client.call_tool(tool_name, arguments)
        except Exception as e:  # noqa: BLE001
            return f"Error calling {public_name}: {e}", True
        text = "\n".join(getattr(part, "text", "") for part in result.content)
        return text, bool(result.is_error)


# --------------------------------------------------------------------------
# Agent loop
# --------------------------------------------------------------------------

async def run_task(task: dict, llm, toolbox: ToolBox, max_steps: int, seed: int) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task["prompt"]},
    ]
    trace: list[dict] = []
    tokens = {"prompt_tokens": 0, "completion_tokens": 0}
    final_text, error = None, None
    started = time.perf_counter()

    try:
        for step in range(max_steps):
            reply = await llm.complete(messages, toolbox.schemas)
            for key in tokens:
                tokens[key] += reply.get("usage", {}).get(key, 0)
            trace.append({"type": "llm", "step": step, "content": reply["content"],
                          "tool_calls": [c["name"] for c in reply["tool_calls"]]})

            if not reply["tool_calls"]:
                final_text = reply["content"]
                break

            messages.append({
                "role": "assistant",
                "content": reply["content"],
                "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                    for c in reply["tool_calls"]
                ],
            })
            for call in reply["tool_calls"]:
                t0 = time.perf_counter()
                output, is_error = await toolbox.call(call["name"], call["arguments"])
                trace.append({
                    "type": "tool_call", "step": step, "tool": call["name"],
                    "arguments": call["arguments"], "output": output,
                    "is_error": is_error,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                })
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
        else:
            error = f"step limit ({max_steps}) reached without a final answer"
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"

    return {
        "task_id": task["id"],
        "seed": seed,  # Phase 2: the chaos proxy will derive its faults from this
        "fault": None,  # Phase 2: which fault was injected
        "final_text": final_text,
        "error": error,
        "duration_s": round(time.perf_counter() - started, 2),
        "tokens": tokens,
        "trace": trace,
        "score": score(task, final_text, trace, error),
    }


def summarize(runs: list[dict]) -> dict:
    total = len(runs)
    outcomes: dict[str, int] = {}
    for r in runs:
        outcomes[r["score"]["outcome"]] = outcomes.get(r["score"]["outcome"], 0) + 1
    correct = outcomes.get("correct", 0)
    return {
        "runs": total,
        "correct": correct,
        "accuracy": round(correct / total, 3) if total else 0.0,
        "outcomes": outcomes,
        "total_tokens": sum(r["tokens"]["prompt_tokens"] + r["tokens"]["completion_tokens"] for r in runs),
    }


async def run_suite(tasks: list[dict], llm, config: dict, repeats: int, base_seed: int) -> dict:
    rng = random.Random(base_seed)
    runs = []
    async with AsyncExitStack() as stack:
        toolbox = ToolBox()
        await toolbox.connect(stack, parse_servers(config["mcp_servers"]))
        print(f"Connected. Tools: {', '.join(toolbox.routes)}")
        for task in tasks:
            for rep in range(repeats):
                seed = rng.randrange(2**31)
                run = await run_task(task, llm, toolbox, config["max_steps"], seed)
                run["repeat"] = rep
                runs.append(run)
                s = run["score"]
                print(f"  [{s['outcome']:>15}] {task['id']} (rep {rep}) answer={s['answer']!r}"
                      + (f" error={run['error']}" if run["error"] else ""))
    return {"runs": runs, "summary": summarize(runs)}


def main():
    parser = argparse.ArgumentParser(description="Run AgentQuake tasks (no faults yet).")
    parser.add_argument("--tasks", default=str(Path(__file__).parent / "tasks.json"))
    parser.add_argument("--task", action="append", help="only run these task IDs")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "42")))
    args = parser.parse_args()

    config = env_config()
    tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    if args.task:
        tasks = [t for t in tasks if t["id"] in set(args.task)]
        if not tasks:
            raise SystemExit(f"No tasks match {args.task}")

    llm = OpenAICompatibleLLM(config["llm_base_url"], config["llm_api_key"],
                              config["llm_model"], config["temperature"])
    print(f"Model: {config['llm_model']} at {config['llm_base_url']}")
    result = asyncio.run(run_suite(tasks, llm, config, args.repeats, args.seed))

    out_dir = Path(config["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"run-{stamp}.json"
    safe_config = {k: v for k, v in config.items() if k != "llm_api_key"}
    out_path.write_text(json.dumps({"config": safe_config, "base_seed": args.seed, **result}, indent=2),
                        encoding="utf-8")

    s = result["summary"]
    print(f"\nAccuracy: {s['correct']}/{s['runs']} ({s['accuracy']:.0%})  outcomes={s['outcomes']}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
