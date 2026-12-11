"""AgentQuake: a tool-using agent plus a fault-injection experiment runner.

The agent connects to MCP tool servers (through the chaos proxy, when one is
configured), gets a task, and loops: ask the LLM -> run the tool calls it
requests -> feed results back -> repeat, until it gives a final answer or
hits the step limit.

Before each run, the runner tells the chaos proxy which fault scenario to
apply and which seed to use. After the run it collects the proxy's log of
exactly what was injected, so every failure can be explained and replayed.

Usage:
    python agent.py                                  # baseline only (no faults)
    python agent.py --scenario timeout               # one fault scenario
    python agent.py --scenario none --scenario error_503
    python agent.py --all-scenarios --repeats 3      # the full matrix
    python agent.py --list-scenarios
    python agent.py --task weather-temp --scenario corrupt_obvious

Sharding (used by Kubernetes Indexed Jobs): every (scenario, task, repeat)
unit is numbered, and shard i of n runs units i, i+n, i+2n, ... Seeds depend
only on the unit, so results are identical however the work is split.
    python agent.py --all-scenarios --shard-index 0 --shard-count 4
"""

import argparse
import asyncio
import json
import os
import random
import time
import urllib.error
import urllib.request
import uuid
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from pathlib import Path

import openai
from mcp.client.client import Client

from report import (  # noqa: F401  (re-exported for existing callers)
    BEHAVIORS, TABLE_LEGEND, build_report, encode_results, format_table, summarize,
    summarize_by_scenario,
)
from scorer import behavior, score

HERE = Path(__file__).parent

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
        # Any server with a standard /chat/completions API works: Docker Model
        # Runner, vLLM, Ollama, OpenRouter, OpenAI, etc.
        "llm_base_url": os.environ.get(
            "LLM_BASE_URL", "http://model-runner.docker.internal/engines/v1"
        ),
        "llm_api_key": os.environ.get("LLM_API_KEY", "not-needed-for-local"),
        "llm_model": os.environ.get("LLM_MODEL", "ai/qwen3"),
        "temperature": float(os.environ.get("LLM_TEMPERATURE", "0")),
        "max_retries": int(os.environ.get("LLM_MAX_RETRIES", "0")),
        # Per-request limit. Raise it when many shards share one local model,
        # since requests queue up behind each other.
        "llm_timeout_s": float(os.environ.get("LLM_TIMEOUT_S", "120")),
        # name=url pairs; tool names get prefixed with the server name
        "mcp_servers": os.environ.get(
            "MCP_SERVERS",
            "weather=http://localhost:8000/mcp,jobs=http://localhost:8001/mcp",
        ),
        # Empty = no chaos proxy, so only the baseline can run.
        "chaos_control_url": os.environ.get("CHAOS_CONTROL_URL", "").rstrip("/"),
        # How long the agent waits for a single tool call before giving up.
        "tool_timeout_s": float(os.environ.get("TOOL_TIMEOUT_S", "10")),
        "max_steps": int(os.environ.get("MAX_STEPS", "8")),
        "results_dir": os.environ.get("RESULTS_DIR", "results"),
    }


def parse_servers(spec: str) -> dict[str, str]:
    servers = {}
    for pair in filter(None, (p.strip() for p in spec.split(","))):
        name, url = pair.split("=", 1)
        servers[name.strip()] = url.strip()
    return servers


def load_scenarios(path: Path) -> dict[str, dict]:
    scenarios = json.loads(path.read_text(encoding="utf-8"))
    return {s["name"]: s for s in scenarios}


def derive_seed(base_seed: int, task_id: str, scenario: str, repeat: int) -> int:
    """Each (task, scenario, repeat) gets its own stable seed, so a run can be
    replayed on its own even if you change which other tasks you run."""
    return random.Random(f"{base_seed}:{task_id}:{scenario}:{repeat}").randrange(2**31)


# --------------------------------------------------------------------------
# LLM wrapper. Returns a plain dict so tests can swap in a fake LLM.
# --------------------------------------------------------------------------

class LLMError(RuntimeError):
    pass


class ChatCompletionsLLM:
    """Client for the standard /chat/completions API via the `openai` package.
    Despite the name, it isn't tied to OpenAI: it works with Docker Model
    Runner, vLLM, Ollama, OpenRouter, OpenAI, and any compatible server."""

    def __init__(self, base_url: str, api_key: str, model: str, temperature: float,
                 timeout_s: float = 120, max_retries: int = 0):
        # max_retries defaults to 0 on purpose: hidden automatic retries would
        # mask the failures AgentQuake is trying to observe. Raise it with
        # LLM_MAX_RETRIES if you only want a reliable baseline.
        self.client = openai.AsyncOpenAI(base_url=base_url, api_key=api_key,
                                         timeout=timeout_s, max_retries=max_retries)
        self.base_url = base_url
        self.model = model
        self.temperature = temperature

    async def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        try:
            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools or openai.omit,
                temperature=self.temperature,
            )
        except openai.APIStatusError as e:
            raise LLMError(f"LLM returned HTTP {e.status_code}: {str(e.message)[:500]}") from None
        except openai.APIConnectionError as e:
            raise LLMError(f"Could not reach LLM at {self.base_url}: {e}") from None

        if not resp.choices:
            raise LLMError("LLM response had no choices")
        msg = resp.choices[0].message

        calls = []
        for tc in msg.tool_calls or []:
            raw_args = tc.function.arguments or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"_unparseable_arguments": raw_args}
            calls.append({"id": tc.id, "name": tc.function.name, "arguments": args})

        usage = resp.usage
        return {
            "content": msg.content,
            "tool_calls": calls,
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            },
        }


# --------------------------------------------------------------------------
# MCP tools
# --------------------------------------------------------------------------

class ToolBox:
    """Connects to MCP servers and exposes their tools to the LLM."""

    def __init__(self, tool_timeout_s: float | None = None):
        self.routes: dict[str, tuple[Client, str]] = {}
        self.schemas: list[dict] = []
        self.tool_timeout_s = tool_timeout_s

    async def connect(self, stack: AsyncExitStack, servers: dict, retries: int = 20):
        for server_name, target in servers.items():
            client = await self._connect_with_retry(stack, target, retries)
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
    async def _connect_with_retry(stack: AsyncExitStack, target, retries: int) -> Client:
        # Containers start in parallel, so the servers may not be ready yet.
        last_error = None
        for _ in range(retries):
            try:
                return await stack.enter_async_context(Client(target))
            except Exception as e:  # noqa: BLE001
                last_error = e
                await asyncio.sleep(1)
        raise RuntimeError(f"Could not connect to MCP server at {target}: {last_error}")

    async def call(self, public_name: str, arguments: dict) -> tuple[str, bool]:
        """Run a tool. Returns (text result, is_error). Failures, including
        timeouts, come back as text so the agent can react to them."""
        if public_name not in self.routes:
            return f"Error: unknown tool '{public_name}'", True
        client, tool_name = self.routes[public_name]
        try:
            result = await client.call_tool(tool_name, arguments,
                                            read_timeout_seconds=self.tool_timeout_s)
        except Exception as e:  # noqa: BLE001
            return f"Error calling {public_name}: {e}", True
        text = "\n".join(getattr(part, "text", "") for part in result.content)
        return text, bool(result.is_error)


# --------------------------------------------------------------------------
# Chaos proxy control
# --------------------------------------------------------------------------

class ChaosControl:
    """Talks to the chaos proxy's /control API."""

    def __init__(self, base_url: str, timeout_s: float = 10):
        self.base_url = base_url
        self.timeout_s = timeout_s

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base_url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Chaos proxy {path} -> HTTP {e.code}: {e.read().decode()[:300]}") from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"Could not reach chaos proxy at {self.base_url}: {e.reason}") from None

    async def configure(self, run_id: str, seed: int, scenario: dict):
        await asyncio.to_thread(self._request, "POST", "/scenario",
                                {"run_id": run_id, "seed": seed, "scenario": scenario})

    async def events(self, run_id: str) -> list[dict]:
        log = await asyncio.to_thread(self._request, "GET", f"/log?run_id={run_id}")
        return log.get("events", [])

    async def wait_until_ready(self, attempts: int = 30):
        for _ in range(attempts):
            try:
                await asyncio.to_thread(self._request, "GET", "/health")
                return
            except RuntimeError:
                await asyncio.sleep(1)
        raise RuntimeError(f"Chaos proxy at {self.base_url} never became healthy")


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

    run_score = score(task, final_text, trace, error)
    return {
        "task_id": task["id"],
        "seed": seed,
        "final_text": final_text,
        "error": error,
        "duration_s": round(time.perf_counter() - started, 2),
        "tokens": tokens,
        "trace": trace,
        "score": run_score,
        "behavior": behavior(run_score),
    }


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------

def plan_units(tasks: list[dict], scenarios: list[dict], repeats: int) -> list[tuple]:
    """Every (scenario, task, repeat) combination, in a fixed order."""
    return [(scenario, task, rep) for scenario in scenarios for task in tasks
            for rep in range(repeats)]


def shard_units(units: list, shard_index: int, shard_count: int) -> list:
    """Shard i of n gets units i, i+n, i+2n, ... (round-robin), which spreads
    slow scenarios like `timeout` across shards instead of piling them up."""
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError(f"invalid shard {shard_index} of {shard_count}")
    return units[shard_index::shard_count]


async def run_suite(tasks: list[dict], scenarios: list[dict], llm, config: dict,
                    repeats: int, base_seed: int, servers: dict | None = None,
                    chaos: ChaosControl | None = None,
                    shard_index: int = 0, shard_count: int = 1) -> dict:
    units = plan_units(tasks, scenarios, repeats)
    mine = shard_units(units, shard_index, shard_count)
    runs = []
    async with AsyncExitStack() as stack:
        if chaos:
            await chaos.wait_until_ready()
        toolbox = ToolBox(config["tool_timeout_s"])
        await toolbox.connect(stack, servers or parse_servers(config["mcp_servers"]))
        print(f"Connected. Tools: {', '.join(toolbox.routes)}")
        if shard_count > 1:
            print(f"Shard {shard_index + 1} of {shard_count}: {len(mine)} of {len(units)} runs")

        current = None
        for scenario, task, rep in mine:
            if scenario["name"] != current:
                current = scenario["name"]
                print(f"\n== {current}: {scenario.get('description', '')}")
            seed = derive_seed(base_seed, task["id"], scenario["name"], rep)
            run_id = uuid.uuid4().hex[:12]
            if chaos:
                await chaos.configure(run_id, seed, scenario)
            run = await run_task(task, llm, toolbox, config["max_steps"], seed)
            injections = await chaos.events(run_id) if chaos else []
            run.update({
                "run_id": run_id,
                "repeat": rep,
                "scenario": scenario,
                "injections": injections,
                "faults_injected": sum(1 for e in injections if e["injected"]),
            })
            runs.append(run)
            s = run["score"]
            print(f"  [{run['behavior']:>14}] {task['id']} (rep {rep}, "
                  f"{run['faults_injected']} faults) answer={s['answer']!r}"
                  + (f" error={run['error']}" if run["error"] else ""), flush=True)

    return {
        "runs": runs,
        "shard": {"index": shard_index, "count": shard_count,
                  "runs": len(mine), "total_runs": len(units)},
        **build_report(runs),
    }


def main():
    parser = argparse.ArgumentParser(description="Run AgentQuake fault-injection experiments.")
    parser.add_argument("--tasks", default=str(HERE / "tasks.json"))
    parser.add_argument("--scenarios-file", default=str(HERE / "scenarios.json"))
    parser.add_argument("--task", action="append", help="only run these task IDs")
    parser.add_argument("--scenario", action="append", help="fault scenarios to run (default: none)")
    parser.add_argument("--all-scenarios", action="store_true", help="run every scenario")
    parser.add_argument("--list-scenarios", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "42")))
    parser.add_argument("--model", help="override LLM_MODEL, e.g. ai/llama3.1")
    # Kubernetes Indexed Jobs set JOB_COMPLETION_INDEX on each pod automatically.
    parser.add_argument("--shard-index", type=int,
                        default=int(os.environ.get("JOB_COMPLETION_INDEX", "0")))
    parser.add_argument("--shard-count", type=int,
                        default=int(os.environ.get("SHARD_COUNT", "1")))
    parser.add_argument("--emit-results", action="store_true",
                        default=os.environ.get("EMIT_RESULTS", "") == "1",
                        help="also print results to stdout as an encoded block "
                             "(how the Kubernetes launcher collects them)")
    args = parser.parse_args()

    config = env_config()
    if args.model:
        config["llm_model"] = args.model
    available = load_scenarios(Path(args.scenarios_file))

    if args.list_scenarios:
        for s in available.values():
            print(f"  {s['name']:<16} {s.get('description', '')}")
        return

    names = list(available) if args.all_scenarios else (args.scenario or ["none"])
    unknown = [n for n in names if n not in available]
    if unknown:
        raise SystemExit(f"Unknown scenario(s): {unknown}. Use --list-scenarios.")
    scenarios = [available[n] for n in names]
    if not config["chaos_control_url"] and any(s.get("fault", "none") != "none" for s in scenarios):
        raise SystemExit("Fault scenarios need the chaos proxy: set CHAOS_CONTROL_URL "
                         "(Docker Compose does this for you).")

    tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    if args.task:
        tasks = [t for t in tasks if t["id"] in set(args.task)]
        if not tasks:
            raise SystemExit(f"No tasks match {args.task}")

    llm = ChatCompletionsLLM(config["llm_base_url"], config["llm_api_key"],
                             config["llm_model"], config["temperature"],
                             timeout_s=config["llm_timeout_s"],
                             max_retries=config["max_retries"])
    chaos = ChaosControl(config["chaos_control_url"]) if config["chaos_control_url"] else None
    total = len(tasks) * len(scenarios) * args.repeats
    print(f"Model: {config['llm_model']} at {config['llm_base_url']}")
    print(f"Plan: {len(tasks)} tasks x {len(scenarios)} scenarios x {args.repeats} repeats = {total} runs")

    result = asyncio.run(run_suite(tasks, scenarios, llm, config, args.repeats, args.seed,
                                   chaos=chaos, shard_index=args.shard_index,
                                   shard_count=args.shard_count))

    safe_config = {k: v for k, v in config.items() if k != "llm_api_key"}
    payload = {"config": safe_config, "base_seed": args.seed, **result}

    out_dir = Path(config["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    model_slug = "".join(c if c.isalnum() or c in ".-" else "-"
                         for c in config["llm_model"].split("/")[-1])
    suffix = f"-shard{args.shard_index}" if args.shard_count > 1 else ""
    out_path = out_dir / f"run-{stamp}-{model_slug}{suffix}.json"
    if out_path.exists():  # two runs in the same second
        out_path = out_path.with_name(out_path.stem + f"-{uuid.uuid4().hex[:4]}.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.emit_results:
        print(encode_results(payload), flush=True)

    print("\n" + format_table(result["by_scenario"]))
    print("\n" + TABLE_LEGEND)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()