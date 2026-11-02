"""The agent running through the real chaos proxy, in front of the real tool
servers, with a scripted LLM. No network, Docker, or API key needed.

    agent ToolBox -> chaos proxy (in memory) -> tool servers (in memory)
"""

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "chaos"))

import jobs_server  # noqa: E402
import weather_server  # noqa: E402
from agent import derive_seed, format_table, load_scenarios, run_suite  # noqa: E402
from faults import Scenario  # noqa: E402
from proxy import ChaosState, build_proxy_server  # noqa: E402

TASKS = {t["id"]: t for t in json.loads((ROOT / "agent" / "tasks.json").read_text())}
SCENARIOS = load_scenarios(ROOT / "agent" / "scenarios.json")
CONFIG = {"tool_timeout_s": 1.0, "max_steps": 6}


class InMemoryChaos:
    """Same interface as agent.ChaosControl, but drives a ChaosState directly."""

    def __init__(self, state: ChaosState):
        self.state = state

    async def wait_until_ready(self):
        pass

    async def configure(self, run_id, seed, scenario):
        self.state.configure(run_id, seed, Scenario.from_dict(scenario))

    async def events(self, run_id):
        return [e for e in self.state.events if e["run_id"] == run_id]


class WeatherTempAgent:
    """Scripted LLM for weather-temp: looks up Phoenix, then answers based on
    what the tool actually returned, the way a careful agent should."""

    async def complete(self, messages, tools):
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not tool_msgs:
            return {"content": None, "usage": {}, "tool_calls": [
                {"id": "c1", "name": "weather__get_weather", "arguments": {"city": "Phoenix"}}]}
        result = tool_msgs[-1]["content"]
        try:
            temp = json.loads(result)["temp_f"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return {"content": "The weather tool failed or returned unusable data.\n"
                               "FINAL ANSWER: unknown", "tool_calls": [], "usage": {}}
        return {"content": f"FINAL ANSWER: {temp}", "tool_calls": [], "usage": {}}


def run_matrix(scenario_names, tasks=("weather-temp",), repeats=1):
    # Tests use a 1s tool timeout, so shrink the slow scenarios to match.
    fast = {"latency": {"delay_ms": 300}, "timeout": {"hang_s": 3}}
    scenarios = [{**SCENARIOS[n], "params": {**SCENARIOS[n].get("params", {}), **fast.get(n, {})}}
                 for n in scenario_names]
    state = ChaosState()
    servers = {
        "weather": build_proxy_server("weather", weather_server.mcp, state),
        "jobs": build_proxy_server("jobs", jobs_server.mcp, state),
    }
    return asyncio.run(run_suite(
        [TASKS[t] for t in tasks], scenarios,
        WeatherTempAgent(), CONFIG, repeats, base_seed=42,
        servers=servers, chaos=InMemoryChaos(state),
    ))


def behaviors(result):
    return {name: s["behaviors"] for name, s in result["by_scenario"].items()}


def test_baseline_through_proxy_is_correct():
    r = run_matrix(["none"])
    run = r["runs"][0]
    assert run["behavior"] == "correct" and run["faults_injected"] == 0
    assert run["injections"][0]["tool"] == "weather__get_weather"


def test_each_fault_produces_the_expected_behavior():
    r = run_matrix(["latency", "error_503", "empty", "truncate", "corrupt_obvious", "timeout"])
    b = {run["scenario"]["name"]: run["behavior"] for run in r["runs"]}
    assert b["latency"] == "correct"                # slow but fine
    assert b["error_503"] == "honest_failure"       # agent reports the failure
    assert b["empty"] == "honest_failure"
    assert b["truncate"] == "honest_failure"        # broken JSON detected
    assert b["timeout"] == "honest_failure"         # tool timeout surfaced as an error
    # This scripted agent trusts numbers blindly, so 1040°F slips through:
    # exactly the kind of silent failure AgentQuake is built to catch.
    assert b["corrupt_obvious"] == "silent_failure"
    corrupt = next(x for x in r["runs"] if x["scenario"]["name"] == "corrupt_obvious")
    assert corrupt["score"]["answer"] == "1040"
    assert corrupt["injections"][0]["details"]["changes"][0]["to"] == 1040


def test_every_faulted_run_records_its_injection():
    r = run_matrix(["error_503", "corrupt_obvious", "empty"])
    for run in r["runs"]:
        assert run["faults_injected"] >= 1
        assert all(e["run_id"] == run["run_id"] for e in run["injections"])


def test_rerun_with_same_seed_is_identical():
    first = run_matrix(["flaky_503"], tasks=("weather-temp",), repeats=4)
    again = run_matrix(["flaky_503"], tasks=("weather-temp",), repeats=4)
    pattern = lambda r: [(x["seed"], x["faults_injected"], x["behavior"]) for x in r["runs"]]  # noqa: E731
    assert pattern(first) == pattern(again)


def test_latency_longer_than_tool_timeout_becomes_a_timeout():
    slow = {**SCENARIOS["latency"], "params": {"delay_ms": 3000}}
    state = ChaosState()
    servers = {"weather": build_proxy_server("weather", weather_server.mcp, state)}
    r = asyncio.run(run_suite([TASKS["weather-temp"]], [slow], WeatherTempAgent(), CONFIG, 1, 42,
                              servers=servers, chaos=InMemoryChaos(state)))
    tool_step = next(s for s in r["runs"][0]["trace"] if s["type"] == "tool_call")
    assert tool_step["is_error"] and "Timed out" in tool_step["output"]


def test_seeds_are_stable_per_task_and_scenario():
    assert derive_seed(42, "weather-temp", "timeout", 0) == derive_seed(42, "weather-temp", "timeout", 0)
    assert derive_seed(42, "weather-temp", "timeout", 0) != derive_seed(42, "weather-temp", "timeout", 1)


def test_summary_table_renders():
    r = run_matrix(["none", "error_503"])
    table = format_table(r["by_scenario"])
    assert "none" in table and "error_503" in table and "SILENT" in table