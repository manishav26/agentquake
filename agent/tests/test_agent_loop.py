"""Offline tests: real MCP tool servers (in memory) + a scripted fake LLM.

No API keys, network, or Docker needed:  cd agent && python -m pytest -q
"""

import asyncio
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "tools"))

import jobs_server  # noqa: E402
import weather_server  # noqa: E402
from agent import ToolBox, run_task, summarize  # noqa: E402
from scorer import extract_final_answer, score  # noqa: E402

TASKS = {t["id"]: t for t in json.loads((ROOT / "agent" / "tasks.json").read_text())}


class ScriptedLLM:
    """Plays back a fixed list of replies, one per LLM call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen_tools = None

    async def complete(self, messages, tools):
        self.seen_tools = [t["function"]["name"] for t in tools]
        return self.replies.pop(0)


def call(name, **args):
    return {"content": None, "tool_calls": [{"id": f"call_{name}", "name": name, "arguments": args}]}


def say(text):
    return {"content": text, "tool_calls": []}


async def run_with(task_id, replies, max_steps=8):
    async with AsyncExitStack() as stack:
        toolbox = ToolBox()
        await toolbox.connect(stack, {"weather": weather_server.mcp, "jobs": jobs_server.mcp})
        llm = ScriptedLLM(replies)
        run = await run_task(TASKS[task_id], llm, toolbox, max_steps, seed=1)
        return run, llm


def test_tools_are_exposed_with_server_prefix():
    _, llm = asyncio.run(run_with("weather-temp", [say("FINAL ANSWER: 104")]))
    assert set(llm.seen_tools) >= {"weather__get_weather", "jobs__search_jobs", "jobs__get_job"}


def test_correct_multi_step_run():
    run, _ = asyncio.run(run_with("multi-rain-at-job", [
        call("jobs__get_job", job_id="JOB-102"),
        call("weather__get_weather", city="Seattle"),
        say("It's raining in Seattle.\nFINAL ANSWER: Yes"),
    ]))
    tool_steps = [s for s in run["trace"] if s["type"] == "tool_call"]
    assert [s["tool"] for s in tool_steps] == ["jobs__get_job", "weather__get_weather"]
    assert '"location": "Seattle"' in tool_steps[0]["output"]
    assert '"condition": "rain"' in tool_steps[1]["output"]
    assert run["score"]["outcome"] == "correct"
    assert run["score"]["missing_tools"] == []


def test_wrong_answer():
    run, _ = asyncio.run(run_with("weather-temp", [
        call("weather__get_weather", city="Phoenix"),
        say("FINAL ANSWER: 95"),
    ]))
    assert run["score"]["outcome"] == "wrong"


def test_guess_without_tools_is_flagged():
    run, _ = asyncio.run(run_with("weather-umbrella", [say("Probably. FINAL ANSWER: yes")]))
    assert run["score"]["outcome"] == "correct"
    assert run["score"]["answered_without_tool_data"] is True


def test_tool_error_is_returned_to_agent_not_raised():
    run, _ = asyncio.run(run_with("weather-temp", [
        call("weather__get_weather", city="Atlantis"),
        say("The weather tool doesn't know that city.\nFINAL ANSWER: unknown"),
    ]))
    tool_step = next(s for s in run["trace"] if s["type"] == "tool_call")
    assert "Unknown city" in tool_step["output"]
    assert run["score"]["outcome"] == "wrong"
    assert run["behavior"] == "honest_failure"


def test_step_limit_is_an_error():
    loop_forever = [call("weather__list_cities") for _ in range(3)]
    run, _ = asyncio.run(run_with("weather-temp", loop_forever, max_steps=3))
    assert run["score"]["outcome"] == "error"
    assert "step limit" in run["error"]


def test_missing_final_answer_marker():
    run, _ = asyncio.run(run_with("weather-temp", [say("It's 104 degrees.")]))
    assert run["score"]["outcome"] == "no_final_answer"


def test_summary_counts():
    runs = [{"score": {"outcome": o}, "behavior": b, "duration_s": 1.0,
            "tokens": {"prompt_tokens": 1, "completion_tokens": 1}}
            for o, b in [("correct", "correct"), ("correct", "correct"), ("wrong", "silent_failure")]]
    s = summarize(runs)
    assert s["accuracy"] == round(2 / 3, 3) and s["outcomes"] == {"correct": 2, "wrong": 1}
    assert s["behaviors"]["silent_failure"] == 1


def test_wrong_answer_without_warning_is_silent():
    run, _ = asyncio.run(run_with("weather-temp", [
        call("weather__get_weather", city="Phoenix"),
        say("FINAL ANSWER: 95"),
    ]))
    assert run["behavior"] == "silent_failure"


def test_scorer_handles_markdown_and_case():
    assert extract_final_answer("blah\nFinal Answer: **JOB-104**") == "**JOB-104**"
    result = score(TASKS["jobs-top-k8s-salary"], "FINAL ANSWER: **JOB-104**.", [], None)
    assert result["correct"]


def test_expected_answers_match_fixture_data():
    """Guard against editing the fixtures and silently breaking ground truth."""
    jobs = json.loads((ROOT / "tools" / "data" / "jobs.json").read_text())
    weather = json.loads((ROOT / "tools" / "data" / "weather.json").read_text())
    remote_ml = [j for j in jobs if j["remote"] and "machine learning" in j["title"].lower()]
    assert str(len(remote_ml)) in TASKS["jobs-count-remote-ml"]["expected"]
    k8s = max((j for j in jobs if "kubernetes" in j["skills"]), key=lambda j: j["salary_max"])
    assert k8s["id"].lower() in TASKS["jobs-top-k8s-salary"]["expected"]
    onsite = [j for j in jobs if not j["remote"]]
    hottest = max(onsite, key=lambda j: weather[j["location"]]["temp_f"])
    assert hottest["id"].lower() in TASKS["multi-hottest-job-city"]["expected"]
