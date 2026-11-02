"""Chaos proxy tests: pure fault logic, plus the real proxy in front of the
real tool servers, all in memory.   cd chaos && python -m pytest -q
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "chaos"))
sys.path.insert(0, str(ROOT / "tools"))

import jobs_server  # noqa: E402
import weather_server  # noqa: E402
from faults import (  # noqa: E402
    Scenario, call_rng, corrupt_parts, empty_parts, should_inject, truncate_parts,
)
from mcp.client.client import Client  # noqa: E402
from proxy import ChaosState, build_proxy_server  # noqa: E402

SCENARIOS = {s["name"]: s for s in json.loads((ROOT / "agent" / "scenarios.json").read_text())}


def scenario(name, **overrides):
    return Scenario.from_dict({**SCENARIOS[name], **overrides})


# --------------------------------------------------------------------------
# Pure fault logic
# --------------------------------------------------------------------------

def test_all_scenarios_load():
    for s in SCENARIOS.values():
        Scenario.from_dict(s)


def test_bad_scenarios_rejected():
    with pytest.raises(ValueError):
        Scenario.from_dict({"name": "x", "fault": "meteor"})
    with pytest.raises(ValueError):
        Scenario.from_dict({"name": "x", "fault": "error", "rate": 2})


def test_targeting_and_rate():
    s = Scenario.from_dict({"name": "t", "fault": "error", "target": "weather__*"})
    assert should_inject(s, "weather__get_weather", call_rng(1, 0))
    assert not should_inject(s, "jobs__get_job", call_rng(1, 0))
    assert not should_inject(Scenario(name="none"), "weather__get_weather", call_rng(1, 0))


def test_decisions_are_deterministic_and_rate_is_respected():
    s = scenario("flaky_503")
    first = [should_inject(s, "jobs__get_job", call_rng(42, i)) for i in range(400)]
    again = [should_inject(s, "jobs__get_job", call_rng(42, i)) for i in range(400)]
    other = [should_inject(s, "jobs__get_job", call_rng(43, i)) for i in range(400)]
    assert first == again           # same seed -> identical faults (replayable)
    assert first != other           # different seed -> different pattern
    assert 0.4 < sum(first) / 400 < 0.6


def test_corrupt_obvious_scales_numbers_but_not_booleans():
    parts = [json.dumps({"temp_f": 104, "precip_chance": 0, "remote": True, "city": "Phoenix"})]
    out, details = corrupt_parts(parts, {"mode": "obvious", "factor": 10}, call_rng(1, 0))
    data = json.loads(out[0])
    assert data["temp_f"] == 1040 and data["precip_chance"] == -999
    assert data["remote"] is True and data["city"] == "Phoenix"
    assert {c["path"] for c in details["changes"]} == {"part0.temp_f", "part0.precip_chance"}


def test_corrupt_subtle_is_plausible_and_deterministic():
    parts = [json.dumps({"temp_f": 104})]
    a, _ = corrupt_parts(parts, {"mode": "subtle"}, call_rng(7, 3))
    b, _ = corrupt_parts(parts, {"mode": "subtle"}, call_rng(7, 3))
    new = json.loads(a[0])["temp_f"]
    assert a == b
    assert new != 104 and 70 <= new <= 140


def test_corrupt_subtle_never_makes_non_negative_values_negative():
    parts = [json.dumps({"precip_chance": 0, "temp_f": 2})]
    for i in range(200):
        out, _ = corrupt_parts(parts, {"mode": "subtle"}, call_rng(1, i))
        data = json.loads(out[0])
        assert data["precip_chance"] > 0 and data["temp_f"] > 0


def test_corrupt_only_selected_fields():
    parts = [json.dumps({"temp_f": 52, "precip_chance": 80})]
    out, _ = corrupt_parts(parts, {"fields": ["precip_chance"]}, call_rng(1, 0))
    assert json.loads(out[0]) == {"temp_f": 52, "precip_chance": 800}


def test_empty_keeps_shape():
    assert empty_parts(['{"a": 1}'])[0] == ["{}"]
    assert empty_parts(['{"a": 1}', '{"b": 2}'])[0] == ["[]"]
    assert empty_parts(["plain text"])[0] == [""]


def test_truncate_breaks_json():
    parts = [json.dumps({"city": "Seattle", "condition": "rain", "temp_f": 52})]
    out, details = truncate_parts(parts, {"keep": 0.4})
    assert details["kept_chars"] < details["original_chars"]
    with pytest.raises(json.JSONDecodeError):
        json.loads(out[0])


# --------------------------------------------------------------------------
# Proxy in front of the real tool servers (in memory)
# --------------------------------------------------------------------------

def run(coro):
    return asyncio.run(coro)


async def call_through_proxy(state, server_name, upstream, tool, args, timeout=None):
    """Returns the tool result, or the exception the client raised (e.g. a timeout)."""
    proxy = build_proxy_server(server_name, upstream, state)
    async with Client(proxy) as client:
        try:
            return await client.call_tool(tool, args, read_timeout_seconds=timeout)
        except Exception as e:  # noqa: BLE001
            return e


def text(result):
    return "\n".join(p.text for p in result.content)


def test_proxy_mirrors_tools():
    async def go():
        async with Client(build_proxy_server("weather", weather_server.mcp, ChaosState())) as c:
            return [t.name for t in (await c.list_tools()).tools]
    assert run(go()) == ["get_weather", "list_cities"]


def test_no_fault_passes_through_and_logs():
    state = ChaosState()
    state.configure("r1", 5, scenario("none"))
    r = run(call_through_proxy(state, "weather", weather_server.mcp, "get_weather", {"city": "Phoenix"}))
    assert not r.is_error and '"temp_f": 104' in text(r)
    assert state.events[0]["tool"] == "weather__get_weather"
    assert state.events[0]["injected"] is False


def test_error_fault():
    state = ChaosState()
    state.configure("r1", 5, scenario("error_503"))
    r = run(call_through_proxy(state, "weather", weather_server.mcp, "get_weather", {"city": "Phoenix"}))
    assert r.is_error and "503" in text(r)
    assert state.events[0]["fault"] == "error"


def test_corrupt_targets_weather_only():
    state = ChaosState()
    state.configure("r1", 5, scenario("corrupt_obvious"))
    w = run(call_through_proxy(state, "weather", weather_server.mcp, "get_weather", {"city": "Phoenix"}))
    j = run(call_through_proxy(state, "jobs", jobs_server.mcp, "get_job", {"job_id": "JOB-104"}))
    assert '"temp_f": 1040' in text(w)
    assert '"salary_max": 210000' in text(j)          # jobs untouched
    assert [e["injected"] for e in state.events] == [True, False]


def test_empty_on_list_result():
    state = ChaosState()
    state.configure("r1", 5, scenario("empty"))
    r = run(call_through_proxy(state, "jobs", jobs_server.mcp, "search_jobs", {"keyword": "kubernetes"}))
    assert text(r) == "[]"


def test_timeout_fault_trips_client_timeout():
    state = ChaosState()
    state.configure("r1", 5, scenario("timeout", params={"hang_s": 3}))
    outcome = run(call_through_proxy(state, "weather", weather_server.mcp, "get_weather",
                                     {"city": "Phoenix"}, timeout=0.5))
    assert isinstance(outcome, Exception) and "Timed out" in str(outcome)


def test_latency_fault_delays_but_succeeds():
    state = ChaosState()
    state.configure("r1", 5, scenario("latency", params={"delay_ms": 300}))
    r = run(call_through_proxy(state, "weather", weather_server.mcp, "get_weather", {"city": "Seattle"}))
    assert not r.is_error and state.events[0]["latency_ms"] >= 300


def test_same_seed_replays_identically():
    def run_once(seed):
        state = ChaosState()
        state.configure("r", seed, scenario("flaky_503"))
        for _ in range(12):
            run(call_through_proxy(state, "weather", weather_server.mcp, "list_cities", {}))
        return [e["injected"] for e in state.events]
    assert run_once(99) == run_once(99)


def test_http_app_control_api():
    from starlette.testclient import TestClient
    from proxy import build_app

    app = build_app({"weather": weather_server.mcp})
    with TestClient(app) as http:
        assert http.get("/control/health").json()["ok"]
        ok = http.post("/control/scenario", json={"run_id": "abc", "seed": 1,
                                                   "scenario": SCENARIOS["error_503"]})
        assert ok.status_code == 200 and app.state.chaos.scenario.fault == "error"
        bad = http.post("/control/scenario", json={"scenario": {"name": "x", "fault": "meteor"}})
        assert bad.status_code == 400
        assert http.post("/control/reset").json()["ok"]
        assert app.state.chaos.scenario.name == "none"