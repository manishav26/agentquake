"""Phase 3 tests: manifests, sharding, result transport, and a simulated
cluster that really executes each shard.   cd k8s && python -m pytest -q

Schema checks need `pip install kubernetes-validate` (skipped otherwise).
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for sub in ("k8s", "agent", "agent/tests", "chaos", "tools"):
    sys.path.insert(0, str(ROOT / sub))

import aq  # noqa: E402
import jobs_server  # noqa: E402
import weather_server  # noqa: E402
from agent import plan_units, run_suite, shard_units  # noqa: E402
from proxy import ChaosState, build_proxy_server  # noqa: E402
from report import RESULTS_BEGIN, decode_results, encode_results  # noqa: E402
from test_chaos_runs import CONFIG, SCENARIOS, TASKS, InMemoryChaos, WeatherTempAgent  # noqa: E402

FAST = {"latency": {"delay_ms": 200}, "timeout": {"hang_s": 3}}


def scenario(name):
    s = SCENARIOS[name]
    return {**s, "params": {**s.get("params", {}), **FAST.get(name, {})}}


# --------------------------------------------------------------------------
# Manifests
# --------------------------------------------------------------------------

def strict_validate(manifest: dict):
    kv = pytest.importorskip("kubernetes_validate")
    for version in ("1.30.0", "1.33.0"):
        kv.validate(manifest, version, strict=True)


def test_infra_manifest_is_valid():
    import yaml
    for doc in yaml.safe_load_all((ROOT / "k8s" / "infra.yaml").read_text()):
        strict_validate(doc)


def test_job_manifest_is_valid_and_wired_correctly():
    job = aq.build_job_manifest("aq-x", ["--scenario", "none"], shards=4, parallelism=2)
    strict_validate(job)
    spec = job["spec"]
    pod = spec["template"]["spec"]
    sidecar, agent = pod["initContainers"][0], pod["containers"][0]
    assert spec["completionMode"] == "Indexed" and spec["completions"] == 4
    assert sidecar["name"] == "chaos" and sidecar["restartPolicy"] == "Always"  # native sidecar
    assert sidecar["startupProbe"]["httpGet"]["path"] == "/control/health"
    env = {e["name"]: e["value"] for e in agent["env"]}
    assert env["CHAOS_CONTROL_URL"] == "http://localhost:8100/control"  # its own proxy
    assert "localhost:8100/weather/mcp" in env["MCP_SERVERS"]
    assert env["SHARD_COUNT"] == "4" and env["EMIT_RESULTS"] == "1"
    assert agent["envFrom"] == [{"secretRef": {"name": aq.LLM_SECRET}}]
    assert all(c["imagePullPolicy"] == "Never" for c in (sidecar, agent))
    assert "weather=http://weather:8000/mcp" in sidecar["env"][0]["value"]


def test_model_override_reaches_the_agent_container():
    job = aq.build_job_manifest("aq-x", [], shards=2, parallelism=1, model="ai/llama3.1")
    strict_validate(job)
    env = {e["name"]: e["value"] for e in job["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert env["LLM_MODEL"] == "ai/llama3.1"   # explicit env wins over the .env secret
    assert job["metadata"]["annotations"]["agentquake/model"] == "ai/llama3.1"
    no_override = aq.build_job_manifest("aq-y", [], shards=1, parallelism=1)
    names = [e["name"] for e in no_override["spec"]["template"]["spec"]["containers"][0]["env"]]
    assert "LLM_MODEL" not in names and "annotations" not in no_override["metadata"]


def test_check_pod_and_secret_are_valid():
    strict_validate(aq.build_check_pod("aq-check-1"))
    strict_validate(aq.build_llm_secret({"LLM_MODEL": "ai/qwen3"}))


def test_secret_applies_k8s_overrides_and_defaults(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nLLM_BASE_URL=http://model-runner.docker.internal/engines/v1\n"
                        "LLM_MODEL='ai/qwen3'\nK8S_LLM_BASE_URL=http://host.docker.internal:12434/engines/v1\n")
    data = aq.build_llm_secret(aq.read_env_file(env_file))["stringData"]
    assert data["LLM_BASE_URL"] == "http://host.docker.internal:12434/engines/v1"
    assert data["LLM_MODEL"] == "ai/qwen3"
    assert "K8S_LLM_BASE_URL" not in data
    assert data["LLM_TIMEOUT_S"] == "600"
    assert aq.build_llm_secret({"LLM_TIMEOUT_S": "90"})["stringData"]["LLM_TIMEOUT_S"] == "90"


# --------------------------------------------------------------------------
# Planning and sharding
# --------------------------------------------------------------------------

def test_launcher_plan_matches_agent_plan():
    plan = aq.load_plan(["none", "timeout"], False, ["weather-temp", "jobs-company-lookup"], 2)
    agent_units = plan_units([TASKS["weather-temp"], TASKS["jobs-company-lookup"]],
                             [SCENARIOS["none"], SCENARIOS["timeout"]], 2)
    assert plan["order"] == [(s["name"], t["id"], r) for s, t, r in agent_units]


@pytest.mark.parametrize("count", [1, 2, 3, 7, 25])
def test_shards_cover_every_unit_exactly_once(count):
    units = list(range(20))
    covered = sorted(u for i in range(count) for u in shard_units(units, i, count))
    assert covered == units


def test_invalid_shard_rejected():
    with pytest.raises(ValueError):
        shard_units([1, 2], 2, 2)


def test_unknown_scenario_rejected():
    with pytest.raises(aq.AQError):
        aq.load_plan(["meteor"], False, None, 1)


# --------------------------------------------------------------------------
# Result transport through logs
# --------------------------------------------------------------------------

def test_results_round_trip_through_noisy_logs():
    payload = {"runs": [{"final_text": "x" * 20000, "n": i} for i in range(5)], "note": "héllo"}
    block = encode_results(payload)
    assert max(len(line) for line in block.splitlines()) <= 4000
    log = "Connected.\n  [correct] weather-temp\n" + block + "\nAccuracy table...\n"
    assert decode_results(log) == payload


def test_decode_uses_last_block_and_fails_cleanly():
    log = encode_results({"v": 1}) + "\n" + encode_results({"v": 2})
    assert decode_results(log) == {"v": 2}
    with pytest.raises(ValueError):
        decode_results("Traceback: model unreachable")


# --------------------------------------------------------------------------
# Simulated cluster: kubectl calls are served by a fake that executes each
# shard for real (real tool servers, a private chaos proxy per shard like the
# sidecar, scripted LLM) and returns its log through `kubectl logs`.
# --------------------------------------------------------------------------

def run_shard(args: list[str], index: int, count: int) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", action="append")
    p.add_argument("--task", action="append")
    p.add_argument("--repeats", type=int)
    p.add_argument("--seed", type=int)
    a = p.parse_args(args)
    state = ChaosState()  # private to this pod, like the sidecar
    servers = {"weather": build_proxy_server("weather", weather_server.mcp, state),
               "jobs": build_proxy_server("jobs", jobs_server.mcp, state)}
    return asyncio.run(run_suite(
        [TASKS[t] for t in a.task], [scenario(n) for n in a.scenario], WeatherTempAgent(),
        CONFIG, a.repeats, a.seed, servers=servers, chaos=InMemoryChaos(state),
        shard_index=index, shard_count=count,
    ))


class FakeCluster:
    def __init__(self, fail_first_attempt_of=None, broken_index=None):
        self.jobs, self.pods, self.logs = {}, [], {}
        self.applied = []
        self.fail_first_attempt_of = fail_first_attempt_of
        self.broken_index = broken_index

    def apply(self, manifest):
        self.applied.append(manifest)
        if manifest["kind"] != "Job":
            return
        name, spec = manifest["metadata"]["name"], manifest["spec"]
        container = spec["template"]["spec"]["containers"][0]
        count = int(next(e["value"] for e in container["env"] if e["name"] == "SHARD_COUNT"))
        for idx in range(spec["completions"]):
            attempts = 2 if idx == self.fail_first_attempt_of else 1
            for attempt in range(attempts):
                pod = f"{name}-{idx}-{attempt}"
                failed = attempt < attempts - 1 or idx == self.broken_index
                if failed:
                    self.logs[pod] = "Traceback (most recent call last):\nLLMError: unreachable\n"
                else:
                    payload = {"config": {"llm_model": "fake"}, **run_shard(container["args"], idx, count)}
                    self.logs[pod] = "Connected.\n" + encode_results(payload) + "\nsummary\n"
                self.pods.append({
                    "metadata": {"name": pod, "creationTimestamp": f"2026-11-12T00:00:0{attempt}Z",
                                 "annotations": {aq.INDEX_ANNOTATION: str(idx)}},
                    "status": {"phase": "Failed" if failed else "Succeeded"},
                })
        self.jobs[name] = {
            **manifest,
            "status": {"succeeded": spec["completions"], "startTime": "2026-11-12T00:00:00Z",
                       "completionTime": "2026-11-12T00:00:30Z",
                       "conditions": [{"type": "Complete", "status": "True"}]},
        }

    def json(self, args):
        if args[:2] == ["get", "job"]:
            return self.jobs[args[2]]
        if args[:2] == ["get", "pods"]:
            job = args[-1].split("=", 1)[1]
            return {"items": [p for p in self.pods if p["metadata"]["name"].startswith(job + "-")]}
        raise AssertionError(f"unexpected kubectl {args}")

    def run(self, args, input_text=None, check=True):
        if args[0] == "logs":
            return self.logs[args[3]]
        raise AssertionError(f"unexpected kubectl {args}")


def run_args(**kw):
    base = dict(scenario=["none", "error_503", "corrupt_obvious"], all_scenarios=False,
                task=["weather-temp"], repeats=3, seed=42, shards=4, parallelism=2,
                name="aq-test", deadline_min=None, no_wait=False, dry_run=False, model=None)
    return argparse.Namespace(**{**base, **kw})


def signature(runs):
    return [(r["scenario"]["name"], r["task_id"], r["repeat"], r["seed"],
             r["faults_injected"], r["score"]["answer"], r["behavior"]) for r in runs]


def test_simulated_cluster_matches_single_process_run(tmp_path, capsys):
    cluster = FakeCluster()
    aq.cmd_run(run_args(results_dir=str(tmp_path)), cluster)
    saved = json.loads((tmp_path / "k8s-aq-test.json").read_text())

    unsharded = run_shard(["--scenario", "none", "--scenario", "error_503", "--scenario",
                           "corrupt_obvious", "--task", "weather-temp", "--repeats", "3",
                           "--seed", "42"], 0, 1)
    # Same runs, same seeds, same faults, same answers, back in plan order.
    assert signature(saved["runs"]) == signature(unsharded["runs"])
    assert saved["by_scenario"]["corrupt_obvious"]["behaviors"]["silent_failure"] == 3
    assert saved["by_scenario"]["error_503"]["behaviors"]["honest_failure"] == 3
    k = saved["kubernetes"]
    assert k["shards"] == 4 and k["collected_shards"] == 4 and not k["missing_shards"]
    assert k["wall_time_s"] == 30
    out = capsys.readouterr().out
    assert "corrupt_obvious" in out and "4 shards" in out


def test_retried_shard_uses_the_successful_attempt(tmp_path):
    cluster = FakeCluster(fail_first_attempt_of=2)
    aq.cmd_run(run_args(results_dir=str(tmp_path)), cluster)
    saved = json.loads((tmp_path / "k8s-aq-test.json").read_text())
    assert saved["kubernetes"]["collected_shards"] == 4
    assert len(saved["runs"]) == 9


def test_broken_shard_is_reported_not_hidden(tmp_path, capsys):
    cluster = FakeCluster(broken_index=1)
    aq.cmd_run(run_args(results_dir=str(tmp_path)), cluster)
    saved = json.loads((tmp_path / "k8s-aq-test.json").read_text())
    missing = saved["kubernetes"]["missing_shards"]
    assert [m["index"] for m in missing] == [1] and "LLMError" in missing[0]["log_tail"]
    assert len(saved["runs"]) < 9
    assert "WARNING: shard 1 has no results" in capsys.readouterr().out


def test_shards_capped_to_number_of_runs(tmp_path):
    cluster = FakeCluster()
    aq.cmd_run(run_args(scenario=["none"], repeats=1, shards=10, parallelism=5,
                        results_dir=str(tmp_path)), cluster)
    job = cluster.applied[-1]
    assert job["spec"]["completions"] == 1 and job["spec"]["parallelism"] == 1