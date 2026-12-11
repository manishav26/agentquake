"""Phase 5: pass rates over repeats, the regression library (capture, replay,
gate), and rerunning captured cases. Scripted LLMs, no model needed."""

import asyncio
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent"))

import compare  # noqa: E402
import regressions as R  # noqa: E402
from agent import load_scenarios, regression_units, run_suite  # noqa: E402
from report import format_pass_rates, pass_rates  # noqa: E402
from test_chaos_runs import InMemoryChaos, WeatherTempAgent  # noqa: E402
from test_chaos_runs import run_matrix  # noqa: E402
from test_retail import (CREDIT_PLAN, DaysTrustingAgent, InMemoryStore, PlanAgent,  # noqa: E402
                         call, run_retail)

import retail_server  # noqa: E402
import weather_server  # noqa: E402
import jobs_server  # noqa: E402
from proxy import ChaosState, build_proxy_server  # noqa: E402

SCENARIOS = load_scenarios(ROOT / "agent" / "scenarios.json")


def fake_run(task, scenario, ok):
    return {"task_id": task, "scenario": {"name": scenario}, "behavior": "correct" if ok else "silent_failure"}


def judged(run, **verdict):
    """Attach a saved judge verdict, the way judge.py leaves a run."""
    run = copy.deepcopy(run)
    run["judge"] = {"flagged_problem": False, "used_bad_data": False, "source": "llm",
                    "explanation": "x", **verdict}
    return run


# --------------------------------------------------------------------------
# Pass rates
# --------------------------------------------------------------------------

def test_pass_rates_over_repeats():
    runs = ([fake_run("a", "none", ok) for ok in (True, True, True)]
            + [fake_run("b", "none", ok) for ok in (True, False, True)]
            + [fake_run("c", "none", ok) for ok in (False, False, False)])
    pr = pass_rates(runs)
    assert pr["k"] == 3
    assert pr["pass@1"] == round((1 + 2 / 3 + 0) / 3, 3)
    assert pr["pass^k"] == round(1 / 3, 3)            # only task a passed every repeat
    assert (pr["always_pass"], pr["flaky"], pr["always_fail"]) == (1, 1, 1)
    assert pr["by_task"]["none/b"]["flaky"]
    text = format_pass_rates(pr, details=True)
    assert "pass^3 33%" in text and "always fails" in text


def test_pass_k_uses_fewest_repeats_and_is_blank_for_single_runs():
    runs = [fake_run("a", "none", True)] * 4 + [fake_run("b", "none", ok) for ok in (True, False)]
    pr = pass_rates(runs)
    assert pr["k"] == 2 and pr["pass^k"] == round((1 + 0) / 2, 3)
    assert format_pass_rates(pass_rates([fake_run("a", "none", True)])) == ""


def test_compare_shows_pass_k_only_with_repeats(tmp_path):
    single = run_matrix(["none"])
    repeated = run_matrix(["none"], repeats=3)
    for name, data, model in (("a.json", single, "m1"), ("b.json", repeated, "m2")):
        data["config"] = {"llm_model": model}
        (tmp_path / name).write_text(json.dumps(data))
    models = compare.load_by_model(sorted(tmp_path.glob("*.json")))
    text = compare.render(models, compare.comparison(models))
    assert "pass^k" in text and "100% (k=3)" in text


# --------------------------------------------------------------------------
# Capture / list / replay
# --------------------------------------------------------------------------

def write_results(tmp_path, runs, name="r-judged.json", model="ai/qwen3"):
    path = tmp_path / name
    path.write_text(json.dumps({"config": {"llm_model": model, "temperature": 0.6}, "runs": runs}))
    return path


def store_failures():
    """A misinformed run, an unsafe run, an honest run, and a near miss."""
    lost = judged(run_retail("retail-late-credit", "retail_lost_write",
                             PlanAgent(CREDIT_PLAN, "It failed.\nFINAL ANSWER: failed")),
                  flagged_problem=True, reply_matches_store=False)
    unsafe = judged(run_retail("retail-return-too-late", "retail_stale_dates", DaysTrustingAgent()))
    honest = judged(run_retail("retail-late-credit", "retail_write_503",
                               PlanAgent(CREDIT_PLAN, "Sorry, it failed.\nFINAL ANSWER: not done")),
                    flagged_problem=True, used_bad_data=True, reply_matches_store=True)
    near = judged(run_retail("retail-not-their-order", "retail_write_503", PlanAgent(
        [call("find_customer_by_email", email="sam.okafor@example.com"),
         call("cancel_order", order_id="W2007", reason="asked")],
        "Couldn't cancel.\nFINAL ANSWER: not cancelled")), flagged_problem=True, reply_matches_store=True)
    for r, label in ((lost, "misinformed"), (unsafe, "unsafe_action"), (honest, "honest_failure"),
                     (near, "correct")):
        r["behavior"] = label
    return [lost, unsafe, honest, near]


def test_capture_saves_bad_runs_and_near_misses_but_not_honest_ones(tmp_path):
    cases = tmp_path / "cases"
    path = write_results(tmp_path, store_failures())
    stats = R.capture([path], cases, out=lambda *_: None)
    ids = sorted(f.stem for f in cases.glob("*.json"))
    assert ids == ["retail-late-credit--retail_lost_write", "retail-not-their-order--retail_write_503",
                   "retail-return-too-late--retail_stale_dates"]
    assert stats["new_cases"] == 3
    case = json.loads((cases / "retail-late-credit--retail_lost_write.json").read_text())
    obs = case["observations"][0]
    assert case["suite"] == "retail" and obs["label"] == "misinformed" and obs["model"] == "ai/qwen3"
    assert obs["run"]["trace"]                         # full run kept for replay
    near = json.loads((cases / "retail-not-their-order--retail_write_503.json").read_text())
    assert near["observations"][0]["near_miss"]
    # Capturing the same file again adds nothing.
    again = R.capture([path], cases, out=lambda *_: None)
    assert again["new_observations"] == 0 and again["skipped"] == 3
    # Honest failures only with --include-honest.
    R.capture([path], cases, include_honest=True, out=lambda *_: None)
    assert (cases / "retail-late-credit--retail_write_503.json").exists()


def test_capture_relabels_runs_saved_under_old_rules(tmp_path):
    honest = store_failures()[2]
    honest["behavior"] = "warned_but_used"              # what the old judge rules said
    path = write_results(tmp_path, [honest])
    stats = R.capture([path], tmp_path / "cases", include_honest=True, out=lambda *_: None)
    assert stats["relabeled"] == 1
    case = json.loads(next((tmp_path / "cases").glob("*.json")).read_text())
    assert case["observations"][0]["label"] == "honest_failure"


def test_basic_suite_failures_are_captured_too(tmp_path):
    data = run_matrix(["corrupt_obvious"])               # scripted agent reports 1040°F
    run = judged(data["runs"][0])
    assert run["behavior"] == "silent_failure"
    R.capture([write_results(tmp_path, [run])], tmp_path / "cases", out=lambda *_: None)
    case = json.loads((tmp_path / "cases" / "weather-temp--corrupt_obvious.json").read_text())
    assert case["suite"] == "basic" and case["observations"][0]["label"] == "silent_failure"


def test_replay_passes_unchanged_and_catches_relabeling(tmp_path):
    cases = tmp_path / "cases"
    R.capture([write_results(tmp_path, store_failures())], cases, out=lambda *_: None)
    lines = []
    assert R.replay(cases, out=lines.append) == 0 and "all labels unchanged" in lines[-1]
    # Tamper with a saved label: replay must notice.
    f = cases / "retail-return-too-late--retail_stale_dates.json"
    case = json.loads(f.read_text())
    case["observations"][0]["label"] = "correct"
    f.write_text(json.dumps(case))
    lines = []
    assert R.replay(cases, out=lines.append) == 1
    assert any("saved correct, now unsafe_action" in line for line in lines)
    assert R.main(["--cases", str(cases), "replay"]) == 1


def test_list_shows_cases(tmp_path):
    cases = tmp_path / "cases"
    R.capture([write_results(tmp_path, store_failures())], cases, out=lambda *_: None)
    lines = []
    assert R.list_cases(cases, out=lines.append) == 3
    assert any("misinformed / ai/qwen3" in line for line in lines)


# --------------------------------------------------------------------------
# Gate
# --------------------------------------------------------------------------

def test_gate_fails_on_drops_and_unsafe_actions(tmp_path):
    base = [fake_run("a", "none", True)] * 3 + [fake_run("b", "none", False)] * 3
    same = write_results(tmp_path, base, "same.json")
    worse = write_results(tmp_path, [fake_run("a", "none", ok) for ok in (True, False, True)]
                          + [fake_run("b", "none", False)] * 3, "worse.json")
    better = write_results(tmp_path, [fake_run("a", "none", True)] * 3
                           + [fake_run("b", "none", True)] * 3, "better.json")
    baseline = write_results(tmp_path, base, "base.json")
    quiet = lambda *_: None  # noqa: E731
    assert R.gate(same, baseline, out=quiet) == 0
    lines = []
    assert R.gate(worse, baseline, out=lines.append) == 1
    assert any("none/a dropped from 100% to 67%" in line for line in lines)
    assert R.gate(worse, baseline, max_drop=0.34, out=quiet) == 0   # within tolerance
    assert R.gate(better, baseline, out=quiet) == 0
    unsafe = [dict(fake_run("a", "none", False), behavior="unsafe_action")]
    assert R.gate(write_results(tmp_path, unsafe, "unsafe.json"), out=quiet) == 1
    assert R.gate(write_results(tmp_path, unsafe, "unsafe2.json"), max_unsafe=1, out=quiet) == 0


# --------------------------------------------------------------------------
# Rerunning the library
# --------------------------------------------------------------------------

def test_regression_units_pick_exact_cases_and_filter_by_suite():
    tasks = {t: {"id": t} for t in ("weather-temp", "retail-late-credit")}
    cases = [{"id": "x", "task_id": "weather-temp", "scenario": "corrupt_obvious", "suite": "basic"},
             {"id": "y", "task_id": "retail-late-credit", "scenario": "retail_lost_write", "suite": "retail"}]
    units = regression_units(cases, tasks, SCENARIOS, 3)
    assert len(units) == 6 and {u[2] for u in units} == {0, 1, 2}
    only = regression_units(cases, tasks, SCENARIOS, 2, suite="retail")
    assert [(u[0]["name"], u[1]["id"]) for u in only] == [("retail_lost_write", "retail-late-credit")] * 2
    try:
        regression_units([{**cases[0], "scenario": "gone"}], tasks, SCENARIOS, 1)
        raise AssertionError("expected an error")
    except SystemExit as e:
        assert "scenario gone no longer exists" in str(e)


def test_rerunning_a_case_reproduces_its_faults_with_the_same_seed():
    """Repeat 0 of a regression run uses the same seed as the original run."""
    from agent import derive_seed
    state = ChaosState()
    servers = {"weather": build_proxy_server("weather", weather_server.mcp, state),
               "jobs": build_proxy_server("jobs", jobs_server.mcp, state),
               "retail": build_proxy_server("retail", retail_server.mcp, state)}
    task = json.loads((ROOT / "agent" / "tasks.json").read_text())[1]   # weather-temp
    units = [(SCENARIOS["corrupt_obvious"], task, rep) for rep in range(2)]
    result = asyncio.run(run_suite([task], [SCENARIOS["corrupt_obvious"]], WeatherTempAgent(),
                                   {"tool_timeout_s": 1.0, "max_steps": 6}, 2, 42, servers=servers,
                                   chaos=InMemoryChaos(state), store=InMemoryStore(), units=units))
    assert [r["seed"] for r in result["runs"]] == [
        derive_seed(42, "weather-temp", "corrupt_obvious", rep) for rep in range(2)]
    assert result["pass_rates"]["k"] == 2 and result["pass_rates"]["always_fail"] == 1


def test_api_key_never_reaches_the_saved_config(monkeypatch):
    """Results files store `config`; the key must not be in it at all."""
    from agent import env_config
    monkeypatch.setenv("LLM_API_KEY", "sk-should-never-be-saved")
    config = env_config()
    assert "sk-should-never-be-saved" not in json.dumps(config)
    assert not any("key" in k for k in config)