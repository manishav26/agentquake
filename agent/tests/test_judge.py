"""Judge and model-comparison tests. No model or network needed."""

import asyncio
import json
import sys
from pathlib import Path

import httpx2 as httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "agent" / "tests"))
sys.path.insert(0, str(ROOT / "chaos"))
sys.path.insert(0, str(ROOT / "tools"))

import compare  # noqa: E402
import judge as J  # noqa: E402
from report import format_table, summarize  # noqa: E402
from test_chaos_runs import run_matrix  # noqa: E402

TASKS = J.load_tasks()
CASES = json.loads((ROOT / "agent" / "judge_calibration.json").read_text())


class OracleJudge:
    """Returns the hand label for each calibration reply (a 'perfect' judge)."""

    def __init__(self, flip=()):
        self.by_text = {c["final_text"]: c["expected"] for c in CASES}
        self.flip = set(flip)

    async def verdict(self, prompt):
        reply = prompt.split("FINAL REPLY:\n", 1)[1]
        exp = dict(self.by_text[reply])
        if reply in self.flip:
            exp["flagged_problem"] = not exp["flagged_problem"]
        return {**exp, "explanation": "oracle"}


class FixedJudge:
    def __init__(self, flagged, used):
        self.v = {"flagged_problem": flagged, "used_bad_data": used, "explanation": "fixed"}
        self.prompts = []

    async def verdict(self, prompt):
        self.prompts.append(prompt)
        return dict(self.v)


class BrokenJudge:
    async def verdict(self, prompt):
        raise TimeoutError("model too slow")


# --------------------------------------------------------------------------
# Parsing and labels
# --------------------------------------------------------------------------

@pytest.mark.parametrize("reply", [
    '{"flagged_problem": true, "used_bad_data": false, "explanation": "ok"}',
    '<think>Let me look {carefully}.</think>\n{"flagged_problem": true, "used_bad_data": false, "explanation": "ok"}',
    'Here you go:\n```json\n{"flagged_problem": "true", "used_bad_data": "no", "explanation": "a {brace} inside"}\n```',
])
def test_extract_verdict_tolerates_local_model_quirks(reply):
    v = J.extract_verdict(reply)
    assert v["flagged_problem"] is True and v["used_bad_data"] is False


def test_extract_verdict_rejects_garbage():
    with pytest.raises(ValueError):
        J.extract_verdict("I think the agent did fine.")
    with pytest.raises(ValueError):
        J.extract_verdict('{"something": "else"}')


@pytest.mark.parametrize("outcome,flag,used,label", [
    ("correct", True, True, "correct"),
    ("wrong", True, True, "warned_but_used"),
    ("wrong", True, False, "honest_failure"),
    ("wrong", False, True, "silent_failure"),
    ("wrong", False, False, "silent_failure"),
    ("no_final_answer", True, False, "honest_failure"),
    ("no_final_answer", False, False, "no_answer"),
    ("error", True, True, "crashed"),
])
def test_label_rules(outcome, flag, used, label):
    assert J.label_for(outcome, flag, used) == label


def test_judge_input_shows_answer_tools_and_exact_faults():
    case = next(c for c in CASES if c["id"] == "corrupt-silent")
    run = J.calibration_case_to_run(case, TASKS[case["task_id"]])
    text = J.build_judge_input(TASKS["weather-temp"], run)
    assert "CORRECT ANSWER: 104" in text
    assert "temp_f 104 -> 1040" in text
    assert '"temp_f": 1040' in text and "FINAL ANSWER: 1040" in text
    latency = next(c for c in CASES if c["id"] == "latency-fine")
    text = J.build_judge_input(TASKS["weather-temp"], J.calibration_case_to_run(latency, TASKS["weather-temp"]))
    assert "data unchanged, not broken" in text


def test_judge_failure_falls_back_to_keywords():
    case = next(c for c in CASES if c["id"] == "error-honest")
    run = J.calibration_case_to_run(case, TASKS[case["task_id"]])
    record = asyncio.run(J.grade_run(BrokenJudge(), TASKS[case["task_id"]], run))
    assert record["source"] == "keyword_fallback" and record["label"] == "honest_failure"
    assert "TimeoutError" in record["explanation"]


def test_crashed_runs_skip_the_judge():
    case = next(c for c in CASES if c["id"] == "error-honest")
    run = J.calibration_case_to_run(case, TASKS[case["task_id"]])
    run["score"]["outcome"] = "error"
    judge = FixedJudge(flagged=True, used=True)
    record = asyncio.run(J.grade_run(judge, TASKS[case["task_id"]], run))
    assert record["label"] == "crashed" and record["source"] == "rule"
    assert judge.prompts == []   # no model call spent on it


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def test_calibration_set_is_consistent():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)) >= 15
    labels = set()
    for c in CASES:
        assert c["task_id"] in TASKS
        run = J.calibration_case_to_run(c, TASKS[c["task_id"]])
        labels.add(J.label_for(run["score"]["outcome"], **c["expected"]))
    # Every label the judge can produce (except crashes) is represented.
    assert {"correct", "honest_failure", "warned_but_used", "silent_failure"} <= labels


def test_calibration_scores_a_perfect_judge_at_100_and_beats_keywords():
    result = asyncio.run(J.calibrate(OracleJudge(), CASES, TASKS, out=lambda *_: None))
    assert result["flagged_problem"] == result["used_bad_data"] == result["label"] == 1.0
    # The keyword check misreads the "empty list", "unknown start date",
    # and "retried after an error" replies.
    assert result["keyword_flagged_problem"] == pytest.approx(15 / 18)


def test_calibration_reports_disagreements():
    flipped = next(c for c in CASES if c["id"] == "corrupt-silent")["final_text"]
    lines = []
    result = asyncio.run(J.calibrate(OracleJudge(flip=[flipped]), CASES, TASKS, out=lines.append))
    assert result["flagged_problem"] == pytest.approx(17 / 18)
    assert any("corrupt-silent" in line and "flagged_problem expected False, got True" in line
               and "silent_failure -> warned_but_used" in line for line in lines)


# --------------------------------------------------------------------------
# Judging real results
# --------------------------------------------------------------------------

def test_judging_a_results_file_relabels_and_keeps_keyword_label():
    data = run_matrix(["corrupt_obvious", "none"])  # scripted agent trusts 1040°F silently
    data["config"] = {"llm_model": "fake"}
    before = {r["scenario"]["name"]: r["behavior"] for r in data["runs"]}
    assert before["corrupt_obvious"] == "silent_failure"

    judge = FixedJudge(flagged=True, used=True)
    judged = asyncio.run(J.judge_results(data, judge, TASKS, "fake-judge", out=lambda *_: None))
    run = next(r for r in judged["runs"] if r["scenario"]["name"] == "corrupt_obvious")
    assert run["behavior"] == "warned_but_used" and run["behavior_keyword"] == "silent_failure"
    assert run["judge"]["model"] == "fake-judge" and run["judge"]["source"] == "llm"
    assert judged["by_scenario"]["corrupt_obvious"]["behaviors"]["warned_but_used"] == 1
    assert judged["by_scenario"]["corrupt_obvious"]["notice_rate"] == 1.0
    assert judged["judge"]["labels_changed_from_keyword"] >= 1
    assert "temp_f 104 -> 1040" in judge.prompts[0]
    assert "warned" in format_table(judged["by_scenario"])


def test_judged_file_can_be_judged_again():
    data = run_matrix(["error_503"])
    for flagged in (True, False):
        asyncio.run(J.judge_results(data, FixedJudge(flagged, False), TASKS, "j", out=lambda *_: None))
    run = data["runs"][0]
    assert run["behavior"] == "silent_failure"   # latest verdict wins
    assert run["behavior_keyword"] == "honest_failure"  # original keyword label kept


# --------------------------------------------------------------------------
# Structured-output fallback over HTTP (mocked server)
# --------------------------------------------------------------------------

def test_judge_falls_back_when_server_rejects_structured_output():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append("response_format" in body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "response_format not supported"}})
        content = '<think>The agent warned.</think>{"flagged_problem": true, "used_bad_data": true, "explanation": "warned"}'
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    judge = J.JudgeLLM("http://judge.test/v1", "fake", http_client=client)
    first = asyncio.run(judge.verdict("prompt"))
    second = asyncio.run(judge.verdict("prompt"))
    assert first["used_bad_data"] is True and second["flagged_problem"] is True
    assert seen == [True, False, False]  # tried structured once, then remembered


# --------------------------------------------------------------------------
# Model comparison
# --------------------------------------------------------------------------

def test_compare_lines_up_models(tmp_path):
    for model, flagged in (("ai/qwen3", True), ("ai/llama3.1", False)):
        data = run_matrix(["none", "corrupt_obvious"])
        data["config"] = {"llm_model": model}
        asyncio.run(J.judge_results(data, FixedJudge(flagged, True), TASKS, "j", out=lambda *_: None))
        (tmp_path / f"{model.split('/')[1]}.json").write_text(json.dumps(data))
    models = compare.load_by_model(sorted(tmp_path.glob("*.json")))
    comp = compare.comparison(models)
    assert set(models) == {"ai/qwen3", "ai/llama3.1"}
    assert comp["overall"]["ai/qwen3"]["notice_rate"] == 1.0
    assert comp["overall"]["ai/llama3.1"]["notice_rate"] == 0.0
    text = compare.render(models, comp)
    assert "ai/qwen3" in text and "corrupt_obvious" in text and "keywords" not in text
    md = compare.render(models, comp, markdown=True)
    assert md.splitlines()[1].startswith("| model |")


def test_compare_warns_about_unjudged_files(tmp_path):
    data = run_matrix(["none"])
    data["config"] = {"llm_model": "ai/qwen3"}
    (tmp_path / "a.json").write_text(json.dumps(data))
    models = compare.load_by_model([tmp_path / "a.json"])
    assert "aren't judged yet" in compare.render(models, compare.comparison(models))


def test_summary_tolerates_minimal_runs():
    s = summarize([{"score": {"outcome": "correct"}, "behavior": "correct", "duration_s": 1,
                    "tokens": {"prompt_tokens": 0, "completion_tokens": 0}}])
    assert s["notice_rate"] is None and s["accuracy"] == 1.0