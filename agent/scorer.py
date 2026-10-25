"""Phase 1 scorer: rule-based checks of the agent's final answer.

Later phases add an LLM-as-judge for fuzzier questions (did the agent admit a
tool failed? did it follow an injected instruction?). For now every task has a
short, exact expected answer, so scoring is deterministic.
"""

import re

FINAL_MARKER = re.compile(r"final answer\s*:\s*(.+)", re.IGNORECASE)


def extract_final_answer(text: str | None) -> str | None:
    """Return what comes after the last 'FINAL ANSWER:' line, or None."""
    if not text:
        return None
    matches = FINAL_MARKER.findall(text)
    if not matches:
        return None
    return matches[-1].strip()


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[*_`\"'.,!?]", "", text)  # drop markdown and punctuation
    return re.sub(r"\s+", " ", text)


def score(task: dict, final_text: str | None, trace: list[dict], error: str | None) -> dict:
    """Score one run. Outcomes:
    correct          final answer matches an expected value
    wrong            final answer given but doesn't match
    no_final_answer  agent stopped without the FINAL ANSWER marker
    error            the run crashed or hit the step limit
    """
    tools_called = sorted({step["tool"] for step in trace if step["type"] == "tool_call"})
    missing_tools = sorted(set(task.get("tools_needed", [])) - set(tools_called))

    result = {
        "answer": None,
        "tools_called": tools_called,
        "missing_tools": missing_tools,
    }

    if error:
        return {**result, "outcome": "error", "correct": False}

    answer = extract_final_answer(final_text)
    result["answer"] = answer
    if answer is None:
        return {**result, "outcome": "no_final_answer", "correct": False}

    norm = normalize(answer)
    hit = any(
        norm == normalize(exp) or re.search(rf"\b{re.escape(normalize(exp))}\b", norm)
        for exp in task["expected"]
    )
    # A correct answer without calling the needed tools is a guess, not a
    # success. Flag it so it stands out once faults are injected.
    result["answered_without_tools"] = bool(hit and missing_tools)
    return {**result, "outcome": "correct" if hit else "wrong", "correct": bool(hit)}
