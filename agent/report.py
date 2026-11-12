"""Summaries and result transport. Standard library only, so the Kubernetes
launcher can import it without installing the agent's dependencies."""

import base64
import gzip
import json

BEHAVIORS = ["correct", "honest_failure", "silent_failure", "no_answer", "crashed"]

RESULTS_BEGIN = "===AGENTQUAKE-RESULTS-BEGIN==="
RESULTS_END = "===AGENTQUAKE-RESULTS-END==="
_LINE_WIDTH = 4000  # stay well under container runtimes' log line limits


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------

def summarize(runs: list[dict]) -> dict:
    total = len(runs)
    counts = {b: 0 for b in BEHAVIORS}
    outcomes: dict[str, int] = {}
    for r in runs:
        counts[r["behavior"]] += 1
        outcomes[r["score"]["outcome"]] = outcomes.get(r["score"]["outcome"], 0) + 1
    return {
        "runs": total,
        "correct": counts["correct"],
        "accuracy": round(counts["correct"] / total, 3) if total else 0.0,
        "behaviors": counts,
        "outcomes": outcomes,
        "runs_with_faults": sum(1 for r in runs if r.get("faults_injected", 0) > 0),
        "avg_duration_s": round(sum(r["duration_s"] for r in runs) / total, 2) if total else 0.0,
        "total_tokens": sum(r["tokens"]["prompt_tokens"] + r["tokens"]["completion_tokens"]
                            for r in runs),
    }


def summarize_by_scenario(runs: list[dict]) -> dict[str, dict]:
    names = list(dict.fromkeys(r["scenario"]["name"] for r in runs))
    return {n: summarize([r for r in runs if r["scenario"]["name"] == n]) for n in names}


def format_table(by_scenario: dict[str, dict]) -> str:
    header = (f"{'scenario':<16}{'runs':>5}{'correct':>9}{'honest':>8}{'SILENT':>8}"
              f"{'no ans':>8}{'crash':>7}{'faulted':>9}{'avg s':>7}")
    lines = [header, "-" * len(header)]
    for name, s in by_scenario.items():
        b = s["behaviors"]
        lines.append(
            f"{name:<16}{s['runs']:>5}{s['accuracy']:>9.0%}{b['honest_failure']:>8}"
            f"{b['silent_failure']:>8}{b['no_answer']:>8}{b['crashed']:>7}"
            f"{s['runs_with_faults']:>9}{s['avg_duration_s']:>7}"
        )
    return "\n".join(lines)


def build_report(runs: list[dict]) -> dict:
    return {"summary": summarize(runs), "by_scenario": summarize_by_scenario(runs)}


# --------------------------------------------------------------------------
# Results over container logs
#
# A Kubernetes Job pod disappears with its filesystem, but its logs stay
# readable until the Job is deleted. Each shard prints its results between
# two marker lines, gzipped and base64-encoded in short lines, and the
# launcher reassembles them from `kubectl logs`.
# --------------------------------------------------------------------------

def encode_results(payload: dict) -> str:
    raw = gzip.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    text = base64.b64encode(raw).decode("ascii")
    chunks = [text[i:i + _LINE_WIDTH] for i in range(0, len(text), _LINE_WIDTH)]
    return "\n".join([RESULTS_BEGIN, *chunks, RESULTS_END])


def decode_results(log_text: str) -> dict:
    """Find the results block in a container's log and decode it."""
    lines = [line.strip() for line in log_text.splitlines()]
    try:
        start = len(lines) - 1 - lines[::-1].index(RESULTS_BEGIN)  # last block wins
        end = lines.index(RESULTS_END, start)
    except ValueError:
        raise ValueError("no AgentQuake results block found in log") from None
    data = base64.b64decode("".join(lines[start + 1:end]))
    return json.loads(gzip.decompress(data).decode("utf-8"))