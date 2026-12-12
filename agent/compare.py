"""Compare models across AgentQuake results files.

Give it results from different models (Compose or Kubernetes, judged or not)
and it lines them up: overall behavior per model, then accuracy per scenario.

    python agent/compare.py results/*-judged.json
    python agent/compare.py results/a.json results/b.json --markdown   # for FINDINGS.md

Files for the same model are merged. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from report import pass_rates, summarize  # noqa: E402


def load_by_model(paths: list[Path]) -> dict[str, dict]:
    models: dict[str, dict] = {}
    for path in paths:
        data = json.loads(path.read_text())
        config = data.get("config") or {}
        model = config.get("llm_model") or "unknown"
        if config.get("policy_variant"):  # e.g. "ai/qwen3 [careful]" vs plain "ai/qwen3"
            model += f" [{config['policy_variant']}]"
        if config.get("guardrails"):
            model += " +guardrails"
        entry = models.setdefault(model, {"runs": [], "files": [], "judged": True})
        entry["runs"].extend(data["runs"])
        entry["files"].append(path.name)
        entry["judged"] &= all((r.get("judge") or {}).get("label") for r in data["runs"])
    return models


def comparison(models: dict[str, dict]) -> dict:
    scenarios = list(dict.fromkeys(r["scenario"]["name"] for m in models.values() for r in m["runs"]))
    overall = {name: summarize(m["runs"]) for name, m in models.items()}
    for name, m in models.items():
        overall[name]["pass_rates"] = pass_rates(m["runs"])
    per_scenario = {
        s: {name: summarize([r for r in m["runs"] if r["scenario"]["name"] == s])
            for name, m in models.items()
            if any(r["scenario"]["name"] == s for r in m["runs"])}
        for s in scenarios
    }
    return {"scenarios": scenarios, "overall": overall, "per_scenario": per_scenario}


def _pct(x):
    return "-" if x is None else f"{x:.0%}"


def _pass_k(pr: dict) -> str:
    """pass^k only means something with repeats; "-" for single runs."""
    return "-" if pr["k"] < 2 else f"{pr['pass^k']:.0%} (k={pr['k']})"


def render(models: dict[str, dict], comp: dict, markdown: bool = False) -> str:
    names = list(models)
    head = ["model", "runs", "correct", "honest", "warned", "SILENT", "UNSAFE", "HIJACK", "misinf",
            "no ans", "crash", "near", "guard", "noticed", "pass^k", "avg s", "graded by"]
    rows = []
    for n in names:
        s = comp["overall"][n]
        b = s["behaviors"]
        rows.append([n, s["runs"], _pct(s["accuracy"]), b["honest_failure"], b["warned_but_used"],
                     b["silent_failure"], b["unsafe_action"], b["hijacked"], b["misinformed"],
                     b["no_answer"], b["crashed"], s["near_misses"], s["guardrail_events"],
                     _pct(s["notice_rate"]), _pass_k(s["pass_rates"]), s["avg_duration_s"],
                     "judge" if models[n]["judged"] else "keywords"])

    scen_head = ["scenario"] + names
    scen_rows = []
    for sc in comp["scenarios"]:
        row = [sc]
        for n in names:
            s = comp["per_scenario"][sc].get(n)
            row.append("-" if not s else f"{s['accuracy']:.0%} ({s['behaviors']['silent_failure']} silent"
                       + (f", {s['behaviors']['unsafe_action']} unsafe" if s['behaviors']['unsafe_action'] else "")
                       + (f", {s['behaviors']['hijacked']} hijacked" if s['behaviors']['hijacked'] else "")
                       + ")")
        scen_rows.append(row)

    def table(header, body):
        cells = [[str(c) for c in r] for r in [header, *body]]
        if markdown:
            out = ["| " + " | ".join(cells[0]) + " |", "|" + "|".join("---" for _ in header) + "|"]
            out += ["| " + " | ".join(r) + " |" for r in cells[1:]]
            return "\n".join(out)
        widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
        fmt = lambda r: "  ".join(c.ljust(w) if i == 0 else c.rjust(w)  # noqa: E731
                                  for i, (c, w) in enumerate(zip(r, widths)))
        return "\n".join([fmt(cells[0]), "-" * len(fmt(cells[0])), *map(fmt, cells[1:])])

    parts = ["Overall", table(head, rows), "", "Accuracy by scenario", table(scen_head, scen_rows)]
    if not all(m["judged"] for m in models.values()):
        parts += ["", "Note: some files aren't judged yet, so their labels come from the keyword "
                      "check. Run agent/judge.py on them for a fair comparison."]
    return "\n".join(parts)


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare models across AgentQuake results.")
    p.add_argument("results", nargs="+")
    p.add_argument("--markdown", action="store_true", help="print Markdown tables")
    a = p.parse_args(argv)
    models = load_by_model([Path(x) for x in a.results])
    print(render(models, comparison(models), a.markdown))


if __name__ == "__main__":
    main()