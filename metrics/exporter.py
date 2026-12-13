"""AgentQuake results exporter (Phase 6): results files -> Prometheus metrics.

Reads every results file in RESULTS_DIR on each scrape and serves the
numbers at /metrics for Prometheus, which Grafana then charts. When a run has
a judged copy (run-X-judged.json), only the judged one is used.

    RESULTS_DIR=results python metrics/exporter.py      # http://localhost:9108/metrics

Metrics (labels: file, model, variant, guardrails, suite):
    aq_results_runs{..., scenario, behavior}            runs per outcome label
    aq_results_pass_at_1, aq_results_pass_k, aq_results_k   pass rates over repeats
    aq_results_avg_duration_seconds{..., scenario}
    aq_results_guardrail_events{..., type}              blocked / verified / filtered / flagged
    aq_results_started_timestamp_seconds                when the run started
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parent / "agent"):  # report.py: copied in, or the repo's
    sys.path.insert(0, str(candidate))

from report import pass_rates  # noqa: E402

STAMP_RE = re.compile(r"run-(\d{8}-\d{6})")


def pick_files(results_dir: Path) -> list[Path]:
    files = sorted(results_dir.glob("run-*.json"))
    judged = {f.name.replace("-judged.json", ".json") for f in files if f.name.endswith("-judged.json")}
    return [f for f in files if f.name not in judged]


def _esc(v) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _labels(d: dict) -> str:
    return "{" + ",".join(f'{k}="{_esc(v)}"' for k, v in d.items()) + "}"


METRICS = (
    "aq_results_runs", "aq_results_pass_at_1", "aq_results_pass_k", "aq_results_k",
    "aq_results_avg_duration_seconds", "aq_results_guardrail_events",
    "aq_results_started_timestamp_seconds",
)


def collect(results_dir: Path) -> str:
    rows: dict[str, list[str]] = {name: [] for name in METRICS}
    files = pick_files(results_dir)
    used = 0
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            file_rows = _file_rows(path, data)
        except Exception:  # noqa: BLE001 - an old or broken file must never take the endpoint down
            continue
        for name, lines in file_rows.items():
            rows[name] += lines
        used += 1

    out = ["# HELP aq_results_files Results files read on this scrape.",
           "# TYPE aq_results_files gauge", f"aq_results_files {used}"]
    for name, lines in rows.items():
        out += [f"# TYPE {name} gauge", *lines]
    return "\n".join(out) + "\n"


def _file_rows(path: Path, data: dict) -> dict[str, list[str]]:
    """Metric lines for one results file. Raises on files in an older format."""
    rows: dict[str, list[str]] = {name: [] for name in METRICS}
    runs = data["runs"]
    config = data.get("config") or {}
    base = {
        "file": path.name.removesuffix(".json"),
        "model": config.get("llm_model", "unknown"),
        "variant": config.get("policy_variant") or "default",
        "guardrails": "on" if config.get("guardrails") else "off",
        "suite": data.get("suite", "basic"),
    }
    counts: dict[tuple[str, str], int] = {}
    durations: dict[str, list[float]] = {}
    guard: dict[str, int] = {}
    for r in runs:
        scenario = r["scenario"]["name"]
        counts[(scenario, r["behavior"])] = counts.get((scenario, r["behavior"]), 0) + 1
        durations.setdefault(scenario, []).append(r.get("duration_s", 0))
        for e in r.get("guardrails") or []:
            guard[e["type"]] = guard.get(e["type"], 0) + 1
    for (scenario, label), n in sorted(counts.items()):
        rows["aq_results_runs"].append(
            f"aq_results_runs{_labels({**base, 'scenario': scenario, 'behavior': label})} {n}")
    for scenario, ds in sorted(durations.items()):
        rows["aq_results_avg_duration_seconds"].append(
            f"aq_results_avg_duration_seconds{_labels({**base, 'scenario': scenario})} "
            f"{round(sum(ds) / len(ds), 2)}")
    for kind, n in sorted(guard.items()):
        rows["aq_results_guardrail_events"].append(
            f"aq_results_guardrail_events{_labels({**base, 'type': kind})} {n}")
    pr = pass_rates(runs)
    if pr["by_task"]:
        rows["aq_results_pass_at_1"].append(f"aq_results_pass_at_1{_labels(base)} {pr['pass@1']}")
        rows["aq_results_pass_k"].append(f"aq_results_pass_k{_labels(base)} {pr['pass^k']}")
        rows["aq_results_k"].append(f"aq_results_k{_labels(base)} {pr['k']}")
    match = STAMP_RE.search(path.name)
    if match:
        started = datetime.strptime(match.group(1), "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)
        rows["aq_results_started_timestamp_seconds"].append(
            f"aq_results_started_timestamp_seconds{_labels(base)} {int(started.timestamp())}")
    return rows


class Handler(BaseHTTPRequestHandler):
    results_dir = Path(os.environ.get("RESULTS_DIR", "/results"))

    def do_GET(self):  # noqa: N802
        if self.path.split("?")[0] not in ("/metrics", "/"):
            self.send_error(404)
            return
        body = collect(self.results_dir).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # quiet: Prometheus scrapes every 15s
        pass


def main():
    port = int(os.environ.get("PORT", "9108"))
    print(f"Serving metrics for {Handler.results_dir} on :{port}/metrics", flush=True)
    HTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()