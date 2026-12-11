#!/usr/bin/env python3
"""AgentQuake Kubernetes launcher.

Runs experiments as Kubernetes Jobs. Each experiment is one Indexed Job split
into shards; every shard pod runs the agent with its own private chaos proxy
as a native sidecar, so shards can't interfere with each other.

    pod (one per shard)
    ├── chaos   sidecar: fault-injecting MCP proxy, private to this pod
    └── agent   runs its share of the (scenario, task, repeat) runs
                  │
                  └──> weather, jobs   shared tool-server Deployments

Commands (run from the repo root):
    python k8s/aq.py build                 # build images, load them into kind
    python k8s/aq.py up                    # tool servers + LLM settings from .env
    python k8s/aq.py check                 # can pods reach the model?
    python k8s/aq.py run --scenario none --scenario corrupt_obvious --shards 4
    python k8s/aq.py run --model ai/llama3.1 --scenario none
    python k8s/aq.py collect <job-name>    # re-collect a finished experiment
    python k8s/aq.py list
    python k8s/aq.py down                  # delete everything

Standard library only; needs `kubectl` (and `docker` + `kind`/`k3d` to build).
"""

from __future__ import annotations

import argparse
import json
import secrets
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))

from report import TABLE_LEGEND, build_report, decode_results, format_table  # noqa: E402

NAMESPACE = "agentquake"
LLM_SECRET = "agentquake-llm"
TAG = "dev"
IMAGES = {  # image name -> build context
    f"agentquake-agent:{TAG}": ROOT / "agent",
    f"agentquake-chaos:{TAG}": ROOT / "chaos",
    f"agentquake-tools:{TAG}": ROOT / "tools",
}
PART_OF = {"app.kubernetes.io/part-of": "agentquake"}
EXPERIMENT_LABEL = "agentquake/experiment"
INDEX_ANNOTATION = "batch.kubernetes.io/job-completion-index"

# Defaults written into the LLM secret when .env doesn't set them.
K8S_ENV_DEFAULTS = {
    # Shards share one model; queued requests need more time than in Compose.
    "LLM_TIMEOUT_S": "600",
}


class AQError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# kubectl wrapper (tests replace this with a fake cluster)
# ---------------------------------------------------------------------------

class Kubectl:
    def __init__(self, context: str | None = None):
        if not shutil.which("kubectl"):
            raise AQError("kubectl not found. Install it (e.g. `brew install kubectl`).")
        self.base = ["kubectl"] + (["--context", context] if context else [])

    def run(self, args: list[str], input_text: str | None = None, check: bool = True) -> str:
        proc = subprocess.run(self.base + args, input=input_text, text=True,
                              capture_output=True)
        if check and proc.returncode != 0:
            raise AQError(f"kubectl {' '.join(args)} failed:\n{proc.stderr.strip()}")
        return proc.stdout

    def json(self, args: list[str]) -> dict:
        return json.loads(self.run(args + ["-o", "json"]))

    def apply(self, manifest: dict):
        self.run(["apply", "-f", "-"], input_text=json.dumps(manifest))


# ---------------------------------------------------------------------------
# Experiment planning (mirrors agent.plan_units, without its dependencies)
# ---------------------------------------------------------------------------

def load_plan(scenario_names: list[str] | None, all_scenarios: bool,
              task_ids: list[str] | None, repeats: int) -> dict:
    scenarios = json.loads((ROOT / "agent" / "scenarios.json").read_text())
    tasks = json.loads((ROOT / "agent" / "tasks.json").read_text())
    available = [s["name"] for s in scenarios]
    # Retail scenarios (Phase 4b) need the store, which runs in Compose only.
    basic = [s["name"] for s in scenarios if "basic" in s.get("suites", ["basic"])]
    names = basic if all_scenarios else (scenario_names or ["none"])
    unknown = [n for n in names if n not in available]
    if unknown:
        raise AQError(f"Unknown scenario(s): {unknown}. Available: {available}")
    task_list = [t["id"] for t in tasks if not task_ids or t["id"] in task_ids]
    if not task_list:
        raise AQError(f"No tasks match {task_ids}")
    order = [(s, t, r) for s in names for t in task_list for r in range(repeats)]
    return {"scenarios": names, "tasks": task_list, "repeats": repeats, "order": order}


def agent_args(plan: dict, seed: int, task_ids: list[str] | None) -> list[str]:
    args = []
    for s in plan["scenarios"]:
        args += ["--scenario", s]
    for t in task_ids or []:
        args += ["--task", t]
    return args + ["--repeats", str(plan["repeats"]), "--seed", str(seed)]


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------

def _hardened(extra: dict | None = None) -> dict:
    return {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]},
            **(extra or {})}


def build_job_manifest(name: str, args: list[str], shards: int, parallelism: int,
                       namespace: str = NAMESPACE, deadline_s: int | None = None,
                       model: str | None = None) -> dict:
    """One Indexed Job: `shards` pods, each running one shard of the plan
    with its own chaos proxy as a native sidecar (Kubernetes 1.29+)."""
    labels = {**PART_OF, EXPERIMENT_LABEL: name}
    chaos = {
        "name": "chaos",
        "image": f"agentquake-chaos:{TAG}",
        "imagePullPolicy": "Never",
        # restartPolicy: Always on an init container makes it a native sidecar:
        # it starts first, runs alongside the agent, and is stopped when the
        # agent exits, so the Job can complete.
        "restartPolicy": "Always",
        "env": [
            {"name": "UPSTREAMS",
             "value": "weather=http://weather:8000/mcp,jobs=http://jobs:8001/mcp"},
            {"name": "PORT", "value": "8100"},
        ],
        "ports": [{"name": "control", "containerPort": 8100}],
        # The agent container starts only after this probe passes.
        "startupProbe": {"httpGet": {"path": "/control/health", "port": 8100},
                         "periodSeconds": 1, "failureThreshold": 60},
        "resources": {"requests": {"cpu": "50m", "memory": "64Mi"},
                      "limits": {"memory": "256Mi"}},
        "securityContext": _hardened(),
    }
    agent = {
        "name": "agent",
        "image": f"agentquake-agent:{TAG}",
        "imagePullPolicy": "Never",
        "args": args,
        # LLM settings come from the secret built from your .env. The values
        # below are set explicitly, so they win over anything in .env.
        "envFrom": [{"secretRef": {"name": LLM_SECRET}}],
        "env": [
            {"name": "MCP_SERVERS",
             "value": "weather=http://localhost:8100/weather/mcp,"
                      "jobs=http://localhost:8100/jobs/mcp"},
            {"name": "CHAOS_CONTROL_URL", "value": "http://localhost:8100/control"},
            {"name": "SHARD_COUNT", "value": str(shards)},
            {"name": "EMIT_RESULTS", "value": "1"},
            {"name": "RESULTS_DIR", "value": "/app/results"},
            # --model overrides the model from .env for this experiment only.
            *([{"name": "LLM_MODEL", "value": model}] if model else []),
        ],
        "resources": {"requests": {"cpu": "100m", "memory": "128Mi"},
                      "limits": {"memory": "512Mi"}},
        "securityContext": _hardened(),
    }
    spec = {
        "completionMode": "Indexed",
        "completions": shards,
        "parallelism": parallelism,
        # Retry a crashed shard once, without failing the other shards.
        "backoffLimitPerIndex": 1,
        "maxFailedIndexes": shards,
        "ttlSecondsAfterFinished": 86400,  # keep pods (and logs) for a day
        "template": {
            "metadata": {"labels": labels},
            "spec": {
                "restartPolicy": "Never",
                "securityContext": {"runAsNonRoot": True, "runAsUser": 1000},
                "initContainers": [chaos],
                "containers": [agent],
            },
        },
    }
    if deadline_s:
        spec["activeDeadlineSeconds"] = deadline_s
    annotations = {"agentquake/model": model} if model else {}
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": namespace, "labels": labels,
                     **({"annotations": annotations} if annotations else {})},
        "spec": spec,
    }


def build_check_pod(name: str, namespace: str = NAMESPACE) -> dict:
    """A one-off pod that checks the model endpoint from inside the cluster."""
    script = (
        "import json,os,urllib.request as u\n"
        "base=os.environ['LLM_BASE_URL'].rstrip('/'); model=os.environ.get('LLM_MODEL','')\n"
        "print('LLM_BASE_URL =', base)\n"
        "req=u.Request(base+'/models', headers={'Authorization':'Bearer '+os.environ.get('LLM_API_KEY','')})\n"
        "ids=[m.get('id') for m in json.load(u.urlopen(req, timeout=15)).get('data',[])]\n"
        "print('models:', ids)\n"
        "ok=any(model and model in i for i in ids)\n"
        "print('CHECK OK' if ok else f'CHECK WARNING: {model!r} not in the list')\n"
    )
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": name, "namespace": namespace, "labels": dict(PART_OF)},
        "spec": {
            "restartPolicy": "Never",
            "securityContext": {"runAsNonRoot": True, "runAsUser": 1000},
            "containers": [{
                "name": "check",
                "image": f"agentquake-agent:{TAG}",
                "imagePullPolicy": "Never",
                "command": ["python", "-c", script],
                "envFrom": [{"secretRef": {"name": LLM_SECRET}}],
                "securityContext": _hardened(),
            }],
        },
    }


def read_env_file(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def build_llm_secret(env: dict[str, str], namespace: str = NAMESPACE) -> dict:
    """LLM settings for the agent pods. K8S_LLM_BASE_URL in .env overrides
    LLM_BASE_URL inside the cluster, for when the address that works from
    Docker Compose doesn't work from Kubernetes pods."""
    data = {**K8S_ENV_DEFAULTS, **env}
    if data.get("K8S_LLM_BASE_URL"):
        data["LLM_BASE_URL"] = data["K8S_LLM_BASE_URL"]
    data.pop("K8S_LLM_BASE_URL", None)
    return {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": LLM_SECRET, "namespace": namespace, "labels": dict(PART_OF)},
        "type": "Opaque",
        "stringData": data,
    }


# ---------------------------------------------------------------------------
# Running and collecting
# ---------------------------------------------------------------------------

def job_state(job: dict) -> str:
    for cond in job.get("status", {}).get("conditions", []):
        if cond.get("status") == "True" and cond.get("type") in ("Complete", "Failed"):
            return cond["type"]
    return "Running"


def wait_for_job(kubectl, name: str, poll_s: float = 5, out=print) -> dict:
    last = None
    while True:
        job = kubectl.json(["get", "job", name, "-n", NAMESPACE])
        st = job.get("status", {})
        progress = (st.get("succeeded", 0), st.get("failed", 0), st.get("active", 0))
        total = job["spec"]["completions"]
        if progress != last:
            out(f"  shards: {progress[0]}/{total} done, {progress[2]} running, "
                f"{progress[1]} failed attempts")
            last = progress
        state = job_state(job)
        if state != "Running":
            return job
        time.sleep(poll_s)


def collect(kubectl, name: str, plan_order: list[tuple] | None = None, out=print) -> dict:
    """Read every shard's results from its pod logs and merge them."""
    job = kubectl.json(["get", "job", name, "-n", NAMESPACE])
    shards = job["spec"]["completions"]
    pods = kubectl.json(["get", "pods", "-n", NAMESPACE, "-l", f"job-name={name}"])["items"]

    # Several attempts can exist per shard after a retry: prefer one that
    # succeeded, then the most recent.
    by_index: dict[int, dict] = {}
    for pod in pods:
        idx = int(pod["metadata"].get("annotations", {}).get(INDEX_ANNOTATION, -1))
        best = by_index.get(idx)
        rank = (pod["status"].get("phase") == "Succeeded",
                pod["metadata"].get("creationTimestamp", ""))
        if best is None or rank > best["rank"]:
            by_index[idx] = {"pod": pod, "rank": rank}

    runs, shard_info, missing = [], [], []
    for idx in range(shards):
        entry = by_index.get(idx)
        if not entry:
            missing.append({"index": idx, "reason": "no pod found"})
            continue
        pod_name = entry["pod"]["metadata"]["name"]
        logs = kubectl.run(["logs", "-n", NAMESPACE, pod_name, "-c", "agent"], check=False)
        try:
            payload = decode_results(logs)
        except ValueError:
            tail = "\n".join(logs.strip().splitlines()[-5:])
            missing.append({"index": idx, "pod": pod_name,
                            "phase": entry["pod"]["status"].get("phase"),
                            "reason": "no results in log", "log_tail": tail})
            continue
        runs.extend(payload["runs"])
        shard_info.append({"index": idx, "pod": pod_name, "runs": len(payload["runs"]),
                           "config": payload.get("config")})

    if plan_order:  # put runs back in plan order, regardless of which shard ran them
        rank = {key: i for i, key in enumerate(plan_order)}
        runs.sort(key=lambda r: rank.get((r["scenario"]["name"], r["task_id"], r["repeat"]),
                                         len(rank)))

    st = job.get("status", {})
    wall = None
    if st.get("startTime") and st.get("completionTime"):
        parse = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))  # noqa: E731
        wall = (parse(st["completionTime"]) - parse(st["startTime"])).total_seconds()

    return {
        "kubernetes": {
            "job": name,
            "state": job_state(job),
            "shards": shards,
            "parallelism": job["spec"].get("parallelism"),
            "collected_shards": len(shard_info),
            "missing_shards": missing,
            "wall_time_s": wall,
            "agent_time_s": round(sum(r["duration_s"] for r in runs), 2),
            "shard_details": shard_info,
        },
        "config": shard_info[0]["config"] if shard_info else None,
        "runs": runs,
        **build_report(runs),
    }


def print_report(result: dict, out=print):
    k = result["kubernetes"]
    if result["runs"]:
        out("\n" + format_table(result["by_scenario"]))
        out("\n" + TABLE_LEGEND)
    if k["wall_time_s"] and k["agent_time_s"] and k["shards"] > 1:
        out(f"\nWall time {k['wall_time_s']:.0f}s for {k['agent_time_s']:.0f}s of agent work "
            f"across {k['shards']} shards ({k['agent_time_s'] / k['wall_time_s']:.1f}x parallel).")
    for m in k["missing_shards"]:
        out(f"\nWARNING: shard {m['index']} has no results ({m['reason']}"
            + (f", pod {m['pod']}, phase {m.get('phase')}" if m.get("pod") else "") + ")")
        if m.get("log_tail"):
            out("  last log lines:\n    " + m["log_tail"].replace("\n", "\n    "))


def save_result(result: dict, results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"k8s-{result['kubernetes']['job']}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


def experiment_name() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"aq-{stamp}-{secrets.token_hex(2)}"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_build(a):
    if not shutil.which("docker"):
        raise AQError("docker not found.")
    for image, context in IMAGES.items():
        print(f"Building {image} from {context.relative_to(ROOT)}/")
        subprocess.run(["docker", "build", "-t", image, str(context)], check=True)
    images = list(IMAGES)
    if a.cluster == "kind":
        if not shutil.which("kind"):
            raise AQError("kind not found. Install it (`brew install kind`) or use --cluster none.")
        print(f"Loading images into kind cluster '{a.cluster_name}'")
        subprocess.run(["kind", "load", "docker-image", *images, "--name", a.cluster_name],
                       check=True)
    elif a.cluster == "k3d":
        subprocess.run(["k3d", "image", "import", *images, "-c", a.cluster_name], check=True)
    else:
        print("Skipping image load (--cluster none): the cluster must share Docker's images.")
    print("Images ready.")


def cmd_up(a, kubectl):
    print("Applying tool servers (k8s/infra.yaml)")
    kubectl.run(["apply", "-f", str(ROOT / "k8s" / "infra.yaml")])
    env_path = Path(a.env_file)
    if not env_path.exists():
        raise AQError(f"{env_path} not found. Copy .env.example to .env first.")
    kubectl.apply(build_llm_secret(read_env_file(env_path)))
    print(f"Stored LLM settings from {env_path} in secret '{LLM_SECRET}'")
    for dep in ("weather", "jobs"):
        kubectl.run(["rollout", "status", f"deployment/{dep}", "-n", NAMESPACE,
                     "--timeout=180s"])
    print("Tool servers ready.")


def cmd_check(a, kubectl):
    name = f"aq-check-{secrets.token_hex(3)}"
    kubectl.apply(build_check_pod(name))
    try:
        for _ in range(90):
            phase = kubectl.json(["get", "pod", name, "-n", NAMESPACE])["status"].get("phase")
            if phase in ("Succeeded", "Failed"):
                break
            time.sleep(2)
        print(kubectl.run(["logs", "-n", NAMESPACE, name], check=False).strip())
        if phase != "Succeeded":
            print("\nThe model is not reachable from inside the cluster. Set K8S_LLM_BASE_URL "
                  "in .env (see the README), run `python k8s/aq.py up`, then check again.")
    finally:
        kubectl.run(["delete", "pod", name, "-n", NAMESPACE, "--wait=false"], check=False)


def cmd_run(a, kubectl):
    plan = load_plan(a.scenario, a.all_scenarios, a.task, a.repeats)
    total = len(plan["order"])
    shards = max(1, min(a.shards, total))
    parallelism = max(1, min(a.parallelism, shards))
    name = a.name = a.name or experiment_name()  # kept on `a` for the Ctrl+C message
    job = build_job_manifest(name, agent_args(plan, a.seed, a.task), shards, parallelism,
                             deadline_s=a.deadline_min * 60 if a.deadline_min else None,
                             model=a.model)
    if a.dry_run:
        print(json.dumps(job, indent=2))
        return
    print(f"Experiment {name}: {total} runs in {shards} shards, {parallelism} at a time"
          + (f", model {a.model}" if a.model else ""))
    kubectl.apply(job)
    print(f"  follow a shard:  kubectl logs -n {NAMESPACE} -f -l job-name={name} -c agent "
          f"--max-log-requests {parallelism}")
    if a.no_wait:
        print(f"  collect later:   python k8s/aq.py collect {name}")
        return
    wait_for_job(kubectl, name)
    finish(kubectl, name, plan["order"], Path(a.results_dir))


def finish(kubectl, name: str, order, results_dir: Path):
    result = collect(kubectl, name, order)
    print_report(result)
    print(f"\nSaved {save_result(result, results_dir)}")


def cmd_collect(a, kubectl):
    finish(kubectl, a.name, None, Path(a.results_dir))


def cmd_list(a, kubectl):
    jobs = kubectl.json(["get", "jobs", "-n", NAMESPACE, "-l", "app.kubernetes.io/part-of=agentquake"])
    if not jobs["items"]:
        print("No experiments.")
    for j in jobs["items"]:
        st = j.get("status", {})
        print(f"{j['metadata']['name']:<32} {job_state(j):<9} "
              f"{st.get('succeeded', 0)}/{j['spec']['completions']} shards")


def cmd_down(a, kubectl):
    kubectl.run(["delete", "namespace", NAMESPACE, "--ignore-not-found"])
    print(f"Deleted namespace {NAMESPACE}.")


def main(argv=None):
    p = argparse.ArgumentParser(description="Run AgentQuake experiments on Kubernetes.")
    p.add_argument("--context", help="kubectl context (default: current)")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build images and load them into the cluster")
    b.add_argument("--cluster", choices=["kind", "k3d", "none"], default="kind")
    b.add_argument("--cluster-name", default="agentquake")

    u = sub.add_parser("up", help="deploy tool servers and LLM settings")
    u.add_argument("--env-file", default=str(ROOT / ".env"))

    sub.add_parser("check", help="check the model is reachable from inside the cluster")

    r = sub.add_parser("run", help="run an experiment as a Kubernetes Job")
    r.add_argument("--scenario", action="append")
    r.add_argument("--all-scenarios", action="store_true")
    r.add_argument("--task", action="append")
    r.add_argument("--repeats", type=int, default=1)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--model", help="override LLM_MODEL from .env, e.g. ai/llama3.1")
    r.add_argument("--shards", type=int, default=4, help="pods to split the runs across")
    r.add_argument("--parallelism", type=int, default=2,
                   help="shards running at once (a local model is usually the bottleneck)")
    r.add_argument("--name", help="experiment name (default: generated)")
    r.add_argument("--deadline-min", type=int, help="stop the experiment after N minutes")
    r.add_argument("--no-wait", action="store_true", help="start it and return")
    r.add_argument("--dry-run", action="store_true", help="print the Job manifest only")
    r.add_argument("--results-dir", default=str(ROOT / "results"))

    c = sub.add_parser("collect", help="collect results of a finished experiment")
    c.add_argument("name")
    c.add_argument("--results-dir", default=str(ROOT / "results"))

    sub.add_parser("list", help="list experiments")
    sub.add_parser("down", help="delete the agentquake namespace")

    a = p.parse_args(argv)
    try:
        if a.cmd == "build":
            return cmd_build(a)
        if a.cmd == "run" and a.dry_run:
            return cmd_run(a, None)
        kubectl = Kubectl(a.context)
        {"up": cmd_up, "check": cmd_check, "run": cmd_run, "collect": cmd_collect,
         "list": cmd_list, "down": cmd_down}[a.cmd](a, kubectl)
    except KeyboardInterrupt:
        name = getattr(a, "name", None) or "<experiment-name>"
        sys.exit("\nStopped waiting. The experiment keeps running in the cluster.\n"
                 f"  check:   python k8s/aq.py list\n"
                 f"  collect: python k8s/aq.py collect {name}")
    except (AQError, subprocess.CalledProcessError) as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()