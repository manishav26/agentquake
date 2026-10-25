# AgentQuake

**A Kubernetes platform for large-scale fault tolerance and security testing of AI agents.**

AgentQuake deliberately breaks the tools and data an AI agent depends on, scores how the agent behaves, and turns every failure into a permanent regression test.

> **Status: Phase 1 of 6.** The agent, mock MCP tools, scorer, and Docker setup are working. No faults are injected yet; that's Phase 2.

## Why

AI agents call tools, and in production those tools time out, return errors, send back wrong data, or contain malicious text. Most agents are only tested when everything works. AgentQuake asks two questions:

1. How does this agent behave when things go wrong?
2. Once a weakness is fixed, does it stay fixed?

## What's here (Phase 1)

```
agentquake/
├── docker-compose.yml     # runs the tool servers + agent
├── .env.example           # model settings (local or cloud)
├── tools/                 # mock MCP tool servers
│   ├── weather_server.py  # get_weather, list_cities
│   ├── jobs_server.py     # search_jobs, get_job
│   └── data/              # fixed, recorded data (so runs are replayable)
├── agent/
│   ├── agent.py           # tool-using agent + test runner
│   ├── scorer.py          # rule-based scoring of final answers
│   ├── tasks.json         # 8 tasks with known correct answers
│   └── tests/             # offline tests (no API key needed)
└── results/               # one JSON file per run
```

**How a run works:** the agent connects to each MCP server, gets a task, then loops: ask the LLM → run the tool calls it requests → send the results back, until it gives a `FINAL ANSWER:` or hits the step limit. Every LLM turn and tool call is logged with its arguments, output, and latency, and each run gets a seed that Phase 2's chaos proxy will use to pick faults reproducibly.

**Scoring outcomes:** `correct`, `wrong`, `no_final_answer`, or `error` (crash or step limit). Runs that get the right answer without calling the needed tools are flagged as `answered_without_tools`, because a lucky guess isn't the same as working correctly.

## Quick start

You need Docker Desktop (or Docker Engine with Compose).

**1. Pick a model.**

```bash
cp .env.example .env
```

- **Free, local:** enable Docker Model Runner in Docker Desktop, then `docker model pull ai/qwen3`. The default `.env` already points at it. Pick a model that supports tool calling.
- **Cloud:** edit `.env` with any OpenAI-compatible endpoint, model, and key.

**2. Run the tasks.**

```bash
docker compose run --rm agent                       # all tasks once
docker compose run --rm agent --task weather-temp   # one task
docker compose run --rm agent --repeats 3           # each task 3 times
```

Compose starts the two tool servers first and waits for their health checks. Results land in `results/run-<timestamp>.json`.

**3. Stop the servers.**

```bash
docker compose down
```

## Running without Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# terminal 1 and 2
cd tools && python weather_server.py
cd tools && python jobs_server.py

# terminal 3 (set LLM_BASE_URL / LLM_MODEL / LLM_API_KEY first)
cd agent && python agent.py
```

## Tests

```bash
pip install -r requirements-dev.txt
cd agent && python -m pytest -q
```

The tests connect to the real MCP servers in memory and use a scripted fake LLM, so they need no network, Docker, or API key. They cover multi-step tool use, wrong answers, tool errors, step limits, missing answers, and a check that the expected answers still match the fixture data.

## Roadmap

| Phase | Goal | Status |
|---|---|---|
| 1 | Agent + MCP tools in Docker, baseline scoring | ✅ Done |
| 2 | Chaos proxy: latency, timeouts, errors, empty/corrupted data, seeded and replayable | Next |
| 3 | Kubernetes (kind/k3d), experiment runner as Jobs, Helm chart | |
| 4 | Judge (rules + LLM-as-judge), model comparison, τ-bench tasks | |
| 5 | Failure capture, regression library, repeated-run pass rates, CI gate | |
| 6 | Prompt injection (InjecAgent, AgentDojo), defense layer, Grafana dashboard | |

## Related work

- **faultline** (`pip install faultline`): deterministic silent-failure testing for a single agent in CI. AgentQuake differs by running large parallel experiments on Kubernetes to compare models, combining infrastructure faults with prompt injection, and tracking pass rates across repeated runs.