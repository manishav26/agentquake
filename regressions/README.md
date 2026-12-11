# Regression library

Every failure worth remembering, saved as a permanent test case: one JSON file
per (task, fault scenario) in `cases/`, holding every failing run seen for it in
full (trace, tool outputs, injected faults, store changes, judge verdict).

```bash
python agent/regressions.py capture results/run-...-judged.json   # add failures
python agent/regressions.py list                                   # see the library
python agent/regressions.py replay                                 # CI: labels still hold?
```

Rerun the library against a model with Docker Compose (3 repeats each):

```bash
docker compose run --rm agent --regressions regressions/cases --suite basic --repeats 3
docker compose run --rm -e LLM_TEMPERATURE=0.6 agent --regressions regressions/cases --suite retail --repeats 3
```

Judge the result, then gate it against an earlier run:

```bash
python agent/judge.py results/run-...-regressions.json
python agent/regressions.py gate results/run-...-regressions-judged.json --baseline results/<earlier>-judged.json
```