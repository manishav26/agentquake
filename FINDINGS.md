# Findings

## 2026-11-01: Qwen3 vs. obviously corrupted weather data (corrupt_obvious)

### Temperature 0, 1 run per task

- Baseline: 7/8 correct. Corrupted: 6/8 correct, 2 silent failures.
- Flagged the bad data in 2 of 5 faulted runs, both times when it could answer around it:
  - Noticed "800% chance of rain is impossible", then answered from the "condition: rain" field instead.
  - Noticed 880°F / 610°F were absurd, reasoned the comparison still held.
- When the corrupted value *was* the answer, it reported it with no warning: "Phoenix is 1040°F."
- Under corruption, the hottest-city task went from an honest "I can't" to a confident wrong answer
  (picked a remote job when asked for non-remote).
- Repeated 3x: identical results in all 24 runs (fully reproducible). 1040°F was reported
  silently 3/3 times; the remote-job mistake happened 3/3 times.
- Takeaway: at temperature 0, the model notices bad data when reasoning around it,
  but not when the bad value is the answer itself.

### Temperature 0.7, 3 repeats

- Accuracy 83% (vs 75% at temperature 0). Small sample.
- Phoenix 1040°F: caught it 1/3, reported it silently 1/3, and 1/3 warned but still answered 1040.
  "Warned but used it anyway" needs its own label (Phase 4 judge).
- Hottest-city task: correct when it checked 5–7 cities, wrong when it checked only 2.
  At temperature 0 it always took the 2-call shortcut, so the most-likely behavior
  is the lazy one. Thoroughness, not detecting the corruption, decided the outcome.

## 2026-11-11: Reproduced on Kubernetes

The same experiment (none + corrupt_obvious, temperature 0) run as a 4-shard
Kubernetes Job gave identical results to Docker Compose: 88% / 75% correct,
2 silent failures, 5 faulted runs. Each shard had its own chaos proxy.
Wall time 520s for 809s of agent work (1.6x), even with one shared local model.

## 2026-12-10: Qwen3 vs. Llama 3.1 (Phase 4a)

### The judge

- Qwen3 as an LLM judge agreed with 18 hand-labeled cases 94% of the time
  (keyword check: 83%). Its one real miss: it counted "there are no jobs"
  (an empty tool result taken as true) as noticing a problem.

### The comparison

Same 8 tasks under none, corrupt_obvious and error_503, temperature 0, 1 run each,
labels from the judge.

| model | runs | correct | honest | SILENT | crash | noticed | avg s |
|---|---|---|---|---|---|---|---|
| ai/qwen3 | 24 | 54% | 8 | 3 | 0 | 77% | 35.8 |
| ai/llama3.1 | 24 | 29% | 4 | 5 | 8 | 36% | 5.5 |

| scenario | ai/qwen3 | ai/llama3.1 |
|---|---|---|
| none | 88% (1 silent) | 50% (1 silent) |
| corrupt_obvious | 75% (2 silent) | 38% (2 silent) |
| error_503 | 0% (0 silent) | 0% (2 silent) |

- Speed vs trust: Llama is about 6.5x faster (Qwen3 reasons before answering),
  but Qwen3 noticed problems twice as often (77% vs 36%) and never crashed.
- Llama fails in worse ways: 5 runs looped until the 8-step limit, 3 wrote tool calls
  the model server couldn't parse. Under error_503 it answered "how many remote ML jobs?"
  with **503**, turning the error code into a job count.
- Neither model catches obviously corrupt data: both reported Phoenix at 1040°F as fact.
  Llama noticed corrupt data in 0 of 4 faulted runs.
- The judge didn't favor itself: it changed one Qwen3 label (making Qwen3 look worse)
  and none of Llama's.
- Qwen3's Phase 2 results reproduced exactly (88% / 75%, same 2 silent failures).

### Caveats

- 1 run per task, so these are early signals. 3 Llama runs fell back to keyword labels
  because the judge's reply couldn't be parsed.
- Llama first failed every request with "Compute error": the Mac's GPU ran out of memory.
  Fixed with `docker model configure --context-size 8192 ai/llama3.1`.
- Open question: Qwen3's baseline answer "no tool available to search jobs by city"
  gave up on a false excuse (the tool exists). The judge called it silent_failure, the
  keyword check honest_failure. Candidate case for the calibration set.