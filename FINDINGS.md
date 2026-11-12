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