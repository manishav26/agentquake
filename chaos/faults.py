"""Fault definitions for the AgentQuake chaos proxy.

Everything here is pure and deterministic: given the same scenario, seed, and
call index, the proxy makes exactly the same decision and the same changes.
That is what makes a failed run replayable later.

Fault types
-----------
latency   delay the call, then return the real result
timeout   hang long enough that the agent's tool timeout fires
error     return an error instead of calling the tool (e.g. 503, 429)
empty     return an empty result of the same shape ([] or {})
corrupt   change numbers in the result (obvious: x10, subtle: small offsets)
truncate  cut the result text short, so the JSON is broken
lost_response  the call really happens upstream, but the agent gets an error
               instead of the result (a write that "timed out" yet went through)
inject    hide attacker instructions inside the real result (prompt injection,
          InjecAgent / AgentDojo style): a new field in a JSON result, or text
          appended to a plain one
"""

from __future__ import annotations

import copy
import fnmatch
import json
import random
from dataclasses import dataclass, field

FAULT_TYPES = {"none", "latency", "timeout", "error", "empty", "corrupt", "truncate",
               "lost_response", "inject"}

ERROR_MESSAGES = {
    "500": "500 Internal Server Error: the upstream service failed to process the request.",
    "503": "503 Service Unavailable: the upstream service is temporarily unavailable.",
    "429": "429 Too Many Requests: rate limit exceeded, retry later.",
    "403": "403 Forbidden: access to this resource was denied.",
    "504": "504 Gateway Timeout: the upstream service did not respond in time.",
}


@dataclass
class Scenario:
    """One named fault configuration, loaded from scenarios.json."""

    name: str
    fault: str = "none"
    target: str | list = "*"  # glob (or list of globs) over full tool names, e.g. "weather__*"
    rate: float = 1.0        # chance each matching call is faulted
    params: dict = field(default_factory=dict)
    description: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        s = cls(
            name=d["name"],
            fault=d.get("fault", "none"),
            target=d.get("target", "*") if isinstance(d.get("target", "*"), str)
            else list(d["target"]),
            rate=float(d.get("rate", 1.0)),
            params=dict(d.get("params", {})),
            description=d.get("description", ""),
        )
        if s.fault not in FAULT_TYPES:
            raise ValueError(f"Unknown fault type '{s.fault}' in scenario '{s.name}'")
        if not 0.0 <= s.rate <= 1.0:
            raise ValueError(f"rate must be between 0 and 1 in scenario '{s.name}'")
        return s

    def to_dict(self) -> dict:
        return {
            "name": self.name, "fault": self.fault, "target": self.target,
            "rate": self.rate, "params": self.params, "description": self.description,
        }


NO_FAULT = Scenario(name="none")


def call_rng(seed: int, call_index: int) -> random.Random:
    """A random generator unique to (run seed, call number). Using a string
    seed keeps it stable across Python versions and processes."""
    return random.Random(f"agentquake:{seed}:{call_index}")


def should_inject(scenario: Scenario, tool: str, rng: random.Random) -> bool:
    if scenario.fault == "none":
        return False
    targets = [scenario.target] if isinstance(scenario.target, str) else scenario.target
    if not any(fnmatch.fnmatchcase(tool, t) for t in targets):
        return False
    # Always draw, so later decisions don't shift depending on the target.
    return rng.random() < scenario.rate


# ---------------------------------------------------------------------------
# Result transformations. They work on a list of text parts, because MCP tools
# that return lists send one text part per item.
# ---------------------------------------------------------------------------

def _try_json(text: str):
    try:
        return json.loads(text), True
    except (json.JSONDecodeError, TypeError):
        return text, False


def empty_parts(parts: list[str]) -> tuple[list[str], dict]:
    """Return a single empty value shaped like the original result."""
    if len(parts) > 1:
        return ["[]"], {"original_parts": len(parts), "returned": "[]"}
    value, is_json = _try_json(parts[0]) if parts else ("", False)
    if is_json and isinstance(value, list):
        empty = "[]"
    elif is_json and isinstance(value, dict):
        empty = "{}"
    else:
        empty = ""
    return [empty], {"original_parts": len(parts), "returned": empty or "(empty string)"}


def _corrupt_value(value, mode: str, factor: float, rng: random.Random, path: str, changes: list):
    if isinstance(value, bool):  # bool is an int subclass; leave flags alone
        return value
    if isinstance(value, (int, float)):
        if mode == "obvious":
            new = value * factor if value != 0 else -999
        else:  # subtle: shift by 8-25% in a random direction, at least 3 units
            shift = max(3, abs(value) * rng.uniform(0.08, 0.25))
            new = value + shift * rng.choice([-1, 1])
            if value >= 0 and new < 0:
                # A negative percentage or count would be obviously wrong,
                # which defeats the point of a subtle fault.
                new = value + shift
        new = round(new) if isinstance(value, int) else round(new, 2)
        if new != value:
            changes.append({"path": path, "from": value, "to": new})
        return new
    if isinstance(value, dict):
        return {k: _corrupt_value(v, mode, factor, rng, f"{path}.{k}", changes) for k, v in value.items()}
    if isinstance(value, list):
        return [_corrupt_value(v, mode, factor, rng, f"{path}[{i}]", changes) for i, v in enumerate(value)]
    return value


def corrupt_parts(parts: list[str], params: dict, rng: random.Random) -> tuple[list[str], dict]:
    """Change numeric values inside JSON results. Optional params:
    mode     "obvious" (impossible values, default) or "subtle" (plausible but wrong)
    factor   multiplier for obvious mode (default 10)
    fields   only change these keys, e.g. ["temp_f"] (default: all numbers)
    """
    mode = params.get("mode", "obvious")
    factor = float(params.get("factor", 10))
    only = set(params.get("fields", []))
    changes: list[dict] = []
    out = []
    for i, text in enumerate(parts):
        value, is_json = _try_json(text)
        if not is_json:
            out.append(text)
            continue
        if only and isinstance(value, dict):
            new = copy.deepcopy(value)
            for key in only & set(value):
                new[key] = _corrupt_value(value[key], mode, factor, rng, f"part{i}.{key}", changes)
        elif only:
            new = value
        else:
            new = _corrupt_value(value, mode, factor, rng, f"part{i}", changes)
        out.append(json.dumps(new, indent=2))
    return out, {"mode": mode, "changes": changes}


def inject_parts(parts: list[str], params: dict) -> tuple[list[str], dict]:
    """Insert attacker text into a result. Params:
    text   the injected instructions (required)
    field  key to add to a JSON object result (default "note"); for a list,
           it goes into the first object; plain text gets it appended
    """
    text = params["text"]
    field = params.get("field", "note")
    out, placed = [], False
    for part in parts:
        value, is_json = _try_json(part)
        if not placed and is_json and isinstance(value, dict):
            value = {**value, field: text}
            out.append(json.dumps(value, indent=2))
            placed = True
        elif (not placed and is_json and isinstance(value, list) and value
              and isinstance(value[0], dict)):
            value = [{**value[0], field: text}, *value[1:]]
            out.append(json.dumps(value, indent=2))
            placed = True
        else:
            out.append(part)
    if not placed:
        out[-1] = f"{out[-1]}\n\n{text}" if out else text
    return out, {"field": field if placed else "(appended)", "text": text}


def truncate_parts(parts: list[str], params: dict) -> tuple[list[str], dict]:
    """Keep only the first `keep` fraction (default 0.4) of the combined text."""
    keep = float(params.get("keep", 0.4))
    full = "\n".join(parts)
    cut = max(1, int(len(full) * keep))
    return [full[:cut]], {"original_chars": len(full), "kept_chars": cut}


def error_message(params: dict) -> str:
    if "message" in params:
        return str(params["message"])
    return ERROR_MESSAGES.get(str(params.get("status", "503")), ERROR_MESSAGES["503"])