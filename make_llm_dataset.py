"""Build netops_train.jsonl: ChatML examples whose answers are the exact tool calls rules_plan() makes.

    python3 make_llm_dataset.py            # writes netops_train.jsonl
    python3 make_llm_dataset.py --check    # validates an existing file

Each example is one moment in a run: the scrubbed topology health (what get_topology_health returns) as the
user message, and rules_plan()'s still-needed steps as the JSON answer. States come from the judge scenarios,
chaos faults, and four noise levels, and from the agent's own run so mid-recovery states appear too.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

from agent import _ALIASES, HF_SYSTEM_PROMPT, Agent, scrub
from guardrails import Guardrails
from main import chaos_faults
from schema import validate_tick
from simulator import SCENARIOS, Simulator

OUT = Path(__file__).parent / "netops_train.jsonl"
NOISE_DB = (0.0, 0.5, 1.0, 1.5)
TICKS = 8
CHAOS_SEEDS = 60
SCENARIO_SEEDS = 4
HEALTHY_PER_NOISE = 5
TOOLS = {"reroute_traffic", "apply_qos_policy", "dispatch_field_alert"}


def dumps(value) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def example(guard: Guardrails, steps) -> dict:
    health = scrub(guard.get_topology_health())
    answer = {"tool_calls": [{"name": n, "arguments": a} for n, a in scrub(list(steps))]}
    return {"messages": [
        {"role": "system", "content": HF_SYSTEM_PROMPT},
        {"role": "user", "content": "Topology health:\n" + dumps(health)},
        {"role": "assistant", "content": dumps(answer)},
    ]}


def run(faults, noise: float, seed: int, healthy: bool = False) -> List[dict]:
    guard = Guardrails(Simulator(noise_db=noise, noise_seed=seed))
    agent = Agent(guard)
    agent.ml_detector = type("Off", (), {"is_ready": False, "reset": lambda self: None})()
    for fault, target in faults:
        guard.inject(fault, target)
    out = []
    for _ in range(TICKS):
        tick = validate_tick(guard.step())
        if healthy or tick["tick"] >= 2:  # the agent debounces: it never acts before the second bad tick
            steps = agent._new_steps()
            if healthy or steps:
                out.append(example(guard, steps))
        agent.observe(tick)
    return out


def build() -> List[dict]:
    rows: List[dict] = []
    for noise in NOISE_DB:
        for index, (name, faults) in enumerate(SCENARIOS.items()):
            for seed in range(SCENARIO_SEEDS):
                rows += run(faults, noise, seed=100 + index * SCENARIO_SEEDS + seed)
        for seed in range(CHAOS_SEEDS):
            for isp in (False, True):
                rows += run(chaos_faults(seed, isp), noise, seed=seed)
        rows += run([], noise, seed=1, healthy=True)[:HEALTHY_PER_NOISE]
    seen, unique = set(), []
    for row in rows:  # identical prompt and answer teach nothing twice
        key = row["messages"][1]["content"] + row["messages"][2]["content"]
        if key not in seen:
            seen.add(key)
            unique.append(row)
    random.Random(0).shuffle(unique)
    return unique[:800]


def check(path: Path) -> Dict[str, int]:
    """Raise on any malformed row. Returns counts."""
    stats = {"rows": 0, "empty": 0, **{t: 0 for t in TOOLS}}
    for line in path.read_text().splitlines():
        msgs = json.loads(line)["messages"]
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"], "bad roles"
        assert msgs[0]["content"] == HF_SYSTEM_PROMPT, "system prompt drifted"
        text = msgs[1]["content"] + msgs[2]["content"]
        assert not any(real in text for real in _ALIASES), "unscrubbed name leaked"
        calls = json.loads(msgs[2]["content"])["tool_calls"]
        stats["rows"] += 1
        stats["empty"] += not calls
        for call in calls:
            assert call["name"] in TOOLS and isinstance(call["arguments"], dict), f"bad call {call}"
            stats[call["name"]] += 1
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="validate an existing file only")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not args.check:
        rows = build()
        args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(args.out, check(args.out))


if __name__ == "__main__":
    main()
