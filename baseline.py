"""Baseline: what a plain threshold bot does on the same faults, next to our system.

The bot is the usual first automation: "loss over 1%? move that span to its first backup and send a crew".
Run ``python3 baseline.py`` for the table. Everything is the simulator, one tick per second.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from agent import Agent
from guardrails import SLA_LOSS_PCT, SPANS, Guardrails, alternate_paths
from schema import validate_tick
from simulator import LINKS, Simulator

Fault = Tuple[str, Optional[str]]
CREW_FAULTS = {"snap", "bend", "laser", "conduit_cut", "flap", "node_down"}  # ground truth: a person must go and fix it
CREW_ALERTS = {"FIBER_CUT", "BENT_FIBER", "FAILING_LASER", "CONDUIT_CUT", "NODE_POWER_FAILURE", "LINK_FLAPPING"}
TICKS = 60


def _worst_loss(sim: Simulator) -> float:
    worst = 0.0
    for span in SPANS:
        delivered = 1.0
        for hop in sim.routes.get(span, [span]):
            delivered *= 1 - sim.link_metrics(hop)["packet_loss_pct"] / 100
        worst = max(worst, (1 - delivered) * 100)
    return round(worst, 2)


def run_threshold_bot(faults: List[Fault], ticks: int = TICKS) -> Dict:
    """Reroute any span whose loss crosses 1% onto its first alternate path; dispatch a crew for every alarm."""
    sim = Simulator()
    for name, target in faults:
        sim.inject(name, target)
    crews, reroutes = set(), 0
    for _ in range(ticks):
        sim.tick()
        for link in (spec["link_id"] for spec in LINKS):
            if sim.link_metrics(link)["packet_loss_pct"] >= SLA_LOSS_PCT:
                crews.add(link)
        for span in SPANS:
            if span not in sim.routes and sim.link_metrics(span)["packet_loss_pct"] >= SLA_LOSS_PCT:
                paths = alternate_paths(span)
                if paths:
                    sim.routes[span] = paths[0]
                    reroutes += 1
    return {"worst_loss": _worst_loss(sim), "crews": len(crews), "reroutes": reroutes}


def run_system(faults: List[Fault], ticks: int = TICKS) -> Dict:
    guard = Guardrails()
    agent = Agent(guard)
    for name, target in faults:
        guard.inject(name, target)
    for _ in range(ticks):
        agent.observe(validate_tick(guard.step()))
    crews = [a for a in guard.alerts if a["fault_type"] in CREW_ALERTS]
    return {"worst_loss": _worst_loss(guard.sim), "crews": len(crews), "reroutes": guard.stats["actions"],
            "held_for_human": len(guard.approvals)}


CASES: Tuple[Tuple[str, Fault], ...] = (
    ("Traffic surge on main fibre", ("flood", None)),
    ("DDoS on the internet uplink", ("ddos", None)),
    ("Provider outage (light fine)", ("transit_down", None)),
    ("Misreading sensor (traffic fine)", ("sensor_glitch", None)),
    ("Clean fibre cut", ("snap", None)),
    ("Bent fibre", ("bend", None)),
    ("Failing laser module", ("laser", None)),
    ("Whole conduit cut", ("conduit_cut", None)),
)


def compare() -> List[Dict]:
    rows = []
    for label, fault in CASES:
        needs_crew = fault[0] in CREW_FAULTS
        bot, ours = run_threshold_bot([fault]), run_system([fault])
        rows.append({
            "case": label, "needs_crew": needs_crew, "bot": bot, "system": ours,
            "bot_wasted_crews": 0 if needs_crew else bot["crews"], "system_wasted_crews": 0 if needs_crew else ours["crews"],
        })
    return rows


def main() -> None:
    print(f"{'Fault':36} {'Crew needed':>11} | {'bot loss':>8} {'bot crews':>9} | {'ours loss':>9} {'our crews':>9}")
    for r in compare():
        print(f"{r['case']:36} {('yes' if r['needs_crew'] else 'no'):>11} | {r['bot']['worst_loss']:>7}% {r['bot']['crews']:>9} |"
              f" {r['system']['worst_loss']:>8}% {r['system']['crews']:>9}")
    print("\nLoss is the worst end-to-end loss after 60 s. Crews are dispatches. A crew for a fault that needs none is wasted.")


if __name__ == "__main__":
    main()
