"""Simulator + guardrails + agent together, driven one tick at a time."""
import json
import time
from types import SimpleNamespace

import pytest

from agent import Agent, scrub, unscrub
from guardrails import Guardrails
from main import App, chaos_faults
from schema import validate_tick
from simulator import LINKS, NODES

L1, B1, L2 = "L1-POP-AGG", "B1-POP-AGG", "L2-AGG-SCH"
SCENARIOS = {
    "clean_fiber_snap": [("snap", None)],
    "traffic_surge_only": [("flood", None)],
    "degraded_bent_fiber": [("bend", None)],
    "saturated_backup": [("saturate_backup", None), ("snap", None)],
}


def run(faults, ticks=30, guard=None, agent=None):
    guard = guard or Guardrails()
    agent = agent or Agent(guard)
    for fault, target in faults:
        guard.inject(fault, target)
    history = []
    for _ in range(ticks):
        tick = validate_tick(guard.step())
        agent.observe(tick)
        history.append(dict(guard.sim.routes))
    return guard, agent, history


def worst(guard):
    return guard.service_health()["worst_loss_pct"]


def alert_types(guard):
    return [a["fault_type"] for a in guard.alerts]


def route_changes(history, span):
    seen = [h.get(span) for h in history]
    return sum(a != b for a, b in zip([None] + seen, seen))


# ----- the judge scenarios, five consecutive runs on one system -------------

EXPECTED = {
    "clean_fiber_snap": ({L1: [B1]}, set(), ["FIBER_CUT"], 1),
    "traffic_surge_only": ({}, {L1}, ["CONGESTION"], 1),
    "degraded_bent_fiber": ({L1: [B1]}, set(), ["BENT_FIBER"], 1),
    "saturated_backup": ({L1: [B1]}, {B1}, ["FIBER_CUT"], 2),
}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_judge_scenario_recovers_five_times_in_a_row(name):
    routes, qos, alerts, actions = EXPECTED[name]
    guard = Guardrails()
    agent = Agent(guard)
    for _ in range(5):
        guard.inject("reset")
        agent.reset()
        _, _, history = run(SCENARIOS[name], guard=guard, agent=agent)
        assert worst(guard) < 1.0
        assert guard.sim.routes == routes
        assert guard.sim.qos == qos
        assert alert_types(guard) == alerts
        assert guard.stats == {"actions": actions, "blocked": 0, "rollbacks": 0}
        assert route_changes(history, L1) == len(routes)  # moved once, never flapped
        assert guard.last_recovery_ticks is not None and guard.last_recovery_ticks <= 3


def test_saturated_backup_ends_under_the_capacity_limit():
    guard, _, _ = run(SCENARIOS["saturated_backup"])
    assert guard.sim.link_metrics(B1)["utilization_pct"] < 90.0


def test_site_power_failure_is_one_work_order_and_no_reroutes():
    guard, _, _ = run([("node_down", None)])
    assert alert_types(guard) == ["NODE_POWER_FAILURE"]
    assert guard.alerts[0]["span_id"] == "EDGE-HOSTEL"
    assert guard.stats["actions"] == 0
    assert guard.sim.routes == {}


def test_bent_fibre_with_sabotaged_backup_rolls_back_then_takes_another_path():
    guard, _, history = run([("brownout", None), ("bend", None)])
    assert guard.stats["rollbacks"] == 1
    assert guard.sim.routes[L1] == ["L5-POP-HST", "L3-AGG-HST"]
    assert worst(guard) < 1.0
    assert "ESCALATION" in alert_types(guard)
    # Onto B1, then (rollback and second move in the same tick) onto L5, then stable.
    assert route_changes(history, L1) == 2


def test_cut_with_sabotaged_backup_is_never_rolled_back_onto_dead_fibre():
    guard, _, history = run([("brownout", None), ("snap", None)])
    assert guard.stats["rollbacks"] == 0
    assert all(h.get(L1) for h in history[history.index(next(h for h in history if h)):])
    assert guard.sim.routes[L1] == ["L5-POP-HST", "L3-AGG-HST"]
    assert worst(guard) < 1.0


def test_bent_fibre_and_surge_together_need_reroute_and_qos():
    guard, _, history = run([("bend", None), ("flood", None)], ticks=60)
    assert worst(guard) < 1.0
    assert guard.sim.routes[L1] == [B1]
    assert B1 in guard.sim.qos
    assert route_changes(history, L1) == 1


@pytest.mark.parametrize("seed", range(40))
def test_random_compound_faults_never_flap_or_use_dead_fibre(seed):
    guard, _, history = run(chaos_faults(seed), ticks=60)
    for span in (L1, L2, "L3-AGG-HST"):
        assert route_changes(history, span) <= 3
        assert len({str(h.get(span)) for h in history[30:]}) == 1  # settled
    for path in guard.sim.routes.values():
        assert all(guard.sim.link_metrics(h)["status"] != "CUT" for h in path)
    assert worst(guard) < 1.0


def test_primary_returns_only_after_fifteen_healthy_ticks():
    guard, agent, _ = run([("snap", None)], ticks=8)
    guard.sim.repair()
    _, _, history = run([], ticks=20, guard=guard, agent=agent)
    assert [bool(h) for h in history] == [True] * 14 + [False] * 6


def test_healthy_network_never_escalates():
    _, agent, _ = run([], ticks=50)
    assert agent.stats["escalations"] == 0
    assert agent.stats["model_calls"] == 0


# ----- guardrail refusals ----------------------------------------------------


def settled(faults):
    guard = Guardrails()
    for fault, target in faults:
        guard.inject(fault, target)
    for _ in range(6):
        guard.step()
    return guard


def refused(result, text):
    assert result["ok"] is False
    assert text in result["detail"]


def test_healthy_span_is_never_rerouted():
    guard = settled([("flood", None)])
    refused(guard.reroute_traffic("POP-CORE", "AGG-CAMPUS", B1), "never reroute")
    assert guard.sim.routes == {}


def test_dual_path_lockout_rejects_a_dead_backup():
    guard = settled([("snap", L1), ("snap", B1)])
    refused(guard.reroute_traffic("POP-CORE", "AGG-CAMPUS", B1), "dual-path lockout")


def test_capacity_gate_blocks_overload_until_qos_is_applied():
    guard = settled([("saturate_backup", None), ("snap", None)])
    refused(guard.reroute_traffic("POP-CORE", "AGG-CAMPUS", B1), "capacity gate")
    assert guard.apply_qos_policy(B1, "CRITICAL_FIRST")["ok"]
    assert guard.reroute_traffic("POP-CORE", "AGG-CAMPUS", B1)["ok"]


def test_second_move_while_unverified_or_healthy_is_refused():
    guard = settled([("snap", None)])
    assert guard.reroute_traffic("POP-CORE", "AGG-CAMPUS", B1)["ok"]
    refused(guard.reroute_traffic("POP-CORE", "AGG-CAMPUS", "L5-POP-HST"), "unverified")
    guard.step()
    guard.step()
    refused(guard.reroute_traffic("POP-CORE", "AGG-CAMPUS", "L5-POP-HST"), "flapping")


def test_bad_arguments_are_refused():
    guard = Guardrails()
    refused(guard.apply_qos_policy(L1, "DROP_ALL"), "unknown mode")
    refused(guard.apply_qos_policy("NOPE", "CRITICAL_FIRST"), "unknown link")
    refused(guard.dispatch_field_alert("NOPE", "FIBER_CUT", "x", "y"), "unknown span")
    refused(guard.reroute_traffic("EDGE-SCHOOL", "POP-CORE", B1), "no protected span")


def test_unsafe_proposal_button_changes_nothing():
    app = App()
    app.trigger("rogue")
    assert app.guard.stats == {"actions": 0, "blocked": 2, "rollbacks": 0}


# ----- privacy and cloud models ----------------------------------------------


def test_no_real_name_survives_scrubbing():
    guard = settled([("snap", None)])
    outbound = json.dumps(scrub(guard.get_topology_health()))
    for name in list(NODES) + [l["link_id"] for l in LINKS]:
        assert name not in outbound
    assert unscrub(scrub(guard.get_topology_health())) == guard.get_topology_health()


class FakeClaude:
    """Stands in for the SDK client: one tool call, then a closing sentence."""

    def __init__(self):
        self.requests = []
        self.beta = SimpleNamespace(messages=self)

    def create(self, **request):
        self.requests.append(json.dumps(request, default=str))
        if len(self.requests) == 1:
            call = SimpleNamespace(
                type="tool_use", id="t1", name="reroute_traffic",
                input={"source": "NODE_01", "target": "NODE_02", "backup_link_id": "SPAN_02"},
            )
            return SimpleNamespace(stop_reason="tool_use", content=[call])
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="SPAN_01 is cut.")])


def test_claude_tool_calls_go_through_guardrails_with_aliases_only():
    guard = Guardrails()
    fake = FakeClaude()
    run([("snap", None)], guard=guard, agent=Agent(guard, claude=fake))
    assert guard.sim.routes == {L1: [B1]}
    assert guard.stats["actions"] == 1  # the rules safety net did not repeat the move
    assert alert_types(guard) == ["FIBER_CUT"]  # the net added what the model skipped
    for sent in fake.requests:
        assert "POP-CORE" not in sent and L1 not in sent
    assert any(L1 + " is cut." in e["message"] for e in guard.events)


def test_api_failures_fall_back_to_offline_rules():
    def broken(*_args, **_kwargs):
        raise TimeoutError("venue wifi")

    guard = Guardrails()
    claude = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=broken)))
    _, agent, _ = run([("snap", None)], guard=guard, agent=Agent(guard, gemini=broken, claude=claude))
    assert guard.sim.routes == {L1: [B1]}
    assert worst(guard) < 1.0
    assert agent.stats["fallbacks"] >= 2


def test_slow_model_is_cut_off_and_the_rules_finish():
    def slow(**_request):
        time.sleep(0.15)
        call = SimpleNamespace(type="tool_use", id="t", name="get_topology_health", input={})
        return SimpleNamespace(stop_reason="tool_use", content=[call])

    guard = Guardrails()
    agent = Agent(guard, claude=SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=slow))))
    agent.deadline_s = 0.2
    run([("snap", None)], ticks=6, guard=guard, agent=agent)
    assert guard.sim.routes == {L1: [B1]}
    assert agent.stats["model_calls"] == 2  # not the full six rounds
