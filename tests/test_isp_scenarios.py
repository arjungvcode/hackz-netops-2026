"""The ISP-era fault scenarios, plus the evidence ladder behind them."""
import pytest

from agent import Agent
from baseline import compare
from confidence import classify
from guardrails import Guardrails
from main import App, chaos_faults
from schema import validate_tick
from simulator import Simulator

L1, B1, L2, L3, U1, U2 = "L1-POP-AGG", "B1-POP-AGG", "L2-AGG-SCH", "L3-AGG-HST", "U1-POP-NET", "U2-POP-NET"


def run(faults, ticks=40, guard=None, agent=None):
    guard = guard or Guardrails()
    agent = agent or Agent(guard)
    for fault, target in faults:
        guard.inject(fault, target)
    history = []
    for _ in range(ticks):
        agent.observe(validate_tick(guard.step()))
        history.append(dict(guard.sim.routes))
    return guard, agent, history


def types(guard):
    return [a["fault_type"] for a in guard.alerts]


def worst(guard):
    return guard.service_health()["worst_loss_pct"]


def changes(history, span):
    seen = [h.get(span) for h in history]
    return sum(a != b for a, b in zip([None] + seen, seen))


# ----- scenarios --------------------------------------------------------------


def test_conduit_cut_is_one_work_order_and_avoids_the_dead_backup():
    guard, _, _ = run([("conduit_cut", None)])
    assert types(guard) == ["CONDUIT_CUT"]
    assert guard.alerts[0]["span_id"] == "CONDUIT-A"
    assert guard.sim.routes == {L1: ["L5-POP-HST", L3]}  # B1 shares the conduit, so it is dead too
    assert worst(guard) < 1.0 and guard.stats["blocked"] == 0


def test_failing_laser_warns_before_it_fails_then_reroutes_and_asks_for_a_module_swap():
    guard, _, _ = run([("laser", None)])
    assert types(guard) == ["EARLY_WARNING", "FAILING_LASER"]  # the ticket came first
    assert guard.alerts[0]["tick"] < guard.alerts[1]["tick"]
    assert "module" in guard.alerts[1]["crew_action"]
    assert guard.sim.routes == {L1: [B1]}
    assert worst(guard) < 1.0


def test_dirty_connector_opens_a_ticket_and_changes_nothing():
    guard, _, _ = run([("dirty", None)])
    assert types(guard) == ["EARLY_WARNING"]
    assert guard.stats == {"actions": 0, "blocked": 0, "rollbacks": 0}
    assert guard.sim.routes == {} and guard.sim.qos == set()


def test_provider_outage_fails_over_with_no_truck():
    guard, _, _ = run([("transit_down", None)])
    assert guard.sim.routes == {U1: [U2]}
    assert types(guard) == ["UPSTREAM_OUTAGE"]
    assert "No truck" in guard.alerts[0]["crew_action"]
    assert worst(guard) < 1.0 and guard.sim.qos == set()


def test_uplink_ddos_is_shaped_not_rerouted():
    guard, _, _ = run([("ddos", None)])
    assert guard.sim.qos == {U1} and guard.sim.routes == {}
    assert types(guard) == ["CONGESTION"]
    assert worst(guard) < 1.0


def test_flapping_link_moves_once_and_stays_put():
    guard, _, history = run([("flap", None)], ticks=60)
    assert changes(history, L1) == 1
    assert guard.sim.routes == {L1: [B1]}
    assert "LINK_FLAPPING" in types(guard)
    assert worst(guard) < 1.0


def test_single_odd_reading_is_held_for_a_human_not_acted_on():
    guard, _, _ = run([("sensor_glitch", None)])
    assert guard.sim.routes == {} and guard.stats["actions"] == 0
    assert types(guard) == ["NEEDS_HUMAN"]
    assert len(guard.approvals) == 1 and guard.approvals[0]["tool"] == "reroute_traffic"
    assert worst(guard) < 1.0  # packets never stopped flowing


def test_a_human_can_approve_the_held_proposal():
    guard, _, _ = run([("sensor_glitch", None)])
    result = guard.approve(guard.approvals[0]["id"])
    assert result["ok"] and guard.sim.routes == {L1: [B1]}
    assert guard.approvals == [] and guard.audit[-1]["approved_by"] == "human"


def test_a_human_can_dismiss_it():
    guard, _, _ = run([("sensor_glitch", None)])
    assert guard.dismiss(guard.approvals[0]["id"])["ok"]
    assert guard.sim.routes == {} and guard.approvals == []


def test_an_unknown_approval_is_rejected():
    guard = Guardrails()
    assert guard.approve("AP-999")["ok"] is False and guard.dismiss("AP-999")["ok"] is False


@pytest.mark.parametrize("fault", [("snap", None), ("bend", None), ("flood", None), ("laser", None), ("transit_down", None)])
def test_receive_power_noise_does_not_break_recovery(fault):
    guard = Guardrails(Simulator(noise_db=0.4))
    guard, _, _ = run([fault], ticks=45, guard=guard)
    assert worst(guard) < 1.0


def test_noise_never_wakes_the_ai_on_a_healthy_network():
    guard = Guardrails(Simulator(noise_db=0.4))
    _, agent, _ = run([], ticks=120, guard=guard)
    assert agent.stats["escalations"] == 0 and guard.alerts == []


# ----- the evidence ladder ----------------------------------------------------


def link(**changes):
    base = {"link_id": "X", "source": "a", "target": "b", "role": "primary", "status": "HEALTHY", "tx_dbm": -1.5,
            "rx_dbm": -3.0, "crc_ber": 1e-12, "latency_ms": 2.4, "packet_loss_pct": 0.01, "utilization_pct": 42.0}
    return {**base, **changes}


def test_one_signal_asks_two_signals_act():
    assert classify(link(rx_dbm=-20.0))["tier"] == "ASK"
    assert classify(link(crc_ber=1e-3))["tier"] == "ASK"
    assert classify(link(rx_dbm=-20.0, crc_ber=1e-3))["tier"] == "ACT"
    assert classify(link(crc_ber=1e-3, packet_loss_pct=2.0))["tier"] == "ACT"


def test_cause_tells_the_stories_apart():
    assert classify(link(status="CUT", rx_dbm=-40.0, crc_ber=1.0, packet_loss_pct=100.0))["cause"] == "FIBER_CUT"
    assert classify(link(tx_dbm=-17.0, rx_dbm=-18.5, crc_ber=1e-6, packet_loss_pct=2.0))["cause"] == "FAILING_LASER"
    assert classify(link(packet_loss_pct=100.0))["cause"] == "UPSTREAM_OUTAGE"
    assert classify(link(utilization_pct=97.0, packet_loss_pct=4.0))["cause"] == "CONGESTION"
    assert classify(link(rx_dbm=-13.5, crc_ber=1e-7))["tier"] == "NOTIFY"
    assert classify(link())["tier"] == "NONE"


def test_confidence_comes_from_readings_not_from_a_model():
    assert classify(link(rx_dbm=-20.0))["score"] == 0.35
    assert classify(link(rx_dbm=-20.0, crc_ber=1e-3))["score"] == 0.7


def test_every_verdict_has_three_lines_of_evidence():
    for case in (link(status="CUT", rx_dbm=-40.0, crc_ber=1.0), link(rx_dbm=-20.0), link(packet_loss_pct=100.0),
                 link(utilization_pct=97.0, packet_loss_pct=4.0), link(rx_dbm=-13.5, crc_ber=1e-7)):
        assert len(classify(case)["evidence"]) == 3


# ----- extended chaos and the baseline ---------------------------------------


@pytest.mark.parametrize("seed", range(40))
def test_isp_chaos_is_safe_even_when_the_network_cannot_carry_everything(seed):
    guard, _, history = run(chaos_faults(seed, isp=True), ticks=70)
    for span in (L1, L2, L3, U1):
        assert changes(history, span) <= 3
        assert len({str(h.get(span)) for h in history[40:]}) == 1  # settled
    for path in guard.sim.routes.values():
        assert all(guard.sim.link_metrics(h)["status"] != "CUT" for h in path)
    for demand in guard.service_health()["demands"]:
        if demand["reachable"] and demand["loss_pct"] >= 1.0:  # whatever we cannot fix, a person has been told
            assert guard.alerts, f"{demand['span']} is lossy and nobody was told"


def test_system_beats_a_threshold_bot_on_surges_and_conduits_and_wastes_no_crews():
    rows = {r["case"]: r for r in compare()}
    for case in ("Traffic surge on main fibre", "DDoS on the internet uplink", "Whole conduit cut"):
        assert rows[case]["system"]["worst_loss"] < 1.0 <= rows[case]["bot"]["worst_loss"]
    assert sum(r["system_wasted_crews"] for r in rows.values()) == 0
    assert sum(r["bot_wasted_crews"] for r in rows.values()) > 0


# ----- the plain-English verdict ---------------------------------------------


def settle(app, faults, ticks=12):
    for fault in faults:
        app.trigger(fault)
    for _ in range(ticks):
        app.latest = validate_tick(app.guard.step())
        app.agent.observe(app.latest)
    return app.status()["verdict"]


def test_verdict_is_calm_when_healthy():
    verdict = settle(App(), [], 3)
    assert verdict["level"] == "ok" and verdict["tier"] == "NONE" and len(verdict["why"]) == 3


def test_verdict_explains_a_cut_in_plain_words():
    verdict = settle(App(), ["snap"])
    assert verdict["level"] == "crit" and "cut" in verdict["headline"] and "Traffic moved" in verdict["action"]
    assert len(verdict["why"]) == 3 and verdict["confidence"] == 1.0


def test_verdict_says_when_a_person_is_needed():
    verdict = settle(App(), ["sensor_glitch"])
    assert verdict["tier"] == "ASK" and "person" in verdict["action"]


def test_verdict_names_a_dark_site_not_three_cuts():
    verdict = settle(App(), ["node_down"])
    assert "lost power" in verdict["headline"]
