"""Change control: freeze, budget, rehearsal, audit trail, shared risk."""
import guardrails
from agent import Agent
from guardrails import Guardrails
from main import App
from schema import validate_tick

L1, B1, L2 = "L1-POP-AGG", "B1-POP-AGG", "L2-AGG-SCH"


def run(guard, faults, ticks=20):
    agent = Agent(guard)
    for fault, target in faults:
        guard.inject(fault, target)
    for _ in range(ticks):
        agent.observe(validate_tick(guard.step()))
    return agent


def test_change_freeze_turns_every_fix_into_a_proposal():
    guard = Guardrails()
    guard.set_freeze(True)
    run(guard, [("snap", None)])
    assert guard.sim.routes == {} and guard.stats["actions"] == 0
    assert len(guard.approvals) == 1 and "freeze" in guard.approvals[0]["reason"]
    assert guard.approve(guard.approvals[0]["id"])["ok"]
    assert guard.sim.routes == {L1: [B1]}


def test_an_approval_still_has_to_pass_every_other_check():
    guard = Guardrails()
    guard.set_freeze(True)
    run(guard, [("snap", L1), ("snap", B1)])  # backup is dead too
    guard.reroute_traffic("POP-CORE", "AGG-CAMPUS", B1)
    guard.approvals.append({"id": "AP-X", "tool": "reroute_traffic", "target": L1, "reason": "x", "tick": 0,
                            "args": {"source": "POP-CORE", "target": "AGG-CAMPUS", "backup_link_id": B1}})
    result = guard.approve("AP-X")
    assert result["ok"] is False and "dual-path lockout" in result["detail"]


def test_asking_again_does_not_pile_up_proposals_or_noise():
    guard = Guardrails()
    guard.set_freeze(True)
    run(guard, [("snap", None)], ticks=30)
    assert len(guard.approvals) == 1
    assert sum(e["message"].startswith("NEEDS HUMAN") for e in guard.events) == 1


def test_freeze_off_restores_automatic_fixes():
    guard = Guardrails()
    guard.set_freeze(True)
    guard.set_freeze(False)
    run(guard, [("snap", None)])
    assert guard.sim.routes == {L1: [B1]}


def test_network_wide_change_budget_stops_a_runaway(monkeypatch):
    monkeypatch.setattr(guardrails, "CHANGE_BUDGET", 1)
    guard = Guardrails()
    run(guard, [("snap", L1), ("snap", L2)], ticks=15)
    assert guard.stats["actions"] == 1
    assert any("change budget" in e["message"] for e in guard.events)


def test_change_budget_frees_up_after_the_window(monkeypatch):
    monkeypatch.setattr(guardrails, "CHANGE_BUDGET", 1)
    guard = Guardrails()
    guard.inject("snap", L1)
    guard.step()
    assert guard.reroute_traffic("POP-CORE", "AGG-CAMPUS", B1)["ok"]
    for _ in range(guardrails.CHANGE_WINDOW_TICKS + 1):
        guard.step()
    assert guard._change_budget_used() == 0


def test_rehearsal_predicts_overload_before_it_happens():
    guard = Guardrails()
    guard.inject("saturate_backup")
    guard.step()
    twin = guard._rehearse(lambda sim: sim.routes.__setitem__(L1, [B1]), [B1])
    assert twin["loss_pct"] >= 1.0
    assert guard.sim.routes == {}  # the real network was never touched


def test_a_rehearsal_worse_than_doing_nothing_blocks_the_change(monkeypatch):
    guard = Guardrails()
    guard.inject("bend")
    for _ in range(6):
        guard.step()
    monkeypatch.setattr(guard, "_rehearse", lambda *_: {"loss_pct": 7.0, "rtt_ms": 9.0, "hops": 1})
    result = guard.reroute_traffic("POP-CORE", "AGG-CAMPUS", B1)
    assert result["ok"] is False and "rehearsal" in result["detail"]


def test_audit_trail_records_what_why_and_the_rehearsal():
    guard = Guardrails()
    run(guard, [("snap", None)])
    applied = [a for a in guard.audit if a["decision"] == "APPLIED"]
    assert applied[0]["tool"] == "reroute_traffic" and applied[0]["cause"] == "FIBER_CUT"
    assert applied[0]["confidence"] == 1.0 and applied[0]["rehearsal"]["loss_pct"] < 1.0
    assert applied[0]["approved_by"] == "policy"
    assert [a["id"] for a in guard.audit] == sorted(a["id"] for a in guard.audit)


def test_audit_trail_records_blocked_ai_proposals():
    app = App()
    app.trigger("rogue")
    blocked = [a for a in app.guard.audit if a["decision"] == "BLOCKED"]
    assert len(blocked) == 2


def test_probe_measures_the_path_the_fix_is_judged_by():
    guard = Guardrails()
    guard.inject("snap")
    guard.step()
    assert guard.probe([L1])["loss_pct"] == 100.0
    assert guard.probe([B1])["loss_pct"] < 1.0


def test_shared_conduit_is_flagged_on_the_backup():
    guard = Guardrails()
    guard.inject("snap")
    guard.step()
    alternates = guard.get_topology_health()["spans"][L1]["alternates"]
    assert alternates[0]["backup_link_id"] == B1 and alternates[0]["shared_risk"] == ["CONDUIT-A"]
    assert alternates[1]["shared_risk"] == []


def test_dispatch_accepts_a_conduit_id():
    guard = Guardrails()
    assert guard.dispatch_field_alert("CONDUIT-A", "CONDUIT_CUT", "x", "y")["ok"]
