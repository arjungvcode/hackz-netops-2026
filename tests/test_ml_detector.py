import pytest

from agent import Agent
from guardrails import Guardrails
from main import App
from ml_detector import OpticalMLDetector

L1 = "L1-T1-T2"
T4_LINKS = {"L3-T2-T4", "L4-T3-T4", "L5-T1-T4"}


def flags(faults, ticks=20, agent=None):
    guard = Guardrails()
    agent = agent or Agent(guard)
    agent.guard = guard
    agent.observe(guard.step())
    for fault, target in faults:
        guard.inject(fault, target)
    for _ in range(ticks):
        agent.observe(guard.step())
    return [e["message"].split("flagged ")[1].split(" (")[0] for e in guard.events if e["stage"] == "ML_GATE"], guard


@pytest.mark.parametrize("faults, expected", [
    ([], set()),
    ([("saturate_backup", None)], set()),
    ([("snap", None)], {f"{L1}: FIBER_CUT"}),
    ([("bend", None)], {f"{L1}: BEND_GRAY_FAILURE"}),
    ([("flood", None)], {f"{L1}: CONGESTION_SURGE"}),
    ([("node_down", None)], {f"{link}: NODE_POWER_FAILURE" for link in T4_LINKS}),
    ([("node_down", "T3-EAST")], {"L2-T2-T3: NODE_POWER_FAILURE", "L4-T3-T4: NODE_POWER_FAILURE"}),
    ([("brownout", None), ("snap", None)], {f"{L1}: FIBER_CUT", "B1-T1-T2: BEND_GRAY_FAILURE"}),
])
def test_labels_match_simulator_faults_and_are_logged_once(faults, expected):
    pytest.importorskip("xgboost")
    found, _ = flags(faults)
    assert sorted(found) == sorted(expected)


def test_agent_still_heals_without_the_model(tmp_path):
    agent = Agent(Guardrails())
    agent.ml_detector = OpticalMLDetector(tmp_path / "missing.json")
    found, guard = flags([("snap", None)], agent=agent)
    assert found == [] and L1 in guard.sim.routes


def test_dashboard_badge_reports_whether_the_model_loaded(tmp_path):
    app = App()
    assert app.status()["ml"] is app.agent.ml_detector.is_ready
    app.agent.ml_detector = OpticalMLDetector(tmp_path / "missing.json")
    assert app.status()["ml"] is False
