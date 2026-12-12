import copy

import pytest

from schema import SchemaError, validate_tick

# The PRD's locked example tick, verbatim.
PRD_EXAMPLE = {
    "timestamp": "2026-12-10T19:54:00Z",
    "tick": 104,
    "topology": {
        "nodes": ["POP-CORE", "AGG-CAMPUS", "EDGE-SCHOOL", "EDGE-HOSTEL"],
        "links": [
            {
                "link_id": "L1-POP-AGG",
                "source": "POP-CORE",
                "target": "AGG-CAMPUS",
                "role": "primary",
                "status": "HEALTHY",
                "tx_dbm": -1.8,
                "rx_dbm": -3.2,
                "crc_ber": 1e-12,
                "latency_ms": 2.4,
                "packet_loss_pct": 0.01,
                "utilization_pct": 42.0,
            }
        ],
    },
    "active_faults": [],
    "routing_state": {"active_path": "PRIMARY", "qos_throttled": False},
}


def _valid() -> dict:
    return copy.deepcopy(PRD_EXAMPLE)


def _set_link(tick: dict, **changes) -> dict:
    tick["topology"]["links"][0].update(changes)
    return tick


def test_prd_example_is_valid():
    assert validate_tick(_valid()) == PRD_EXAMPLE


def test_fault_referencing_a_known_link_is_valid():
    tick = _valid()
    tick["active_faults"] = [{"link_id": "L1-POP-AGG", "fault_type": "FIBER_CUT"}]
    tick["routing_state"]["qos_throttled"] = True
    validate_tick(tick)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: t.pop("routing_state"),
        lambda t: t.__setitem__("extra", 1),
        lambda t: t.__setitem__("timestamp", "2026-12-10 19:54:00"),
        lambda t: t.__setitem__("tick", -1),
        lambda t: t.__setitem__("tick", True),
        lambda t: t["topology"].__setitem__("nodes", []),
        lambda t: t["topology"].__setitem__("nodes", ["POP-CORE", "POP-CORE"]),
        lambda t: _set_link(t, source="T9-GHOST"),
        lambda t: _set_link(t, target="POP-CORE"),
        lambda t: _set_link(t, role="tertiary"),
        lambda t: _set_link(t, status="OK"),
        lambda t: _set_link(t, tx_dbm=True),
        lambda t: _set_link(t, rx_dbm=float("nan")),
        lambda t: _set_link(t, crc_ber=1.5),
        lambda t: _set_link(t, crc_ber=-0.1),
        lambda t: _set_link(t, latency_ms=-2.0),
        lambda t: _set_link(t, packet_loss_pct=100.5),
        lambda t: _set_link(t, utilization_pct=-1.0),
        lambda t: _set_link(t, utilization_pct=101.0),
        lambda t: t["topology"]["links"][0].pop("crc_ber"),
        lambda t: t["topology"]["links"][0].__setitem__("bonus", 1),
        lambda t: t["active_faults"].append({"link_id": "NOPE", "fault_type": "FIBER_CUT"}),
        lambda t: t["active_faults"].append({"link_id": "L1-POP-AGG", "fault_type": "GREMLIN"}),
        lambda t: t["routing_state"].__setitem__("active_path", "SIDEWAYS"),
        lambda t: t["routing_state"].__setitem__("qos_throttled", "no"),
    ],
    ids=[
        "missing-routing_state",
        "extra-top-level-key",
        "bad-timestamp",
        "negative-tick",
        "bool-tick",
        "empty-nodes",
        "duplicate-nodes",
        "unknown-source-node",
        "self-loop",
        "bad-role",
        "bad-status",
        "bool-as-number",
        "nan-rx",
        "ber-above-1",
        "ber-negative",
        "negative-latency",
        "loss-above-100",
        "negative-utilization",
        "utilization-above-100",
        "missing-link-field",
        "extra-link-field",
        "fault-unknown-link",
        "fault-bad-type",
        "bad-active-path",
        "qos-not-bool",
    ],
)
def test_contract_violations_are_rejected(mutate):
    tick = _valid()
    mutate(tick)
    with pytest.raises(SchemaError):
        validate_tick(tick)


def test_duplicate_link_ids_are_rejected():
    tick = _valid()
    tick["topology"]["links"].append(copy.deepcopy(tick["topology"]["links"][0]))
    with pytest.raises(SchemaError, match="duplicate link_id"):
        validate_tick(tick)


def test_error_message_names_the_offending_field():
    tick = _valid()
    _set_link(tick, utilization_pct=120.0)
    with pytest.raises(SchemaError, match=r"utilization_pct"):
        validate_tick(tick)
