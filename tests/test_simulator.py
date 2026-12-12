import pytest

from schema import validate_tick
from simulator import (
    BENT_RAMP_TICKS,
    LINKS,
    NODES,
    SCENARIOS,
    Simulator,
    run_scenario,
)

PRIMARY = "L1-POP-AGG"
BACKUP = "B1-POP-AGG"
OTHER_PRIMARY = "L2-AGG-SCH"


def _link(tick: dict, link_id: str) -> dict:
    return next(l for l in tick["topology"]["links"] if l["link_id"] == link_id)


def _fault_types(tick: dict) -> set:
    return {f["fault_type"] for f in tick["active_faults"]}


def _fault_links(tick: dict, fault_type: str) -> set:
    return {f["link_id"] for f in tick["active_faults"] if f["fault_type"] == fault_type}


# ----- baseline and structure ----------------------------------------------


def test_healthy_baseline_matches_prd():
    tick = validate_tick(Simulator().tick())
    assert tick["tick"] == 1
    assert tick["timestamp"] == "2026-12-10T19:54:00Z"
    assert tick["active_faults"] == []
    assert tick["routing_state"] == {"active_path": "PRIMARY", "qos_throttled": False}
    for link in tick["topology"]["links"]:
        assert link["status"] == "HEALTHY"
        assert link["tx_dbm"] == pytest.approx(-1.5)
        assert link["rx_dbm"] == pytest.approx(-3.0)
        assert link["crc_ber"] <= 1e-9
        assert link["packet_loss_pct"] < 0.05
        assert link["utilization_pct"] < 95.0


def test_topology_matches_the_isp_nodes_and_links():
    tick = Simulator().tick()
    assert tick["topology"]["nodes"] == list(NODES)
    assert [l["link_id"] for l in tick["topology"]["links"]] == [s["link_id"] for s in LINKS]
    roles = {l["link_id"]: l["role"] for l in tick["topology"]["links"]}
    assert roles[PRIMARY] == "primary"
    assert roles[BACKUP] == "backup"


def test_ticks_count_up_and_timestamps_advance_one_second():
    sim = Simulator()
    ticks = [sim.tick() for _ in range(3)]
    assert [t["tick"] for t in ticks] == [1, 2, 3]
    assert [t["timestamp"] for t in ticks] == [
        "2026-12-10T19:54:00Z",
        "2026-12-10T19:54:01Z",
        "2026-12-10T19:54:02Z",
    ]


def test_simulation_is_deterministic():
    def run():
        sim = Simulator()
        sim.inject("bend")
        sim.inject("saturate_backup")
        return [sim.tick() for _ in range(8)]

    assert run() == run()


# ----- the four judge scenarios --------------------------------------------


def test_clean_fiber_snap_drops_light_immediately_and_kills_the_span():
    ticks = run_scenario("clean_fiber_snap", ticks=5)
    for tick in ticks:
        validate_tick(tick)

    # Sudden, not gradual: the very first tick is already fully cut.
    first = _link(ticks[0], PRIMARY)
    assert first["rx_dbm"] == pytest.approx(-40.0)
    assert first["packet_loss_pct"] == pytest.approx(100.0)

    last = ticks[-1]
    cut = _link(last, PRIMARY)
    assert cut["status"] == "CUT"
    assert cut["rx_dbm"] == pytest.approx(-40.0)
    assert cut["packet_loss_pct"] == pytest.approx(100.0)
    assert _fault_types(last) == {"FIBER_CUT"}
    assert _fault_links(last, "FIBER_CUT") == {PRIMARY}

    # Unaffected spans stay healthy.
    for link in last["topology"]["links"]:
        if link["link_id"] != PRIMARY:
            assert link["status"] == "HEALTHY"


def test_traffic_surge_only_keeps_optics_healthy_but_congests_the_link():
    tick = validate_tick(run_scenario("traffic_surge_only", ticks=3)[-1])
    link = _link(tick, PRIMARY)

    assert link["status"] == "CONGESTED"
    assert link["utilization_pct"] > 95.0
    assert link["rx_dbm"] == pytest.approx(-3.0)
    assert link["tx_dbm"] == pytest.approx(-1.5)
    assert link["crc_ber"] <= 1e-9
    assert link["packet_loss_pct"] > 1.0
    assert link["latency_ms"] > 20.0
    assert _fault_types(tick) == {"TRAFFIC_SURGE"}


def test_degraded_bent_fiber_ramps_gradually_into_the_prd_band():
    ticks = run_scenario("degraded_bent_fiber", ticks=8)
    for tick in ticks:
        validate_tick(tick)
    series = [_link(t, PRIMARY) for t in ticks]

    rx = [l["rx_dbm"] for l in series]
    loss = [l["packet_loss_pct"] for l in series]
    ber = [l["crc_ber"] for l in series]

    # Gradual: optical power falls and loss rises monotonically, not a cliff.
    assert all(a >= b for a, b in zip(rx, rx[1:]))
    assert all(a <= b for a, b in zip(loss, loss[1:]))
    assert rx[0] > rx[-1]
    assert ber[0] < ber[-1]

    # The ramp completes at BENT_RAMP_TICKS and then holds.
    settled = series[BENT_RAMP_TICKS - 1]
    assert -24.0 <= settled["rx_dbm"] <= -18.0
    assert settled["crc_ber"] > 1e-5
    assert series[-1]["rx_dbm"] == pytest.approx(settled["rx_dbm"])

    final = series[-1]
    assert final["status"] == "DEGRADED"
    assert final["packet_loss_pct"] > 1.0
    assert final["packet_loss_pct"] < 100.0  # still carrying some traffic, not cut
    assert _fault_types(ticks[-1]) == {"FIBER_DEGRADATION"}
    assert _fault_links(ticks[-1], "FIBER_DEGRADATION") == {PRIMARY}


def test_saturated_backup_with_primary_cut_flags_both_faults():
    tick = validate_tick(run_scenario("saturated_backup", ticks=3)[-1])

    primary = _link(tick, PRIMARY)
    backup = _link(tick, BACKUP)
    assert primary["status"] == "CUT"
    assert primary["rx_dbm"] == pytest.approx(-40.0)

    # Backup is saturated but its optics are fine.
    assert backup["utilization_pct"] == pytest.approx(92.0)
    assert backup["status"] == "HEALTHY"
    assert backup["rx_dbm"] == pytest.approx(-3.0)

    assert _fault_types(tick) == {"FIBER_CUT", "BACKUP_SATURATED"}
    assert _fault_links(tick, "BACKUP_SATURATED") == {BACKUP}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_every_judge_scenario_emits_only_valid_ticks(name):
    for tick in run_scenario(name, ticks=12):
        validate_tick(tick)


# ----- fault triggers ------------------------------------------------------


def test_saturate_backup_alone_does_not_touch_the_primary():
    sim = Simulator()
    sim.inject("saturate_backup")
    tick = sim.tick()
    assert _link(tick, BACKUP)["utilization_pct"] == pytest.approx(92.0)
    assert _link(tick, PRIMARY)["utilization_pct"] == pytest.approx(42.0)
    assert _fault_types(tick) == {"BACKUP_SATURATED"}


def test_snap_on_a_named_link_leaves_other_spans_alone():
    sim = Simulator()
    sim.inject("snap", OTHER_PRIMARY)
    tick = sim.tick()
    assert _link(tick, OTHER_PRIMARY)["status"] == "CUT"
    assert _link(tick, PRIMARY)["status"] == "HEALTHY"
    assert _fault_links(tick, "FIBER_CUT") == {OTHER_PRIMARY}


def test_reset_clears_every_fault_and_keeps_the_clock_running():
    sim = Simulator()
    sim.inject("snap")
    sim.inject("saturate_backup")
    sim.tick()
    sim.inject("reset")
    tick = validate_tick(sim.tick())
    assert tick["tick"] == 2
    assert tick["active_faults"] == []
    assert _link(tick, PRIMARY)["status"] == "HEALTHY"
    assert _link(tick, BACKUP)["utilization_pct"] == pytest.approx(42.0)


def test_unknown_fault_or_link_is_rejected():
    sim = Simulator()
    with pytest.raises(ValueError):
        sim.inject("explode")
    with pytest.raises(ValueError):
        sim.inject("snap", "NOT-A-LINK")


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError):
        run_scenario("no_such_scenario")


# ----- live stream ---------------------------------------------------------


def test_stream_yields_valid_ticks_one_second_apart():
    pauses = []
    ticks = list(Simulator().stream(4, interval_s=1.0, sleep=pauses.append))
    assert [t["tick"] for t in ticks] == [1, 2, 3, 4]
    for tick in ticks:
        validate_tick(tick)
    # One pause between ticks, none before the first.
    assert pauses == [1.0, 1.0, 1.0]
