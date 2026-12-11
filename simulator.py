"""Track 1 — deterministic optical topology simulator.

Emits one locked-contract telemetry snapshot per tick (see schema.py).
There is no randomness: the same sequence of injections and ticks always
produces the same output, which keeps the judge scenarios repeatable.

Run as a script to stream JSON lines at one tick per second:
    python simulator.py --ticks 30
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, Iterator, List, Optional, Tuple

NODES: Tuple[str, ...] = ("T1-CORE", "T2-NORTH", "T3-EAST", "T4-SOUTH")

LINKS: Tuple[Dict[str, str], ...] = (
    {"link_id": "L1-T1-T2", "source": "T1-CORE", "target": "T2-NORTH", "role": "primary"},
    {"link_id": "B1-T1-T2", "source": "T1-CORE", "target": "T2-NORTH", "role": "backup"},
    {"link_id": "L2-T2-T3", "source": "T2-NORTH", "target": "T3-EAST", "role": "primary"},
    {"link_id": "L3-T2-T4", "source": "T2-NORTH", "target": "T4-SOUTH", "role": "primary"},
    {"link_id": "L4-T3-T4", "source": "T3-EAST", "target": "T4-SOUTH", "role": "backup"},
    {"link_id": "L5-T1-T4", "source": "T1-CORE", "target": "T4-SOUTH", "role": "backup"},
)

DEFAULT_FAULT_LINK = "L1-T1-T2"
DEFAULT_BACKUP_LINK = "B1-T1-T2"

# Healthy baseline (PRD Track 1).
HEALTHY_TX_DBM = -1.5
HEALTHY_RX_DBM = -3.0
HEALTHY_CRC_BER = 1e-12
HEALTHY_LATENCY_MS = 2.4
HEALTHY_LOSS_PCT = 0.01
HEALTHY_UTIL_PCT = 42.0

# Clean fiber cut: sudden optical drop, total loss on the span.
CUT_RX_DBM = -40.0
CUT_CRC_BER = 1.0
CUT_LATENCY_MS = 500.0  # sentinel for a probe timeout
CUT_LOSS_PCT = 100.0

# Degraded / bent fiber: attenuation ramps in over BENT_RAMP_TICKS.
BENT_TARGET_RX_DBM = -21.0
BENT_RAMP_TICKS = 5
BENT_CRC_BER = 1e-4
BENT_LOSS_PCT = 3.0
BENT_LATENCY_MS = 8.0

# Traffic surge: optical power stays healthy, queues overflow.
SURGE_UTIL_PCT = 97.0
SURGE_LOSS_PCT = 4.0
SURGE_LATENCY_MS = 48.0

# Saturated backup edge case.
SATURATED_UTIL_PCT = 92.0
BACKUP_SATURATION_THRESHOLD_PCT = 90.0

# QoS sheds this share of a link's load (best-effort bulk traffic).
BULK_TRAFFIC_SHARE = 0.4

FAULT_NAMES = ("snap", "bend", "flood", "saturate_backup", "node_down", "brownout", "reset")
DEFAULT_DEAD_NODE = "T4-SOUTH"
START_TIME = datetime(2026, 12, 10, 19, 54, 0, tzinfo=timezone.utc)


def _lerp(start: float, end: float, progress: float) -> float:
    return start + (end - start) * progress


@dataclass
class _LinkState:
    fault: Optional[str] = None  # physical: "cut" | "bent" | None
    age: int = 0  # ticks since the current physical fault was injected
    util_pct: float = HEALTHY_UTIL_PCT  # the link's own offered load
    surge: bool = False
    latent: bool = False  # brownout: degrades only once rerouted traffic lands on it


class Simulator:
    """Stateful optical topology. Call ``tick()`` once per second."""

    def __init__(self, start_time: datetime = START_TIME) -> None:
        self._start = start_time
        self.tick_no = 0
        self._state: Dict[str, _LinkState] = {}
        self.reset()

    # ----- fault injection -------------------------------------------------

    def inject(self, fault: str, target: Optional[str] = None) -> None:
        """Apply a judge fault trigger. ``target`` is a link id (node name for ``node_down``).

        ``snap``, ``bend`` and ``flood`` default to the primary span L1,
        ``saturate_backup`` and ``brownout`` to the backup span B1.
        ``reset`` clears every fault, reroute and QoS policy.
        """
        if fault not in FAULT_NAMES:
            raise ValueError(f"unknown fault {fault!r}; expected one of {FAULT_NAMES}")
        if fault == "reset":
            self.reset()
        elif fault == "saturate_backup":
            self._require(target or DEFAULT_BACKUP_LINK).util_pct = SATURATED_UTIL_PCT
        elif fault == "brownout":
            self._require(target or DEFAULT_BACKUP_LINK).latent = True
        elif fault == "node_down":
            node = target or DEFAULT_DEAD_NODE
            if node not in NODES:
                raise ValueError(f"unknown node {node!r}")
            for spec in LINKS:
                if node in (spec["source"], spec["target"]):
                    self.inject("snap", spec["link_id"])
        elif fault == "flood":
            state = self._require(target or DEFAULT_FAULT_LINK)
            state.surge = True
            state.util_pct = SURGE_UTIL_PCT
        else:
            state = self._require(target or DEFAULT_FAULT_LINK)
            state.age = 0
            state.fault = "cut" if fault == "snap" else "bent"

    def reset(self) -> None:
        """Clear all faults and routing changes. The tick counter keeps running."""
        self._state = {spec["link_id"]: _LinkState() for spec in LINKS}
        self.routes: Dict[str, List[str]] = {}  # rerouted span -> link ids now carrying it
        self.qos: set = set()  # link ids shedding bulk traffic

    def _require(self, link_id: str) -> _LinkState:
        if link_id not in self._state:
            raise ValueError(f"unknown link_id {link_id!r}")
        return self._state[link_id]

    # ----- telemetry -------------------------------------------------------

    def offered_load(self, link_id: str) -> float:
        """Load on a link before QoS: its own traffic plus anything rerouted onto it."""
        own = 0.0 if link_id in self.routes else self._state[link_id].util_pct
        moved = sum(self._state[span].util_pct for span, path in self.routes.items() if link_id in path)
        return own + moved

    def own_load(self, link_id: str) -> float:
        return self._require(link_id).util_pct

    def physical_metrics(self, link_id: str) -> dict:
        """The fibre's own condition, ignoring where traffic is routed."""
        state = self._require(link_id)
        status = "CUT" if state.fault == "cut" else "OK"
        bent = state.fault == "bent"
        return {
            "status": status,
            "rx_dbm": CUT_RX_DBM if status == "CUT" else BENT_TARGET_RX_DBM if bent else HEALTHY_RX_DBM,
            "crc_ber": BENT_CRC_BER if bent else HEALTHY_CRC_BER,
        }

    def repair(self) -> None:
        """Field crews fix every fault. Routing and QoS stay until guardrails restore them."""
        self._state = {spec["link_id"]: _LinkState() for spec in LINKS}

    def link_metrics(self, link_id: str) -> dict:
        """Current metrics for one link, without advancing time."""
        spec = next(s for s in LINKS if s["link_id"] == link_id)
        state = self._require(link_id)
        load = self.offered_load(link_id)
        if link_id in self.qos:
            load *= 1 - BULK_TRAFFIC_SHARE
        carrying = any(link_id in path for path in self.routes.values())
        fault = state.fault or ("bent" if state.latent and carrying else None)

        rx, ber = HEALTHY_RX_DBM, HEALTHY_CRC_BER
        latency, loss = HEALTHY_LATENCY_MS, HEALTHY_LOSS_PCT
        status = "SELF_HEALED" if carrying or link_id in self.qos else "HEALTHY"

        if fault == "cut":
            rx, ber = CUT_RX_DBM, CUT_CRC_BER
            latency, loss = CUT_LATENCY_MS, CUT_LOSS_PCT
            status = "CUT"
        elif fault == "bent":
            latent = state.fault is None
            progress = 1.0 if latent else min(state.age / BENT_RAMP_TICKS, 1.0)
            rx = _lerp(HEALTHY_RX_DBM, BENT_TARGET_RX_DBM, progress)
            ber = _lerp(HEALTHY_CRC_BER, BENT_CRC_BER, progress)
            latency = _lerp(HEALTHY_LATENCY_MS, BENT_LATENCY_MS, progress)
            loss = _lerp(HEALTHY_LOSS_PCT, BENT_LOSS_PCT * (2 if latent else 1), progress)
            status = "DEGRADED"

        # Queue overflow: a surge, or rerouted traffic pushing the link past 95%.
        if fault != "cut" and load > 95.0:
            overflow = max(SURGE_LOSS_PCT, (load - 100.0) / load * 100.0)
            loss = max(loss, overflow)
            latency = max(latency, SURGE_LATENCY_MS)
            if status != "DEGRADED":
                status = "CONGESTED"

        return {
            "link_id": link_id,
            "source": spec["source"],
            "target": spec["target"],
            "role": spec["role"],
            "status": status,
            "tx_dbm": HEALTHY_TX_DBM,
            "rx_dbm": round(rx, 4),
            "crc_ber": ber,
            "latency_ms": round(latency, 4),
            "packet_loss_pct": round(loss, 4),
            "utilization_pct": round(min(load, 100.0), 4),
        }

    def snapshot(self) -> dict:
        """Contract-conformant view of the current state, without advancing time."""
        links = [self.link_metrics(spec["link_id"]) for spec in LINKS]
        active_faults: List[dict] = []
        for spec in LINKS:
            link_id = spec["link_id"]
            state = self._state[link_id]
            found = []
            if state.fault == "cut":
                found.append("FIBER_CUT")
            elif state.fault == "bent":
                found.append("FIBER_DEGRADATION")
            if state.surge:
                found.append("TRAFFIC_SURGE")
            if spec["role"] == "backup" and state.util_pct >= BACKUP_SATURATION_THRESHOLD_PCT:
                found.append("BACKUP_SATURATED")
            active_faults += [{"link_id": link_id, "fault_type": f} for f in found]

        stamp = self._start + timedelta(seconds=max(self.tick_no - 1, 0))
        return {
            "timestamp": stamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tick": self.tick_no,
            "topology": {"nodes": list(NODES), "links": links},
            "active_faults": active_faults,
            "routing_state": {
                "active_path": "BACKUP" if self.routes else "PRIMARY",
                "qos_throttled": bool(self.qos),
            },
        }

    def tick(self) -> dict:
        """Advance one second and return a contract-conformant snapshot."""
        self.tick_no += 1
        for state in self._state.values():
            if state.fault is not None:
                state.age += 1
        return self.snapshot()

    def stream(
        self,
        n_ticks: Optional[int] = None,
        interval_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Iterator[dict]:
        """Yield one snapshot per tick, pausing ``interval_s`` between ticks.

        ``n_ticks=None`` streams forever. ``sleep`` is injectable for tests.
        """
        counter = itertools.count() if n_ticks is None else range(n_ticks)
        for index in counter:
            if index:
                sleep(interval_s)
            yield self.tick()


# ----- judge scenarios ----------------------------------------------------

SCENARIOS: Dict[str, Tuple[Tuple[str, Optional[str]], ...]] = {
    "clean_fiber_snap": (("snap", None),),
    "traffic_surge_only": (("flood", None),),
    "degraded_bent_fiber": (("bend", None),),
    "saturated_backup": (("saturate_backup", None), ("snap", None)),
}


def run_scenario(name: str, ticks: int = 10) -> List[dict]:
    """Run one named judge scenario from a fresh simulator and return its ticks."""
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; expected one of {sorted(SCENARIOS)}")
    sim = Simulator()
    for fault, link_id in SCENARIOS[name]:
        sim.inject(fault, link_id)
    return [sim.tick() for _ in range(ticks)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream optical telemetry as JSON lines.")
    parser.add_argument("--ticks", type=int, default=None, help="number of ticks (default: forever)")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between ticks")
    args = parser.parse_args()
    for snapshot in Simulator().stream(args.ticks, args.interval):
        print(json.dumps(snapshot), flush=True)


if __name__ == "__main__":
    main()
