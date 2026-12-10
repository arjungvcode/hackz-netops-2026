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

FAULT_NAMES = ("snap", "bend", "flood", "saturate_backup", "reset")
START_TIME = datetime(2026, 12, 10, 19, 54, 0, tzinfo=timezone.utc)


def _lerp(start: float, end: float, progress: float) -> float:
    return start + (end - start) * progress


@dataclass
class _LinkState:
    fault: Optional[str] = None  # "cut" | "bent" | "surge" | None
    age: int = 0  # ticks since the current fault was injected
    util_pct: float = HEALTHY_UTIL_PCT


class Simulator:
    """Stateful optical topology. Call ``tick()`` once per second."""

    def __init__(self, start_time: datetime = START_TIME) -> None:
        self._start = start_time
        self.tick_no = 0
        self._state: Dict[str, _LinkState] = {}
        self.reset()

    # ----- fault injection -------------------------------------------------

    def inject(self, fault: str, link_id: Optional[str] = None) -> None:
        """Apply a judge fault trigger.

        ``snap``, ``bend`` and ``flood`` default to the primary span L1.
        ``saturate_backup`` defaults to the backup span B1.
        ``reset`` clears every fault and restores baseline utilisation.
        """
        if fault not in FAULT_NAMES:
            raise ValueError(f"unknown fault {fault!r}; expected one of {FAULT_NAMES}")
        if fault == "reset":
            self.reset()
            return
        if fault == "saturate_backup":
            self._require(link_id or DEFAULT_BACKUP_LINK).util_pct = SATURATED_UTIL_PCT
            return

        state = self._require(link_id or DEFAULT_FAULT_LINK)
        state.age = 0
        if fault == "snap":
            state.fault = "cut"
        elif fault == "bend":
            state.fault = "bent"
        elif fault == "flood":
            state.fault = "surge"
            state.util_pct = SURGE_UTIL_PCT

    def reset(self) -> None:
        """Clear all faults. The tick counter keeps running."""
        self._state = {spec["link_id"]: _LinkState() for spec in LINKS}

    def _require(self, link_id: str) -> _LinkState:
        if link_id not in self._state:
            raise ValueError(f"unknown link_id {link_id!r}")
        return self._state[link_id]

    # ----- telemetry -------------------------------------------------------

    def tick(self) -> dict:
        """Advance one second and return a contract-conformant snapshot."""
        self.tick_no += 1
        links: List[dict] = []
        active_faults: List[dict] = []

        for spec in LINKS:
            link_id = spec["link_id"]
            state = self._state[link_id]
            if state.fault is not None:
                state.age += 1
            link = self._link_metrics(spec, state)
            links.append(link)

            if state.fault == "cut":
                active_faults.append({"link_id": link_id, "fault_type": "FIBER_CUT"})
            elif state.fault == "bent":
                active_faults.append({"link_id": link_id, "fault_type": "FIBER_DEGRADATION"})
            elif state.fault == "surge":
                active_faults.append({"link_id": link_id, "fault_type": "TRAFFIC_SURGE"})
            if spec["role"] == "backup" and state.util_pct >= BACKUP_SATURATION_THRESHOLD_PCT:
                active_faults.append({"link_id": link_id, "fault_type": "BACKUP_SATURATED"})

        return {
            "timestamp": (self._start + timedelta(seconds=self.tick_no - 1)).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "tick": self.tick_no,
            "topology": {"nodes": list(NODES), "links": links},
            "active_faults": active_faults,
            # Routing is owned by guardrails.py; the simulator reports the default path.
            "routing_state": {"active_path": "PRIMARY", "qos_throttled": False},
        }

    @staticmethod
    def _link_metrics(spec: Dict[str, str], state: _LinkState) -> dict:
        tx = HEALTHY_TX_DBM
        rx = HEALTHY_RX_DBM
        ber = HEALTHY_CRC_BER
        latency = HEALTHY_LATENCY_MS
        loss = HEALTHY_LOSS_PCT
        status = "HEALTHY"

        if state.fault == "cut":
            rx = CUT_RX_DBM
            ber = CUT_CRC_BER
            latency = CUT_LATENCY_MS
            loss = CUT_LOSS_PCT
            status = "CUT"
        elif state.fault == "bent":
            progress = min(state.age / BENT_RAMP_TICKS, 1.0)
            rx = _lerp(HEALTHY_RX_DBM, BENT_TARGET_RX_DBM, progress)
            ber = _lerp(HEALTHY_CRC_BER, BENT_CRC_BER, progress)
            latency = _lerp(HEALTHY_LATENCY_MS, BENT_LATENCY_MS, progress)
            loss = _lerp(HEALTHY_LOSS_PCT, BENT_LOSS_PCT, progress)
            status = "DEGRADED"
        elif state.fault == "surge":
            loss = SURGE_LOSS_PCT
            latency = SURGE_LATENCY_MS
            status = "CONGESTED"

        return {
            "link_id": spec["link_id"],
            "source": spec["source"],
            "target": spec["target"],
            "role": spec["role"],
            "status": status,
            "tx_dbm": round(tx, 4),
            "rx_dbm": round(rx, 4),
            "crc_ber": ber,
            "latency_ms": round(latency, 4),
            "packet_loss_pct": round(loss, 4),
            "utilization_pct": round(state.util_pct, 4),
        }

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
