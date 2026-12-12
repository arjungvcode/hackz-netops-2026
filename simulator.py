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
import zlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, Iterator, List, Optional, Tuple

# A small ISP / campus network: one POP, one aggregation site, two customer edges, and the
# upstream transit provider. UPSTREAM is outside our control: we only ever see our side of it.
NODES: Tuple[str, ...] = ("POP-CORE", "AGG-CAMPUS", "EDGE-SCHOOL", "EDGE-HOSTEL", "UPSTREAM")
EXTERNAL_NODES: Tuple[str, ...] = ("UPSTREAM",)

LINKS: Tuple[Dict[str, str], ...] = (
    {"link_id": "L1-POP-AGG", "source": "POP-CORE", "target": "AGG-CAMPUS", "role": "primary"},
    {"link_id": "B1-POP-AGG", "source": "POP-CORE", "target": "AGG-CAMPUS", "role": "backup"},
    {"link_id": "L2-AGG-SCH", "source": "AGG-CAMPUS", "target": "EDGE-SCHOOL", "role": "primary"},
    {"link_id": "L3-AGG-HST", "source": "AGG-CAMPUS", "target": "EDGE-HOSTEL", "role": "primary"},
    {"link_id": "L4-SCH-HST", "source": "EDGE-SCHOOL", "target": "EDGE-HOSTEL", "role": "backup"},
    {"link_id": "L5-POP-HST", "source": "POP-CORE", "target": "EDGE-HOSTEL", "role": "backup"},
    {"link_id": "U1-POP-NET", "source": "POP-CORE", "target": "UPSTREAM", "role": "primary"},
    {"link_id": "U2-POP-NET", "source": "POP-CORE", "target": "UPSTREAM", "role": "backup"},
)

# Plain-English names for people who do not read link ids.
NODE_LABELS: Dict[str, str] = {
    "POP-CORE": "ISP point of presence", "AGG-CAMPUS": "Campus aggregation", "EDGE-SCHOOL": "School block",
    "EDGE-HOSTEL": "Hostel block", "UPSTREAM": "Upstream provider",
}
LINK_LABELS: Dict[str, str] = {
    "L1-POP-AGG": "main fibre POP to campus", "B1-POP-AGG": "backup fibre POP to campus",
    "L2-AGG-SCH": "campus to school fibre", "L3-AGG-HST": "campus to hostel fibre",
    "L4-SCH-HST": "school to hostel backup", "L5-POP-HST": "POP to hostel backup",
    "U1-POP-NET": "main internet circuit", "U2-POP-NET": "backup internet circuit",
}

# Shared-risk link groups: fibres that run through one physical conduit and so die together.
SRLGS: Dict[str, Tuple[str, ...]] = {"CONDUIT-A": ("L1-POP-AGG", "B1-POP-AGG")}

DEFAULT_FAULT_LINK = "L1-POP-AGG"
DEFAULT_BACKUP_LINK = "B1-POP-AGG"
DEFAULT_UPLINK = "U1-POP-NET"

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

# Failing laser: transmit power sinks while the fibre itself stays fine (loss budget unchanged).
LASER_TARGET_TX_DBM = -17.0
LASER_RAMP_TICKS = 8
LASER_BUDGET_DB = 1.5  # healthy tx - rx
LASER_END_BER = 1e-6
LASER_END_LOSS_PCT = 2.0

# Dirty connector: a slow, mild light loss that is still above the alarm limits.
DIRTY_RX_DBM = -13.5
DIRTY_CRC_BER = 1e-7
DIRTY_LOSS_PCT = 0.05

# Sensor misreading (DDM is only accurate to about +-3 dB): the reading is low, the traffic is fine.
GLITCH_RX_DBM = -19.5

# Upstream outage: our light is fine, the provider beyond it is not.
TRANSIT_LOSS_PCT = 100.0

# Flapping optic: three ticks down, three ticks up, repeating.
FLAP_PERIOD_TICKS = 3

# Traffic surge: optical power stays healthy, queues overflow.
SURGE_UTIL_PCT = 97.0
SURGE_LOSS_PCT = 4.0
SURGE_LATENCY_MS = 48.0

# Saturated backup edge case.
SATURATED_UTIL_PCT = 92.0
BACKUP_SATURATION_THRESHOLD_PCT = 90.0

# QoS sheds this share of a link's load (best-effort bulk traffic).
BULK_TRAFFIC_SHARE = 0.4

FAULT_NAMES = (
    "snap", "bend", "flood", "saturate_backup", "node_down", "brownout", "reset",
    "conduit_cut", "laser", "dirty", "transit_down", "flap", "sensor_glitch", "ddos",
)
DEFAULT_DEAD_NODE = "EDGE-HOSTEL"
DEFAULT_CONDUIT = "CONDUIT-A"
START_TIME = datetime(2026, 12, 10, 19, 54, 0, tzinfo=timezone.utc)


_TRUTH_LABELS = {
    "cut": "FIBER_CUT", "bent": "FIBER_DEGRADATION", "laser": "OPTICS_AGING", "dirty": "CONNECTOR_DIRTY",
    "transit": "TRANSIT_OUTAGE", "flap": "LINK_FLAPPING", "glitch": "SENSOR_DRIFT",
}


def _lerp(start: float, end: float, progress: float) -> float:
    return start + (end - start) * progress


@dataclass
class _LinkState:
    fault: Optional[str] = None  # physical: cut | bent | laser | dirty | transit | flap | glitch | None
    age: int = 0  # ticks since the current physical fault was injected
    util_pct: float = HEALTHY_UTIL_PCT  # the link's own offered load
    surge: bool = False
    latent: bool = False  # brownout: degrades only once rerouted traffic lands on it


class Simulator:
    """Stateful optical topology. Call ``tick()`` once per second."""

    def __init__(self, start_time: datetime = START_TIME, noise_db: float = 0.0, noise_seed: int = 7) -> None:
        self._start = start_time
        self.noise_db = noise_db  # optional +- uniform noise on the receive reading, like real DDM
        self._noise_seed = noise_seed
        self.tick_no = 0
        self._state: Dict[str, _LinkState] = {}
        self.reset()

    # ----- fault injection -------------------------------------------------

    def inject(self, fault: str, target: Optional[str] = None) -> None:
        """Apply a judge fault trigger. ``target`` is a link id (node name for ``node_down``).

        ``snap``, ``bend``, ``flood`` and the optical faults default to the primary span L1,
        ``transit_down`` and ``ddos`` to the upstream circuit U1, ``conduit_cut`` to CONDUIT-A,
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
            if node not in NODES or node in EXTERNAL_NODES:
                raise ValueError(f"unknown or external node {node!r}")
            for spec in LINKS:
                if node in (spec["source"], spec["target"]):
                    self.inject("snap", spec["link_id"])
        elif fault == "conduit_cut":
            group = target or DEFAULT_CONDUIT
            if group not in SRLGS:
                raise ValueError(f"unknown conduit {group!r}; expected one of {sorted(SRLGS)}")
            for link_id in SRLGS[group]:
                self.inject("snap", link_id)
        elif fault in ("flood", "ddos"):
            state = self._require(target or (DEFAULT_UPLINK if fault == "ddos" else DEFAULT_FAULT_LINK))
            state.surge = True
            state.util_pct = SURGE_UTIL_PCT
        elif fault == "transit_down":
            state = self._require(target or DEFAULT_UPLINK)
            state.age, state.fault = 0, "transit"
        else:
            state = self._require(target or DEFAULT_FAULT_LINK)
            state.age = 0
            state.fault = {
                "snap": "cut", "bend": "bent", "laser": "laser", "dirty": "dirty",
                "flap": "flap", "sensor_glitch": "glitch",
            }[fault]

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

    @staticmethod
    def _flap_down(state: _LinkState) -> bool:
        return state.age == 0 or ((state.age - 1) // FLAP_PERIOD_TICKS) % 2 == 0

    def _reading(self, state: _LinkState, fault: Optional[str], latent: bool = False) -> Optional[dict]:
        """What a fault does to the optical and packet readings, or None if the link looks fine."""
        if fault == "flap":
            fault = "cut" if self._flap_down(state) else None
        if fault == "cut":
            return dict(tx=HEALTHY_TX_DBM, rx=CUT_RX_DBM, ber=CUT_CRC_BER, latency=CUT_LATENCY_MS,
                        loss=CUT_LOSS_PCT, status="CUT", outage=False)
        if fault == "bent":
            progress = 1.0 if latent else min(state.age / BENT_RAMP_TICKS, 1.0)
            return dict(
                tx=HEALTHY_TX_DBM,
                rx=_lerp(HEALTHY_RX_DBM, BENT_TARGET_RX_DBM, progress),
                ber=_lerp(HEALTHY_CRC_BER, BENT_CRC_BER, progress),
                latency=_lerp(HEALTHY_LATENCY_MS, BENT_LATENCY_MS, progress),
                loss=_lerp(HEALTHY_LOSS_PCT, BENT_LOSS_PCT * (2 if latent else 1), progress),
                status="DEGRADED", outage=False,
            )
        if fault == "laser":
            progress = min(state.age / LASER_RAMP_TICKS, 1.0)
            tx = _lerp(HEALTHY_TX_DBM, LASER_TARGET_TX_DBM, progress)
            late = max(0.0, (progress - 0.75) / 0.25)  # errors only appear in the last quarter
            rx = tx - LASER_BUDGET_DB - 1.5  # healthy link loss is 1.5 dB
            return dict(
                tx=tx, rx=rx,
                ber=_lerp(HEALTHY_CRC_BER, LASER_END_BER, late),
                latency=HEALTHY_LATENCY_MS,
                loss=_lerp(HEALTHY_LOSS_PCT, LASER_END_LOSS_PCT, late),
                status="DEGRADED" if rx <= -18.0 else "HEALTHY", outage=False,
            )
        if fault == "dirty":
            return dict(tx=HEALTHY_TX_DBM, rx=DIRTY_RX_DBM, ber=DIRTY_CRC_BER, latency=HEALTHY_LATENCY_MS + 0.2,
                        loss=DIRTY_LOSS_PCT, status="DEGRADED", outage=False)
        if fault == "glitch":
            return dict(tx=HEALTHY_TX_DBM, rx=GLITCH_RX_DBM, ber=HEALTHY_CRC_BER, latency=HEALTHY_LATENCY_MS,
                        loss=HEALTHY_LOSS_PCT, status="HEALTHY", outage=False)
        if fault == "transit":
            return dict(tx=HEALTHY_TX_DBM, rx=HEALTHY_RX_DBM, ber=HEALTHY_CRC_BER, latency=CUT_LATENCY_MS,
                        loss=TRANSIT_LOSS_PCT, status="DEGRADED", outage=True)
        return None

    def physical_metrics(self, link_id: str) -> dict:
        """The link's own condition, ignoring where traffic is routed (and without noise)."""
        state = self._require(link_id)
        reading = self._reading(state, state.fault)
        if reading is None:
            return {"status": "OK", "tx_dbm": HEALTHY_TX_DBM, "rx_dbm": HEALTHY_RX_DBM,
                    "crc_ber": HEALTHY_CRC_BER, "outage": False}
        return {"status": "CUT" if reading["status"] == "CUT" else "OK", "tx_dbm": reading["tx"],
                "rx_dbm": reading["rx"], "crc_ber": reading["ber"], "outage": reading["outage"]}

    def repair(self) -> None:
        """Field crews fix every fault. Routing and QoS stay until guardrails restore them."""
        self._state = {spec["link_id"]: _LinkState() for spec in LINKS}

    def _noise(self, link_id: str) -> float:
        if not self.noise_db:
            return 0.0
        unit = zlib.crc32(f"{self._noise_seed}:{self.tick_no}:{link_id}".encode()) / 0xFFFFFFFF
        return (unit * 2 - 1) * self.noise_db

    def link_metrics(self, link_id: str) -> dict:
        """Current metrics for one link, without advancing time."""
        spec = next(s for s in LINKS if s["link_id"] == link_id)
        state = self._require(link_id)
        load = self.offered_load(link_id)
        if link_id in self.qos:
            load *= 1 - BULK_TRAFFIC_SHARE
        carrying = any(link_id in path for path in self.routes.values())
        latent = state.fault is None and state.latent and carrying
        reading = self._reading(state, state.fault or ("bent" if latent else None), latent)

        tx, rx, ber = HEALTHY_TX_DBM, HEALTHY_RX_DBM, HEALTHY_CRC_BER
        latency, loss = HEALTHY_LATENCY_MS, HEALTHY_LOSS_PCT
        status = "SELF_HEALED" if carrying or link_id in self.qos else "HEALTHY"
        if reading:
            tx, rx, ber, latency, loss = (reading[k] for k in ("tx", "rx", "ber", "latency", "loss"))
            if reading["status"] != "HEALTHY" or reading["rx"] == GLITCH_RX_DBM:
                status = reading["status"]
            elif carrying or link_id in self.qos:
                status = "SELF_HEALED"
        is_cut = reading is not None and reading["status"] == "CUT"

        # Queue overflow: a surge, or rerouted traffic pushing the link past 95%.
        if not is_cut and load > 95.0:
            overflow = max(SURGE_LOSS_PCT, (load - 100.0) / load * 100.0)
            loss = max(loss, overflow)
            latency = max(latency, SURGE_LATENCY_MS)
            if status != "DEGRADED":
                status = "CONGESTED"
        if not is_cut:
            rx += self._noise(link_id)

        return {
            "link_id": link_id,
            "source": spec["source"],
            "target": spec["target"],
            "role": spec["role"],
            "status": status,
            "tx_dbm": round(tx, 4),
            "rx_dbm": round(rx, 4),
            "crc_ber": ber,
            "latency_ms": round(latency, 4),
            "packet_loss_pct": round(min(loss, 100.0), 4),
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
            if state.fault in _TRUTH_LABELS:
                found.append(_TRUTH_LABELS[state.fault])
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
    "conduit_cut": (("conduit_cut", None),),
    "failing_laser": (("laser", None),),
    "dirty_connector": (("dirty", None),),
    "transit_outage": (("transit_down", None),),
    "link_flapping": (("flap", None),),
    "sensor_glitch": (("sensor_glitch", None),),
    "uplink_ddos": (("ddos", None),),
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
