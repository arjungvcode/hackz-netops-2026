"""Locked JSON telemetry contract shared by all four tracks.

Every simulator tick must pass ``validate_tick``. Validation is strict: missing,
extra, or wrongly typed fields are rejected, so a contract break fails loudly
in the tests rather than quietly in the dashboard.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, NoReturn

LINK_ROLES = frozenset({"primary", "backup"})
LINK_STATUSES = frozenset({"HEALTHY", "DEGRADED", "CUT", "CONGESTED", "SELF_HEALED"})
ACTIVE_PATHS = frozenset({"PRIMARY", "BACKUP"})
FAULT_TYPES = frozenset(
    {
        "FIBER_CUT", "FIBER_DEGRADATION", "TRAFFIC_SURGE", "BACKUP_SATURATED",
        "OPTICS_AGING", "CONNECTOR_DIRTY", "TRANSIT_OUTAGE", "LINK_FLAPPING", "SENSOR_DRIFT",
    }
)

TOP_LEVEL_KEYS = frozenset(
    {"timestamp", "tick", "topology", "active_faults", "routing_state"}
)
TOPOLOGY_KEYS = frozenset({"nodes", "links"})
LINK_KEYS = frozenset(
    {
        "link_id",
        "source",
        "target",
        "role",
        "status",
        "tx_dbm",
        "rx_dbm",
        "crc_ber",
        "latency_ms",
        "packet_loss_pct",
        "utilization_pct",
    }
)
FAULT_KEYS = frozenset({"link_id", "fault_type"})
ROUTING_KEYS = frozenset({"active_path", "qos_throttled"})

_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class SchemaError(ValueError):
    """Raised when a telemetry tick violates the locked contract."""


def _fail(path: str, message: str) -> NoReturn:
    raise SchemaError(f"{path}: {message}")


def _check_keys(obj: Any, expected: frozenset, path: str) -> None:
    if not isinstance(obj, Mapping):
        _fail(path, "expected an object")
    missing = expected - obj.keys()
    extra = obj.keys() - expected
    if missing:
        _fail(path, f"missing keys {sorted(missing)}")
    if extra:
        _fail(path, f"unexpected keys {sorted(extra)}")


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _check_number(value: Any, path: str, lo: float, hi: float) -> None:
    if not _is_number(value):
        _fail(path, f"expected a finite number, got {value!r}")
    if not lo <= value <= hi:
        _fail(path, f"{value} is outside [{lo}, {hi}]")


def _check_enum(value: Any, allowed: frozenset, path: str) -> None:
    if value not in allowed:
        _fail(path, f"{value!r} is not one of {sorted(allowed)}")


def _check_nonempty_str(value: Any, path: str) -> None:
    if not isinstance(value, str) or not value:
        _fail(path, f"expected a non-empty string, got {value!r}")


def _validate_link(link: Any, path: str, nodes: list) -> str:
    _check_keys(link, LINK_KEYS, path)
    _check_nonempty_str(link["link_id"], f"{path}.link_id")
    for end in ("source", "target"):
        if link[end] not in nodes:
            _fail(f"{path}.{end}", f"unknown node {link[end]!r}")
    if link["source"] == link["target"]:
        _fail(path, "source and target must differ")
    _check_enum(link["role"], LINK_ROLES, f"{path}.role")
    _check_enum(link["status"], LINK_STATUSES, f"{path}.status")
    _check_number(link["tx_dbm"], f"{path}.tx_dbm", -math.inf, math.inf)
    _check_number(link["rx_dbm"], f"{path}.rx_dbm", -math.inf, math.inf)
    _check_number(link["crc_ber"], f"{path}.crc_ber", 0.0, 1.0)
    _check_number(link["latency_ms"], f"{path}.latency_ms", 0.0, math.inf)
    _check_number(link["packet_loss_pct"], f"{path}.packet_loss_pct", 0.0, 100.0)
    _check_number(link["utilization_pct"], f"{path}.utilization_pct", 0.0, 100.0)
    return link["link_id"]


def validate_tick(tick: Any) -> Mapping:
    """Validate one telemetry tick against the locked contract.

    Returns the tick unchanged on success so calls can be chained.
    Raises ``SchemaError`` with the offending field path on failure.
    """
    _check_keys(tick, TOP_LEVEL_KEYS, "tick")

    timestamp = tick["timestamp"]
    if not isinstance(timestamp, str) or not _TIMESTAMP_RE.match(timestamp):
        _fail("timestamp", f"expected YYYY-MM-DDTHH:MM:SSZ, got {timestamp!r}")

    counter = tick["tick"]
    if not isinstance(counter, int) or isinstance(counter, bool) or counter < 0:
        _fail("tick", f"expected a non-negative integer, got {counter!r}")

    topology = tick["topology"]
    _check_keys(topology, TOPOLOGY_KEYS, "topology")

    nodes = topology["nodes"]
    if not isinstance(nodes, list) or not nodes:
        _fail("topology.nodes", "expected a non-empty list")
    for node in nodes:
        _check_nonempty_str(node, "topology.nodes[]")
    if len(set(nodes)) != len(nodes):
        _fail("topology.nodes", "node names must be unique")

    links = topology["links"]
    if not isinstance(links, list):
        _fail("topology.links", "expected a list")
    link_ids: set = set()
    for index, link in enumerate(links):
        link_id = _validate_link(link, f"topology.links[{index}]", nodes)
        if link_id in link_ids:
            _fail(f"topology.links[{index}].link_id", f"duplicate link_id {link_id!r}")
        link_ids.add(link_id)

    faults = tick["active_faults"]
    if not isinstance(faults, list):
        _fail("active_faults", "expected a list")
    for index, fault in enumerate(faults):
        path = f"active_faults[{index}]"
        _check_keys(fault, FAULT_KEYS, path)
        if fault["link_id"] not in link_ids:
            _fail(f"{path}.link_id", f"unknown link {fault['link_id']!r}")
        _check_enum(fault["fault_type"], FAULT_TYPES, f"{path}.fault_type")

    routing = tick["routing_state"]
    _check_keys(routing, ROUTING_KEYS, "routing_state")
    _check_enum(routing["active_path"], ACTIVE_PATHS, "routing_state.active_path")
    if not isinstance(routing["qos_throttled"], bool):
        _fail("routing_state.qos_throttled", "expected a boolean")

    return tick
