"""Track 3: the only code allowed to change routing or QoS.

Whatever proposes an action (Claude, the offline rules, a rogue script), it
passes the same checks here, is verified two ticks later, and is rolled back
if it made things worse.
"""
from __future__ import annotations

import copy
import threading
from collections import deque
from typing import Dict, List, Optional

from confidence import ACT_THRESHOLD, ASK_CAUSES, REROUTE_CAUSES, classify
from simulator import BULK_TRAFFIC_SHARE, EXTERNAL_NODES, LINKS, NODES, SRLGS, Simulator

CAPACITY_LIMIT_PCT = 90.0
SLA_LOSS_PCT = 1.0
VERIFY_AFTER_TICKS = 2
STABLE_TICKS_BEFORE_RESTORE = 15
MAX_ACTIONS_PER_INCIDENT = 2
QOS_MODES = ("CRITICAL_FIRST", "EMERGENCY_VOICE_FIRST")
ALERT_TYPES = (
    "FIBER_CUT", "BENT_FIBER", "CONGESTION", "NODE_POWER_FAILURE", "ESCALATION",
    "CONDUIT_CUT", "FAILING_LASER", "UPSTREAM_OUTAGE", "LINK_FLAPPING", "EARLY_WARNING", "NEEDS_HUMAN",
)
CHANGE_BUDGET = 10  # network-wide cap on automatic changes per window: a runaway loop cannot rewrite the network
CHANGE_WINDOW_TICKS = 60
SLA_RTT_MS = 100.0
FLAP_WINDOW = 12
FLAP_TRANSITIONS = 3

SPECS = {spec["link_id"]: spec for spec in LINKS}
SPANS = tuple(s["link_id"] for s in LINKS if s["role"] == "primary")  # protected traffic


def physically_ok(link: dict) -> bool:
    return (
        link["status"] != "CUT" and link["rx_dbm"] > -18.0 and link["crc_ber"] < 1e-5
        and not link.get("outage", False)
    )


def link_usable(link: dict) -> bool:
    """Fit to carry traffic: healthy light and not blackholing packets (an upstream outage keeps its light)."""
    return physically_ok(link) and link["packet_loss_pct"] < 50.0


def alternate_paths(span: str) -> List[List[str]]:
    """Every loop-free path between the span's endpoints that avoids it, shortest first."""
    start, goal = SPECS[span]["source"], SPECS[span]["target"]
    found: List[List[str]] = []

    def walk(node: str, visited: set, path: List[str]) -> None:
        if node == goal:
            found.append(path)
            return
        for link_id, spec in SPECS.items():
            ends = (spec["source"], spec["target"])
            if link_id == span or node not in ends:
                continue
            other = ends[1] if ends[0] == node else ends[0]
            if other not in visited:
                walk(other, visited | {other}, path + [link_id])

    walk(start, {start}, [])
    return sorted(found, key=len)


class Guardrails:
    def __init__(self, sim: Optional[Simulator] = None) -> None:
        self.sim = sim or Simulator()
        self.lock = threading.RLock()
        self.events: deque = deque(maxlen=200)
        self.audit: deque = deque(maxlen=100)
        self._seq = 0
        self._audit_seq = 0
        self.freeze = False
        self._ctx: dict = {}
        self._clear()

    def _clear(self) -> None:
        self.pending: List[dict] = []
        self.approvals: List[dict] = []
        self.proposed_total = 0
        self._approval_seq = 0
        self.change_ticks: deque = deque()
        self._down_hist: Dict[str, deque] = {}
        self.failed: Dict[str, set] = {}  # span -> paths that did not verify
        self.actions: Dict[str, int] = {}
        self.stable: Dict[tuple, int] = {}
        self.alerts: List[dict] = []
        self.stats = {"actions": 0, "blocked": 0, "rollbacks": 0}
        self.outage_started: Optional[int] = None
        self.last_recovery_ticks: Optional[int] = None

    def log(self, stage: str, message: str, level: str = "info") -> None:
        with self.lock:
            self._seq += 1
            self.events.append(
                {"id": self._seq, "tick": self.sim.tick_no, "stage": stage, "level": level, "message": message}
            )

    # ----- clock and fault triggers ----------------------------------------

    def step(self) -> dict:
        """Advance one tick: verify pending actions, restore healed primaries."""
        with self.lock:
            self.sim.tick()
            self._track_flaps()
            self._verify()
            self._restore()
            worst = self.service_health()["worst_loss_pct"]
            if worst >= SLA_LOSS_PCT and self.outage_started is None:
                self.outage_started = self.sim.tick_no
            elif worst < SLA_LOSS_PCT and self.outage_started is not None:
                self.last_recovery_ticks = self.sim.tick_no - self.outage_started
                self.outage_started = None
                self.log("VERIFY", f"Service back under {SLA_LOSS_PCT}% loss after {self.last_recovery_ticks}s", "ok")
            return self.sim.snapshot()

    def inject(self, fault: str, target: Optional[str] = None) -> None:
        with self.lock:
            self.sim.inject(fault, target)
            if fault == "reset":
                self._clear()
            self.log("FAULT", f"Judge trigger: {fault}" + (f" on {target}" if target else ""), "warn")

    # ----- tool 1 ------------------------------------------------------------

    def get_topology_health(self) -> dict:
        with self.lock:
            links = self.sim.snapshot()["topology"]["links"]
            by_id = {l["link_id"]: l for l in links}
            spans = {}
            for span in SPANS:
                current = self.sim.routes.get(span)
                spans[span] = {
                    "loss_pct": self._path_loss(current or [span]),
                    "current_route": current,
                    "pending_verification": any(p["target"] == span for p in self.pending),
                    "failed_attempts": len(self.failed.get(span, ())),
                    "alternates": [
                        {
                            "backup_link_id": path[0],
                            "path": path,
                            "usable": all(link_usable(by_id[h]) for h in path),
                            "shared_risk": self._shared_risk(span, path),
                            "projected_load_pct": {h: round(self._projected_load(h, span), 1) for h in path},
                        }
                        for path in alternate_paths(span)
                        if path != current and tuple(path) not in self.failed.get(span, ())
                    ],
                }
            return {
                "links": links,
                "spans": spans,
                "dead_nodes": self._dead_nodes(by_id),
                "qos_active": sorted(self.sim.qos),
                "srlgs": {name: list(members) for name, members in SRLGS.items()},
                "flapping": self.flapping_links(),
                "change_freeze": self.freeze,
                "capacity_limit_pct": CAPACITY_LIMIT_PCT,
                "qos_sheds_share": BULK_TRAFFIC_SHARE,
            }

    def service_health(self) -> dict:
        """End-to-end loss for each protected span's traffic, on whatever route it uses now."""
        with self.lock:
            by_id = {l["link_id"]: l for l in self.sim.snapshot()["topology"]["links"]}
            dead = self._dead_nodes(by_id)
            demands = []
            for span in SPANS:
                route = self.sim.routes.get(span, [span])
                demands.append(
                    {
                        "span": span,
                        "route": route,
                        "loss_pct": self._path_loss(route),
                        "reachable": SPECS[span]["source"] not in dead and SPECS[span]["target"] not in dead,
                    }
                )
            return {
                "demands": demands,
                "worst_loss_pct": max((d["loss_pct"] for d in demands if d["reachable"]), default=0.0),
                "dead_nodes": dead,
            }

    # ----- tool 2 ------------------------------------------------------------

    def reroute_traffic(self, source: str, target: str, backup_link_id: str, approved: bool = False) -> dict:
        with self.lock:
            name = "reroute_traffic"
            self._ctx = {}
            span = next(
                (s for s in SPANS if {SPECS[s]["source"], SPECS[s]["target"]} == {source, target}), None
            )
            if span is None:
                return self._refuse(name, f"no protected span between {source} and {target}")
            self._ctx["target"] = span
            health = self.get_topology_health()
            if {source, target} & set(health["dead_nodes"]):
                return self._refuse(name, "the site is dark; no path can reach it. Dispatch a power crew.")
            if health["spans"][span]["pending_verification"]:
                return self._refuse(name, f"{span} still has an unverified change")

            by_id = {l["link_id"]: l for l in health["links"]}
            current = self.sim.routes.get(span)
            diagnosis = classify(by_id[span], span in health["flapping"])
            self._ctx.update(cause=diagnosis["cause"], confidence=diagnosis["score"])
            if current is None and diagnosis["cause"] not in REROUTE_CAUSES | ASK_CAUSES:
                return self._refuse(name, f"{span} optics are healthy. Congestion is handled by QoS, never reroute.")
            if current and self._path_loss(current) < SLA_LOSS_PCT:
                return self._refuse(name, f"{span} backup route is healthy; moving again would be flapping")
            if self.actions.get(span, 0) >= MAX_ACTIONS_PER_INCIDENT:
                return self._refuse(name, f"action budget for {span} is used up; escalate to a human")
            if self._change_budget_used() >= CHANGE_BUDGET:
                return self._refuse(name, f"network-wide change budget ({CHANGE_BUDGET} per {CHANGE_WINDOW_TICKS}s) is used up; escalate to a human")

            candidates = [a for a in health["spans"][span]["alternates"] if a["backup_link_id"] == backup_link_id]
            if not candidates:
                return self._refuse(name, f"{backup_link_id} offers no untried path for {span}")
            usable = [a for a in candidates if a["usable"]]
            if not usable:
                return self._refuse(name, "dual-path lockout: the backup is also down or degraded")
            safe = [a for a in usable if max(a["projected_load_pct"].values()) < CAPACITY_LIMIT_PCT]
            if not safe:
                load = usable[0]["projected_load_pct"]
                worst = max(load, key=load.get)
                return self._refuse(
                    name,
                    f"capacity gate: {worst} would reach {load[worst]}% (limit {CAPACITY_LIMIT_PCT}%). "
                    "Apply QoS on it first.",
                )

            path = safe[0]["path"]
            twin = self._rehearse(lambda sim: sim.routes.__setitem__(span, path), path)
            self._ctx["rehearsal"] = twin
            if twin["loss_pct"] >= SLA_LOSS_PCT and twin["loss_pct"] >= self._path_loss(current or [span]):
                return self._refuse(name, f"rehearsal on the digital twin predicts {twin['loss_pct']}% loss on {' > '.join(path)}; not applied")
            gate = self._autonomy_gate(name, {"source": source, "target": target, "backup_link_id": backup_link_id},
                                       diagnosis, approved)
            if gate:
                return gate
            before = self._path_loss(current or [span])
            self.sim.routes[span] = path
            return self._applied(
                name, span, f"{span} moved to {' > '.join(path)} (loss was {before}%)",
                {"kind": "reroute", "path": path, "previous": current},
            )

    # ----- tool 3 ------------------------------------------------------------

    def apply_qos_policy(self, link_id: str, priority_mode: str, approved: bool = False) -> dict:
        with self.lock:
            name = "apply_qos_policy"
            self._ctx = {"target": link_id}
            if link_id not in SPECS:
                return self._refuse(name, f"unknown link {link_id}")
            if priority_mode not in QOS_MODES:
                return self._refuse(name, f"unknown mode {priority_mode!r}; allowed: {', '.join(QOS_MODES)}")
            if self.sim.link_metrics(link_id)["status"] == "CUT":
                return self._refuse(name, f"{link_id} is dark; there is no traffic to shape")
            if link_id in self.sim.qos:
                return self._refuse(name, f"QoS is already active on {link_id}")
            if self.actions.get(link_id, 0) >= MAX_ACTIONS_PER_INCIDENT:
                return self._refuse(name, f"action budget for {link_id} is used up; escalate to a human")
            if self._change_budget_used() >= CHANGE_BUDGET:
                return self._refuse(name, f"network-wide change budget ({CHANGE_BUDGET} per {CHANGE_WINDOW_TICKS}s) is used up; escalate to a human")
            metrics = self.sim.link_metrics(link_id)
            diagnosis = classify(metrics)
            self._ctx.update(cause=diagnosis["cause"], confidence=diagnosis["score"])
            self._ctx["rehearsal"] = self._rehearse(lambda sim: sim.qos.add(link_id), [link_id])
            gate = self._autonomy_gate(name, {"link_id": link_id, "priority_mode": priority_mode}, None, approved)
            if gate:
                return gate
            self.sim.qos.add(link_id)
            return self._applied(
                name, link_id, f"{priority_mode} on {link_id}: bulk traffic shed, critical traffic first",
                {"kind": "qos"},
            )

    # ----- tool 4 ------------------------------------------------------------

    def dispatch_field_alert(self, span_id: str, fault_type: str, rca_summary: str, crew_action: str) -> dict:
        with self.lock:
            name = "dispatch_field_alert"
            self._ctx = {"target": span_id}
            if span_id not in SPECS and span_id not in NODES and span_id not in SRLGS:
                return self._refuse(name, f"unknown span or site {span_id}")
            if fault_type not in ALERT_TYPES:
                return self._refuse(name, f"unknown fault type {fault_type!r}")
            if any(a["span_id"] == span_id and a["fault_type"] == fault_type for a in self.alerts):
                return {"ok": True, "action": name, "detail": "work order already open", "duplicate": True}
            order = {
                "order_id": f"WO-{len(self.alerts) + 1:03d}",
                "tick": self.sim.tick_no,
                "span_id": span_id,
                "fault_type": fault_type,
                "rca_summary": str(rca_summary)[:600],
                "crew_action": str(crew_action)[:300],
            }
            self.alerts.append(order)
            self.log("DISPATCH", f"{order['order_id']} {fault_type} at {span_id}", "ok")
            self._record(name, "ALERT", f"{order['order_id']} {fault_type}")
            return {"ok": True, "action": name, "detail": order["order_id"]}

    # ----- internals ---------------------------------------------------------

    def _refuse(self, action: str, reason: str) -> dict:
        self.stats["blocked"] += 1
        self.log("GUARD", f"BLOCKED {action}: {reason}", "blocked")
        self._record(action, "BLOCKED", reason)
        return {"ok": False, "action": action, "detail": reason}

    def _applied(self, action: str, target: str, detail: str, pending: dict) -> dict:
        self.actions[target] = self.actions.get(target, 0) + 1
        self.stats["actions"] += 1
        self.change_ticks.append(self.sim.tick_no)
        self.pending.append({**pending, "target": target, "due": self.sim.tick_no + VERIFY_AFTER_TICKS})
        twin = self._ctx.get("rehearsal")
        if twin:
            self.log("REHEARSE", f"Digital twin predicted {twin['loss_pct']}% loss, {twin['rtt_ms']} ms round trip before this change.", "info")
        self.log("GUARD", f"APPROVED {detail}. Verifying in {VERIFY_AFTER_TICKS}s.", "ok")
        self._record(action, "APPLIED", detail)
        return {"ok": True, "action": action, "detail": detail}

    def _record(self, tool: str, decision: str, detail: str) -> None:
        """Append-only decision trail: who asked for what, on what evidence, and what we did."""
        self._audit_seq += 1
        ctx = self._ctx
        self.audit.append({
            "id": self._audit_seq, "tick": self.sim.tick_no, "tool": tool, "target": ctx.get("target"),
            "decision": decision, "detail": detail[:300], "cause": ctx.get("cause"),
            "confidence": ctx.get("confidence"),
            "rehearsal": ctx.get("rehearsal"), "approved_by": ctx.get("approved_by", "policy"),
        })

    # ----- autonomy ladder, approvals, change control ------------------------

    def _autonomy_gate(self, tool: str, args: dict, diagnosis: Optional[dict], approved: bool) -> Optional[dict]:
        """Act alone only when the evidence is strong and no change freeze is on; otherwise ask a human."""
        if approved:
            self._ctx["approved_by"] = "human"
            return None
        if self.freeze:
            return self._propose(tool, args, "change freeze is on; a human must approve network changes")
        if diagnosis is not None and diagnosis["score"] < ACT_THRESHOLD:
            pct = int(diagnosis["score"] * 100)
            return self._propose(
                tool, args,
                f"evidence is thin ({pct}% confidence, act threshold {int(ACT_THRESHOLD * 100)}%): {diagnosis['evidence'][0]}",
            )
        return None

    def _propose(self, tool: str, args: dict, reason: str) -> dict:
        for item in self.approvals:
            if item["tool"] == tool and item["args"] == args:
                if item["reason"] == reason:
                    return {"ok": False, "action": tool, "detail": f"needs human approval: {reason}", "needs_approval": True}
                item["reason"] = reason
                break
        else:
            self._approval_seq += 1
            self.proposed_total += 1
            self.approvals.append({
                "id": f"AP-{self._approval_seq:03d}", "tick": self.sim.tick_no, "tool": tool, "args": args,
                "target": self._ctx.get("target"), "reason": reason, "cause": self._ctx.get("cause"),
                "confidence": self._ctx.get("confidence"),
            })
        self.log("GUARD", f"NEEDS HUMAN {tool}: {reason}", "warn")
        self._record(tool, "PROPOSED", reason)
        return {"ok": False, "action": tool, "detail": f"needs human approval: {reason}", "needs_approval": True}

    def approve(self, approval_id: str) -> dict:
        """A human OKs a held proposal. It still passes every other guardrail."""
        with self.lock:
            item = next((a for a in self.approvals if a["id"] == approval_id), None)
            if item is None:
                return {"ok": False, "detail": f"no pending approval {approval_id}"}
            self.approvals.remove(item)
            self.log("GUARD", f"{approval_id} approved by a human; running the normal checks", "ok")
            return getattr(self, item["tool"])(**item["args"], approved=True)

    def dismiss(self, approval_id: str) -> dict:
        with self.lock:
            item = next((a for a in self.approvals if a["id"] == approval_id), None)
            if item is None:
                return {"ok": False, "detail": f"no pending approval {approval_id}"}
            self.approvals.remove(item)
            self.log("GUARD", f"{approval_id} dismissed by a human; nothing changed", "info")
            return {"ok": True, "detail": "dismissed"}

    def set_freeze(self, on: bool) -> None:
        with self.lock:
            self.freeze = on
            self.log("GUARD", "Change freeze " + ("ON: every change now needs a human" if on else "OFF: automatic fixes allowed"), "warn" if on else "ok")

    def _change_budget_used(self) -> int:
        while self.change_ticks and self.change_ticks[0] <= self.sim.tick_no - CHANGE_WINDOW_TICKS:
            self.change_ticks.popleft()
        return len(self.change_ticks)

    def _rehearse(self, apply, path: List[str]) -> dict:
        """Dry-run the change on a copy of the simulator, as the monitoring can see it, before touching the real one.

        The copy knows only what telemetry shows: faults that wake up later (a sabotaged backup) stay hidden,
        which is why the live verify-and-rollback step still exists.
        """
        twin = copy.deepcopy(self.sim)
        for state in twin._state.values():
            state.latent = False
        apply(twin)
        for _ in range(VERIFY_AFTER_TICKS):
            twin.tick()
        delivered, rtt = 1.0, 0.0
        for hop in path:
            m = twin.link_metrics(hop)
            delivered *= 1 - m["packet_loss_pct"] / 100
            rtt += m["latency_ms"]
        return {"loss_pct": round((1 - delivered) * 100, 2), "rtt_ms": round(rtt, 1), "hops": len(path)}

    def probe(self, path: List[str]) -> dict:
        """Active synthetic probe along a path: the measurement the fix is judged by."""
        delivered, rtt = 1.0, 0.0
        for hop in path:
            m = self.sim.link_metrics(hop)
            delivered *= 1 - m["packet_loss_pct"] / 100
            rtt += m["latency_ms"]
        return {"loss_pct": round((1 - delivered) * 100, 2), "rtt_ms": round(rtt, 1)}

    def _shared_risk(self, span: str, path: List[str]) -> List[str]:
        """Conduits that the failed span and the proposed path both run through."""
        return [g for g, members in SRLGS.items() if span in members and any(h in members for h in path)]

    def _track_flaps(self) -> None:
        for link in self.sim.snapshot()["topology"]["links"]:
            hist = self._down_hist.setdefault(link["link_id"], deque(maxlen=FLAP_WINDOW))
            hist.append(link["status"] == "CUT" or link["packet_loss_pct"] >= 50.0)

    def flapping_links(self) -> List[str]:
        out = []
        for link_id, hist in self._down_hist.items():
            flips = sum(a != b for a, b in zip(hist, list(hist)[1:]))
            if flips >= FLAP_TRANSITIONS:
                out.append(link_id)
        return out

    def _probe_loss(self, path: List[str]) -> float:
        probe = self.probe(path)
        return probe["loss_pct"] if probe["rtt_ms"] < SLA_RTT_MS else max(probe["loss_pct"], SLA_LOSS_PCT)

    def _path_loss(self, path: List[str]) -> float:
        delivered = 1.0
        for link_id in path:
            delivered *= 1 - self.sim.link_metrics(link_id)["packet_loss_pct"] / 100
        return round((1 - delivered) * 100, 2)

    def _projected_load(self, hop: str, span: str) -> float:
        """Load on ``hop`` if ``span``'s traffic moved onto it."""
        load = self.sim.offered_load(hop)
        if hop not in self.sim.routes.get(span, []):
            load += self.sim.own_load(span)
        return load * (1 - BULK_TRAFFIC_SHARE) if hop in self.sim.qos else load

    @staticmethod
    def _dead_nodes(by_id: dict) -> List[str]:
        dead = []
        for node in NODES:
            if node in EXTERNAL_NODES:
                continue
            touching = [l for l in by_id.values() if node in (l["source"], l["target"])]
            if len(touching) >= 2 and all(l["status"] == "CUT" for l in touching):
                dead.append(node)
        return dead

    def _verify(self) -> None:
        due = [p for p in self.pending if p["due"] <= self.sim.tick_no]
        self.pending = [p for p in self.pending if p["due"] > self.sim.tick_no]
        for item in due:
            target = item["target"]
            if item["kind"] == "reroute":
                if self.sim.routes.get(target) != item["path"]:
                    continue

                def undo(target=target, previous=item["previous"]):
                    if previous:
                        self.sim.routes[target] = previous
                    else:
                        self.sim.routes.pop(target, None)

                def redo(target=target, path=item["path"]):
                    self.sim.routes[target] = path

                measure = lambda target=target: self._probe_loss(self.sim.routes.get(target, [target]))
            else:
                if target not in self.sim.qos:
                    continue
                undo = lambda target=target: self.sim.qos.discard(target)
                redo = lambda target=target: self.sim.qos.add(target)
                measure = lambda target=target: self._probe_loss([target])

            after = measure()
            if after < SLA_LOSS_PCT:
                rtt = self.probe(self.sim.routes.get(target, [target]))["rtt_ms"] if item["kind"] == "reroute" else None
                self.log("VERIFY", f"{target}: probe loss {after}% < {SLA_LOSS_PCT}%"
                         + (f", round trip {rtt} ms" if rtt is not None else "") + ". Fix confirmed.", "ok")
                continue
            if item["kind"] == "reroute":
                self.failed.setdefault(target, set()).add(tuple(item["path"]))
            undo()
            without = measure()
            if without < after:
                self.stats["rollbacks"] += 1
                self.log("VERIFY", f"{target}: loss {after}% is worse than before ({without}%). ROLLED BACK.", "blocked")
            else:
                redo()
                self.log("VERIFY", f"{target}: loss {after}% still above SLA but better than {without}%. Kept.", "warn")
            self.dispatch_field_alert(
                target, "ESCALATION",
                f"Automated fix on {target} left {after}% loss, above the {SLA_LOSS_PCT}% target.",
                "NOC engineer to inspect the backup path.",
            )

    def _restore(self) -> None:
        """Hysteresis: undo a fix only after the cause has stayed gone for a while."""
        for span in list(self.sim.routes):
            healthy = physically_ok(self.sim.physical_metrics(span))
            if self._stable_for(("route", span), healthy):
                del self.sim.routes[span]
                self.actions.pop(span, None)
                self.failed.pop(span, None)
                self.log("VERIFY", f"{span} healthy for {STABLE_TICKS_BEFORE_RESTORE}s. Primary restored.", "ok")
        for link_id in list(self.sim.qos):
            if self._stable_for(("qos", link_id), self.sim.offered_load(link_id) <= CAPACITY_LIMIT_PCT):
                self.sim.qos.discard(link_id)
                self.actions.pop(link_id, None)
                self.log("VERIFY", f"Load on {link_id} stayed normal. QoS lifted.", "ok")

    def _stable_for(self, key: tuple, healthy: bool) -> bool:
        self.stable[key] = self.stable.get(key, 0) + 1 if healthy else 0
        if self.stable[key] < STABLE_TICKS_BEFORE_RESTORE:
            return False
        del self.stable[key]
        return True
