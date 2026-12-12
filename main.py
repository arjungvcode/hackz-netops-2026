"""Track 4: NOC dashboard server. Run: python3 main.py  then open http://127.0.0.1:8000

The telemetry clock and the agent run on separate threads, so a slow model call
never delays a tick. That is the out-of-band rule.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List, Optional, Tuple

from confidence import classify
from schema import validate_tick
from simulator import LINK_LABELS, NODE_LABELS, Simulator

ROOT = Path(__file__).parent
CHAOS_POOL: Tuple[Tuple[str, Optional[str]], ...] = (
    ("snap", "L1-POP-AGG"), ("bend", "L2-AGG-SCH"), ("flood", "L3-AGG-HST"), ("bend", "L1-POP-AGG"),
    ("flood", "L1-POP-AGG"), ("saturate_backup", None), ("brownout", None), ("snap", "L2-AGG-SCH"),
)
# The ISP fault types added later. Kept apart so the original 40 judge seeds keep their meaning.
ISP_CHAOS_POOL: Tuple[Tuple[str, Optional[str]], ...] = CHAOS_POOL + (
    ("laser", "L3-AGG-HST"), ("transit_down", None), ("conduit_cut", None), ("flap", "L2-AGG-SCH"),
    ("dirty", "L3-AGG-HST"), ("ddos", None), ("sensor_glitch", "L2-AGG-SCH"),
)


def load_env(path: Path = ROOT / ".env") -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def chaos_faults(seed: int, isp: bool = False) -> List[Tuple[str, Optional[str]]]:
    """Two or three random faults at once. The seed makes any run replayable."""
    rng = random.Random(seed)
    return rng.sample(ISP_CHAOS_POOL if isp else CHAOS_POOL, rng.choice((2, 3)))


class App:
    def __init__(self, noise_db: float = 0.0) -> None:
        from agent import Agent, claude_from_env, gemini_from_env
        from guardrails import Guardrails

        self.guard = Guardrails(Simulator(noise_db=noise_db))
        self.agent = Agent(self.guard, gemini_from_env(), claude_from_env())
        self.latest = validate_tick(self.guard.step())
        self.inbox: queue.Queue = queue.Queue(maxsize=1)

    def tick_forever(self, interval: float) -> None:
        while True:
            time.sleep(interval)
            try:
                self.latest = validate_tick(self.guard.step())
                if self.inbox.full():  # agent is busy: keep only the newest tick
                    try:
                        self.inbox.get_nowait()
                    except queue.Empty:
                        pass
                self.inbox.put_nowait(self.latest)
            except Exception as error:
                self.guard.log("SYSTEM", f"tick failed: {type(error).__name__}: {error}", "blocked")

    def agent_forever(self) -> None:
        while True:
            tick = self.inbox.get()
            try:
                self.agent.observe(tick)
            except Exception as error:
                self.guard.log("SYSTEM", f"agent failed: {type(error).__name__}: {error}", "blocked")

    def trigger(self, fault: str, seed: Optional[int] = None) -> None:
        if fault == "reset":
            self.guard.inject("reset")
            self.agent.reset()
        elif fault == "repair":
            with self.guard.lock:
                self.guard.sim.repair()
                self.guard.alerts.clear()
                self.guard.log("FAULT", "Field crews repaired every fault. Waiting 15s before restoring.", "ok")
        elif fault == "chaos":
            seed = random.randrange(10000) if seed is None else seed
            self.guard.log("FAULT", f"Chaos seed {seed}", "warn")
            for name, target in chaos_faults(seed, isp=True):
                self.guard.inject(name, target)
        elif fault == "rogue":
            self.rogue()
        elif fault in ("freeze_on", "freeze_off"):
            self.guard.set_freeze(fault == "freeze_on")
        else:
            self.guard.inject(fault)

    def rogue(self) -> None:
        """Send the kind of calls a hallucinating model might. All must be refused."""
        with self.guard.lock:
            self.guard.log("ROGUE", "Simulated unsafe AI proposal: reroute a healthy span, then drop all traffic", "warn")
            healthy = next(
                (s for s in ("L2-AGG-SCH", "L3-AGG-HST", "L1-POP-AGG")
                 if s not in self.guard.sim.routes and self.guard.sim.link_metrics(s)["status"] != "CUT"
                 and self.guard.sim.link_metrics(s)["crc_ber"] < 1e-5),
                None,
            )
            if healthy:
                link = self.guard.sim.link_metrics(healthy)
                other = "L3-AGG-HST" if healthy != "L3-AGG-HST" else "L2-AGG-SCH"
                self.guard.reroute_traffic(link["source"], link["target"], other)
            self.guard.apply_qos_policy("L1-POP-AGG", "DROP_ALL")

    def verdict(self) -> dict:
        """Layer 1 and 2 of the UI: one plain sentence, the action, and three lines of evidence."""
        with self.guard.lock:
            links = self.latest["topology"]["links"]
            flapping = set(self.guard.flapping_links())
            service = self.guard.service_health()
            routes, approvals = self.guard.sim.routes, self.guard.approvals
            rank = {"ACT": 0, "ASK": 1, "NOTIFY": 2}
            found = []
            for link in links:
                diagnosis = classify(link, link["link_id"] in flapping)
                if diagnosis["tier"] != "NONE":
                    found.append((rank.get(diagnosis["tier"], 3), -link["packet_loss_pct"], link, diagnosis))
            if service["dead_nodes"]:
                node = service["dead_nodes"][0]
                return {"level": "crit", "headline": f"{NODE_LABELS[node]} has lost power", "action": "One power crew dispatched. No rerouting can reach a dark site.",
                        "why": ["Every fibre into this site went dark at the same moment",
                                "Separate fibre cuts at the same instant are very unlikely",
                                "One power failure explains all of it, so one crew is enough"],
                        "cause": "NODE_POWER_FAILURE", "confidence": 0.95, "tier": "ACT", "link": node}
            if not found:
                return {"level": "ok", "headline": "Everything is healthy", "action": "No action needed. Nothing is waiting on a person.",
                        "why": ["All readings are inside normal limits", "No packet loss or error bursts",
                                "The AI is idle and costs nothing until something changes"],
                        "cause": "HEALTHY", "confidence": 1.0, "tier": "NONE", "link": None}
            found.sort(key=lambda item: item[:2])
            _, _, link, d = found[0]
            where = LINK_LABELS[link["link_id"]]
            headline = {
                "FIBER_CUT": f"The {where} is cut",
                "FIBER_DEGRADED": f"The {where} is leaking light",
                "FAILING_LASER": f"An optical module on the {where} is failing",
                "UPSTREAM_OUTAGE": "Our internet provider is down",
                "LINK_FLAPPING": f"The {where} keeps dropping out",
                "CONGESTION": f"The {where} is overloaded",
                "SENSOR_SUSPECT": f"The {where} shows a odd reading",
                "AMBIGUOUS": f"The {where} looks wrong, but the signs disagree",
                "OPTICS_AGING": f"An optical module on the {where} is wearing out",
                "EARLY_WARNING": f"The {where} is slowly getting worse",
            }[d["cause"]].replace("a odd", "an odd")
            if d["tier"] == "ASK":
                pending = [a for a in approvals if a["target"] == link["link_id"]]
                moved = routes.get(link["link_id"])
                action = ("Held for a person: approve or dismiss the proposed reroute below." if pending
                          else f"A person approved it. Traffic is on {' then '.join(moved)}." if moved
                          else "Held for a person: confidence is too low to act alone.")
                level = "warn"
            elif d["tier"] == "NOTIFY":
                action, level = "Maintenance ticket opened. Nothing was changed.", "warn"
            else:
                moved = routes.get(link["link_id"])
                if d["cause"] == "CONGESTION":
                    action = "Bulk traffic is being shaped. No truck needed."
                elif moved:
                    action = f"Traffic moved to {' then '.join(moved)}. Work order open."
                else:
                    action = "Deciding the safest fix now."
                level = "crit"
            return {"level": level, "headline": headline, "action": action, "why": d["evidence"],
                    "cause": d["cause"], "confidence": d["score"], "tier": d["tier"], "link": link["link_id"]}

    def telemetry(self) -> dict:
        return self.latest

    def status(self) -> dict:
        with self.guard.lock:
            return {
                "events": list(self.guard.events),
                "alerts": list(self.guard.alerts),
                "service": self.guard.service_health(),
                "stats": {**self.agent.stats, **self.guard.stats, "proposed": self.guard.proposed_total,
                          "last_recovery_ticks": self.guard.last_recovery_ticks},
                "routes": dict(self.guard.sim.routes),
                "mode": self.agent.mode,
                "ml": self.agent.ml_detector.is_ready,
                "outbound": self.agent.last_outbound,
                "approvals": list(self.guard.approvals),
                "audit": list(self.guard.audit)[-20:],
                "freeze": self.guard.freeze,
                "verdict": self.verdict(),
                "labels": {"nodes": NODE_LABELS, "links": LINK_LABELS},
            }


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: dict, code: int = 200) -> None:
            self._send(code, json.dumps(data).encode())

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, (ROOT / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/telemetry":
                self._json(app.telemetry())
            elif self.path == "/api/events":
                self._json(app.status())
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            # Requiring JSON stops other web pages from firing faults at this server.
            if self.path not in ("/api/inject", "/api/approve", "/api/dismiss") or self.headers.get("Content-Type") != "application/json":
                self._json({"error": "not found"}, 404)
                return
            try:
                length = min(int(self.headers.get("Content-Length", 0)), 1000)
                body = json.loads(self.rfile.read(length))
                if self.path == "/api/inject":
                    app.trigger(body["fault"], body.get("seed"))
                    self._json({"ok": True})
                else:
                    handler = app.guard.approve if self.path == "/api/approve" else app.guard.dismiss
                    self._json(handler(str(body["id"])))
            except (ValueError, KeyError, TypeError) as error:
                self._json({"error": str(error)}, 400)

        def log_message(self, *args) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="NetOps self-healing dashboard")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--noise", type=float, default=0.0, help="+- dB of measurement noise on receive power")
    parser.add_argument("--offline", action="store_true", help="ignore API keys")
    args = parser.parse_args()

    if not args.offline:
        load_env()
    else:
        for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "GEMINI_API_KEY"):
            os.environ.pop(key, None)
    app = App(args.noise)
    threading.Thread(target=app.tick_forever, args=(args.interval,), daemon=True).start()
    threading.Thread(target=app.agent_forever, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app))
    print(f"NOC dashboard: http://127.0.0.1:{args.port}  [{app.agent.mode}]")
    server.serve_forever()


if __name__ == "__main__":
    main()
