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

from schema import validate_tick

ROOT = Path(__file__).parent
CHAOS_POOL: Tuple[Tuple[str, Optional[str]], ...] = (
    ("snap", "L1-T1-T2"), ("bend", "L2-T2-T3"), ("flood", "L3-T2-T4"), ("bend", "L1-T1-T2"),
    ("flood", "L1-T1-T2"), ("saturate_backup", None), ("brownout", None), ("snap", "L2-T2-T3"),
)


def load_env(path: Path = ROOT / ".env") -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def chaos_faults(seed: int) -> List[Tuple[str, Optional[str]]]:
    """Two or three random faults at once. The seed makes any run replayable."""
    rng = random.Random(seed)
    return rng.sample(CHAOS_POOL, rng.choice((2, 3)))


class App:
    def __init__(self) -> None:
        from agent import Agent, claude_from_env, gemini_from_env
        from guardrails import Guardrails

        self.guard = Guardrails()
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
            for name, target in chaos_faults(seed):
                self.guard.inject(name, target)
        elif fault == "rogue":
            self.rogue()
        else:
            self.guard.inject(fault)

    def rogue(self) -> None:
        """Send the kind of calls a hallucinating model might. All must be refused."""
        with self.guard.lock:
            self.guard.log("ROGUE", "Simulated unsafe AI proposal: reroute a healthy span, then drop all traffic", "warn")
            healthy = next(
                (s for s in ("L2-T2-T3", "L3-T2-T4", "L1-T1-T2")
                 if s not in self.guard.sim.routes and self.guard.sim.link_metrics(s)["status"] != "CUT"
                 and self.guard.sim.link_metrics(s)["crc_ber"] < 1e-5),
                None,
            )
            if healthy:
                link = self.guard.sim.link_metrics(healthy)
                other = "L3-T2-T4" if healthy != "L3-T2-T4" else "L2-T2-T3"
                self.guard.reroute_traffic(link["source"], link["target"], other)
            self.guard.apply_qos_policy("L1-T1-T2", "DROP_ALL")

    def telemetry(self) -> dict:
        return self.latest

    def status(self) -> dict:
        with self.guard.lock:
            return {
                "events": list(self.guard.events),
                "alerts": list(self.guard.alerts),
                "service": self.guard.service_health(),
                "stats": {**self.agent.stats, **self.guard.stats,
                          "last_recovery_ticks": self.guard.last_recovery_ticks},
                "routes": dict(self.guard.sim.routes),
                "mode": self.agent.mode,
                "ml": self.agent.ml_detector.is_ready,
                "outbound": self.agent.last_outbound,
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
            if self.path != "/api/inject" or self.headers.get("Content-Type") != "application/json":
                self._json({"error": "not found"}, 404)
                return
            try:
                length = min(int(self.headers.get("Content-Length", 0)), 1000)
                body = json.loads(self.rfile.read(length))
                app.trigger(body["fault"], body.get("seed"))
            except (ValueError, KeyError, TypeError) as error:
                self._json({"error": str(error)}, 400)
                return
            self._json({"ok": True})

        def log_message(self, *args) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="NetOps self-healing dashboard")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--offline", action="store_true", help="ignore API keys")
    args = parser.parse_args()

    if not args.offline:
        load_env()
    else:
        for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "GEMINI_API_KEY"):
            os.environ.pop(key, None)
    app = App()
    threading.Thread(target=app.tick_forever, args=(args.interval,), daemon=True).start()
    threading.Thread(target=app.agent_forever, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app))
    print(f"NOC dashboard: http://127.0.0.1:{args.port}  [{app.agent.mode}]")
    server.serve_forever()


if __name__ == "__main__":
    main()
