"""Track 2: three-stage funnel.

Stage 0  local Python gate: healthy ticks cost nothing.
Tier 1   Gemini Flash names the kind of anomaly.
Tier 2   Claude diagnoses and calls the four guardrail tools.
Fallback offline rules, used with no API key or when any call fails.

Cloud models only ever see NODE_nn / SPAN_nn aliases.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Any, Callable, List, Optional, Tuple

from guardrails import ALERT_TYPES, CAPACITY_LIMIT_PCT, QOS_MODES, SPANS, SPECS, Guardrails
from confidence import ASK_CAUSES, REROUTE_CAUSES, classify
from ml_detector import OpticalMLDetector
from simulator import LINKS, NODES

CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEBOUNCE_TICKS = 2  # one bad sample is noise, two in a row is an incident
MAX_TOOL_ROUNDS = 6
LIVE_DEADLINE_S = 8.0  # after this the offline rules finish the job
HF_TIMEOUT_S = float(os.environ.get("HF_TIMEOUT_S", "6"))  # a cold-starting endpoint must not hold the rules back
HF_TOOLS = ("reroute_traffic", "apply_qos_policy", "dispatch_field_alert")

Step = Tuple[str, dict]


# ----- privacy shield ------------------------------------------------------

_ALIASES = {spec["link_id"]: f"SPAN_{i:02d}" for i, spec in enumerate(LINKS, 1)}
_ALIASES.update({node: f"NODE_{i:02d}" for i, node in enumerate(NODES, 1)})


def _swap(value: Any, table: dict) -> Any:
    if isinstance(value, str):
        for old, new in table.items():
            value = value.replace(old, new)
        return value
    if isinstance(value, dict):
        return {_swap(k, table): _swap(v, table) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_swap(v, table) for v in value]
    return value


def scrub(value: Any) -> Any:
    return _swap(value, _ALIASES)


def unscrub(value: Any) -> Any:
    return _swap(value, {alias: real for real, alias in _ALIASES.items()})


# ----- stage 0 and the offline brain ---------------------------------------


def anomalies(tick: dict) -> List[dict]:
    return [
        l for l in tick["topology"]["links"]
        if l["packet_loss_pct"] >= 1.0 or l["rx_dbm"] <= -18.0 or l["crc_ber"] > 1e-5 or l["utilization_pct"] > 95.0
    ]


def _alert(span_id: str, fault_type: str, rca: str, crew: str) -> Step:
    return "dispatch_field_alert", {"span_id": span_id, "fault_type": fault_type, "rca_summary": rca, "crew_action": crew}


def _reroute_steps(span: str, health: dict) -> List[Step]:
    info = health["spans"][span]
    if info["pending_verification"] or (info["current_route"] and info["loss_pct"] < 1.0):
        return []
    keep = 1 - health["qos_sheds_share"]
    for option in info["alternates"]:  # shortest first
        if not option["usable"]:
            continue
        hot = [h for h, load in option["projected_load_pct"].items() if load >= CAPACITY_LIMIT_PCT]
        if any(option["projected_load_pct"][h] * keep >= CAPACITY_LIMIT_PCT for h in hot):
            continue
        shed = [("apply_qos_policy", {"link_id": h, "priority_mode": "CRITICAL_FIRST"}) for h in hot]
        spec = SPECS[span]
        move = {"source": spec["source"], "target": spec["target"], "backup_link_id": option["backup_link_id"]}
        return shed + [("reroute_traffic", move)]
    return [_alert(span, "ESCALATION", f"No safe alternate path remains for {span}.", "NOC engineer: manual recovery.")]


def rules_plan(health: dict) -> List[Step]:
    """Deterministic diagnosis. Returns only the actions still needed."""
    plan: List[Step] = []
    dead = health["dead_nodes"]
    by_id = {l["link_id"]: l for l in health["links"]}
    flapping = set(health["flapping"])
    for node in dead:
        dark = [l["link_id"] for l in health["links"] if node in (l["source"], l["target"])]
        plan.append(_alert(
            node, "NODE_POWER_FAILURE",
            f"All {len(dark)} fibres into {node} went dark together ({', '.join(dark)}). "
            "Separate cuts at the same instant are very unlikely, so the site has lost power.",
            "ONE power crew to the site. Do not send splicing crews.",
        ))
    covered: set = set()  # links whose work order is the shared-conduit one
    for conduit, members in health["srlgs"].items():
        if all(by_id[m]["status"] == "CUT" for m in members):
            plan.append(_alert(
                conduit, "CONDUIT_CUT",
                f"{' and '.join(members)} run through the same conduit ({conduit}) and went dark at the same instant. "
                "Two separate breaks at once are very unlikely: the conduit itself was cut.",
                "ONE splicing crew with OTDR to the conduit. Do not send a crew per fibre.",
            ))
            covered.update(members)
    for link in health["links"]:
        link_id, rx, ber = link["link_id"], link["rx_dbm"], link["crc_ber"]
        if link["source"] in dead or link["target"] in dead:
            continue
        diagnosis = classify(link, link_id in flapping)
        cause = diagnosis["cause"]
        if cause in REROUTE_CAUSES or cause in ASK_CAUSES:
            if link_id in SPANS:
                plan += _reroute_steps(link_id, health)
            if link_id in covered:
                continue
            if cause == "FIBER_CUT":
                plan.append(_alert(
                    link_id, "FIBER_CUT", f"{link_id}: receive power {rx} dBm, no light arriving. Physical cut.",
                    "Splicing crew with OTDR to locate and splice the break.",
                ))
            elif cause == "FIBER_DEGRADED":
                plan.append(_alert(
                    link_id, "BENT_FIBER",
                    f"{link_id}: receive power {rx} dBm and bit-error rate {ber:.0e} while transmit power is normal. "
                    "Light is leaking from a bend or dirty connector, not a traffic problem.",
                    "Inspect for tight bends, clean connectors.",
                ))
            elif cause == "FAILING_LASER":
                plan.append(_alert(
                    link_id, "FAILING_LASER",
                    f"{link_id}: our transmitter has sunk to {link['tx_dbm']} dBm but the fibre loss is normal "
                    f"({link['tx_dbm'] - rx:.1f} dB). The optical module is failing, not the glass.",
                    "Swap the optical module on the transmit end. No splicing crew.",
                ))
            elif cause == "UPSTREAM_OUTAGE":
                plan.append(_alert(
                    link_id, "UPSTREAM_OUTAGE",
                    f"{link_id}: light is healthy ({rx} dBm) but {link['packet_loss_pct']:.0f}% of packets are lost and the link "
                    "is not busy. The fault is on the transit provider's side.",
                    "No truck. Open a ticket with the transit provider and keep traffic on the other circuit.",
                ))
            elif cause == "LINK_FLAPPING":
                plan.append(_alert(
                    link_id, "LINK_FLAPPING",
                    f"{link_id} keeps dropping and recovering. A real cut stays down, so suspect a failing optic, "
                    "loose connector or unstable power feed.",
                    "Reseat and clean the connectors, then swap the optic if it repeats.",
                ))
            else:
                plan.append(_alert(
                    link_id, "NEEDS_HUMAN",
                    f"{link_id}: {diagnosis['evidence'][0]}. Confidence {int(diagnosis['score'] * 100)}%: not enough to act alone.",
                    "NOC engineer: confirm the reading or approve the proposed reroute on the dashboard.",
                ))
        else:
            if link_id in SPANS and health["spans"][link_id]["current_route"]:
                plan += _reroute_steps(link_id, health)
            if cause == "CONGESTION" and link_id not in health["qos_active"]:
                plan.append(("apply_qos_policy", {"link_id": link_id, "priority_mode": "CRITICAL_FIRST"}))
                plan.append(_alert(
                    link_id, "CONGESTION",
                    f"{link_id}: optics healthy ({rx} dBm) but {link['utilization_pct']}% utilised. "
                    "This is traffic, not fibre.",
                    "No truck roll. Plan a capacity upgrade.",
                ))
    return plan


def early_warnings(links: List[dict]) -> List[Tuple[dict, dict]]:
    """Links that still work but are drifting the wrong way: a maintenance ticket, never a change."""
    out = []
    for link in links:
        diagnosis = classify(link)
        if diagnosis["tier"] == "NOTIFY" and diagnosis["cause"] in ("EARLY_WARNING", "OPTICS_AGING"):
            out.append((link, diagnosis))
    return out


# ----- cloud models ----------------------------------------------------------


def _tool(name: str, description: str, properties: dict) -> dict:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


_TEXT = {"type": "string"}
TOOLS = [
    _tool("get_topology_health", "Current link metrics, safe alternate paths and projected loads.", {}),
    _tool("reroute_traffic", "Move a primary span's traffic to an alternate path starting at backup_link_id.",
          {"source": _TEXT, "target": _TEXT, "backup_link_id": _TEXT}),
    _tool("apply_qos_policy", "Shed bulk traffic on one link so critical traffic gets through.",
          {"link_id": _TEXT, "priority_mode": {"type": "string", "enum": list(QOS_MODES)}}),
    _tool("dispatch_field_alert", "Open a field work order with a plain-English root cause.",
          {"span_id": _TEXT, "fault_type": {"type": "string", "enum": list(ALERT_TYPES)},
           "rca_summary": _TEXT, "crew_action": _TEXT}),
]

SYSTEM_PROMPT = (
    "You are a network operations engineer for a small ISP or campus network. Call get_topology_health first. "
    "Tell physical faults (low receive power or high bit-error rate) from congestion (healthy optics, high "
    "utilisation): reroute physical faults, apply QoS to congestion, never reroute congestion. A weak transmitter "
    "with a normal fibre loss is a failing optic (module swap, not splicing). Healthy light with near-total packet "
    "loss is the upstream provider's fault: fail over to the other transit circuit and open a provider ticket. "
    "Two fibres in one conduit dark at once is one conduit cut, one crew. If a backup would reach the capacity "
    "limit, apply QoS on it before rerouting. If every link into one site is dark, treat it as one power failure. "
    "If only a single signal looks wrong, do not act: the guardrails will ask a human. Open one work order per "
    "root cause, written so a field technician understands it. Guardrails may refuse a call; read the reason and "
    "adapt. Finish with a one-sentence diagnosis."
)

# The fine-tuned reasoner gets the health snapshot in the prompt (the same data get_topology_health returns)
# and answers with its tool calls as JSON, so one request replaces the tool-calling loop.
HF_SYSTEM_PROMPT = SYSTEM_PROMPT + (
    " The topology health snapshot is already given, so do not call get_topology_health. Reply with only JSON: "
    '{"tool_calls": [{"name": "<tool>", "arguments": {...}}]}, in the order to run them. '
    'Use an empty list when no action is needed.'
)


def gemini_from_env() -> Optional[Callable[[str], str]]:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None

    def ask(prompt: str) -> str:
        request = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
            data=json.dumps({
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            }).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
        )
        with urllib.request.urlopen(request, timeout=4) as response:
            return json.load(response)["candidates"][0]["content"]["parts"][0]["text"]

    return ask


def hf_reasoner_from_env() -> Optional[Callable[[str, str], str]]:
    """The fine-tuned model on Hugging Face: ask(system, user) -> reply text, or None when no URL is set.

    HF_ENDPOINT_URL is an Inference Endpoint (vLLM or TGI, OpenAI-style chat) or a Gradio Space (*.hf.space).
    HF_TOKEN is sent as a bearer token when set. Any error propagates: the agent falls back to its rules.
    """
    url = os.environ.get("HF_ENDPOINT_URL", "").strip().rstrip("/")
    if not url:
        return None
    token = os.environ.get("HF_TOKEN", "").strip()
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}

    def send(target: str, body: Optional[dict] = None) -> bytes:
        request = urllib.request.Request(
            target, data=None if body is None else json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=HF_TIMEOUT_S) as response:
            return response.read()

    def ask(system: str, user: str) -> str:
        if ".hf.space" in url:  # Gradio: queue a call, then read its event stream
            event = json.loads(send(f"{url}/gradio_api/call/chat", {"data": [system, user]}))["event_id"]
            for block in send(f"{url}/gradio_api/call/chat/{event}").decode().split("\n\n"):
                lines = block.strip().splitlines()
                if len(lines) == 2 and lines[0] == "event: complete":
                    return json.loads(lines[1][len("data: "):])[0]
                if lines and lines[0] == "event: error":
                    raise RuntimeError("space error")
            raise RuntimeError("space returned no result")
        target = url if url.endswith("/chat/completions") else url + "/v1/chat/completions"
        reply = json.loads(send(target, {
            "model": os.environ.get("HF_MODEL", "netops-qwen3-8b"),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": 1500, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }))
        return reply["choices"][0]["message"]["content"]

    return ask


def parse_tool_calls(text: str) -> List[Step]:
    """Pull [(tool, arguments)] out of a model reply. Raises ValueError on anything that is not that shape."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON in reply")
    calls = json.loads(text[start:end + 1]).get("tool_calls")
    if not isinstance(calls, list) or not all(
            isinstance(c, dict) and isinstance(c.get("name"), str) and isinstance(c.get("arguments"), dict) for c in calls):
        raise ValueError("bad tool_calls")
    return [(c["name"], c["arguments"]) for c in calls]


def claude_from_env():
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    return anthropic.Anthropic(timeout=15.0, max_retries=0)


# ----- the agent -------------------------------------------------------------


class Agent:
    def __init__(self, guard: Guardrails, gemini: Optional[Callable] = None, claude: Any = None,
                 hf: Optional[Callable[[str, str], str]] = None) -> None:
        self.guard, self.gemini, self.claude, self.hf = guard, gemini, claude, hf
        self.deadline_s = LIVE_DEADLINE_S
        self.ml_detector = OpticalMLDetector()
        self.reset()

    @property
    def mode(self) -> str:
        names = [n for n, on in (("Gemini", self.gemini), ("Claude", self.claude), ("HF fine-tune", self.hf)) if on]
        return "LIVE: " + " + ".join(names) if names else "OFFLINE rules"

    def reset(self) -> None:
        self.stats = {"ticks": 0, "escalations": 0, "model_calls": 0, "fallbacks": 0}
        self.last_outbound: Optional[dict] = None
        self._streak = 0
        self._done: set = set()
        self._drift: dict = {}
        self._held: dict = {}  # steps waiting on a human: retried only when the evidence changes
        self._ml_labels: dict = {}
        self.ml_detector.reset()

    def observe(self, tick: dict) -> None:
        self.stats["ticks"] += 1
        try:  # advisory only: a model error must never block remediation
            self._ml_gate(tick["topology"]["links"])
        except Exception as error:
            self.guard.log("ML_GATE", f"XGBoost unavailable ({type(error).__name__}).", "warn")
        self._watch(tick["topology"]["links"])
        bad = anomalies(tick)
        if not bad:
            self._streak = 0
            self._done.clear()
            self._held.clear()
            return
        self._streak += 1
        if self._streak < DEBOUNCE_TICKS:
            return
        plan = self._new_steps()
        if not plan:
            return

        self.stats["escalations"] += 1
        names = ", ".join(f"{l['link_id']} ({l['status']})" for l in bad)
        self.guard.log("GATE", f"Threshold breach held {DEBOUNCE_TICKS}s: {names}", "warn")
        self.last_outbound = scrub({"tick": tick["tick"], "anomalous_links": bad})
        self._triage()
        if self.hf:  # the fine-tuned model takes the Tier-2 slot when configured
            try:
                self._hf_run()
            except Exception as error:  # timeout, cold start, bad JSON: the rules below finish the job
                self.stats["fallbacks"] += 1
                self.guard.log("HF", f"Fine-tuned model unavailable ({type(error).__name__}). Using offline rules.", "warn")
        elif self.claude:
            try:
                self._claude_loop()
            except Exception as error:  # a live demo must survive any API failure
                self.stats["fallbacks"] += 1
                self.guard.log("TIER2", f"Claude unavailable ({type(error).__name__}). Using offline rules.", "warn")
        # Offline path, and the safety net for anything a model left undone.
        for name, args in self._new_steps():
            signature = self._signature(name, args)
            outcome = self._call("RULES", name, args)
            if outcome.get("needs_approval"):
                self._held[signature] = self._hold_key(name, args)
            else:
                self._done.add(signature)

    def _watch(self, links: List[dict]) -> None:
        """Open one maintenance ticket per drifting link, once the drift has held for two ticks."""
        seen = set()
        for link, diagnosis in early_warnings(links):
            key = (link["link_id"], diagnosis["cause"])
            seen.add(key)
            self._drift[key] = self._drift.get(key, 0) + 1
            if self._drift[key] == DEBOUNCE_TICKS:
                crew = ("Schedule an optical module swap before it fails." if diagnosis["cause"] == "OPTICS_AGING"
                        else "Clean and inspect the connectors at the next visit.")
                self.guard.dispatch_field_alert(
                    link["link_id"], "EARLY_WARNING",
                    f"{link['link_id']}: " + " ".join(diagnosis["evidence"][:2]), crew,
                )
        for key in list(self._drift):
            if key not in seen:
                del self._drift[key]

    def _ml_gate(self, links: List[dict]) -> None:
        """Log XGBoost's early read of each link, once per change of label. It never acts."""
        if not self.ml_detector.is_ready:
            return
        dead = self.guard._dead_nodes({l["link_id"]: l for l in links})  # same rule as the work orders
        for link in links:
            pred = self.ml_detector.predict_link(
                link["link_id"], link["tx_dbm"], link["rx_dbm"], link["crc_ber"],
                link["packet_loss_pct"], link["utilization_pct"], link["source"] in dead or link["target"] in dead,
            )
            if pred["label"] != "HEALTHY" and pred["confidence"] < 85.0:
                continue
            if pred["label"] != self._ml_labels.get(link["link_id"], "HEALTHY"):
                self._ml_labels[link["link_id"]] = pred["label"]
                if pred["label"] != "HEALTHY":
                    self.guard.log(
                        "ML_GATE",
                        f"XGBoost flagged {link['link_id']}: {pred['label']} "
                        f"({pred['confidence']}% conf in {pred['latency_ms']}ms | {pred['driver']})",
                        "warn",
                    )

    def _signature(self, name: str, args: dict) -> str:
        parts = [name] + [str(args[k]) for k in ("source", "target", "backup_link_id", "link_id", "span_id", "fault_type") if k in args]
        if name == "reroute_traffic":
            spans = self.guard.get_topology_health()["spans"]
            parts += [str((s["current_route"], s["failed_attempts"])) for s in spans.values()]
        return "|".join(parts)

    def _hold_key(self, name: str, args: dict) -> str:
        """What the evidence looked like when a human was asked: a change here means ask again."""
        links = {l["link_id"]: l for l in self.guard.get_topology_health()["links"]}
        if name == "reroute_traffic":
            span = next(s for s in SPANS if {SPECS[s]["source"], SPECS[s]["target"]} == {args["source"], args["target"]})
        else:
            span = args.get("link_id")
        diagnosis = classify(links[span]) if span in links else {"cause": "?", "score": 0}
        return f"{diagnosis['cause']}:{diagnosis['score']}:{self.guard.freeze}"

    def _new_steps(self) -> List[Step]:
        with self.guard.lock:
            plan = rules_plan(self.guard.get_topology_health())
            return [
                (n, a) for n, a in plan
                if self._signature(n, a) not in self._done
                and self._held.get(self._signature(n, a)) != self._hold_key(n, a)
            ]

    def _call(self, stage: str, name: str, args: dict) -> dict:
        shown = ", ".join(str(v) for k, v in args.items() if k not in ("rca_summary", "crew_action"))
        self.guard.log(stage, f"{name}({shown})")
        return getattr(self.guard, name)(**args)

    def _triage(self) -> None:
        if not self.gemini:
            return
        prompt = (
            "Classify this optical telemetry anomaly. Reply as JSON "
            '{"class": "fiber_cut|degraded_fiber|congestion|site_power|mixed", "reason": "<one sentence>"}\n'
            + json.dumps(self.last_outbound)
        )
        try:
            self.stats["model_calls"] += 1
            verdict = json.loads(self.gemini(prompt))
            self.guard.log("TIER1", unscrub(f"{verdict['class']}: {verdict['reason']}"))
        except Exception as error:
            self.stats["fallbacks"] += 1
            self.guard.log("TIER1", f"Gemini unavailable ({type(error).__name__}). Continuing.", "warn")

    def _hf_run(self) -> None:
        """One request: scrubbed health in, tool calls out. Every call still goes through the guardrails."""
        health = json.dumps(scrub(self.guard.get_topology_health()), separators=(",", ":"), sort_keys=True)
        self.stats["model_calls"] += 1
        calls = parse_tool_calls(self.hf(HF_SYSTEM_PROMPT, "Topology health:\n" + health))
        for name, args in calls:
            if name not in HF_TOOLS:
                self.guard.log("HF", f"Ignored unknown tool {name!r} from the model.", "warn")
                continue
            try:
                self._call("HF", name, unscrub(args))
            except TypeError as error:  # wrong argument names: the guardrails never see the call
                self.guard.log("HF", f"Ignored malformed call to {name}: {error}", "warn")

    def _claude_loop(self) -> None:
        messages: list = [{"role": "user", "content": "Anomaly detected:\n" + json.dumps(self.last_outbound)}]
        deadline = time.monotonic() + self.deadline_s
        for _ in range(MAX_TOOL_ROUNDS):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("model took too long")
            self.stats["model_calls"] += 1
            response = self.claude.beta.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=4000,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                tool_choice={"type": "auto"},
                messages=messages,
                output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"],
                extra_body={"fallbacks": "default"},
                timeout=remaining,
            )
            if response.stop_reason == "refusal":
                raise RuntimeError("refusal")
            for block in response.content:
                if block.type == "text" and block.text.strip():
                    self.guard.log("TIER2", unscrub(block.text.strip())[:600])
            if response.stop_reason != "tool_use":
                return
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                try:
                    outcome = self._call("TIER2", block.name, unscrub(block.input)) if any(
                        t["name"] == block.name for t in TOOLS) else {"ok": False, "detail": "unknown tool"}
                except TypeError as error:
                    outcome = {"ok": False, "detail": f"bad arguments: {error}"}
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(scrub(outcome)),
                    "is_error": outcome.get("ok") is False,
                })
            messages.append({"role": "user", "content": results})
