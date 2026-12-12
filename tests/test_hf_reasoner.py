"""The fine-tuned model is a Tier-2 planner behind the guardrails. A fake endpoint stands in for Hugging Face."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import agent as agent_module
import make_llm_dataset
import spaces_app
from agent import Agent, hf_reasoner_from_env, parse_tool_calls, scrub
from guardrails import Guardrails

L1 = "L1-POP-AGG"


def serve(reply, status=200, delay=0.0, gradio=False):
    """Start a local server. reply() returns the model text; gradio=True speaks the Space API."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, kind="application/json"):
            import time
            time.sleep(delay)
            if status != 200:
                self.send_response(status); self.end_headers(); return
            self.send_response(200); self.send_header("Content-Type", kind); self.end_headers()
            self.wfile.write(body.encode())

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers.get("Authorization"), body))
            if gradio:
                self._send(json.dumps({"event_id": "abc"}))
            else:
                self._send(json.dumps({"choices": [{"message": {"content": reply()}}]}))

        def do_GET(self):
            self._send("event: complete\ndata: " + json.dumps([reply()]) + "\n\n", "text/event-stream")

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def run(agent, guard, faults, ticks=12):
    for fault, target in faults:
        guard.inject(fault, target)
    for _ in range(ticks):
        agent.observe(guard.step())


def oracle_reply(faults):
    """What a perfect model says: the rules' plan for the state the agent will see, scrubbed."""
    twin = Guardrails()
    twin_agent = Agent(twin)
    for fault, target in faults:
        twin.inject(fault, target)
    twin.step(); twin.step()
    steps = twin_agent._new_steps()
    return json.dumps({"tool_calls": [{"name": n, "arguments": a} for n, a in scrub(steps)]})


def env(monkeypatch, server, **extra):
    monkeypatch.setenv("HF_ENDPOINT_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("HF_TOKEN", "tok")
    for key, value in extra.items():
        monkeypatch.setattr(agent_module, key, value)


def test_no_url_means_no_reasoner(monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT_URL", raising=False)
    assert hf_reasoner_from_env() is None


def test_model_calls_run_through_guardrails_and_are_unscrubbed(monkeypatch):
    faults = [("snap", None)]
    server, seen = serve(lambda: oracle_reply(faults))
    env(monkeypatch, server)
    guard = Guardrails()
    agent = Agent(guard, hf=hf_reasoner_from_env())
    run(agent, guard, faults)
    path, auth, body = seen[0]
    assert path == "/v1/chat/completions" and auth == "Bearer tok"
    assert L1 not in body["messages"][1]["content"]  # the model only sees aliases
    assert any(e["stage"] == "HF" for e in guard.events)
    assert agent.stats["fallbacks"] == 0 and L1 in guard.sim.routes
    assert guard.service_health()["worst_loss_pct"] < 1.0


@pytest.mark.parametrize("status, delay", [(503, 0.0), (200, 1.0)])
def test_cold_or_slow_endpoint_falls_back_to_rules(monkeypatch, status, delay):
    server, _ = serve(lambda: "{}", status=status, delay=delay)
    env(monkeypatch, server, HF_TIMEOUT_S=0.3)
    # the closure reads the module constant at call time
    guard = Guardrails()
    agent = Agent(guard, hf=hf_reasoner_from_env())
    run(agent, guard, [("snap", None)])
    assert agent.stats["fallbacks"] >= 1
    assert L1 in guard.sim.routes and any(a["fault_type"] == "FIBER_CUT" for a in guard.alerts)


def test_rogue_model_calls_are_refused_and_rules_still_heal(monkeypatch):
    rogue = json.dumps({"tool_calls": [
        {"name": "apply_qos_policy", "arguments": {"link_id": "SPAN_01", "priority_mode": "DROP_ALL"}},
        {"name": "format_disk", "arguments": {}},
        {"name": "reroute_traffic", "arguments": {"wrong": 1}},
    ]})
    server, _ = serve(lambda: rogue)
    env(monkeypatch, server)
    guard = Guardrails()
    agent = Agent(guard, hf=hf_reasoner_from_env())
    run(agent, guard, [("snap", None)])
    assert guard.stats["blocked"] >= 1
    assert L1 in guard.sim.routes and guard.service_health()["worst_loss_pct"] < 1.0


def test_gradio_space_api(monkeypatch):
    server, seen = serve(lambda: "hello", gradio=True)
    monkeypatch.setenv("HF_ENDPOINT_URL", f"http://127.0.0.1:{server.server_port}/x.hf.space")
    assert hf_reasoner_from_env()("sys", "usr") == "hello"
    assert seen[0][0].endswith("/gradio_api/call/chat") and seen[0][2] == {"data": ["sys", "usr"]}


def test_parse_tool_calls_accepts_fences_and_rejects_junk():
    ok = '```json\n{"tool_calls":[{"name":"reroute_traffic","arguments":{"a":1}}]}\n```'
    assert parse_tool_calls(ok) == [("reroute_traffic", {"a": 1})]
    for bad in ("no json", '{"tool_calls": 3}', '{"tool_calls":[{"name":"x"}]}'):
        with pytest.raises(ValueError):
            parse_tool_calls(bad)


def test_space_prompt_matches_training_prompt_shape():
    class Tok:
        def apply_chat_template(self, messages, **kw):
            assert kw["enable_thinking"] is False and kw["add_generation_prompt"] is True
            return "|".join(m["role"] for m in messages)
    assert spaces_app.build_prompt(Tok(), "s", "u") == "system|user"


def test_dataset_rows_hold_the_rules_ground_truth(tmp_path):
    rows = make_llm_dataset.run([("snap", None)], noise=0.5, seed=3)
    assert rows
    out = tmp_path / "t.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    stats = make_llm_dataset.check(out)
    assert stats["reroute_traffic"] >= 1 and stats["dispatch_field_alert"] >= 1
    answer = json.loads(rows[0]["messages"][2]["content"])["tool_calls"]
    assert answer == json.loads(oracle_reply([("snap", None)]))["tool_calls"]  # scrubbed, same order as the rules
