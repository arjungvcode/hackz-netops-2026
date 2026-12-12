# hackz-netops-2026

Autonomous hybrid-AI NetOps with optical self-healing for small ISPs, campuses, schools and small industries (HACK-Z 2026). Everything runs in simulation. Spec: [PRD.md](PRD.md). Demo script: [PITCH.md](PITCH.md).

## Run

```bash
python3 main.py
```

Open http://127.0.0.1:8000. No dependencies or API keys are needed for the offline demo (Python 3.9+).

Live AI: `pip install -r requirements.txt`, copy `.env.example` to `.env`, add keys.

## Test

```bash
python3 -m pytest -q
```

## Scenarios
Core: clean fibre snap, traffic surge, bent fibre, saturated backup, site power failure, sabotaged backup, chaos, unsafe AI proposal.
ISP additions: conduit cut (two fibres, one crew), provider outage (healthy light, no truck), uplink DDoS, failing laser
(early ticket, then module swap), dirty connector (ticket only), flapping link, and an odd sensor reading (held for a human).

## Guardrails
Every change passes: healthy light is never rerouted, dual-path lockout, 90% capacity gate, rehearsal on a digital twin,
an evidence check (act / ask a human / ticket only), a change freeze, a network-wide change budget, two-second probe
verification with rollback, and an append-only audit trail. See [docs/STANDARDS.md](docs/STANDARDS.md).

`python3 baseline.py` compares a plain threshold bot with this system on the same faults. `python3 main.py --noise 0.3`
adds realistic measurement noise to receive power.

## Layout

| File | Role |
|---|---|
| `schema.py` | locked telemetry contract |
| `simulator.py` | optical mesh and fault physics |
| `confidence.py` | evidence-based diagnosis and the act / ask / ticket ladder |
| `guardrails.py` | the only code that changes routing: checks, rehearsal, approvals, verification, rollback, audit |
| `baseline.py` | threshold-bot comparison |
| `agent.py` | local gate, Gemini triage, Claude tools, offline rules, name scrubbing |
| `main.py`, `dashboard.html` | server and NOC dashboard |

## XGBoost early warning (optional)
`ml_detector.py` labels each link every tick and writes an `ML_GATE` line to the brain log. It is advisory: rules and
guardrails alone decide actions. The model is trained on synthetic data shaped to this simulator, so its test scores
say nothing about real hardware. Retrain with `python3 train_ml_detector.py`.
