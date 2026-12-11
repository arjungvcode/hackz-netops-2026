# hackz-netops-2026

Autonomous hybrid-AI NetOps with optical self-healing (HACK-Z 2026). Spec: [PRD.md](PRD.md). Demo script: [PITCH.md](PITCH.md).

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

## Layout

| File | Role |
|---|---|
| `schema.py` | locked telemetry contract |
| `simulator.py` | optical mesh and fault physics |
| `guardrails.py` | the only code that changes routing: checks, verification, rollback |
| `agent.py` | local gate, Gemini triage, Claude tools, offline rules, name scrubbing |
| `main.py`, `dashboard.html` | server and NOC dashboard |

## XGBoost early warning (optional)
`ml_detector.py` labels each link every tick and writes an `ML_GATE` line to the brain log. It is advisory: rules and
guardrails alone decide actions. The model is trained on synthetic data shaped to this simulator, so its test scores
say nothing about real hardware. Retrain with `python3 train_ml_detector.py`.
