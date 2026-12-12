# Standards we follow, and where we stop

We say "in the style of" or "inspired by". We do not claim certification or compliance with any of these. Everything runs in simulation.

| Standard or practice | What we took from it | Where in the code |
|---|---|---|
| SFF-8472 digital diagnostics (DDM) | Read transmit power, receive power and error rate per optic. Real readings are only accurate to about 3 dB, so one reading is never trusted alone | `confidence.py`, `simulator.py` (optional `--noise`) |
| Fast reroute, protection switching | Move protected traffic to a pre-computed alternate path within seconds | `guardrails.reroute_traffic`, `alternate_paths` |
| Shared-risk link groups (SRLG) | Fibres in one conduit die together: one work order, and the backup is flagged when it shares the conduit | `simulator.SRLGS`, `agent.rules_plan`, `get_topology_health` |
| Hysteresis against link flapping (cf. BFD, RFC 5880 damping) | Detect on two bad ticks, return to the primary only after 15 healthy ticks, never retry a path that failed | `agent.DEBOUNCE_TICKS`, `guardrails._restore` |
| NETCONF confirmed commit (RFC 6241) | Style only: every change is unconfirmed until a probe proves it, and is undone if it did not help | `guardrails._verify` |
| Active probing (PingMesh, NetBouncer) | Judge a fix by a synthetic probe's loss and round trip, not by the device saying "up" | `guardrails.probe` |
| Digital-twin what-if validation | Dry-run each change on a copy of the simulator before touching the real one | `guardrails._rehearse` |
| TM Forum autonomous-network levels | Conditional autonomy inside one domain: act alone on strong evidence, ask a human on weak evidence, open a ticket on early warnings | `confidence.py`, `guardrails._autonomy_gate` |
| ITIL change management | Change freeze, a network-wide change budget, and an append-only audit trail with evidence and approver | `guardrails.set_freeze`, `CHANGE_BUDGET`, `audit` |
| Calibrated confidence and abstention | Confidence is computed from independent readings, not from a model's own claim | `confidence.classify` |
| Data minimisation | Names are replaced with `NODE_nn` / `SPAN_nn` before any cloud call | `agent.scrub` |

## What is ours, on top
- **Evidence ladder with human approval**: one odd signal asks a person; two agree and it acts.
- **Rehearse first**: the change is tried on a twin, then applied, then verified, then undone if worse.
- **Plain-English verdict**: one sentence, the action taken, and three lines of evidence. Raw gauges stay one click away.
- **Failure the monitor cannot see**: a provider outage with healthy light is told apart from congestion and fibre faults.
- **Baseline comparison**: `python3 baseline.py` runs a plain threshold bot against the same faults.

## What we do not do
- No real hardware, no real provider network. Carrier systems are out of scope.
- No pre-FEC BER, Q-margin or OSNR yet. They need coherent optics most small sites do not run. They are a planned optional signal.
- The XGBoost model is trained on synthetic data and is advisory only.
- The baseline bot is deliberately simple. It shows why single-signal automation is risky, not that nothing else exists.
