# PRD: Autonomous Hybrid-AI NetOps & Optical Self-Healing Module (HACK-Z 2026)

## 1. Mission & Core Architecture
- **Objective:** Build an out-of-band (parallel) autonomous network operations (NetOps) system that monitors optical transceiver diagnostics ($T_x/R_x$ optical power in dBm, CRC bit-error rates, packet loss, and latency) across a multi-site ISP topology, distinguishes physical fiber degradation from traffic congestion, and executes verified closed-loop recovery without slowing live customer traffic.
- **Core Architectural Rule:** All modules communicate strictly through locked JSON telemetry contracts and deterministic Python control functions. **No module may block live packet flow or issue unverified raw router commands.**

## 2. Locked JSON Telemetry Schema (`schema.py` / `telemetry_schema.json`)
Every 1-second tick from `simulator.py` must conform to this exact contract across all 4 tracks:
```json
{
  "timestamp": "2026-12-10T19:54:00Z",
  "tick": 104,
  "topology": {
    "nodes": ["POP-CORE", "AGG-CAMPUS", "EDGE-SCHOOL", "EDGE-HOSTEL", "UPSTREAM"],
    "links": [
      {
        "link_id": "L1-POP-AGG",
        "source": "POP-CORE",
        "target": "AGG-CAMPUS",
        "role": "primary",
        "status": "HEALTHY",
        "tx_dbm": -1.8,
        "rx_dbm": -3.2,
        "crc_ber": 1e-12,
        "latency_ms": 2.4,
        "packet_loss_pct": 0.01,
        "utilization_pct": 42.0
      }
    ]
  },
  "active_faults": [],
  "routing_state": {
    "active_path": "PRIMARY",
    "qos_throttled": false
  }
}
```

## 3. Four-Track Module Specifications
1. **Track 1 — Optical Topology Simulator (`simulator.py`):**
   - ISP optical graph (`POP-CORE`, `AGG-CAMPUS`, `EDGE-SCHOOL`, `EDGE-HOSTEL`, plus the external `UPSTREAM` provider) with primary and backup links. Target: small ISPs, campuses, schools and small industries. Carrier networks are out of scope.
   - 1-second continuous telemetry loop outputting valid JSON snapshots.
   - Deterministic fault-state physics:
     - **Healthy Baseline:** $T_x \approx -1.5\text{ dBm}$, $R_x \approx -3.0\text{ dBm}$, negligible CRC errors, $<0.05\%$ packet loss.
     - **Clean Fiber Cut:** Sudden optical drop ($R_x \approx -40.0\text{ dBm}$), $100\%$ link loss on affected span.
     - **Degraded / Bent Fiber:** Gradual/elevated attenuation ($R_x \approx -18\text{ to }-24\text{ dBm}$) + severe CRC bit-error rate spike ($>10^{-5}$) + rising packet loss.
     - **Traffic Surge Only:** Healthy optical power ($T_x/R_x$ normal) + $>95\%$ utilization + queue drops and high latency.
     - **Saturated Backup Edge Case:** Primary link fails while backup path is already at $92\%$ utilization (requires combined reroute + QoS policy without route flapping).

2. **Track 2 — Two-Tier Hybrid AI Agent (`agent.py`):**
   - **Tier 1 (Gemini Flash Fast Screener):** Sub-second anomaly classifier inspecting 1-second JSON telemetry ticks; stays silent during healthy steady-state and triggers Tier 2 immediately upon threshold breach.
   - **Tier 2 (Claude Tool-Use Reasoner):** Diagnoses physical fiber fault vs. traffic congestion by correlating $T_x/R_x$ dBm and CRC BER against utilization. Calls only the 4 deterministic tools in `guardrails.py` and generates plain-English Root-Cause Analysis (RCA) dispatch cards.
   - **Offline Demo Fallback:** Deterministic local rule/reasoning fallback if external API keys or venue Wi-Fi drop during live judging.

3. **Track 3 — Deterministic Guardrails & Control Plane (`guardrails.py`):**
   - Four mandatory control-plane functions:
     1. `get_topology_health()` — validates current link metrics and available backup capacity.
     2. `reroute_traffic(source, target, backup_link_id)` — shifts traffic cleanly to backup fiber path.
     3. `apply_qos_policy(link_id, priority_mode)` — sheds non-critical bulk traffic when backup links exceed safe capacity (e.g., $92\%$ saturation).
     4. `dispatch_field_alert(span_id, fault_type, rca_summary, crew_action)` — emits structured field work order (e.g., fiber splicing vs. connector cleaning vs. QoS capacity upgrade).
   - **Hard Safety Interlocks:**
     - **Dual-Path Lockout:** Rejects any action that would disable or overload both primary and backup paths simultaneously.
     - **Post-Fix Math Verification & Auto-Rollback:** Verifies packet loss drops below `<1.0%` after remediation; automatically rolls back and escalates if verification fails.
     - **Anti-Flapping Dampening:** Prevents oscillation when overlapping faults (bent fiber + traffic spike) occur simultaneously.

4. **Track 4 — Command Center & Live Judge UI (`main.py` + Dashboard):**
   - Real-time 1-second NOC dashboard with:
     - Interactive ISP optical topology diagram with live link status colors (Healthy Green, Degraded Amber, Cut Red, Self-Healed Cyan).
     - Live $T_x/R_x$ dBm gauges, CRC BER counters, and packet loss / latency sparklines.
     - Streaming AI Brain Log showing Tier-1 screening -> Tier-2 tool calls -> Guardrail safety verification -> Post-fix $<1\%$ check.
     - Plain-English RCA Field Dispatch Card panel.
     - **4 Interactive Judge Fault Triggers:** `Snap Fiber`, `Bend Cable`, `Flood Traffic`, `Reset` (+ optional `Saturate Backup` toggle).

## 3A. Hybrid Decisions (Dec 11) — these override anything above that conflicts
- **Source of truth:** this PRD and the locked schema. Ideas from the execution handbook are added only as listed here.
- **Mesh:** `L1-POP-AGG` (primary), `B1-POP-AGG` (backup), `L2-AGG-SCH`, `L3-AGG-HST` (primary), `L4-SCH-HST`, `L5-POP-HST` (backup), `U1-POP-NET` (primary transit), `U2-POP-NET` (backup transit). Every span has an alternate path. `L1` and `B1` share conduit `CONDUIT-A` (shared-risk group).
- **Funnel:** Stage 0 local Python gate (healthy ticks cost nothing) → Tier 1 Gemini Flash (`gemini-3.5-flash-lite`; 2.5 Flash shut down Dec 1) → Tier 2 Claude (`claude-opus-5-5`) → offline rules if any call fails or no key is set.
- **Capacity gate:** projected load on every backup hop must be `< 90%`, using the load actually moved. Above that, QoS bulk shedding must be applied first.
- **Never reroute congestion:** a span with healthy optics is never rerouted.
- **Verification:** 2 ticks after an action, if loss is `>= 1%` *and* the previous route would now be better, roll back. If the new route is better but still lossy, keep it and escalate. Never roll traffic back onto dead fiber.
- **Anti-flapping:** max 2 mutations per link per incident; a failed path is never retried; primary is restored only after 15 healthy ticks.
- **Privacy:** site and link names are replaced with `NODE_nn` / `SPAN_nn` before any cloud call.
- **Extra demo faults:** site power failure (correlated into one work order), sabotaged backup (forces rollback), random compound "chaos", unsafe-AI-proposal refusal.
- **ISP faults (added Dec 12):** conduit cut, provider outage (healthy light, packets lost), uplink DDoS, failing laser, dirty connector, flapping link, odd sensor reading. Extra schema fault types: `OPTICS_AGING`, `CONNECTOR_DIRTY`, `TRANSIT_OUTAGE`, `LINK_FLAPPING`, `SENSOR_DRIFT`.
- **Evidence ladder (`confidence.py`):** confidence is computed from independent readings. Two or more agree: act. One: a human approves (`/api/approve`, `/api/dismiss`). Early warning: ticket only.
- **Change control:** rehearsal on a copy of the simulator before each reroute, change freeze, network-wide change budget (10 per 60 s), probe-based verification, append-only audit trail.
- **Optional noise:** `python3 main.py --noise 0.3` adds measurement noise to receive power. Off by default so the judge scenarios stay deterministic.
- **Out of scope:** sector profiles, terminal console, real hardware, carrier networks, pre-FEC / Q-margin / OSNR (planned optional signals).

## 4. Execution Gates & Definition of Done
- **Phase 1 — 40% Foundation Gate (Target: Dec 11, 10:00 PM Checkpoint):**
  - [x] Locked JSON schema + validator tests passing.
  - [x] `simulator.py` streaming baseline + clean fiber cut + traffic surge.
  - [x] `agent.py` Tier-1 screening + Tier-2 tool definitions wired.
  - [x] `guardrails.py` 4 functions + dual-path lockout unit tests passing.
  - [x] `main.py` & UI polling 1-second telemetry with 4 interactive fault buttons.
- **Phase 2 — 60% Live Sprint (Dec 12):**
  - [x] Bent-fiber & $92\%$-saturated backup edge cases active.
  - [ ] Live Tier-2 Claude tool loop + $<1\%$ packet loss auto-rollback verified. *(Rollback verified; live Claude not yet run: no API key.)*
  - [x] Overlapping faults stress-tested with zero route flapping.
  - [x] All 4 mandatory judge scenarios (`Clean Fiber Snap`, `Traffic Surge Only`, `Degraded/Bent Fiber`, `Saturated Backup`) pass **5 consecutive runs** before Hour 10.5 code freeze.
