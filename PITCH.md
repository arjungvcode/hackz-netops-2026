# Pitch, demo script and judge answers

## One line
**An AI network engineer that can tell a bent fibre from a traffic jam, fix it in seconds, and is physically unable to make it worse.**

## 30-second opening
"On a normal monitoring screen, a pinched fibre and a rush-hour surge look the same: packets drop, latency rises.
They need opposite fixes. One needs a reroute and a technician. The other needs traffic shaping and no truck at all.
Our system reads the light in the fibre to tell them apart, acts through four safety-checked tools, proves the fix worked,
and undoes it if it didn't."

## Demo script (about 3.5 minutes)
Press **Reset** between steps. Wait for the log to show "Fix confirmed" before talking over the next one.

| # | Click | Say | Point at |
|---|---|---|---|
| 1 | nothing | "Healthy network. No AI is running, because there is nothing to think about." | "ticks needing no AI" |
| 2 | Flood Traffic | "Loss is rising, but the light is perfect. So it shapes traffic and sends **no truck**." | Rx gauge, dispatch card |
| 3 | Bend Cable | "Same symptom, different cause: receive power falls while transmit stays normal. Now it reroutes." | Rx gauge, map turns cyan |
| 4 | Saturate Backup, then Snap Fiber | "The obvious fix would overload the backup. It sheds bulk traffic first, then moves." | log order: QoS before reroute |
| 5 | Sabotage Backup, then Bend Cable | "The backup looks fine until you use it. Watch: it checks its own work, **rolls back**, and finds another path." | ROLLED BACK line |
| 6 | Unsafe AI Proposal | "What if the AI hallucinates? It can only ask. Python decides." | red BLOCKED lines |
| 7 | Site Power Fail | "Three fibres go dark. Not three splicing crews: one power crew." | single work order |
| 7a | Cut Conduit | "Two fibres in one duct die together. One crew to the duct, and it skips the backup that shares it." | CONDUIT_CUT order |
| 7b | Provider Outage | "Our light is perfect, the internet is gone. That is the provider's fault: fail over, open a ticket, no truck." | UPSTREAM_OUTAGE order |
| 7c | Odd Sensor | "One reading looks bad, packets are fine. It will not move traffic on one signal. A person decides." | Approve button, audit trail |
| 7d | Failing Laser | "It warned us before it failed, and the fix is a module swap, not a splicing crew." | EARLY_WARNING then FAILING_LASER |
| 8 | Chaos (offer to a judge) | "Pick any moment. These faults are random, and the seed is logged so we can replay it." | seed in log |

If time is short, do 2, 3, 5, 6.

## Numbers we can defend
Measured on our simulator with the offline rules, 1 tick = 1 second:

- Service back under 1% loss **1 to 3 seconds** after it first crosses 1%.
- In a 60-second incident, the AI is escalated **once** (3 times in the rollback case), not 60 times.
- The local screening check takes about **1 microsecond** per tick.
- Each judge scenario passes **5 consecutive runs**; 40 random compound-fault seeds settle without flapping.

Say "in simulation" every time. Live model calls add their own seconds, which we have not measured yet.

## Judge questions

**"Why do you need an LLM? A few if-statements could do this."**
"For these faults, yes, and we built exactly that: it is the guaranteed floor and the offline fallback. When the rules see
work to do, Claude diagnoses it, chooses among the actions the guardrails allow, and writes the root cause for the technician.
We deliberately never let it hold the safety logic."
*Do not claim the model handles cases the rules cannot: today it is only called when the rules also have an action.*

**"What stops a hallucination taking the network down?"**
"The model has four tools and no command line. Each call is checked: backup alive, load under 90%, no rerouting of healthy
fibre, at most two changes per link. Two seconds later we measure, and roll back if things got worse."

**"Your rollback: what if the old path is dead?"**
"We only roll back if the old route would be better right now. After a cut it never is, so we keep the new route and escalate."

**"Doesn't rerouting oscillate?"**
"A path that failed is never retried, and we return to the primary only after 15 healthy seconds in a row."

**"It's a simulator. What about real hardware?"**
"Correct, it is a simulator. Everything above it reads one JSON contract. On real equipment you would write a collector for
optical diagnostics and streaming telemetry, and a control adapter behind the same four functions. We have not built or
tested either."

**"You're sending network data to a cloud AI?"**
"Site and link names are replaced with NODE_01 and SPAN_01 first; the panel shows exactly what is sent, and a test checks
that no real name gets through. The shape of the network and its readings are still sent. With no keys, nothing leaves the machine."

**"What happens if the Wi-Fi drops now?"**
"Nothing. Any failed call falls back to local rules, and the dashboard loads no outside files."

## Theory, if a telecom judge digs in
- **dBm** is logarithmic: 3 dB less is half the light; 10 dB less is one tenth.
- **Bent fibre** leaks light, so receive power drops while transmit power stays normal. A failing transmitter would show low
  transmit power too.
- **CRC / bit errors** climb sharply as receive power nears the receiver's sensitivity limit, while the link still says "up".
- **Queueing (M/M/1):** time waiting in queue is `ρ / (μ − λ)`; total time in the system is `1 / (μ − λ)`. Both grow
  hyperbolically as utilisation ρ approaches 1. Not "exponentially".

## New judge answers
**"How is this different from a threshold script?"** `python3 baseline.py`: on a surge or a cut conduit the plain bot leaves
28% to 100% loss in simulation; ours ends under 1%, and sends no crew for faults that need none.
**"Why not just let the AI act?"** "Confidence comes from independent readings, not the model's own word. One signal asks a
person; two agree and it acts. A change freeze makes everything ask."
**"What standards?"** Say "in the style of" and point at docs/STANDARDS.md. Never say certified or compliant.

## Don't say
- "XGBoost scores 100%". That is on synthetic data we generated to match our own simulator, not on real fibre.
- "ML predicts the fault seconds early". It logs one tick before the rule gate, because it skips the 2-second debounce. It never acts.
- "Guaranteed", "production ready", "carrier grade", "Level 4 autonomy".
- Market percentages or truck-roll costs, unless you can show the source.
- "Gemini 2.5": it was shut down on 1 December 2026.
- "Without changing a single line" about real hardware.

## Before you go on stage
1. `python3 -m pytest -q` passes. Click Bend Cable once and check an `ML_GATE` line appears; without the ML packages it is silently off.
2. `python3 main.py` then open http://127.0.0.1:8000.
3. With keys: copy `.env.example` to `.env`, fill it in, restart, and **run every demo step once**. Check the header says LIVE
   and the log shows TIER1 and TIER2 lines with no "unavailable".
4. If anything about live mode looks slow or odd: `python3 main.py --offline`.
