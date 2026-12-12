"""Evidence-based diagnosis and the autonomy ladder.

``classify`` turns one link's readings into a cause, a deterministic confidence score and a tier:

    ACT     enough independent signals agree: the guardrails may act on their own
    ASK     the evidence is thin or conflicts: a human approves before anything changes
    NOTIFY  an early warning: open a maintenance ticket, change nothing
    NONE    nothing to do

The score is computed from the readings, never from a model's own claim of certainty.
No signal is ever trusted alone: a single low optical reading is the textbook sign of a
miscalibrated sensor (digital diagnostics are only accurate to about +-3 dB).
"""
from __future__ import annotations

from typing import Dict, List

RX_ALARM_DBM = -18.0  # receiver close to its sensitivity limit
RX_WARN_DBM = -12.0  # early warning: connector or splice slowly losing light
BER_ALARM = 1e-5
BER_WARN = 1e-8
TX_LOW_DBM = -8.0  # transmitter far below its healthy output
LOSS_BUDGET_OK_DB = 6.0  # tx - rx within this means the fibre path itself is fine
LOSS_ALARM_PCT = 1.0
UPSTREAM_LOSS_PCT = 50.0
CONGESTION_UTIL_PCT = 95.0
UNCONGESTED_UTIL_PCT = 90.0
ACT_THRESHOLD = 0.6
ASK_THRESHOLD = 0.3

# Weights of the three independent symptoms of a fibre problem (they sum to 1.0).
W_LIGHT, W_ERRORS, W_LOSS = 0.35, 0.35, 0.30

ASK_CAUSES = frozenset({"SENSOR_SUSPECT", "AMBIGUOUS"})
REROUTE_CAUSES = frozenset({"FIBER_CUT", "FIBER_DEGRADED", "FAILING_LASER", "UPSTREAM_OUTAGE", "LINK_FLAPPING"})


def _result(cause: str, score: float, tier: str, evidence: List[str]) -> Dict:
    return {"cause": cause, "score": round(score, 2), "tier": tier, "evidence": evidence[:3]}


def classify(link: dict, flapping: bool = False) -> Dict:
    """Diagnose one telemetry link dict (see schema.py)."""
    rx, tx, ber = link["rx_dbm"], link["tx_dbm"], link["crc_ber"]
    loss, util = link["packet_loss_pct"], link["utilization_pct"]
    budget = tx - rx

    if link["status"] == "CUT" or rx <= -30.0:
        if flapping:
            return _result("LINK_FLAPPING", 0.9, "ACT", [
                "Link keeps dropping and returning (3+ state changes in 12 s)",
                f"Right now: receive power {rx:.1f} dBm, loss {loss:.0f}%",
                "A real cut stays down. A flapping link points at an optic, connector or power feed",
            ])
        return _result("FIBER_CUT", 1.0, "ACT", [
            f"No light arriving: receive power {rx:.1f} dBm while we still transmit {tx:.1f} dBm",
            f"Bit-error rate {ber:.0e} and packet loss {loss:.0f}%: every signal agrees",
            "Physical break: traffic must move to another path and a crew must splice",
        ])

    rx_low, ber_high = rx <= RX_ALARM_DBM, ber > BER_ALARM
    loss_unexplained = loss >= LOSS_ALARM_PCT and util <= UNCONGESTED_UTIL_PCT
    tx_low = tx <= TX_LOW_DBM
    optical = (rx_low, ber_high, loss_unexplained)

    if loss >= UPSTREAM_LOSS_PCT and not rx_low and not ber_high and util <= UNCONGESTED_UTIL_PCT:
        return _result("UPSTREAM_OUTAGE", 0.9, "ACT", [
            f"Our light is healthy ({rx:.1f} dBm) and error-free ({ber:.0e})",
            f"Yet {loss:.0f}% of packets are lost and the link is not busy ({util:.0f}% used)",
            "The fault is beyond our fibre: fail over to the other transit circuit and call the provider",
        ])

    if any(optical) and tx_low and budget <= LOSS_BUDGET_OK_DB:
        return _result("FAILING_LASER", 0.9, "ACT", [
            f"Our own transmitter is weak: {tx:.1f} dBm (healthy is about -1.5)",
            f"Fibre loss between the ends is normal ({budget:.1f} dB), so the glass is fine",
            "Swap the optical module; no splicing crew needed",
        ])

    if any(optical):
        score = W_LIGHT * rx_low + W_ERRORS * ber_high + W_LOSS * loss_unexplained
        seen = [name for name, hit in zip(("low light", "bit errors", "unexplained packet loss"), optical) if hit]
        if score >= ACT_THRESHOLD:
            return _result("FIBER_DEGRADED", score, "ACT", [
                f"Receive power {rx:.1f} dBm while transmit is normal ({tx:.1f} dBm)",
                f"{len(seen)} of 3 independent signals agree: {', '.join(seen)}",
                "Light is leaking from a bend or dirty connector; this is not traffic",
            ])
        only_light = rx_low and not ber_high and not loss_unexplained
        return _result("SENSOR_SUSPECT" if only_light else "AMBIGUOUS", score, "ASK" if score >= ASK_THRESHOLD else "NOTIFY", [
            f"Only one signal is off: {seen[0]} (receive {rx:.1f} dBm, errors {ber:.0e}, loss {loss:.2f}%)",
            "Packets are flowing normally, so this may be a miscalibrated sensor rather than a fault"
            if only_light else "The other signals look normal, so the cause is not visible from here",
            "Not enough evidence to move traffic on its own: a human decides",
        ])

    if util > CONGESTION_UTIL_PCT:
        return _result("CONGESTION", 0.9, "ACT", [
            f"Optics are healthy ({rx:.1f} dBm, errors {ber:.0e})",
            f"But the link is {util:.0f}% full and dropping {loss:.1f}% of packets",
            "This is traffic, not fibre: shape bulk traffic, no truck roll",
        ])

    if tx_low and budget <= LOSS_BUDGET_OK_DB:
        return _result("OPTICS_AGING", 0.5, "NOTIFY", [
            f"Transmit power has sunk to {tx:.1f} dBm and is still falling",
            "Nothing is failing yet: packets are fine",
            "Schedule a module swap before it becomes an outage",
        ])
    if rx <= RX_WARN_DBM or ber > BER_WARN:
        return _result("EARLY_WARNING", 0.4, "NOTIFY", [
            f"Receive power {rx:.1f} dBm and error rate {ber:.0e} are worse than normal",
            "Still above the alarm limits and no packets are lost",
            "Typical of a dirty connector: clean it at the next visit",
        ])
    return _result("HEALTHY", 0.0, "NONE", ["All readings are normal"])
