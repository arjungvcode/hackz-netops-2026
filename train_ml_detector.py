"""Train an interpretable Tier-1 XGBoost optical fault detector for HACK-Z 2026."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from simulator import (BENT_CRC_BER, BENT_LOSS_PCT, BENT_RAMP_TICKS, BENT_TARGET_RX_DBM,
                       HEALTHY_CRC_BER, HEALTHY_LOSS_PCT, HEALTHY_RX_DBM)

CLASSES = [
    "HEALTHY",
    "FIBER_CUT",
    "BEND_GRAY_FAILURE",
    "CONGESTION_SURGE",
    "NODE_POWER_FAILURE",
    "OPTICS_AGING",
    "UPSTREAM_OUTAGE",
]

FEATURE_NAMES = [
    "tx_dbm",
    "rx_dbm",
    "tx_rx_gap_db",
    "log10_ber",
    "packet_loss_pct",
    "utilization_pct",
    "rx_slope_3s",
    "ber_log_delta_3s",
    "util_delta_3s",
    "site_dark",
]


def _make_sample(
    rng: np.random.Generator,
    tx: float,
    rx: float,
    ber: float,
    loss: float,
    util: float,
    rx_slope: float,
    ber_delta: float,
    util_delta: float,
    site_dark: int,
) -> list[float]:
    ber_clamped = max(1e-12, min(1.0, ber))
    return [
        tx,
        rx,
        tx - rx,
        math.log10(ber_clamped),
        max(0.0, min(100.0, loss)),
        max(0.0, min(100.0, util)),
        rx_slope,
        ber_delta,
        util_delta,
        float(site_dark),
    ]


def _dark_link(rng: np.random.Generator, site_dark: int) -> list[float]:
    """One dark link. Cut and site blackout differ only in site_dark, or the model learns noise."""
    return _make_sample(
        rng, rng.normal(-1.5, 0.2), rng.uniform(-42.0, -32.0), rng.uniform(0.2, 1.0),
        100.0 if rng.random() < 0.5 else rng.uniform(95.0, 100.0), rng.uniform(0.0, 42.0),
        rng.uniform(-38.0, -18.0) if rng.random() < 0.6 else rng.normal(0, 0.2),  # onset, or already dark
        rng.uniform(8.0, 12.0) if rng.random() < 0.8 else rng.normal(0, 0.15), rng.normal(-15, 10), site_dark,
    )


def _simulator_bend(rng: np.random.Generator) -> tuple[float, ...]:
    """(rx, log_ber, loss, rx_slope, ber_delta) on the simulator's own ramp, where BER is linear."""
    age = int(rng.integers(1, BENT_RAMP_TICKS + 4))  # past the ramp the reading holds steady
    now = min(age / BENT_RAMP_TICKS, 1.0)
    before = min(max(age - 2, 0) / BENT_RAMP_TICKS, 1.0)
    loss_end = BENT_LOSS_PCT
    if rng.random() < 0.2:  # brownout: full degradation at once, double loss
        now, before, loss_end = 1.0, float(rng.integers(0, 2)), 2 * BENT_LOSS_PCT

    def at(p: float) -> tuple[float, float]:
        rx = HEALTHY_RX_DBM + (BENT_TARGET_RX_DBM - HEALTHY_RX_DBM) * p
        return rx, math.log10(HEALTHY_CRC_BER + (BENT_CRC_BER - HEALTHY_CRC_BER) * p)

    (rx, log_ber), (old_rx, old_log_ber) = at(now), at(before)
    loss = HEALTHY_LOSS_PCT + (loss_end - HEALTHY_LOSS_PCT) * now
    return rx + rng.normal(0, 0.3), log_ber, loss, rx - old_rx, log_ber - old_log_ber


def generate_dataset(samples_per_class: int = 3000, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate noise-augmented DDM windows matching simulator physics + early ramps."""
    rng = np.random.default_rng(seed)
    X: list[list[float]] = []
    y: list[int] = []

    for _ in range(samples_per_class):
        # 0: HEALTHY (includes benign brief traffic bumps and minor laser drift)
        tx = rng.normal(-1.5, 0.25)
        rx = rng.normal(-3.2, 0.9)
        ber = 10 ** rng.uniform(-12.0, -10.5)
        loss = abs(rng.normal(0.01, 0.04))
        util = rng.uniform(20.0, 82.0)
        X.append(_make_sample(rng, tx, rx, ber, loss, util, rng.normal(0, 0.2), rng.normal(0, 0.15), rng.normal(0, 2.5), 0))
        y.append(0)

        # 1: FIBER_CUT (sudden LOS; both end sites still have light on another fibre)
        X.append(_dark_link(rng, 0))
        y.append(1)

        # 2: BEND_GRAY_FAILURE (includes early ramp at -8 to -24 dBm before hard cutoff!)
        tx = rng.normal(-1.5, 0.2)
        stage = rng.uniform(0.25, 1.0)  # 0.25 = early bend warning, 1.0 = full bend
        rx = -3.0 - stage * rng.uniform(14.0, 22.0) + rng.normal(0, 0.6)
        log_ber = -12.0 + stage * rng.uniform(6.0, 8.5) + rng.normal(0, 0.3)
        loss = stage * rng.uniform(0.4, 5.5)
        util = rng.uniform(0.0, 95.0)  # a bend happens at any load, including after traffic moves away
        rx_slope = -rng.uniform(2.0, 6.5) * stage
        ber_delta = rng.uniform(1.5, 5.0) * stage
        if rng.random() < 0.5:
            rx, log_ber, loss, rx_slope, ber_delta = _simulator_bend(rng)
        X.append(_make_sample(rng, tx, rx, 10 ** log_ber, loss, util, rx_slope, ber_delta, rng.normal(0, 1.5), 0))
        y.append(2)

        # 3: CONGESTION_SURGE (healthy light, high utilization + rising delay/loss)
        tx = rng.normal(-1.5, 0.2)
        rx = rng.normal(-3.1, 0.8)
        ber = 10 ** rng.uniform(-12.0, -10.5)
        util = rng.uniform(88.0, 99.5)
        loss = rng.uniform(1.2, 9.0)
        X.append(_make_sample(rng, tx, rx, ber, loss, util, rng.normal(0, 0.2), rng.normal(0, 0.15),
                              rng.uniform(8.0, 60.0) if rng.random() < 0.6 else rng.normal(0, 2.5), 0))
        y.append(3)

        # 4: NODE_POWER_FAILURE (correlated blackout: every fibre into an end site is dark)
        X.append(_dark_link(rng, 1))
        y.append(4)

        # 5: OPTICS_AGING (our own transmitter sinks; the fibre between the ends is fine)
        tx = rng.uniform(-17.5, -6.0)
        rx = tx - 1.5 - rng.uniform(0.0, 1.5) + rng.normal(0, 0.3)
        late = rng.random() < 0.5
        X.append(_make_sample(
            rng, tx, rx, 10 ** (rng.uniform(-9.0, -6.0) if late else rng.uniform(-12.0, -11.0)),
            rng.uniform(0.2, 2.5) if late else abs(rng.normal(0.01, 0.04)), rng.uniform(20.0, 80.0),
            rng.uniform(-3.0, -0.5), rng.uniform(0.0, 2.0) if late else rng.normal(0, 0.15), rng.normal(0, 2.0), 0))
        y.append(5)

        # 6: UPSTREAM_OUTAGE (our light and errors are fine, the provider beyond it drops the packets)
        X.append(_make_sample(
            rng, rng.normal(-1.5, 0.2), rng.normal(-3.1, 0.8), 10 ** rng.uniform(-12.0, -10.5),
            rng.uniform(50.0, 100.0), rng.uniform(15.0, 88.0), rng.normal(0, 0.2), rng.normal(0, 0.15),
            rng.normal(0, 2.0), 0))
        y.append(6)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def main() -> None:
    X, y = generate_dataset(samples_per_class=3000, seed=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=120,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    macro_f1 = float(f1_score(y_test, preds, average="macro"))
    accuracy = float(np.mean(preds == y_test))

    print("\n=== XGBoost Optical Fault Classifier Evaluation ===")
    print(classification_report(y_test, preds, target_names=CLASSES, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

    importances = {
        name: round(float(score), 4)
        for name, score in sorted(
            zip(FEATURE_NAMES, model.feature_importances_),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }
    print("\nTop Feature Drivers:", json.dumps(importances, indent=2))

    out_dir = Path(__file__).parent / "models"
    out_dir.mkdir(exist_ok=True)
    model_path = out_dir / "optical_xgb.json"
    model.save_model(model_path)

    metrics = {
        "model_type": "XGBoost Multi-Class Optical Fault Classifier",
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "classes": CLASSES,
        "feature_importances": importances,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\n[SAVED] Model -> {model_path} | Metrics -> models/metrics.json")


if __name__ == "__main__":
    main()
