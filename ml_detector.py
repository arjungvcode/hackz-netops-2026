"""Sub-millisecond Stage-1 XGBoost optical fault inference wrapper."""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path
from typing import Any

try:  # without the ML packages the detector is off and the agent runs as before
    import numpy as np
    from xgboost import XGBClassifier

    from train_ml_detector import CLASSES, FEATURE_NAMES
except Exception:  # xgboost raises its own error type when libomp is missing
    XGBClassifier = None

MODEL_PATH = Path(__file__).parent / "models" / "optical_xgb.json"


@lru_cache(maxsize=None)
def _load(path: Path):
    if XGBClassifier is None or not path.exists():
        return None
    try:
        clf = XGBClassifier(n_jobs=1)
        clf.load_model(path)
        return clf
    except Exception:
        return None


class OpticalMLDetector:
    """Runs local XGBoost inference on rolling 3-second optical DDM telemetry."""

    def __init__(self, model_path: str | Path = MODEL_PATH) -> None:
        self.model = _load(Path(model_path))
        self._history: dict[str, deque[tuple[float, float, float]]] = defaultdict(
            lambda: deque(maxlen=3)
        )

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def reset(self) -> None:
        self._history.clear()

    def predict_link(
        self,
        link_id: str,
        tx_dbm: float,
        rx_dbm: float,
        ber: float,
        packet_loss_pct: float,
        utilization_pct: float,
        site_dark: bool = False,
    ) -> dict[str, Any]:
        """Return predicted fault class, confidence, inference latency, and top driver."""
        ber_log = math.log10(max(1e-12, min(1.0, ber)))
        hist = self._history[link_id]
        hist.append((rx_dbm, ber_log, utilization_pct))

        rx_slope = rx_dbm - hist[0][0]
        ber_delta = ber_log - hist[0][1]
        util_delta = utilization_pct - hist[0][2]

        if self.model is None:
            return {"enabled": False, "label": "HEALTHY", "confidence": 0.0}

        features = np.array(
            [[
                tx_dbm,
                rx_dbm,
                tx_dbm - rx_dbm,
                ber_log,
                packet_loss_pct,
                utilization_pct,
                rx_slope,
                ber_delta,
                util_delta,
                float(site_dark),
            ]],
            dtype=np.float32,
        )

        t0 = time.perf_counter()
        probs = self.model.predict_proba(features)[0]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        idx = int(np.argmax(probs))
        label = CLASSES[idx]
        confidence = round(float(probs[idx]) * 100.0, 1)

        # Explainable driver for the AI Brain Log
        driver = "nominal"
        if label == "NODE_POWER_FAILURE":
            driver = f"every fibre into the site is dark, rx={rx_dbm:.1f} dBm"
        elif label == "FIBER_CUT":
            driver = f"rx_power={rx_dbm:.1f} dBm (LOS)"
        elif label == "BEND_GRAY_FAILURE":
            driver = f"rx_slope_3s={rx_slope:+.1f} dB, ber_delta={ber_delta:+.1f}"
        elif label == "OPTICS_AGING":
            driver = f"tx={tx_dbm:.1f} dBm is low while the fibre loss is normal"
        elif label == "UPSTREAM_OUTAGE":
            driver = f"loss={packet_loss_pct:.0f}% with healthy rx={rx_dbm:.1f} dBm and util={utilization_pct:.0f}%"
        elif label == "CONGESTION_SURGE":
            driver = f"util={utilization_pct:.0f}% with healthy rx={rx_dbm:.1f} dBm"

        return {
            "enabled": True,
            "label": label,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "driver": driver,
            "features": dict(zip(FEATURE_NAMES, [round(float(v), 3) for v in features[0]])),
        }
