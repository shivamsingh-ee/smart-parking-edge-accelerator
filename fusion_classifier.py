"""Sensor fusion classifier skeleton: vacant / car / ev / bike / false_trigger.

Wake-up design intent: a low-power magnetometer threshold crossing wakes
the node; only then are richer features extracted and the classifier run.
The wake-up threshold, false wake-up rate, and classifier accuracy must
all be measured on real labeled traces before any paper claim.

scikit-learn is optional at import time; training raises a clear error
without it. Feature extraction is pure numpy.
"""

from __future__ import annotations

import numpy as np

try:
    from metrics import CLASSES  # noqa: F401  (re-exported for callers)
except ImportError:  # imported as part of a package
    from .metrics import CLASSES  # noqa: F401

try:
    from sklearn.ensemble import RandomForestClassifier

    HAS_SKLEARN = True
except ImportError:  # pragma: no cover - depends on environment
    RandomForestClassifier = None
    HAS_SKLEARN = False


FEATURE_NAMES = [
    "delta_mag_mean",      # mean ||B - baseline|| over the event window
    "delta_mag_max",
    "delta_mag_std",
    "delta_x_mean",        # per-axis mean deviation - sign/shape cues
    "delta_y_mean",
    "delta_z_mean",
    "duration_samples",    # how long the deviation stayed above wake threshold
    "rise_slope",          # max sample-to-sample increase in delta magnitude
    "settle_std",          # std of delta magnitude in the final part of window
    # TODO: add second-sensor features here once the prototype sensor set is
    # fixed (for example ultrasonic distance, IR, or temperature). Do not
    # list a sensor in the paper that the prototype does not have.
]


def extract_features(mag_window, baseline_xyz, wake_threshold):
    """Features for one event window.

    mag_window: (n_samples, 3) magnetometer readings during one event.
    baseline_xyz: (3,) empty-slot baseline for this slot. Baseline drift
    handling (temperature, neighboring vehicles) is an open design point -
    TODO: document how baselines are estimated and refreshed.
    wake_threshold: same units as delta magnitude; used for duration.

    Returns dict feature_name -> float, in FEATURE_NAMES order via
    feature_vector() below.
    """
    mag = np.asarray(mag_window, dtype=float)
    base = np.asarray(baseline_xyz, dtype=float)
    if mag.ndim != 2 or mag.shape[1] != 3 or mag.shape[0] == 0:
        raise ValueError("mag_window must be (n_samples, 3) with n_samples >= 1")
    if base.shape != (3,):
        raise ValueError("baseline_xyz must be shape (3,)")

    delta_vec = mag - base
    delta_mag = np.linalg.norm(delta_vec, axis=1)
    n = len(delta_mag)
    settle_start = max(0, int(0.75 * n))
    diffs = np.diff(delta_mag) if n > 1 else np.array([0.0])

    return {
        "delta_mag_mean": float(np.mean(delta_mag)),
        "delta_mag_max": float(np.max(delta_mag)),
        "delta_mag_std": float(np.std(delta_mag)),
        "delta_x_mean": float(np.mean(delta_vec[:, 0])),
        "delta_y_mean": float(np.mean(delta_vec[:, 1])),
        "delta_z_mean": float(np.mean(delta_vec[:, 2])),
        "duration_samples": float(np.sum(delta_mag >= float(wake_threshold))),
        "rise_slope": float(np.max(diffs)) if diffs.size else 0.0,
        "settle_std": float(np.std(delta_mag[settle_start:])),
    }


def feature_vector(feature_dict):
    """Ordered numeric vector matching FEATURE_NAMES."""
    return np.array([float(feature_dict[name]) for name in FEATURE_NAMES],
                    dtype=float)


class FusionClassifier:
    """Random-forest placeholder classifier over extracted features.

    TODO: model choice is a placeholder. Compare at least a small decision
    tree / random forest (edge-friendly) against the threshold baseline on
    the same split, and report model size + inference cost if edge claims
    are made. An FPGA-targeted model may need quantization - not done here.
    """

    def __init__(self, seed=42, n_estimators=200):
        if not HAS_SKLEARN:
            raise ImportError(
                "scikit-learn is not installed - pip install -r "
                "requirements.txt to train the fusion classifier. Feature "
                "extraction in this module works without it."
            )
        self.seed = int(seed)
        self.model = RandomForestClassifier(
            n_estimators=int(n_estimators), random_state=self.seed, n_jobs=-1
        )
        self.classes_ = None

    def fit(self, feature_dicts, labels):
        X = np.stack([feature_vector(d) for d in feature_dicts])
        y = np.asarray([str(v) for v in labels])
        unknown = set(y) - set(CLASSES)
        if unknown:
            raise ValueError(f"unknown labels {sorted(unknown)}; expected {CLASSES}")
        self.model.fit(X, y)
        self.classes_ = list(self.model.classes_)
        return self

    def predict(self, feature_dicts):
        if self.classes_ is None:
            raise RuntimeError("classifier is not fitted yet")
        X = np.stack([feature_vector(d) for d in feature_dicts])
        return self.model.predict(X)
