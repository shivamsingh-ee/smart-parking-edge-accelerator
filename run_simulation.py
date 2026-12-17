"""Reproducible SIMULATION study for the smart-parking paper.

IMPORTANT: every number produced here comes from synthetic traces generated
by the documented generative models below, plus an analytical energy model
with assumed parameters. Nothing here is a field measurement, a hardware
measurement, or a public-dataset result. The manuscript must label these
results as simulation results with the assumptions stated.

Run:  python3 code/src/run_simulation.py
Outputs (relative to project root):
  results/simulation_results.json
  results/*.csv
  figures/*.png
Only numpy / pandas / matplotlib are required.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"; FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
SEED = 42
CLASSES = ["vacant", "car", "EV", "bike", "false_trigger"]
OCCUPIED = {1, 2, 3}

# ---------------------------------------------------------------- fusion ----
# Synthetic magnetometer + second-sensor (ultrasonic/radar) event features.
# Class-conditional Gaussians; parameters are ASSUMED simulation parameters
# chosen so EV and bike overlap vacant/false-trigger more than car does,
# reflecting the qualitative hard cases in the literature. They are not
# fitted to any real sensor trace.
# features: [mag_mean_dev_uT, mag_peak_dev_uT, axis_ratio, event_duration_s,
#            mag_variance, baseline_drift, ultrasonic_range_m, radar_rcs,
#            range_variance]
CLASS_PARAMS = {
    #          mean vector                                   std vector
    "vacant":        ([2, 4, .45, 3, 1.0, .5, 2.6, .05, .30],
                      [2, 3, .15, 2, .8, .4, .5, .05, .20]),
    "car":           ([38, 62, .72, 18, 9.0, 1.0, .45, 1.6, .05],
                      [10, 15, .12, 6, 4.0, .6, .18, .5, .04]),
    "EV":            ([20, 34, .62, 16, 6.0, 1.0, .50, 1.3, .06],
                      [9, 14, .14, 6, 3.5, .6, .20, .5, .05]),
    "bike":          ([11, 19, .55, 10, 4.0, .8, .85, .55, .12],
                      [6, 9, .15, 5, 2.5, .5, .35, .30, .10]),
    "false_trigger": ([14, 26, .50, 6, 5.0, .7, 2.4, .10, .28],
                      [7, 11, .16, 4, 3.0, .5, .6, .10, .20]),
}
PRIORS = np.array([.30, .30, .15, .10, .15])
MAG_IDX = list(range(6)); ALL_IDX = list(range(9))

def gen_fusion(rng, n):
    y = rng.choice(5, size=n, p=PRIORS)
    X = np.zeros((n, 9))
    for c, name in enumerate(CLASSES):
        m = y == c
        mu, sd = CLASS_PARAMS[name]
        X[m] = rng.normal(np.array(mu), np.array(sd), size=(m.sum(), 9))
    X[:, [0, 1, 3, 4, 6, 7, 8]] = np.clip(X[:, [0, 1, 3, 4, 6, 7, 8]], 0, None)
    return X, y

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)

def train_softmax(X, y, seed, epochs=300, lr=0.5, l2=1e-4):
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    W = rng.normal(0, .01, (X.shape[1], 5)); b = np.zeros(5)
    Y = np.eye(5)[y]
    for _ in range(epochs):
        P = softmax(Xs @ W + b)
        G = (P - Y) / len(y)
        W -= lr * (Xs.T @ G + l2 * W); b -= lr * G.sum(0)
    return {"W": W, "b": b, "mu": mu, "sd": sd}

def predict_proba(model, X, W=None, b=None):
    W = model["W"] if W is None else W; b = model["b"] if b is None else b
    return softmax(((X - model["mu"]) / model["sd"]) @ W + b)

def class_metrics(y, pred):
    acc = float((y == pred).mean())
    f1 = {}
    for c, name in enumerate(CLASSES):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1[name] = float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0
    true_occ = np.isin(y, list(OCCUPIED)); pred_occ = np.isin(pred, list(OCCUPIED))
    return {
        "accuracy": acc, "f1": f1,
        "false_occupied_rate": float(pred_occ[~true_occ].mean()),
        "false_vacant_rate": float((~pred_occ)[true_occ].mean()),
        "confusion_matrix_rows_true_cols_pred": [
            [int(((y == i) & (pred == j)).sum()) for j in range(5)] for i in range(5)],
    }

def quantize_int8(W):
    scale = np.abs(W).max() / 127.0
    return np.round(W / scale).clip(-127, 127) * scale, scale

def fusion_experiment(seed=SEED):
    rng = np.random.default_rng(seed)
    X, y = gen_fusion(rng, 6000)
    idx = rng.permutation(len(y)); tr, te = idx[:4200], idx[4200:]
    mag = train_softmax(X[tr][:, MAG_IDX], y[tr], seed)
    full = train_softmax(X[tr][:, ALL_IDX], y[tr], seed)
    p_mag = predict_proba(mag, X[te][:, MAG_IDX])
    p_full = predict_proba(full, X[te][:, ALL_IDX])
    # threshold baseline: peak deviation > 25 uT -> car, else vacant
    pred_thr = np.where(X[te][:, 1] > 25, 1, 0)
    # uncertainty-gated fusion: second sensor only if mag confidence < 0.70
    uncertain = p_mag.max(1) < 0.70
    p_gated = p_mag.copy(); p_gated[uncertain] = p_full[uncertain]
    out = {
        "n_events": 6000, "n_train": 4200, "n_test": 1800, "seed": seed,
        "priors": dict(zip(CLASSES, PRIORS.tolist())),
        "uncertainty_threshold": 0.70,
        "threshold_only": class_metrics(y[te], pred_thr),
        "magnetometer_only": class_metrics(y[te], p_mag.argmax(1)),
        "fusion_always_on": class_metrics(y[te], p_full.argmax(1)),
        "fusion_gated": class_metrics(y[te], p_gated.argmax(1)),
        "second_sensor_activation_rate": float(uncertain.mean()),
    }
    out["fusion_gated"]["second_sensor_rate"] = float(uncertain.mean())
    out["fusion_always_on"]["second_sensor_rate"] = 1.0
    out["magnetometer_only"]["second_sensor_rate"] = 0.0
    out["threshold_only"]["second_sensor_rate"] = 0.0
    # quantisation of the full fusion classifier (weights only, per-tensor)
    Wq, scale = quantize_int8(full["W"])
    p_int8 = predict_proba(full, X[te][:, ALL_IDX], W=Wq)
    Wbin = np.sign(full["W"]) * np.abs(full["W"]).mean()
    p_bin = predict_proba(full, X[te][:, ALL_IDX], W=Wbin)
    out["quantisation"] = {
        "fp32_accuracy": out["fusion_always_on"]["accuracy"],
        "int8_accuracy": float((p_int8.argmax(1) == y[te]).mean()),
        "binarized_accuracy": float((p_bin.argmax(1) == y[te]).mean()),
        "n_parameters": int(full["W"].size + full["b"].size),
        "fp32_bytes": int((full["W"].size + full["b"].size) * 4),
        "int8_bytes": int(full["W"].size + full["b"].size * 4),
        "int8_scale": float(scale),
        "note": "weight-only per-tensor INT8 simulation; activations kept FP32",
    }
    return out

# ------------------------------------------------------------ prediction ----
# Simulated slot occupancy: 48 slots in 4 zones of 12, 15-min steps, 70 days.
# Latent logit = daily pattern + zone latent AR(1) + slot offset + weekly
# effect; binary occupancy sampled per step with persistence (state flips
# with probability depending on latent probability). ASSUMED parameters.
def gen_occupancy(seed=SEED, days=70, slots=48, zones=4):
    rng = np.random.default_rng(seed)
    steps = days * 96
    t = np.arange(steps); hour = (t % 96) / 4.0; dow = (t // 96) % 7
    daily = 1.5 * np.exp(-((hour - 10) ** 2) / 8) + 1.2 * np.exp(-((hour - 15) ** 2) / 10) \
        - 1.6 * np.exp(-((hour - 3) ** 2) / 6)
    weekend = np.where(dow >= 5, -0.9, 0.0)
    zone_of = np.repeat(np.arange(zones), slots // zones)
    zone_lat = np.zeros((steps, zones))
    for z in range(zones):
        e = rng.normal(0, .18, steps)
        for i in range(1, steps):
            zone_lat[i, z] = .92 * zone_lat[i - 1, z] + e[i]
    slot_off = rng.normal(0, .35, slots)
    logit = 0.55 + daily[:, None] + weekend[:, None] + zone_lat[:, zone_of] + slot_off[None, :]
    p = 1 / (1 + np.exp(-logit))
    occ = np.zeros((steps, slots), dtype=float)
    occ[0] = (rng.random(slots) < p[0]).astype(float)
    for i in range(1, steps):
        # persistence: stay with prob 0.93, else resample from p
        stay = rng.random(slots) < 0.93
        fresh = (rng.random(slots) < p[i]).astype(float)
        occ[i] = np.where(stay, occ[i - 1], fresh)
    return occ, zone_of

def adjacency(slots=48, zones=4):
    A = np.eye(slots)
    for i in range(slots):
        for j in range(slots):
            if i != j and i // (slots // zones) == j // (slots // zones) and abs(i - j) <= 2:
                A[i, j] = 1.0
    d = A.sum(1)
    Ahat = A / np.sqrt(np.outer(d, d))
    return A, Ahat

def node_features(occ, t):
    """Features at time t for every slot: current, lags, rolling means, time."""
    hour = (t % 96) / 4.0
    feats = [occ[t], occ[t - 1], occ[t - 2], occ[t - 4],
             occ[t - 3:t + 1].mean(0), occ[t - 11:t + 1].mean(0),
             np.full(occ.shape[1], np.sin(2 * np.pi * hour / 24)),
             np.full(occ.shape[1], np.cos(2 * np.pi * hour / 24))]
    return np.stack(feats, axis=1)  # slots x 8

def ridge_fit(X, Y, lam=1.0):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    return np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ Y)

def ridge_pred(X, W):
    return np.hstack([X, np.ones((len(X), 1))]) @ W

def train_mlp(X, Y, seed, hidden=32, epochs=250, lr=0.05):
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-9; Xs = (X - mu) / sd
    ymu = Y.mean(0)
    W1 = rng.normal(0, .3, (X.shape[1], hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, .3, (hidden, Y.shape[1])); b2 = np.zeros(Y.shape[1])
    Yc = Y - ymu
    for _ in range(epochs):
        H = np.tanh(Xs @ W1 + b1); out = H @ W2 + b2
        G = 2 * (out - Yc) / len(X)
        gW2 = H.T @ G; gb2 = G.sum(0)
        GH = (G @ W2.T) * (1 - H ** 2)
        gW1 = Xs.T @ GH; gb1 = GH.sum(0)
        W1 -= lr * gW1; b1 -= lr * gb1; W2 -= lr * gW2; b2 -= lr * gb2
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "mu": mu, "sd": sd, "ymu": ymu}

def mlp_pred(m, X):
    return np.tanh(((X - m["mu"]) / m["sd"]) @ m["W1"] + m["b1"]) @ m["W2"] + m["b2"] + m["ymu"]

def prediction_experiment(seed=SEED):
    occ, zone_of = gen_occupancy(seed)
    slots = occ.shape[1]; A, Ahat = adjacency(slots)
    horizons = [1, 2, 4]  # steps of 15 min
    split = int(len(occ) * 0.7)
    times = list(range(12, len(occ) - 4))
    train_t = [t for t in times if t < split]; test_t = [t for t in times if t >= split]
    # historical average: train mean occupancy by time-of-day slot (96 buckets)
    # historical average by (day-of-week, time-of-day) bucket, train only
    hist = np.zeros((7 * 96, slots))
    for b in range(7 * 96):
        rows = [t for t in train_t if (t // 96) % 7 * 96 + t % 96 == b]
        hist[b] = occ[rows].mean(0) if rows else occ[train_t].mean(0)
    def build(ts, graph):
        X, Y = [], []
        for t in ts:
            F = node_features(occ, t)
            if graph:
                F = np.hstack([F, Ahat @ F[:, :6]])
            X.append(F)
            Y.append(np.stack([occ[t + h] for h in horizons], axis=1))
        return np.vstack(X), np.vstack(Y)
    Xtr_g, Ytr = build(train_t, True); Xte_g, Yte = build(test_t, True)
    Xtr_p, _ = build(train_t, False); Xte_p, _ = build(test_t, False)
    gcn_W = ridge_fit(Xtr_g, Ytr, lam=3.0)
    mlp = train_mlp(Xtr_p, Ytr, seed)
    # per-query predictions reshaped: queries x slots x horizons (occupancy prob)
    def reshape(P): return P.reshape(len(test_t), slots, 3)
    preds = {
        "gcn": np.clip(reshape(ridge_pred(Xte_g, gcn_W)), 0, 1),
        "mlp": np.clip(reshape(mlp_pred(mlp, Xte_p)), 0, 1),
        "persistence": np.stack([np.repeat(occ[t][:, None], 3, axis=1) for t in test_t]),
        "historical_average": np.stack(
            [np.stack([hist[((t + h) // 96) % 7 * 96 + (t + h) % 96] for h in horizons], axis=1) for t in test_t]),
    }
    truth = np.stack([np.stack([occ[t + h] for h in horizons], axis=1) for t in test_t])
    # lot-level free-slot count error; full-lot subset = free slots now <= 4
    free_now = slots - occ[test_t].sum(1)
    full_mask = free_now <= 4
    out = {"slots": slots, "zones": 4, "step_minutes": 15, "days": 70,
           "train_steps": int(split), "test_queries": len(test_t),
           "full_lot_queries_free_le_4": int(full_mask.sum()),
           "mean_occupancy_rate": float(occ.mean()),
           "adjacency_density_incl_self_loops": float((A > 0).mean()),
           "adjacency_edges_incl_self_loops": int((A > 0).sum()),
           "horizons_minutes": [15, 30, 60], "seed": seed, "methods": {}}
    for name, P in preds.items():
        free_pred = slots - P.sum(1); free_true = slots - truth.sum(1)
        entry = {}
        for hi, hmin in enumerate([15, 30, 60]):
            err = free_pred[:, hi] - free_true[:, hi]
            entry[f"mae_{hmin}"] = float(np.abs(err).mean())
            entry[f"rmse_{hmin}"] = float(np.sqrt((err ** 2).mean()))
            if full_mask.sum():
                ferr = err[full_mask]
                entry[f"full_lot_mae_{hmin}"] = float(np.abs(ferr).mean())
                entry[f"full_lot_rmse_{hmin}"] = float(np.sqrt((ferr ** 2).mean()))
        out["methods"][name] = entry
    # INT8 quantisation of GCN readout weights
    Wq, _ = quantize_int8(gcn_W)
    Pq = np.clip(reshape(ridge_pred(Xte_g, Wq)), 0, 1)
    free_pred = slots - Pq.sum(1); free_true = slots - truth.sum(1)
    out["gcn_int8"] = {f"mae_{h}": float(np.abs(free_pred[:, i] - free_true[:, i]).mean())
                       for i, h in enumerate([15, 30, 60])}
    # compute model: aggregation MACs dense vs sparse (per inference)
    feat = 6
    out["compute"] = {
        "dense_aggregation_macs": int(slots * slots * feat),
        "sparse_aggregation_macs": int((A > 0).sum() * feat),
        "mac_reduction_factor": float(slots * slots / (A > 0).sum()),
        "note": "sparse and dense aggregation give identical outputs for the same adjacency; sparsity skipping saves operations, not accuracy",
    }
    # state transitions per slot per day (drives event rate in energy model)
    transitions = np.abs(np.diff(occ, axis=0)).sum(0)
    out["transitions_per_slot_per_day"] = float(transitions.mean() / 70)
    return out

# ---------------------------------------------------------------- energy ----
# Analytical energy model. ALL parameters are ASSUMED simulation values in a
# plausible range for low-power nodes; none is a measurement from this work.
ENERGY_PARAMS = {
    "sleep_power_uW": 60.0,            # magnetometer + MCU sleep, assumed
    "polling_interval_s": 60.0,        # polling baseline wakes every minute
    "wake_energy_uJ": 50.0,            # wake-up + clock restart, assumed
    "classify_energy_uJ": 350.0,       # magnetometer features + classifier, assumed
    "second_sensor_energy_uJ": 2000.0,  # ultrasonic/radar burst, assumed
    "tx_energy_mJ": 50.0,              # one LoRaWAN-class uplink, assumed
    "idle_ungated_power_mW": 2.0,      # active-idle without clock gating, assumed
    "battery_Wh": 9.36,                # 3.6 V, 2.6 Ah cell, assumed
    "candidate_events_per_day": 40.0,  # incl. false triggers, assumed
}

def energy_experiment(second_sensor_rate, transitions_per_day):
    p = dict(ENERGY_PARAMS)
    day = 86400.0
    sleep_J = p["sleep_power_uW"] * 1e-6 * day
    tx_per_day = transitions_per_day  # transmit only on genuine state change
    tx_J = tx_per_day * p["tx_energy_mJ"] * 1e-3
    def total(wakes, second_rate):
        return (sleep_J + wakes * (p["wake_energy_uJ"] + p["classify_energy_uJ"]) * 1e-6
                + wakes * second_rate * p["second_sensor_energy_uJ"] * 1e-6 + tx_J)
    configs = {
        "polling_60s": total(day / p["polling_interval_s"], 0.0),
        "polling_10s": total(day / 10.0, 0.0),
        "event_driven_mag_only": total(p["candidate_events_per_day"], 0.0),
        "event_driven_gated_fusion": total(p["candidate_events_per_day"], second_sensor_rate),
        "event_driven_fusion_always": total(p["candidate_events_per_day"], 1.0),
    }
    out = {"parameters_assumed": p, "tx_per_day_from_simulated_transitions": tx_per_day,
           "second_sensor_rate_from_fusion_sim": second_sensor_rate, "configs": {}}
    for name, J in configs.items():
        out["configs"][name] = {
            "energy_per_day_J": float(J),
            "avg_power_uW": float(J / day * 1e6),
            "battery_life_years_estimate": float(p["battery_Wh"] * 3600 / J / 365.25),
        }
    # clock-gating ablation: ungated idle power during non-sleep active windows
    # assumed active duty 1 percent of the day if clocks are not gated
    ungated_extra_J = p["idle_ungated_power_mW"] * 1e-3 * day * 0.01
    gated = configs["event_driven_gated_fusion"]
    out["clock_gating_ablation"] = {
        "assumed_ungated_active_duty": 0.01,
        "energy_per_day_J_gated": float(gated),
        "energy_per_day_J_ungated": float(gated + ungated_extra_J),
        "extra_energy_percent_without_gating": float(ungated_extra_J / gated * 100),
    }
    out["polling_vs_event_driven_factor"] = float(
        configs["polling_10s"] / configs["event_driven_gated_fusion"])
    # sensitivity: candidate events per day
    out["sensitivity_events_per_day"] = {}
    for ev in [10, 20, 40, 80, 160]:
        J = (sleep_J + ev * (p["wake_energy_uJ"] + p["classify_energy_uJ"]) * 1e-6
             + ev * second_sensor_rate * p["second_sensor_energy_uJ"] * 1e-6 + tx_J)
        out["sensitivity_events_per_day"][str(ev)] = {
            "energy_per_day_J": float(J),
            "battery_life_years_estimate": float(p["battery_Wh"] * 3600 / J / 365.25)}
    return out

# ---------------------------------------------------------------- figures ---
def figures(fus, pred, energy):
    names = ["threshold_only", "magnetometer_only", "fusion_gated", "fusion_always_on"]
    labels = ["Threshold", "Mag only", "Fusion gated", "Fusion always"]
    plt.figure(figsize=(6, 4))
    plt.bar(labels, [fus[n]["accuracy"] * 100 for n in names])
    plt.ylabel("Accuracy (%) - simulation"); plt.ylim(0, 100)
    plt.title("Fusion classifier accuracy (synthetic traces)")
    plt.tight_layout(); plt.savefig(FIGURES / "fig_fusion_accuracy.png", dpi=200); plt.close()

    plt.figure(figsize=(6, 4))
    for name in ["persistence", "historical_average", "mlp", "gcn"]:
        plt.plot([15, 30, 60], [pred["methods"][name][f"mae_{h}"] for h in [15, 30, 60]],
                 marker="o", label=name)
    plt.xlabel("Horizon (min)"); plt.ylabel("MAE of free-slot count (slots) - simulation")
    plt.title("Availability prediction MAE, 48-slot simulated lot")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(FIGURES / "fig_prediction_mae.png", dpi=200); plt.close()

    cfgs = energy["configs"]
    plt.figure(figsize=(6.5, 4))
    plt.bar([k.replace("_", "\n") for k in cfgs],
            [v["energy_per_day_J"] for v in cfgs.values()])
    plt.ylabel("Energy per day (J) - analytical model, assumed parameters")
    plt.title("Node energy per day by configuration (simulation)")
    plt.tight_layout(); plt.savefig(FIGURES / "fig_energy.png", dpi=200); plt.close()

    cm = np.array(fus["fusion_gated"]["confusion_matrix_rows_true_cols_pred"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True)
    plt.figure(figsize=(5.5, 4.5))
    plt.imshow(cmn, vmin=0, vmax=1, cmap="Blues"); plt.colorbar(label="Row fraction")
    plt.xticks(range(5), CLASSES, rotation=30, ha="left"); plt.yticks(range(5), CLASSES)
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.title("Gated fusion confusion matrix (simulation)")
    for i in range(5):
        for j in range(5):
            plt.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.tight_layout(); plt.savefig(FIGURES / "fig_confusion.png", dpi=200); plt.close()

def main():
    fus = fusion_experiment()
    # 5-seed robustness for headline fusion numbers
    seeds = []
    for s in [1, 2, 3, 4, 5]:
        r = fusion_experiment(s)
        seeds.append({"seed": s,
                      "mag_accuracy": r["magnetometer_only"]["accuracy"],
                      "gated_accuracy": r["fusion_gated"]["accuracy"],
                      "second_sensor_rate": r["second_sensor_activation_rate"]})
    fus["robustness_5_seeds"] = seeds
    fus["robustness_mean_gated_accuracy"] = float(np.mean([s["gated_accuracy"] for s in seeds]))
    fus["robustness_std_gated_accuracy"] = float(np.std([s["gated_accuracy"] for s in seeds]))
    pred = prediction_experiment()
    energy = energy_experiment(fus["second_sensor_activation_rate"],
                               pred["transitions_per_slot_per_day"])
    results = {
        "study_type": "SIMULATION ONLY - synthetic traces and analytical energy model; "
                      "no field data, no hardware measurement, no public dataset",
        "seed": SEED, "fusion": fus, "prediction": pred, "energy": energy,
    }
    (RESULTS / "simulation_results.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame([{"method": n, "accuracy": fus[n]["accuracy"],
                   **{f"f1_{k}": v for k, v in fus[n]["f1"].items()},
                   "false_occupied": fus[n]["false_occupied_rate"],
                   "false_vacant": fus[n]["false_vacant_rate"],
                   "second_sensor_rate": fus[n]["second_sensor_rate"]}
                  for n in ["threshold_only", "magnetometer_only",
                            "fusion_gated", "fusion_always_on"]]
                 ).to_csv(RESULTS / "table1_fusion.csv", index=False)
    pd.DataFrame([{"method": n, **v} for n, v in pred["methods"].items()]
                 ).to_csv(RESULTS / "table2_prediction.csv", index=False)
    pd.DataFrame([{"config": n, **v} for n, v in energy["configs"].items()]
                 ).to_csv(RESULTS / "table3_energy.csv", index=False)
    figures(fus, pred, energy)
    print(json.dumps({
        "fusion_gated_accuracy": fus["fusion_gated"]["accuracy"],
        "mag_accuracy": fus["magnetometer_only"]["accuracy"],
        "threshold_accuracy": fus["threshold_only"]["accuracy"],
        "second_sensor_rate": fus["second_sensor_activation_rate"],
        "gcn_mae": [pred["methods"]["gcn"][f"mae_{h}"] for h in [15, 30, 60]],
        "persistence_mae": [pred["methods"]["persistence"][f"mae_{h}"] for h in [15, 30, 60]],
        "energy_polling_J_day": energy["configs"]["polling_60s"]["energy_per_day_J"],
        "energy_gated_J_day": energy["configs"]["event_driven_gated_fusion"]["energy_per_day_J"],
    }, indent=2))

if __name__ == "__main__":
    main()
