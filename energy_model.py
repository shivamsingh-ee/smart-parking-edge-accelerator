"""Energy-per-event model: formulas only, explicit assumption parameters.

Every default below is an ASSUMPTION placeholder, not a measured value.
Replace each one with a datasheet figure (cited) or a prototype / FPGA
measurement before using any output in the paper, and state in the paper
which inputs were measured and which were assumed.

Model sketch per node per day:
  E_day = P_sleep * T_sleep
        + N_wake * E_wake
        + N_inference * E_inference
        + N_tx * E_tx
where N_wake includes false wake-ups, and N_tx is transmissions per day.
Battery life = battery energy / E_day. No other losses are modeled -
self-discharge, regulator efficiency, and temperature derating are TODOs
if lifetime claims are made.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EnergyAssumptions:
    """All values are ASSUMPTION placeholders until measured / cited."""

    # ASSUMPTION placeholder - replace with measured sleep power (watts).
    sleep_power_w: float = 10e-6
    # ASSUMPTION placeholder - energy to wake and sample sensors (joules).
    wake_energy_j: float = 1e-3
    # ASSUMPTION placeholder - energy per classifier / GCN inference (joules).
    inference_energy_j: float = 5e-3
    # ASSUMPTION placeholder - energy per radio transmission (joules).
    tx_energy_j: float = 20e-3
    # ASSUMPTION placeholder - wake events per day, including false wake-ups.
    wakes_per_day: float = 100.0
    # ASSUMPTION placeholder - inferences per day (<= wakes if some wakes
    # are rejected by a cheap pre-check; state the policy in the paper).
    inferences_per_day: float = 100.0
    # ASSUMPTION placeholder - transmissions per day.
    transmissions_per_day: float = 100.0
    # ASSUMPTION placeholder - battery capacity in watt-hours.
    battery_capacity_wh: float = 10.0
    # Seconds per day the node is asleep. Default assumes wake/inference/tx
    # time is negligible vs a day; TODO: subtract active time if measured.
    sleep_seconds_per_day: float = 86400.0

    notes: dict = field(default_factory=lambda: {
        "status": "ASSUMPTION placeholders - not measured values",
    })


def energy_per_day_j(a: EnergyAssumptions) -> dict:
    """Daily energy breakdown in joules, from assumption parameters only."""
    sleep_j = a.sleep_power_w * a.sleep_seconds_per_day
    wake_j = a.wakes_per_day * a.wake_energy_j
    inference_j = a.inferences_per_day * a.inference_energy_j
    tx_j = a.transmissions_per_day * a.tx_energy_j
    total_j = sleep_j + wake_j + inference_j + tx_j
    return {
        "sleep_j_per_day": sleep_j,
        "wake_j_per_day": wake_j,
        "inference_j_per_day": inference_j,
        "tx_j_per_day": tx_j,
        "total_j_per_day": total_j,
        "status": "model estimate from ASSUMPTION parameters - not measured",
    }


def energy_per_event_j(a: EnergyAssumptions) -> float:
    """Marginal energy of one wake + inference + transmission event (joules).

    Excludes sleep energy, which is a background cost. State this exclusion
    wherever the number is used.
    """
    return a.wake_energy_j + a.inference_energy_j + a.tx_energy_j


def battery_life_days(a: EnergyAssumptions) -> float:
    """Battery life in days from assumption parameters only.

    Ignores self-discharge, regulator efficiency, and temperature effects.
    TODO: add those terms (with cited values) before any lifetime claim.
    """
    total_j = energy_per_day_j(a)["total_j_per_day"]
    if total_j <= 0:
        raise ValueError("total daily energy must be positive")
    battery_j = a.battery_capacity_wh * 3600.0
    return battery_j / total_j


def summarize(a: EnergyAssumptions) -> dict:
    """Full summary dict for logging alongside a run. Assumptions included
    verbatim so a reader can see exactly what was assumed."""
    return {
        "assumptions": {
            "sleep_power_w": a.sleep_power_w,
            "wake_energy_j": a.wake_energy_j,
            "inference_energy_j": a.inference_energy_j,
            "tx_energy_j": a.tx_energy_j,
            "wakes_per_day": a.wakes_per_day,
            "inferences_per_day": a.inferences_per_day,
            "transmissions_per_day": a.transmissions_per_day,
            "battery_capacity_wh": a.battery_capacity_wh,
            "sleep_seconds_per_day": a.sleep_seconds_per_day,
            "status": "ASSUMPTION placeholders unless replaced by measured "
                      "or cited values - check run log",
        },
        "energy_per_day": energy_per_day_j(a),
        "energy_per_event_j": energy_per_event_j(a),
        "battery_life_days_estimate": battery_life_days(a),
    }
