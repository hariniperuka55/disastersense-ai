"""
Decision engine: turns flood probabilities into actions.
Run from the project folder:  python -m decision.engine
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from models.prediction import (DATA, FEATURES, build_dataset, predict_flood_probability,
                               split_by_time, train_model)

CALIBRATOR_FILE = Path(__file__).parent / "calibrator.joblib"

# ---- Assumptions (change these and explain them in your report) ----
ACTION_COST = {"Monitor": 0, "Alert": 2, "Pre-position": 10, "Evacuate": 30}
FLOOD_LOSS = 100                                  # cost if a flood hits unprepared
LOSS_LEFT = {"Monitor": 1.0, "Alert": 0.7,        # share of the loss that remains
             "Pre-position": 0.4, "Evacuate": 0.1}  # after each action
NEEDS_HUMAN = {"Evacuate"}                        # tiered autonomy


# ---------- 1. CALIBRATION ----------
def fit_calibrator(raw_p, y):
    """Learns to fix over/under-confident probabilities."""
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    cal.fit(raw_p, y)
    joblib.dump(cal, CALIBRATOR_FILE)
    return cal


# ---------- 2. EXPECTED-COST RULE ----------
def expected_cost(action, p):
    return ACTION_COST[action] + p * FLOOD_LOSS * LOSS_LEFT[action]


def decide(p):
    """Picks the action with the lowest expected cost."""
    action = min(ACTION_COST, key=lambda a: expected_cost(a, p))
    return action, round(expected_cost(action, p), 1), action in NEEDS_HUMAN


# ---------- 3. TOPSIS (rank zones by urgency) ----------
def topsis_rank(table):
    """table needs: flood_prob, population, road_access, elevation_m."""
    crit = pd.DataFrame({
        "flood_prob": table["flood_prob"],
        "population": table["population"],
        "blocked_roads": 1 - table["road_access"],          # more blocked = more urgent
        "low_ground": table["elevation_m"].max() - table["elevation_m"],
    })
    weights = np.array([0.5, 0.2, 0.15, 0.15])
    norm = crit / np.sqrt((crit ** 2).sum())                # make columns comparable
    v = norm * weights
    best, worst = v.max(), v.min()                          # all criteria: bigger = worse
    d_best = np.sqrt(((v - best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((v - worst) ** 2).sum(axis=1))
    score = d_worst / (d_best + d_worst)                    # 1 = most urgent
    return score.round(3)


# ---------- DEMO ----------
if __name__ == "__main__":
    model, train, calib, test = train_model()
    cal = fit_calibrator(predict_flood_probability(model, calib), calib["flood_next_6h"])

    raw = predict_flood_probability(model, test)
    fixed = cal.predict(raw)
    y = test["flood_next_6h"]
    print("Brier score BEFORE calibration:", round(brier_score_loss(y, raw), 4))
    print("Brier score AFTER  calibration:", round(brier_score_loss(y, fixed), 4))

    # Pick a moment when zones are in very different situations (a good demo)
    test = test.assign(raw_p=raw, flood_prob=fixed)
    worst_hour = test.groupby("hour").flood_prob.std().idxmax()
    now = test[test.hour == worst_hour].merge(
        pd.read_csv(DATA / "zones.csv")[["zone_id", "name", "population"]], on="zone_id")

    now["urgency"] = topsis_rank(now)
    decisions = now["flood_prob"].apply(decide)
    now["action"] = [d[0] for d in decisions]
    now["exp_cost"] = [d[1] for d in decisions]
    now["human_ok"] = ["needed" if d[2] else "auto" for d in decisions]

    cols = ["name", "raw_p", "flood_prob", "urgency", "action", "exp_cost", "human_ok"]
    print(f"\nCity status at hour {worst_hour}:")
    print(now.sort_values("urgency", ascending=False)[cols].round(2).to_string(index=False))