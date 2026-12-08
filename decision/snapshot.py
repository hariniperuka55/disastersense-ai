"""
Helper: gives a table of the city's situation at one moment
(flood chance, urgency and action for each zone).
"""
import joblib
import pandas as pd

from decision.engine import CALIBRATOR_FILE, decide, topsis_rank
from models.prediction import (DATA, MODEL_FILE, build_dataset, predict_flood_probability,
                               split_by_time)


def city_snapshot(hour=None):
    """Uses the saved model + calibrator. If hour is None, picks a mixed-risk hour."""
    model, cal = joblib.load(MODEL_FILE), joblib.load(CALIBRATOR_FILE)
    test = split_by_time(build_dataset())[2]
    test = test.assign(flood_prob=cal.predict(predict_flood_probability(model, test)))
    if hour is None:
        hour = test.groupby("hour").flood_prob.std().idxmax()

    zones = pd.read_csv(DATA / "zones.csv")[["zone_id", "name", "lat", "lon", "population"]]
    now = test[test.hour == hour].merge(zones, on="zone_id")
    now["urgency"] = topsis_rank(now)
    now["action"] = now["flood_prob"].apply(lambda p: decide(p)[0])
    cols = ["zone_id", "name", "lat", "lon", "population", "road_access", "elevation_m",
            "flood_prob", "urgency", "action"]
    return hour, now[cols].reset_index(drop=True)