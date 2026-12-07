"""
Prediction model: will a zone flood in the next 6 hours?
Run from the project folder:  python models/prediction.py
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import brier_score_loss, recall_score, roc_auc_score
from xgboost import XGBClassifier

DATA = Path(__file__).parent.parent / "data" / "simulated"
MODEL_FILE = Path(__file__).parent / "flood_model.joblib"

FEATURES = ["rainfall_mm", "rain_last_6h", "rain_last_24h", "river_level_m",
            "river_change_3h", "elevation_m", "road_access"]


def build_dataset():
    """Reads the CSV files and prepares the table the model learns from."""
    weather = pd.read_csv(DATA / "weather.csv")
    zones = pd.read_csv(DATA / "zones.csv")
    df = weather.merge(zones[["zone_id", "elevation_m", "road_access"]], on="zone_id")
    df = df.sort_values(["zone_id", "hour"]).reset_index(drop=True)

    g = df.groupby("zone_id")
    df["rain_last_24h"] = g["rainfall_mm"].transform(lambda s: s.rolling(24, min_periods=1).sum())
    df["river_change_3h"] = g["river_level_m"].diff(3).fillna(0)
    return df


def split_by_time(df):
    """Train on the past, calibrate on the middle, test on the 'future'."""
    last = df.hour.max() + 1
    train = df[df.hour < 0.6 * last]                                # first 60% of days
    calib = df[(df.hour >= 0.6 * last) & (df.hour < 0.8 * last)]    # next 20% (calibration)
    test = df[df.hour >= 0.8 * last]                                # last 20% (test)
    return train, calib, test


def train_model():
    df = build_dataset()
    train, calib, test = split_by_time(df)

    model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                          eval_metric="logloss")
    model.fit(train[FEATURES], train["flood_next_6h"])
    joblib.dump(model, MODEL_FILE)
    return model, train, calib, test


def predict_flood_probability(model, rows):
    """Returns the chance (0 to 1) of flooding in the next 6 hours."""
    return model.predict_proba(rows[FEATURES])[:, 1]


if __name__ == "__main__":
    model, train, calib, test = train_model()
    p = predict_flood_probability(model, test)
    y = test["flood_next_6h"]

    print("Rows -> train:", len(train), "| calibrate:", len(calib), "| test:", len(test))
    print("Flood hours in test set:", int(y.sum()), "of", len(y))
    print("ROC-AUC :", round(roc_auc_score(y, p), 3))
    print("Recall  :", round(recall_score(y, p > 0.5), 3))
    print("Brier   :", round(brier_score_loss(y, p), 3))
    print("Saved model to", MODEL_FILE)