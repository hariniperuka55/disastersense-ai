"""
Creates fake (simulated) data for DisasterSense AI.
Run from the project folder:  python data/simulate.py
Outputs CSV files into data/simulated/
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)          # fixed seed = same data every time
OUT = Path(__file__).parent / "simulated"
OUT.mkdir(exist_ok=True)

# ---------- 1. ZONES (areas of the city) ----------
zones = pd.DataFrame({
    "zone_id": range(1, 11),
    "name": ["Chaderghat", "Amberpet", "Musheerabad", "LB Nagar", "Uppal",
             "Kukatpally", "Secunderabad", "Charminar", "Mehdipatnam", "Gachibowli"],
    "lat": [17.3787, 17.3920, 17.4130, 17.3457, 17.4058,
            17.4948, 17.4399, 17.3616, 17.3950, 17.4401],
    "lon": [78.4983, 78.5180, 78.4970, 78.5522, 78.5591,
            78.3996, 78.4983, 78.4747, 78.4400, 78.3489],
    "population": rng.integers(20000, 120000, 10),
    "elevation_m": rng.uniform(500, 560, 10).round(1),
    "road_access": rng.uniform(0.4, 1.0, 10).round(2),   # 1 = roads fully open
})
zones.to_csv(OUT / "zones.csv", index=False)

# ---------- 2. WEATHER + RIVER (hour by hour, 30 days) ----------
HOURS = 24 * 120
city_rain = np.zeros(HOURS)
for _ in range(32):                                   # 8 random storms
    start = rng.integers(0, HOURS - 30)
    length = rng.integers(6, 24)
    strength = rng.uniform(8, 25)
    city_rain[start:start + length] += strength * rng.uniform(0.5, 1.2, length)

rows = []
for z in zones.itertuples():
    local_rain = city_rain * rng.uniform(0.7, 1.3) + rng.exponential(0.3, HOURS)
    level, river = 1.0, []
    for t in range(HOURS):
        level = 0.97 * level + 0.02 * local_rain[t]  # river rises with rain, drains slowly
        river.append(level)
    river = np.array(river)
    danger_level = 2.5 + (z.elevation_m - 500) / 25    # lower ground floods sooner
    flooded = river > danger_level
    # label: will this zone be flooded in the next 6 hours?
    flood_next_6h = [flooded[t + 1:t + 7].any() for t in range(HOURS)]
    for t in range(HOURS):
        rows.append({
            "hour": t, "zone_id": z.zone_id,
            "rainfall_mm": round(local_rain[t], 2),
            "rain_last_6h": round(local_rain[max(0, t - 5):t + 1].sum(), 2),
            "river_level_m": round(river[t], 2),
            "flood_next_6h": int(flood_next_6h[t]),
        })
weather = pd.DataFrame(rows)
weather.to_csv(OUT / "weather.csv", index=False)

# ---------- 3. SHELTERS, BOATS, VOLUNTEERS ----------
shelters = pd.DataFrame({
    "shelter_id": range(1, 9),
    "zone_id": rng.choice(zones.zone_id, 8),
    "capacity": rng.integers(100, 600, 8),
})
shelters.to_csv(OUT / "shelters.csv", index=False)

boats = pd.DataFrame({
    "boat_id": range(1, 7),
    "base_zone_id": rng.choice(zones.zone_id, 6),
    "seats": rng.integers(8, 20, 6),
})
boats.to_csv(OUT / "boats.csv", index=False)

skills = ["medical", "boat", "driver", "food", "general"]
volunteers = pd.DataFrame({
    "volunteer_id": range(1, 31),
    "zone_id": rng.choice(zones.zone_id, 30),
    "skill": rng.choice(skills, 30),
})
volunteers.to_csv(OUT / "volunteers.csv", index=False)

# ---------- 4. CITIZEN REPORTS (real + fake, 3 languages) ----------
real = [
    ("en", "Water is entering houses near {z}, please send help"),
    ("en", "Road to {z} is blocked, water above knee level"),
    ("te", "{z} లో ఇళ్లలోకి నీరు వస్తోంది, సహాయం కావాలి"),
    ("hi", "{z} में घरों में पानी घुस रहा है, मदद चाहिए"),
]
fake = [
    ("en", "Dam has burst, whole city will be underwater tonight, forward to all"),
    ("en", "Government says drink hot water to stop the flood, share now"),
    ("hi", "सभी लोग तुरंत शहर छोड़ दें, बांध टूट गया है, आगे भेजें"),
]
reports = []
for i in range(200):
    is_real = rng.random() < 0.7
    lang, text = (real if is_real else fake)[rng.integers(0, len(real if is_real else fake))]
    zone = zones.sample(1, random_state=int(rng.integers(0, 10**6))).iloc[0]
    reports.append({
        "report_id": i + 1,
        "zone_id": int(zone.zone_id),
        "language": lang,
        "text": text.format(z=zone["name"]),
        "source_trust": round(rng.uniform(0.6, 1.0) if is_real else rng.uniform(0.0, 0.5), 2),
        "is_real": int(is_real),
    })
pd.DataFrame(reports).to_csv(OUT / "reports.csv", index=False, encoding="utf-8-sig")

# ---------- Summary ----------
print("Done! Files created in", OUT)
print("zones:", len(zones), "| weather rows:", len(weather),
      "| shelters:", len(shelters), "| boats:", len(boats),
      "| volunteers:", len(volunteers), "| reports:", len(reports))
print("Share of hours labelled flood_next_6h = 1:",
      round(weather.flood_next_6h.mean() * 100, 1), "%")
print(weather.groupby("zone_id").flood_next_6h.mean().round(2).to_dict())