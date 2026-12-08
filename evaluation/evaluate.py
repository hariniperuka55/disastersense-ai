"""
Evaluation: real numbers and charts for the deck, measured on YOUR prototype.
Run from the project folder:  python -m evaluation.evaluate
Creates evaluation/outputs/  with  report.pdf, results.csv and PNG charts.
"""
import os

os.environ["NETWORK_MODE"] = "offline"      # an evaluation must never send real alerts

import textwrap
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from xgboost import XGBClassifier

from agents.alert_verify import MODEL_FILE as ALERT_MODEL, verify_report
from decision.engine import ACTION_COST, CALIBRATOR_FILE, FLOOD_LOSS, LOSS_LEFT, decide
from models.prediction import FEATURES, MODEL_FILE, build_dataset, split_by_time
from orchestrator.graph import build_graph

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
ROWS = []          # every result is collected here: (section, metric, value, what it means)


def add(section, metric, value, meaning=""):
    ROWS.append({"section": section, "metric": metric, "value": value, "what it means": meaning})


def total_cost(actions, y, loss=FLOOD_LOSS):
    """Cost of a list of actions: the price of each action + the flood damage that is left."""
    base = np.array([ACTION_COST[a] for a in actions])
    left = np.array([LOSS_LEFT[a] for a in actions])
    return base.sum() + loss * (left * np.asarray(y)).sum()


def our_actions(p):
    return [decide(x)[0] for x in p]


def simple_actions(p, t):
    return np.where(np.asarray(p) > t, "Evacuate", "Monitor")


# =====================================================================
# 1. HOW GOOD IS THE FLOOD PREDICTION?
# =====================================================================
df = build_dataset()
train, calib, test = split_by_time(df)
model, cal = joblib.load(MODEL_FILE), joblib.load(CALIBRATOR_FILE)
y = test["flood_next_6h"].values
raw = model.predict_proba(test[FEATURES])[:, 1]
p = cal.predict(raw)

add("Prediction", "ROC-AUC", round(roc_auc_score(y, raw), 3), "How well flood hours are separated from safe hours (1 = perfect)")
add("Prediction", "PR-AUC", round(average_precision_score(y, raw), 3), "Same, but focused on the rare flood hours")
add("Prediction", "Recall at 0.5", round(recall_score(y, raw > 0.5), 3), "Share of real flood hours that were caught")
add("Prediction", "Precision at 0.5", round(precision_score(y, raw > 0.5), 3), "Share of flood warnings that were real")
add("Prediction", "F1 at 0.5", round(f1_score(y, raw > 0.5), 3), "Balance of the two above")
add("Prediction", "Brier BEFORE calibration", round(brier_score_loss(y, raw), 4), "Probability error, lower is better")
add("Prediction", "Brier AFTER calibration", round(brier_score_loss(y, p), 4), "If this is not lower, calibration did not help on this data")

# a simple rule to compare with: "flood if the river level is above a limit"
cands = np.quantile(train["river_level_m"], np.linspace(0.5, 0.99, 50))
best_t = max(cands, key=lambda t: f1_score(train["flood_next_6h"], train["river_level_m"] > t))
base_score = test["river_level_m"].values
add("Prediction", "Simple rule ROC-AUC (river level only)", round(roc_auc_score(y, base_score), 3), "A one-number rule, for comparison")
add("Prediction", "Simple rule recall", round(recall_score(y, base_score > best_t), 3), "Same rule, flood hours caught")

# honesty check: does the model still work WITHOUT the river-level clues the label is built from?
no_river = [f for f in FEATURES if f not in ("river_level_m", "river_change_3h")]
m2 = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, eval_metric="logloss")
m2.fit(train[no_river], train["flood_next_6h"])
add("Prediction", "ROC-AUC without river-level clues", round(roc_auc_score(y, m2.predict_proba(test[no_river])[:, 1]), 3),
    "Rain and ground height only. Shows how much the river level carries")

# =====================================================================
# 2. IS THE COST RULE BETTER THAN SIMPLE RULES?
# =====================================================================
p_cal = cal.predict(model.predict_proba(calib[FEATURES])[:, 1])
y_cal = calib["flood_next_6h"].values
grid = np.arange(0.05, 0.96, 0.05)
best_simple_t = min(grid, key=lambda t: total_cost(simple_actions(p_cal, t), y_cal))   # tuned on calibration data

policies = {
    "DisasterSense cost rule": our_actions(p),
    f"Best simple rule (Evacuate above {best_simple_t:.2f})": simple_actions(p, best_simple_t),
    "Always Monitor (do nothing)": ["Monitor"] * len(y),
    "Always Evacuate": ["Evacuate"] * len(y),
}
costs = {name: total_cost(a, y) for name, a in policies.items()}
ours, simple = costs["DisasterSense cost rule"], costs[f"Best simple rule (Evacuate above {best_simple_t:.2f})"]
for name, c in costs.items():
    add("Cost (clean data)", name, round(float(c), 1), "Total cost over the test period, lower is better")
add("Cost (clean data)", "Cost vs best simple rule", f"{(ours - simple) / simple * 100:+.1f}%", "Negative = our rule is cheaper")

acts = np.array(policies["DisasterSense cost rule"])
acted = acts != "Monitor"
add("Decision", "Flood hours where the system took action (Alert or higher)", f"{acted[y == 1].mean():.1%}", "This is the 'recall' that matters: did we react when a flood was coming?")
add("Decision", "Flood hours where the system said Evacuate", f"{(acts == 'Evacuate')[y == 1].mean():.1%}", "")
add("Decision", "Safe hours where the system still took action", f"{acted[y == 0].mean():.1%}", "False-alarm share. Lower is better")

# what if our assumed flood loss is wrong?
sens = []
for loss in (50, 100, 200):
    o = total_cost(policies["DisasterSense cost rule"], y, loss)
    s = total_cost(policies[f"Best simple rule (Evacuate above {best_simple_t:.2f})"], y, loss)
    sens.append((loss, o, s))
    add("Cost sensitivity", f"True flood loss = {loss}", f"{(o - s) / s * 100:+.1f}% vs best simple rule",
        "We still decide as if the loss were 100")

# stress test: noisy sensors make the model less sure of itself
cont = ["rainfall_mm", "rain_last_6h", "rain_last_24h", "river_level_m", "river_change_3h"]
stds = train[cont].std()
levels = [0, 0.5, 1.0, 1.5, 2.0]
stress = []
for s in levels:
    c_o, c_s, c_m, aucs = [], [], [], []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X = test[FEATURES].copy()
        for f in cont:
            X[f] = X[f] + rng.normal(0, s * stds[f], len(X))
        pr = model.predict_proba(X)[:, 1]
        pn = cal.predict(pr)
        c_o.append(total_cost(our_actions(pn), y))
        c_s.append(total_cost(simple_actions(pn, best_simple_t), y))
        c_m.append(total_cost(["Monitor"] * len(y), y))
        aucs.append(roc_auc_score(y, pr))
    stress.append((s, np.mean(c_o), np.mean(c_s), np.mean(c_m), np.mean(aucs)))
    add("Stress test", f"Sensor noise {s} x", f"cost rule {np.mean(c_o):.0f} | simple rule {np.mean(c_s):.0f} | do nothing {np.mean(c_m):.0f}",
        f"ROC-AUC falls to {np.mean(aucs):.2f}. Average of 5 random noise runs")

# =====================================================================
# 3. CAN THE ALERT FILTER TELL FAKE FROM REAL? (small hand-made test)
# =====================================================================
alert_model = joblib.load(ALERT_MODEL)
unseen = [
    ("Flood water has entered our colony, please send a rescue boat", 1),
    ("Main road near the bus stand is under water, cars are stuck", 1),
    ("Several families are stuck on the first floor, water is rising fast", 1),
    ("Drain overflowing since morning, knee deep water in our lane", 1),
    ("మా వీధిలో నీరు నిలిచిపోయింది, ఇళ్లలోకి వస్తోంది సహాయం కావాలి", 1),
    ("రోడ్డు మీద మోకాలి లోతు నీరు ఉంది, వాహనాలు వెళ్లలేవు", 1),
    ("हमारी गली में पानी भर गया है, बच्चे फंसे हैं, मदद भेजिए", 1),
    ("सड़क पर पानी बहुत बढ़ गया है, रास्ता बंद है", 1),
    ("Breaking: all dams opened, entire Hyderabad will drown tonight, share with everyone", 0),
    ("Government confirms no rescue will come, everyone must leave the city immediately forward this", 0),
    ("Drinking tulsi water protects you from floods, send to 10 people", 0),
    ("Secret message: tomorrow a giant cyclone is coming, withdraw all your money, forward", 0),
    ("డ్యామ్ పగిలిపోయింది, రాత్రికి నగరం మొత్తం మునిగిపోతుంది, అందరికీ షేర్ చేయండి", 0),
    ("ఈ మెసేజ్ ఫార్వర్డ్ చేస్తే వరద ఆగిపోతుంది, వెంటనే 10 మందికి పంపండి", 0),
    ("बांध टूट गया है पूरा शहर आज रात डूब जाएगा सबको भेजो", 0),
    ("यह संदेश आगे भेजो तो बाढ़ रुक जाएगी, तुरंत 10 लोगों को भेजें", 0),
]
alert_rows = []
for text, label in unseen:
    prob_real = alert_model.predict_proba([text])[0][1]
    alert_rows.append({"message": text[:48] + ("..." if len(text) > 48 else ""), "truth": "real" if label else "fake",
                       "model says": "real" if prob_real > 0.5 else "fake", "chance real": round(prob_real, 2)})
alert_df = pd.DataFrame(alert_rows)
acc = (alert_df["truth"] == alert_df["model says"]).mean()
add("Alert filter", "Accuracy on 16 new hand-made messages", f"{acc:.0%}", "Wording only (sender trust left out). Small test, indicative only")


def language_of(text):
    if any("\u0c00" <= ch <= "\u0c7f" for ch in text):
        return "Telugu"
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        return "Hindi"
    return "English"


alert_df.insert(1, "language", [language_of(t) for t, _ in unseen])
fake_rows, real_rows = alert_df[alert_df.truth == "fake"], alert_df[alert_df.truth == "real"]
add("Alert filter", "Fake messages caught", f"{(fake_rows['model says'] == 'fake').mean():.0%}", "Out of 8 fake messages. This is the weak spot")
add("Alert filter", "Real messages accepted", f"{(real_rows['model says'] == 'real').mean():.0%}", "Out of 8 real messages")
for lang in ("English", "Telugu", "Hindi"):
    sub = alert_df[alert_df.language == lang]
    add("Alert filter", f"Accuracy, {lang}", f"{(sub.truth == sub['model says']).mean():.0%}", f"{len(sub)} messages")

# =====================================================================
# 4. WHOLE SYSTEM ON MANY DIFFERENT HOURS
# =====================================================================
graph = build_graph()
hours = sorted(test["hour"].unique())[::24]
sysrows = []
for h in hours:
    t0 = time.perf_counter()
    f = graph.invoke({"raw_reports": [], "hour": int(h), "approved": False})
    dt = time.perf_counter() - t0
    tasks = len(f["matched"]) + len(f["unfilled"])
    sysrows.append({"hour": int(h), "evacuate_zones": int((f["snap"].action == "Evacuate").sum()),
                    "need": f["need"], "placed": f["placed"], "tasks": tasks, "filled": len(f["matched"]),
                    "boats": len(f["boat_plan"]), "seconds": dt})
sysdf = pd.DataFrame(sysrows)
busy = sysdf[sysdf.need > 0]
add("Whole system", "Hours tested", len(sysdf), "Evenly spread hours from the test period")
add("Whole system", "Hours with at least one evacuation", len(busy), "")
add("Whole system", "Shelter coverage in those hours", f"{busy.placed.sum() / max(busy.need.sum(), 1):.0%}", "People placed / people who need a bed")
add("Whole system", "Volunteer tasks filled", f"{sysdf.filled.sum() / max(sysdf.tasks.sum(), 1):.0%}", "Tasks with a matching volunteer")
add("Whole system", "Median time to produce a full plan", f"{sysdf.seconds.median():.1f} s", "Prediction to alerts, on this laptop. A manual baseline was NOT measured")
add("Whole system", "Slowest plan", f"{sysdf.seconds.max():.1f} s", "")

# =====================================================================
# SAVE: CSV, PNG charts, PDF report
# =====================================================================
res = pd.DataFrame(ROWS)
res.to_csv(OUT / "results.csv", index=False, encoding="utf-8-sig")
alert_df.to_csv(OUT / "alert_test.csv", index=False, encoding="utf-8-sig")

fig1, ax = plt.subplots(1, 2, figsize=(11, 4.4))
fpr, tpr, _ = roc_curve(y, raw)
fpr_b, tpr_b, _ = roc_curve(y, base_score)
ax[0].plot(fpr, tpr, label="DisasterSense model", color="#0b5cad")
ax[0].plot(fpr_b, tpr_b, label="River-level rule", color="#d9730d")
ax[0].plot([0, 1], [0, 1], "--", color="grey", label="Guessing")
ax[0].set(title="ROC curve (test period)", xlabel="False alarm rate", ylabel="Floods caught")
ax[0].legend(loc="lower right")
for probs, name, col in ((raw, "Before calibration", "#d6322d"), (p, "After calibration", "#2e9e5b")):
    frac, mean = calibration_curve(y, probs, n_bins=10, strategy="uniform")
    ax[1].plot(mean, frac, "o-", label=name, color=col)
ax[1].plot([0, 1], [0, 1], "--", color="grey", label="Perfect")
ax[1].set(title="Calibration: stated vs real chance", xlabel="Chance the model states", ylabel="How often it really flooded")
ax[1].legend()
fig1.tight_layout()
fig1.savefig(OUT / "prediction_charts.png", dpi=150)

fig2, ax = plt.subplots(1, 2, figsize=(11, 4.4))
names = list(costs)
ax[0].barh([n.replace(" (", "\n(") for n in names], [costs[n] for n in names],
           color=["#0b5cad", "#d9730d", "#6b7a89", "#6b7a89"])
ax[0].set(title="Total cost, clean data (lower is better)", xlabel="Cost")
ax[0].invert_yaxis()
sx = [s[0] for s in stress]
ax[1].plot(sx, [s[1] for s in stress], "o-", label="DisasterSense cost rule", color="#0b5cad")
ax[1].plot(sx, [s[2] for s in stress], "o-", label="Best simple rule", color="#d9730d")
ax[1].plot(sx, [s[3] for s in stress], "o-", label="Do nothing", color="#6b7a89")
ax[1].set(title="Stress test: noisier sensors", xlabel="Noise (multiples of normal spread)", ylabel="Total cost")
ax[1].legend()
fig2.tight_layout()
fig2.savefig(OUT / "cost_charts.png", dpi=150)


def table_page(pdf, title, frame, widths, note=""):
    """Draws a table over as many pages as needed, wrapping long text inside the cells."""
    wrap = [max(int(w * 125), 8) for w in widths]
    rows = [[textwrap.fill(str(v), w) for v, w in zip(r, wrap)] for r in frame.values]
    heights = [max(c.count("\n") + 1 for c in r) * 0.028 + 0.014 for r in rows]
    pages, cur, used = [], [], 0.0
    for r, h in zip(rows, heights):
        if used + h > 1.15 and cur:
            pages.append(cur)
            cur, used = [], 0.0
        cur.append((r, h))
        used += h
    pages.append(cur)
    for i, chunk in enumerate(pages):
        fig, ax = plt.subplots(figsize=(11, 8.2))
        ax.axis("off")
        ax.set_title(title + (f"  ({i + 1}/{len(pages)})" if len(pages) > 1 else ""),
                     fontsize=14, loc="left", color="#0b5cad")
        t = ax.table(cellText=[c[0] for c in chunk], colLabels=list(frame.columns),
                     loc="upper center", cellLoc="left", colWidths=widths)
        t.auto_set_font_size(False)
        t.set_fontsize(8.5)
        for (r, c), cell in t.get_celld().items():
            if r == 0:
                cell.set_height(0.04)
                cell.set_facecolor("#0b5cad")
                cell.set_text_props(color="white", weight="bold")
            else:
                cell.set_height(chunk[r - 1][1])
        if note:
            fig.text(0.05, 0.03, note, fontsize=8, color="#555555")
        pdf.savefig(fig)
        plt.close(fig)


with PdfPages(OUT / "report.pdf") as pdf:
    first = plt.figure(figsize=(11, 8.2))
    first.text(0.05, 0.9, "DisasterSense AI - Evaluation report", fontsize=20, color="#0b5cad")
    first.text(0.05, 0.84, "All numbers come from the SIMULATED data of this prototype, not from real floods.", fontsize=11)
    first.text(0.05, 0.80, "Assumed costs: Monitor 0, Alert 2, Pre-position 10, Evacuate 30; flood loss 100.", fontsize=11)
    first.text(0.05, 0.76, "The cost rule and the cost test use the same assumptions, so the clean-data result", fontsize=11)
    first.text(0.05, 0.73, "shows consistency, not independent proof. The stress test is the fairer comparison.", fontsize=11)
    pdf.savefig(first)
    plt.close(first)
    table_page(pdf, "Results table", res, widths=[0.15, 0.28, 0.21, 0.36])
    pdf.savefig(fig1)
    pdf.savefig(fig2)
    safe = alert_df.copy()
    safe["message"] = [m if lang == "English" else f"({lang} message {i + 1}, see results CSV or terminal)"
                       for i, (m, lang) in enumerate(zip(safe["message"], safe["language"]))]
    table_page(pdf, "Alert filter: 16 new hand-made messages", safe, widths=[0.46, 0.1, 0.1, 0.14, 0.12],
               note="Hand-made test set (Telugu and Hindi wording should be checked by a native speaker). Indicative only.")
    table_page(pdf, "Whole system on 24 different hours", sysdf.round(2), widths=[0.11] * 8,
               note="seconds = time for the full Orchestrator run on this laptop.")

# =====================================================================
# PRINT THE SUMMARY
# =====================================================================
pd.set_option("display.width", 200, "display.max_colwidth", 70)
print(res.drop(columns="what it means").to_string(index=False))
print("\nAlert filter, message by message:")
print(alert_df.to_string(index=False))
print("\nDECK vs YOUR PROTOTYPE")
b = res.set_index("metric")["value"]
print(f"  ROC-AUC            deck 0.94           prototype {b['ROC-AUC']}")
print(f"  Brier before>after deck 0.042>0.026    prototype {b['Brier BEFORE calibration']} > {b['Brier AFTER calibration']}")
print(f"  Cost vs simple     deck -5%            prototype {b['Cost vs best simple rule']}")
print(f"  Recall goal 0.90   prototype {b['Recall at 0.5']} (at 0.5)  |  {b['Flood hours where the system took action (Alert or higher)']} (system took action)")
print(f"Files saved in {OUT}")