"""
Backend API for DisasterSense AI.
Run from the project folder:  uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs
"""
import json
import sqlite3
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agents.alert_verify import MODEL_FILE as ALERT_MODEL, verify_report
from agents.comms import send_alert
from agents.explain import explain, llm_status
from agents.network import is_online
from decision.snapshot import city_snapshot
from models.prediction import DATA, build_dataset, split_by_time
from orchestrator.graph import build_graph

app = FastAPI(title="DisasterSense AI")
app.add_middleware(CORSMiddleware,                      # lets the React dashboard talk to us
                   allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])

DB_FILE = Path(__file__).parent.parent / "data" / "disastersense.db"
graph = build_graph()
REPORTS = []          # citizen reports received so far (kept in memory)
RUN_STATES = {}       # alert messages of each run, so a human can approve them later
APPROVED_RUNS = set()


# ---------------- small helpers ----------------
def db():
    return sqlite3.connect(DB_FILE)


def init_db():
    with db() as con:
        con.execute("CREATE TABLE IF NOT EXISTS runs ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, hour INTEGER, summary TEXT)")


init_db()


@lru_cache(maxsize=1)
def hour_range():
    hours = split_by_time(build_dataset())[2].hour
    return int(hours.min()), int(hours.max())


@lru_cache(maxsize=1)
def zone_ids():
    return set(pd.read_csv(DATA / "zones.csv").zone_id)


@lru_cache(maxsize=1)
def alert_model():
    return joblib.load(ALERT_MODEL)


@lru_cache(maxsize=64)
def snapshot(hour):
    return city_snapshot(hour)


def check_hour(hour):
    low, high = hour_range()
    if hour is not None and not (low <= hour <= high):
        raise HTTPException(400, f"hour must be between {low} and {high} (see /hours)")


def records(df):
    return json.loads(df.to_json(orient="records"))


# ---------------- data models ----------------
class ReportIn(BaseModel):
    zone_id: int
    text: str = Field(min_length=3, max_length=500)
    source_trust: float = Field(default=0.5, ge=0, le=1)


class RunIn(BaseModel):
    hour: int | None = None


# ---------------- endpoints ----------------
@app.get("/")
def home():
    return {"message": "DisasterSense AI is running",
            "try": ["/docs", "/hours", "/zones", "/reports", "/decisions"]}


@app.get("/hours")
def hours():
    low, high = hour_range()
    return {"min": low, "max": high}


@app.get("/zones")
def zones(hour: int | None = None):
    """Every zone with flood chance, urgency and chosen action (for the map)."""
    check_hour(hour)
    h, snap = snapshot(hour)
    return {"hour": int(h), "zones": records(snap.round(3))}


@app.post("/reports")
def add_report(report: ReportIn):
    """A citizen report arrives. It is checked right away and stored."""
    if report.zone_id not in zone_ids():
        raise HTTPException(400, "unknown zone_id (see /zones)")
    score, verdict = verify_report(alert_model(), report.text, report.source_trust)
    item = {**report.model_dump(), "score": score, "verdict": verdict}
    REPORTS.append(item)
    return item


@app.get("/reports")
def list_reports():
    return REPORTS


@app.delete("/reports")
def clear_reports():
    REPORTS.clear()
    return {"cleared": True}


def summarize(final):
    """Turns the Orchestrator's notebook into a clean answer, with a reason per zone."""
    snap, overrides = final["snap"], final.get("overrides", {})
    zone_rows = []
    for z in snap.sort_values("urgency", ascending=False).itertuples():
        if z.zone_id in overrides:
            reason = (f"Raised to Alert: verified citizen reports contradicted the model "
                      f"(flood chance {z.flood_prob:.0%})")
        else:
            reason = f"Flood chance {z.flood_prob:.0%}; lowest expected cost is {z.action}"
        zone_rows.append({"zone_id": int(z.zone_id), "name": z.name,
                          "flood_prob": round(float(z.flood_prob), 3),
                          "urgency": round(float(z.urgency), 3),
                          "action": z.action, "reason": reason})
    volunteers = [{"volunteer_id": int(v.volunteer_id), "skill": v.skill,
                   "task": t.skill, "zone": t.zone} for v, t, _ in final["matched"]]
    return {
        "hour": int(final["hour"]),
        "zones": zone_rows,
        "counts": snap.action.value_counts().to_dict(),
        "shelters": {"need": int(final["need"]), "placed": int(final["placed"]),
                     "plan": records(final["shelter_plan"])},
        "boats": records(final["boat_plan"]),
        "volunteers": {"matched": volunteers, "unfilled": records(final["unfilled"])},
        "issues": final["issues"],
        "alerts": final["released"],
        "log": final["log"],
        "approvals": [],
    }


@app.post("/run")
def run(body: RunIn | None = None):
    """Runs the whole Orchestrator on the reports received so far."""
    hour = body.hour if body else None
    check_hour(hour)
    raw = [{"zone_id": r["zone_id"], "text": r["text"], "source_trust": r["source_trust"]}
           for r in REPORTS]
    final = graph.invoke({"raw_reports": raw, "hour": hour, "approved": False})
    summary = summarize(final)
    with db() as con:
        cur = con.execute("INSERT INTO runs (created, hour, summary) VALUES (?, ?, ?)",
                          (datetime.now().isoformat(timespec="seconds"), summary["hour"],
                           json.dumps(summary)))
        run_id = cur.lastrowid
    RUN_STATES[run_id] = final["messages"]
    summary["run_id"] = run_id
    return summary


@app.post("/approve/{run_id}")
def approve(run_id: int):
    """A human coordinator approves the evacuation alerts of one run."""
    if run_id in APPROVED_RUNS:
        raise HTTPException(409, "this run was already approved")
    messages = RUN_STATES.get(run_id)
    if messages is None:
        raise HTTPException(404, "run not found (the server restarts forget alerts - run again)")
    results = [{"zone": m["zone"], "status": send_alert(m["text"])}
               for m in messages if m["needs_approval"]]
    APPROVED_RUNS.add(run_id)
    with db() as con:
        row = con.execute("SELECT summary FROM runs WHERE id = ?", (run_id,)).fetchone()
        summary = json.loads(row[0])
        summary["approvals"].append({"at": datetime.now().isoformat(timespec="seconds"),
                                     "results": results})
        con.execute("UPDATE runs SET summary = ? WHERE id = ?", (json.dumps(summary), run_id))
    return {"run_id": run_id, "sent": results}


@app.get("/decisions")
def decisions():
    """The decision log: the last 20 runs."""
    with db() as con:
        rows = con.execute("SELECT id, created, hour, summary FROM runs "
                           "ORDER BY id DESC LIMIT 20").fetchall()
    return [{"run_id": r[0], "created": r[1], "hour": r[2],
             "counts": json.loads(r[3])["counts"],
             "approved": bool(json.loads(r[3])["approvals"])} for r in rows]


@app.get("/decisions/{run_id}")
def decision_detail(run_id: int):
    with db() as con:
        row = con.execute("SELECT summary FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "run not found")
    return json.loads(row[0])

@app.get("/resources")
def resources():
    """Shelters and boats with map positions (for the dashboard)."""
    zones = pd.read_csv(DATA / "zones.csv").set_index("zone_id")
    shelters = pd.read_csv(DATA / "shelters.csv")
    boats = pd.read_csv(DATA / "boats.csv")
    shelters = shelters.assign(zone=shelters.zone_id.map(zones["name"]),
                               lat=shelters.zone_id.map(zones["lat"]),
                               lon=shelters.zone_id.map(zones["lon"]))
    boats = boats.assign(zone=boats.base_zone_id.map(zones["name"]),
                         lat=boats.base_zone_id.map(zones["lat"]),
                         lon=boats.base_zone_id.map(zones["lon"]))
    return {"shelters": records(shelters), "boats": records(boats)}


@app.get("/status")
def status():
    """Are we online, and which AI writer is available?"""
    return {"online": is_online(), "llm": llm_status()}


@app.post("/explain/{run_id}")
def explain_run(run_id: int):
    """Writes a plain-language briefing for one run (cloud, Ollama, or built-in template)."""
    with db() as con:
        row = con.execute("SELECT summary FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "run not found")
    summary = json.loads(row[0])
    summary["briefing"] = explain(summary)          # may take a few seconds
    with db() as con:
        con.execute("UPDATE runs SET summary = ? WHERE id = ?", (json.dumps(summary), run_id))
    return summary["briefing"]