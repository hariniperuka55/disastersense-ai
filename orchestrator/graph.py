"""
Orchestrator: connects all agents into one flow with LangGraph.
Flow: read reports -> assess risk -> plan resources -> draft alerts -> VERIFY -> (re-plan) -> act

Run from the project folder:
    python -m orchestrator.graph              (evacuation alerts wait for a human)
    python -m orchestrator.graph --approve    (a human approved the evacuations)
    python -m orchestrator.graph --diagram    (prints the flow chart)
"""
import operator
import sys
from typing import Annotated, Any, TypedDict

import joblib
import pandas as pd
from langgraph.graph import END, START, StateGraph

from agents.alert_verify import MODEL_FILE as ALERT_MODEL, verify_report
from agents.comms import build_messages, send_alert
from agents.resource import plan_boats, plan_shelters
from agents.volunteer import make_tasks, match_volunteers
from decision.snapshot import city_snapshot
from models.prediction import DATA

MAX_ATTEMPTS = 2          # the Orchestrator may re-plan at most this many times
CONFIRMING_REPORTS = 2    # this many verified citizen reports contradict a "Monitor" decision


class State(TypedDict, total=False):
    """The shared notebook that every step reads from and writes to."""
    hour: int
    raw_reports: list
    reports: list
    snap: Any
    overrides: dict
    shelter_plan: Any
    need: int
    placed: int
    boat_plan: Any
    boat_targets: Any
    matched: list
    unfilled: Any
    messages: list
    issues: list
    attempt: int
    approved: bool
    released: list
    log: Annotated[list, operator.add]      # new log lines are added, never overwritten


# ---------------- STEP 1: read and check citizen reports ----------------
def ingest(state: State):
    model = joblib.load(ALERT_MODEL)
    kept, blocked = [], 0
    for r in state["raw_reports"]:
        score, verdict = verify_report(model, r["text"], r["source_trust"])
        if verdict == "Likely fake":
            blocked += 1
            continue
        kept.append({**r, "score": score, "verdict": verdict})
    return {"reports": kept,
            "log": [f"Alert&Verify: {len(kept)} reports kept, {blocked} blocked as likely fake"]}


# ---------------- STEP 2: predict flood risk and choose actions ----------------
def assess(state: State):
    hour, snap = city_snapshot(state.get("hour"))
    for zone_id, action in state.get("overrides", {}).items():     # fixes from a re-plan
        snap.loc[snap.zone_id == zone_id, "action"] = action
    counts = snap.action.value_counts().to_dict()
    return {"hour": hour, "snap": snap,
            "log": [f"Prediction+Decision: hour {hour}, actions per zone {counts}"]}


# ---------------- STEP 3: plan shelters, boats and volunteers ----------------
def allocate(state: State):
    snap = state["snap"]
    shelters = pd.read_csv(DATA / "shelters.csv")
    boats = pd.read_csv(DATA / "boats.csv")
    volunteers = pd.read_csv(DATA / "volunteers.csv")

    shelter_plan, need, placed = plan_shelters(snap, shelters)
    boat_plan, boat_targets = plan_boats(snap, boats)
    tasks = make_tasks(snap)
    if tasks.empty:
        matched, unfilled = [], tasks
    else:
        matched, unfilled = match_volunteers(tasks, volunteers, snap)
    return {"shelter_plan": shelter_plan, "need": need, "placed": placed,
            "boat_plan": boat_plan, "boat_targets": boat_targets,
            "matched": matched, "unfilled": unfilled,
            "log": [f"Resource+Volunteer: {placed}/{need} people placed, "
                    f"{len(boat_plan)} boats sent, {len(matched)} volunteer tasks filled"]}


# ---------------- STEP 4: write the alerts ----------------
def draft(state: State):
    zones = pd.read_csv(DATA / "zones.csv")
    shelters = pd.read_csv(DATA / "shelters.csv")
    messages = build_messages(state["snap"], shelters, zones)
    return {"messages": messages, "log": [f"Communication: {len(messages)} alerts drafted"]}


# ---------------- STEP 5: VERIFIER - double-check the whole plan ----------------
def verify(state: State):
    issues = []
    snap = state["snap"]

    # Check 1: citizens say "flooding" but the model said "Monitor" -> second source disagrees
    for z in snap[snap.action == "Monitor"].itertuples():
        confirmed = [r for r in state["reports"]
                     if r["zone_id"] == z.zone_id and r["verdict"] == "Verified"]
        if len(confirmed) >= CONFIRMING_REPORTS:
            issues.append({"kind": "disagreement", "zone_id": int(z.zone_id), "zone": z.name,
                           "fixable": True,
                           "detail": f"{len(confirmed)} verified citizen reports, but model says Monitor"})

    # Check 2: not enough shelter beds
    if state["need"] > state["placed"]:
        issues.append({"kind": "shelter_shortfall", "zone_id": None, "zone": "city", "fixable": False,
                       "detail": f"{state['need'] - state['placed']} people have no shelter bed"})

    # Check 3: a flooded, hard-to-reach zone got no boat
    sent_to = set(state["boat_plan"].to_zone) if len(state["boat_plan"]) else set()
    for z in state["boat_targets"].itertuples():
        if z.name not in sent_to:
            issues.append({"kind": "no_boat", "zone_id": int(z.zone_id), "zone": z.name,
                           "fixable": False, "detail": "cut-off zone has no boat"})

    # Check 4: tasks nobody can do
    for t in state["unfilled"].itertuples():
        issues.append({"kind": "no_volunteer", "zone_id": int(t.zone_id), "zone": t.zone,
                       "fixable": False, "detail": f"no volunteer available for '{t.skill}'"})

    attempt = state.get("attempt", 0) + 1
    return {"issues": issues, "attempt": attempt,
            "log": [f"Verifier (check #{attempt}): found {len(issues)} issues, "
                    f"{sum(i['fixable'] for i in issues)} fixable by re-planning"]}


def route_after_verify(state: State):
    fixable = any(i["fixable"] for i in state["issues"])
    return "replan" if fixable and state["attempt"] < MAX_ATTEMPTS else "act"


# ---------------- STEP 6: RE-PLAN - fix what can be fixed ----------------
def replan(state: State):
    overrides = dict(state.get("overrides", {}))
    for i in state["issues"]:
        if i["fixable"] and i["kind"] == "disagreement":
            overrides[i["zone_id"]] = "Alert"          # trust the citizens: raise to Alert
    return {"overrides": overrides,
            "log": [f"Re-plan: raised {len(overrides)} zone(s) to Alert and planning again"]}


# ---------------- STEP 7: ACT - send alerts (evacuations need a human) ----------------
def act(state: State):
    released = []
    for m in state["messages"]:
        if m["needs_approval"] and not state.get("approved", False):
            status = "QUEUED - waiting for human approval"
        else:
            status = send_alert(m["text"])
        released.append({"zone": m["zone"], "action": m["action"], "status": status})
    return {"released": released, "log": [f"Act: {len(released)} alerts processed"]}


def build_graph():
    g = StateGraph(State)
    for name, fn in [("ingest", ingest), ("assess", assess), ("allocate", allocate),
                     ("draft", draft), ("verify", verify), ("replan", replan), ("act", act)]:
        g.add_node(name, fn)
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "assess")
    g.add_edge("assess", "allocate")
    g.add_edge("allocate", "draft")
    g.add_edge("draft", "verify")
    g.add_conditional_edges("verify", route_after_verify, {"replan": "replan", "act": "act"})
    g.add_edge("replan", "assess")                      # the loop: plan again with the fix
    g.add_edge("act", END)
    return g.compile()


def demo_reports():
    """Makes a small test situation: 2 real reports + 1 fake from a zone the model calls quiet."""
    _, snap = city_snapshot()
    quiet = snap[snap.action == "Monitor"].sort_values("flood_prob", ascending=False).iloc[0]
    zid, name = int(quiet.zone_id), quiet["name"]
    return [
        {"zone_id": zid, "text": f"Water is entering houses near {name}, please send help", "source_trust": 0.9},
        {"zone_id": zid, "text": f"Road to {name} is blocked, water above knee level", "source_trust": 0.85},
        {"zone_id": zid, "text": "Dam has burst, whole city will be underwater tonight, forward to all", "source_trust": 0.1},
    ]


if __name__ == "__main__":
    app = build_graph()
    if "--diagram" in sys.argv:
        print(app.get_graph().draw_mermaid())
        sys.exit()

    final = app.invoke({"raw_reports": demo_reports(), "approved": "--approve" in sys.argv})

    print("=== WHAT THE ORCHESTRATOR DID ===")
    for line in final["log"]:
        print(" -", line)

    print("\n=== FINAL ACTIONS (most urgent first) ===")
    print(final["snap"].sort_values("urgency", ascending=False)
          [["name", "flood_prob", "urgency", "action"]].round(2).to_string(index=False))

    print("\n=== ALERTS ===")
    for r in final["released"]:
        print(f" {r['zone']:12} {r['action']:12} {r['status']}")

    todo = [i for i in final["issues"] if not i["fixable"]]
    print("\n=== FOR THE HUMAN COORDINATOR ===")
    for i in todo:
        print(f" - {i['zone']}: {i['detail']}")
    if not todo:
        print(" - nothing extra")