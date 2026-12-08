"""
Volunteer agent: matches volunteers to tasks (Hungarian algorithm).
Run from the project folder:  python -m agents.volunteer
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from agents.routing import km_between
from decision.snapshot import city_snapshot
from models.prediction import DATA

CANNOT_DO = 1000          # a cost this high means "this volunteer cannot do this task"
SKILL_TASKS = ["medical", "boat", "driver", "food"]   # tasks for zones being evacuated


def make_tasks(snap):
    """Evacuating zones need 4 skilled tasks; other at-risk zones need 1 general helper."""
    tasks = []
    for z in snap.itertuples():
        if z.action == "Evacuate":
            tasks += [{"zone_id": z.zone_id, "zone": z.name, "skill": s, "urgency": z.urgency}
                      for s in SKILL_TASKS]
        elif z.action in ("Pre-position", "Alert"):
            tasks.append({"zone_id": z.zone_id, "zone": z.name, "skill": "general",
                          "urgency": z.urgency})
    return pd.DataFrame(tasks)


def match_volunteers(tasks, volunteers, snap):
    pos = snap.set_index("zone_id")
    cost = np.zeros((len(volunteers), len(tasks)))
    for i, v in enumerate(volunteers.itertuples()):
        for j, t in enumerate(tasks.itertuples()):
            km = km_between(pos.loc[v.zone_id, "lat"], pos.loc[v.zone_id, "lon"],
                            pos.loc[t.zone_id, "lat"], pos.loc[t.zone_id, "lon"])
            if t.skill == "general":
                skill_cost = 0 if v.skill == "general" else 5     # anyone can help, a bit worse
            else:
                skill_cost = 0 if v.skill == t.skill else CANNOT_DO
            cost[i, j] = km * (1.5 - t.urgency) + skill_cost      # urgent tasks care less about distance
    rows, cols = linear_sum_assignment(cost)                      # the Hungarian algorithm
    matched = [(volunteers.iloc[r], tasks.iloc[c], cost[r, c])
               for r, c in zip(rows, cols) if cost[r, c] < CANNOT_DO]
    filled = {c for r, c in zip(rows, cols) if cost[r, c] < CANNOT_DO}
    unfilled = tasks.iloc[[j for j in range(len(tasks)) if j not in filled]]
    return matched, unfilled


if __name__ == "__main__":
    hour, snap = city_snapshot()
    volunteers = pd.read_csv(DATA / "volunteers.csv")
    names = dict(zip(snap.zone_id, snap.name))
    tasks = make_tasks(snap)
    matched, unfilled = match_volunteers(tasks, volunteers, snap)

    print(f"Hour {hour}. Tasks: {len(tasks)} | filled: {len(matched)} | unfilled: {len(unfilled)}\n")
    print(f"{'volunteer':>9} {'skill':8} {'lives in':12} -> {'task':8} {'zone':12}")
    for v, t, c in sorted(matched, key=lambda m: -m[1].urgency):
        print(f"{v.volunteer_id:>9} {v.skill:8} {names[v.zone_id]:12} -> {t.skill:8} {t.zone:12}")
    if len(unfilled):
        print("\nUNFILLED (no volunteer with that skill):")
        print(unfilled[["zone", "skill"]].to_string(index=False))