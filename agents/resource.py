"""
Resource agent: decides who goes to which shelter, and which boat goes where.
Run from the project folder:  python -m agents.resource
"""
import pandas as pd
from ortools.linear_solver import pywraplp

from agents.routing import km_between
from decision.snapshot import city_snapshot
from models.prediction import DATA

NEED_SHARE = 0.02        # assumption: 2% of people in a flooding zone need shelter
BOAT_ROAD_BELOW = 0.7    # zones with road access below this need boats


def plan_shelters(snap, shelters):
    """Moves people from flooding zones to shelters in safe zones (fewest km, most urgent first)."""
    at_risk = snap[snap.flood_prob > 0.5].copy()
    at_risk["need"] = (at_risk.population * at_risk.flood_prob * NEED_SHARE).round().astype(int)
    safe_zones = set(snap[snap.flood_prob <= 0.5].zone_id)
    open_shelters = shelters[shelters.zone_id.isin(safe_zones)]

    solver = pywraplp.Solver.CreateSolver("GLOP")
    x = {}
    for z in at_risk.itertuples():
        for s in open_shelters.itertuples():
            x[z.zone_id, s.shelter_id] = solver.NumVar(0, solver.infinity(), "")
    for z in at_risk.itertuples():                       # cannot move more people than need it
        solver.Add(sum(x[z.zone_id, s.shelter_id] for s in open_shelters.itertuples()) <= z.need)
    for s in open_shelters.itertuples():                 # cannot exceed shelter capacity
        solver.Add(sum(x[z.zone_id, s.shelter_id] for z in at_risk.itertuples()) <= s.capacity)

    objective = solver.Objective()
    zone_pos = snap.set_index("zone_id")
    for (zid, sid), var in x.items():
        sz = open_shelters[open_shelters.shelter_id == sid].iloc[0].zone_id
        km = km_between(zone_pos.loc[zid, "lat"], zone_pos.loc[zid, "lon"],
                        zone_pos.loc[sz, "lat"], zone_pos.loc[sz, "lon"])
        urgency = zone_pos.loc[zid, "urgency"]
        objective.SetCoefficient(var, 1000 * (1 + urgency) - km)   # help people first, then save km
    objective.SetMaximization()
    solver.Solve()

    rows = [{"from_zone": zone_pos.loc[zid, "name"], "shelter_id": sid,
             "shelter_zone": zone_pos.loc[open_shelters[open_shelters.shelter_id == sid].iloc[0].zone_id, "name"],
             "people": round(var.solution_value())}
            for (zid, sid), var in x.items() if var.solution_value() > 0.5]
    plan = pd.DataFrame(rows)
    need_total = int(at_risk.need.sum())
    placed = int(plan.people.sum()) if len(plan) else 0
    return plan, need_total, placed


def plan_boats(snap, boats):
    """Sends each boat to at most one zone that is flooding AND hard to reach by road."""
    targets = snap[(snap.flood_prob > 0.5) & (snap.road_access < BOAT_ROAD_BELOW)]
    solver = pywraplp.Solver.CreateSolver("SCIP")
    zone_pos = snap.set_index("zone_id")
    x = {(b.boat_id, z.zone_id): solver.BoolVar("") for b in boats.itertuples()
         for z in targets.itertuples()}
    for b in boats.itertuples():
        solver.Add(sum(x[b.boat_id, z.zone_id] for z in targets.itertuples()) <= 1)
    for z in targets.itertuples():
        solver.Add(sum(x[b.boat_id, z.zone_id] for b in boats.itertuples()) <= 2)  # up to 2 boats a zone
    obj = solver.Objective()
    for (bid, zid), var in x.items():
        base = boats[boats.boat_id == bid].iloc[0].base_zone_id
        km = km_between(zone_pos.loc[base, "lat"], zone_pos.loc[base, "lon"],
                        zone_pos.loc[zid, "lat"], zone_pos.loc[zid, "lon"])
        obj.SetCoefficient(var, 100 * (1 + zone_pos.loc[zid, "urgency"]) - km)
    obj.SetMaximization()
    solver.Solve()
    rows = [{"boat_id": bid, "to_zone": zone_pos.loc[zid, "name"]}
            for (bid, zid), var in x.items() if var.solution_value() > 0.5]
    return pd.DataFrame(rows), targets


if __name__ == "__main__":
    hour, snap = city_snapshot()
    shelters = pd.read_csv(DATA / "shelters.csv")
    boats = pd.read_csv(DATA / "boats.csv")

    plan, need, placed = plan_shelters(snap, shelters)
    print(f"Hour {hour}. People needing shelter: {need} | placed: {placed} | "
          f"unplaced: {need - placed}\n")
    print(plan.to_string(index=False))

    boat_plan, targets = plan_boats(snap, boats)
    print(f"\nZones needing boats (flooding + poor roads): {list(targets.name)}")
    print(boat_plan.to_string(index=False) if len(boat_plan) else "No boats needed.")