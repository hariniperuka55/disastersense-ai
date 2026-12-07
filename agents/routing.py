"""
Routing agent: finds safe routes to shelters, avoiding flooded zones.
Run from the project folder:  python -m agents.routing
"""
import math

import joblib
import networkx as nx
import pandas as pd

from decision.engine import CALIBRATOR_FILE
from models.prediction import (DATA, MODEL_FILE, build_dataset, predict_flood_probability,
                               split_by_time)

BLOCK_ABOVE = 0.5      # zones with flood chance above this are treated as blocked


def km_between(lat1, lon1, lat2, lon2):
    """Straight-line distance in km between two map points (haversine)."""
    r = 6371
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def build_road_graph(zones, neighbours=3):
    """Zones are dots; roads join each zone to its 3 nearest zones."""
    g = nx.Graph()
    for z in zones.itertuples():
        g.add_node(z.zone_id, name=z.name, lat=z.lat, lon=z.lon, access=z.road_access)
    for z in zones.itertuples():
        others = zones[zones.zone_id != z.zone_id].copy()
        others["d"] = [km_between(z.lat, z.lon, o.lat, o.lon) for o in others.itertuples()]
        for o in others.nsmallest(neighbours, "d").itertuples():
            access = (z.road_access + o.road_access) / 2
            # bad roads (low access) make the trip "longer" in cost
            g.add_edge(z.zone_id, o.zone_id, km=o.d, cost=o.d / max(access, 0.1))
    return g


def safe_route(g, start, goal, blocked):
    """A* search from start to goal that never enters a blocked zone."""
    blocked = set(blocked) - {start, goal}
    usable = g.subgraph([n for n in g.nodes if n not in blocked])

    def heuristic(a, b):                       # straight-line km, never over-estimates
        return km_between(g.nodes[a]["lat"], g.nodes[a]["lon"],
                          g.nodes[b]["lat"], g.nodes[b]["lon"])
    try:
        path = nx.astar_path(usable, start, goal, heuristic=heuristic, weight="cost")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None, None
    km = sum(g[a][b]["km"] for a, b in zip(path, path[1:]))
    return path, round(km, 1)


def nearest_safe_shelter(g, start, shelters, blocked):
    """Tries every shelter in a safe zone and returns the cheapest reachable one."""
    best = None
    for s in shelters.itertuples():
        if s.zone_id in blocked:
            continue
        path, km = safe_route(g, start, s.zone_id, blocked)
        if path and (best is None or km < best[2]):
            best = (s.shelter_id, path, km)
    return best


if __name__ == "__main__":
    zones = pd.read_csv(DATA / "zones.csv")
    shelters = pd.read_csv(DATA / "shelters.csv")
    names = dict(zip(zones.zone_id, zones.name))

    # Re-use the saved model + calibrator to see which zones are flooding
    model, cal = joblib.load(MODEL_FILE), joblib.load(CALIBRATOR_FILE)
    test = split_by_time(build_dataset())[2]
    test = test.assign(p=cal.predict(predict_flood_probability(model, test)))
    hour = test.groupby("hour").p.std().idxmax()
    now = test[test.hour == hour].set_index("zone_id").p
    blocked = set(now[now > BLOCK_ABOVE].index)
    print(f"Hour {hour}: blocked zones =", [names[z] for z in sorted(blocked)])

    g = build_road_graph(zones)
    print("\nEvacuation routes from blocked zones:")
    for z in sorted(blocked):
        best = nearest_safe_shelter(g, z, shelters, blocked)
        if best:
            sid, path, km = best
            print(f"  {names[z]:12} -> shelter {sid} in {names[path[-1]]:12}"
                  f"{km:5} km via {' > '.join(names[n] for n in path)}")
        else:
            print(f"  {names[z]:12} -> NO safe route (needs boat / airlift)")