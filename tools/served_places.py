"""Which places a route still serves: it calls at them, or its road path passes within PASS_KM of them

Used by the clean-up after training (tools/review_fix.py, README section 10.6): a stop the bus now passes on its own
side of the road, instead of calling at it as a route node, still counts as kept.
"""
import json
import math
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
PASS_KM = 0.2                         # a place counts as served when the route's road path passes within this
_GEO = {}


def path_points(env, nodes):
    """km coordinates of the road path the bus drives (the tour of a one-way loop, else both directions)"""
    if "links" not in _GEO:
        links = json.loads((DATA / "network_links.json").read_text(encoding="utf-8")); cl = math.cos(math.radians(7.95))
        _GEO["links"] = [np.array([(q[1] * 111.2 * cl, q[0] * 111.2) for q in l["geom"]]) for l in links]
        _GEO["node"] = np.array([(lo * 111.2 * cl, la * 111.2) for la, lo in zip(env.lat, env.lon)])
    seqs = [nodes] if (len(nodes) >= 3 and nodes[0] == nodes[-1]) else [nodes, nodes[::-1]]
    return np.concatenate([_GEO["links"][l] for s in seqs for a, b in zip(s, s[1:]) for l in env.F.edge[(a, b)]])


def lost_places(env, src, nodes):
    """the places of src (candidate nodes) that the route nodes neither call at nor pass within PASS_KM"""
    P = path_points(env, nodes)
    return [n for n in dict.fromkeys(src) if n not in nodes and float(np.hypot(*(P - _GEO["node"][n]).T).min()) > PASS_KM]
