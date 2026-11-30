"""Extra candidate edges for the route review only (data/review_extra_edges.json); training and the RL runs never load
them.

Why: some stops' candidate nodes sit on one carriageway of a divided road, and the candidate graph has no edge that
passes them on the other side. Example (user review, 1 Dec 2026): 300 buses R5 returning south from Central Phuket
Floresta must call at Lomprayah Bus Terminal on the northbound side (U-turn south of it, then another north of it).
The extra edge corridor 302 -> Naka Street Food is the shortest road path between their road nodes that passes within
80 m of Central Floresta, with no U-turn and no road side the outbound drives: south past Central Floresta (51 m) on
the southbound side, Chalermprakiat Ror 9 and Chaofah Tawantok Road past Lomprayah (11 m), onto Wirat Hongyok Road to
Naka; 1.96 km, replacing 4.83 km (corridor - Central - Lomprayah - Naka with two U-turns). The bus serves Central
Floresta and Lomprayah from stops on its own side. File format: {"a-b": [road link ids]} (one direction only).

    import review_edges; review_edges.install(F, env)      # fast.Fast(), optionally an env.Env
"""
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


def load():
    """the review-only edges as {(a, b): road links}"""
    p = DATA / "review_extra_edges.json"
    return {tuple(int(x) for x in k.split("-")): v for k, v in json.loads(p.read_text(encoding="utf-8")).items()} if p.exists() else {}


def install(F, env=None, edge_dicts=()):
    """add the extra edges to the fast evaluator (and its full-model conversion), an environment's km / minutes and
    side tables, and any extra {(a, b): links} dicts (e.g. tools/route_animation.EDGE)"""
    net = np.load(DATA / "network.npz"); km = net["km"]
    for (a, b), L in load().items():
        F.edge[(a, b)] = list(L)
        F._stops.pop((a, b), None)
        for d in edge_dicts:
            d[(a, b)] = list(L)
        if env is not None:
            env.ekm[(a, b)] = float(km[L].sum())
            env.sides[(a, b)] = {}
            for l in L:
                env.sides[(a, b)][int(l)] = env.sides[(a, b)].get(int(l), 0.0) + float(km[l])
            env.self_rep[(a, b)] = 0.0
