"""Remove repeated runs from the 200- and 300-bus networks by the manual review rules (1 Dec 2026)
-> data/review_fixed.json (networks and per-route notes)

    py RL_Bus/tools/review_fix.py

The review rules (from the manual review of 200 buses R3, 300 buses R6 and R8):
- a short in-and-out run that reaches a real (named) stop mid-route is kept (e.g. Big C, Surakul Stadium);
- back-and-forth at a route's ends is removed: the start and end move to the real terminal of the road layout;
- pointless zigzags are removed;
- a dead-end attraction can be served by a one-way loop with no return (R6).
Those three routes stay exactly as approved in the manual review (tools/review_full_check.py). Every other route is changed
only by small moves, each taken only if it cuts repeated road (road side driven twice in the round trip, beyond the
0.06 km junction allowance of sim/env.py) and keeps every named place of the route served (the route calls there or
its road path passes within 0.2 km) and the route at least MIN_KM (8 km) long:
- drop the route's first or last node (an end moved to the real terminal);
- drop a middle node, joining its neighbours by their own candidate edge or else the shortest path on the candidate
  graph (a zigzag removed).
The move that cuts most repeated road is taken first, until none helps. Places are not added except as nodes of a
shortest connecting path; headways stay as trained. A repeat that only a named place needs stays.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "sim")); sys.path.insert(0, str(ROOT / "tools"))
import env as E  # noqa: E402
import fast  # noqa: E402
import served_places as R  # noqa: E402
import shape_check as S  # noqa: E402

UNNAMED = ("", "corridor", "junction")
APPROVED = {("300", 5), ("300", 7), ("200", 2)}          # R6, R8 (300 buses), R3 (200 buses): as approved in the manual review


def repeat_km(env, ns):
    """km of road side driven twice in a route's round trip (tour for a loop), beyond the junction allowance"""
    reps = S.tour_repeats(env, ns) if (len(ns) >= 3 and ns[0] == ns[-1]) else S.side_repeats(env, ns)
    return sum(x for x in reps if x > E.JUNCTION_KM)


def fix_route(env, ns, pred, named):
    """greedy moves; returns (new nodes, list of moves)"""
    moves = []
    km = lambda q: sum(env.ekm[(a, b)] for a, b in zip(q, q[1:]))
    need = [n for n in dict.fromkeys(ns) if named(n)]

    def ok(q):
        """a route is acceptable: no node twice, at least MIN_KM, and every named place still served"""
        return len(q) >= 2 and len(set(q)) == len(q) and km(q) >= E.MIN_KM and not R.lost_places(env, need, q)

    def path(u, w):
        """candidate-graph path from u to w: their own edge, else the shortest path"""
        if (u, w) in env.ekm:
            return [u, w]
        if not np.isfinite(pred[1][u, w]):
            return None
        p = [w]
        while p[-1] != u:
            p.append(int(pred[0][u, p[-1]]))
        return p[::-1]
    cur = list(ns); best = repeat_km(env, cur)
    while best > 1e-9:
        opts = [("drop start " + str(cur[0]), cur[1:]), ("drop end " + str(cur[-1]), cur[:-1])]
        for i in range(1, len(cur) - 1):
            p = path(cur[i - 1], cur[i + 1])
            if p:
                opts.append((f"drop {cur[i]} (join {cur[i - 1]}-{cur[i + 1]})", cur[:i - 1] + p + cur[i + 2:]))
        scored = [(repeat_km(env, q), len(q), name, q) for name, q in opts if ok(q)]
        scored = [s for s in scored if s[0] < best - 1e-6]
        if not scored:
            break
        rk, _, name, q = min(scored, key=lambda s: (s[0], -s[1]))
        moves.append(f"{name}: repeated road {best:.2f} -> {rk:.2f} km"); cur, best = q, rk
    return cur, moves


def main():
    """fix every route not approved by hand, print the moves -> data/review_fixed.json"""
    F = fast.Fast(); S._F = F
    lab = lambda n: F.cg["nodes"][n]["label"]
    named = lambda n: lab(n) not in UNNAMED
    J = json.loads((DATA / "review_full_check.json").read_text(encoding="utf-8"))
    out = {}
    for key, b in (("200 buses, R3 fixed", 200), ("300 buses, R6 and R8 fixed", 300)):
        env = E.Env(F, b, 0)
        ij = list(env.ekm)
        G = csr_matrix(([env.ekm[k] for k in ij], ([k[0] for k in ij], [k[1] for k in ij])), shape=(env.C, env.C))
        d, p = dijkstra(G, directed=True, return_predecessors=True); pred = (p, np.where(p >= 0, d, np.inf))
        net = json.loads(json.dumps(J[key]["network"])); notes = []
        for k, r in enumerate(net):
            before = repeat_km(env, r["nodes"])
            if (str(b), k) in APPROVED:
                notes.append({"route": f"R{k + 1}", "approved_in_review": True, "repeated_km": round(before, 2)}); continue
            new, moves = fix_route(env, r["nodes"], pred, named)
            notes.append({"route": f"R{k + 1}", "before": r["nodes"], "after": new, "moves": moves,
                          "repeated_km_before": round(before, 2), "repeated_km_after": round(repeat_km(env, new), 2),
                          "km_before": round(sum(env.ekm[(x, y)] for x, y in zip(r["nodes"], r["nodes"][1:])), 1),
                          "km_after": round(sum(env.ekm[(x, y)] for x, y in zip(new, new[1:])), 1),
                          "named_dropped_from_nodes": [lab(n) for n in r["nodes"] if named(n) and n not in new]})
            r["nodes"] = new
            n = notes[-1]
            print(f"{b} R{k + 1}: {lab(r['nodes'][0])[:18]} -> {lab(r['nodes'][-1])[:18]}; repeated road {n['repeated_km_before']} -> "
                  f"{n['repeated_km_after']} km; km {n['km_before']} -> {n['km_after']}; {len(moves)} moves"
                  + (f"; named places now passed, not called at: {n['named_dropped_from_nodes']}" if n["named_dropped_from_nodes"] else ""))
            for m in moves:
                print("      " + m)
        fleet = sum(env.route_fleet(r["nodes"], r["headway"]) for r in net)
        out[f"{b}"] = {"budget": b, "fleet": fleet, "network": net, "notes": notes}
        print(f"{b} buses: fleet {fleet}/{b}")
    (DATA / "review_fixed.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
