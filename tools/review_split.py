"""Keep the stops (and transfer points) a straightened return passes: split review-only edges at them
-> data/review_extra_edges.json, data/review_backs/b<budget>_R<k>.json

    py RL_Bus/tools/review_split.py

Why: a review-only edge (tools/review_edges.py) replaces several legs of a return by one road path that passes their
nodes from the bus's own side. The evaluators let riders change routes only at candidate nodes on a route's node list,
so a node the return now merely passes stops being a stop and a transfer point. For 200 buses R4 that dropped a junction
shared with another route and cut the fast evaluator's delay saved from 96 to 49 PCU-h.
How: for every return (data/review_backs/) and every pair of consecutive nodes joined by a review-only edge, the nodes of
the original return (the one the user reviewed: data/review_backs/options/*_before_return_fix.json, else the reversed
outbound) that the edge's road path passes within NEAR_KM, in order along the path, become route nodes again: the edge is
split at the road node nearest each of them. The road path is unchanged; only its stops and transfer points come back.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "sim"))
import fast  # noqa: E402

NEAR_KM = 0.08


def main():
    """split review-only edges at the stops they pass and add those stops back to the returns"""
    F = fast.Fast()
    links = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
    net = np.load(DATA / "network.npz"); rb = net["b"].astype(int)
    cl = np.cos(np.radians(7.95)); XY = lambda la, lo: np.array([lo * 111.2 * cl, la * 111.2])
    lab = lambda n: F.cg["nodes"][n]["label"]
    extra = json.loads((DATA / "review_extra_edges.json").read_text(encoding="utf-8"))
    X = json.loads((DATA / "review_fixed.json").read_text(encoding="utf-8"))
    for bf in sorted((DATA / "review_backs").glob("b*_R*.json")):
        b, k = bf.stem[1:].split("_R"); k = int(k)
        back = json.loads(bf.read_text(encoding="utf-8"))
        snap = DATA / f"review_backs/options/b{b}_R{k}_before_return_fix.json"
        orig = json.loads(snap.read_text(encoding="utf-8")) if snap.exists() else X[b]["network"][k - 1]["nodes"][::-1]
        out = [back[0]]; added = []
        for a, c in zip(back, back[1:]):
            key = f"{a}-{c}"
            if key not in extra:
                out.append(c); continue
            L = extra[key]
            shapes = [np.array([XY(*q) for q in links[l]["geom"]]) for l in L]   # each link's shape; split at its end
            pts = []
            for n in orig:
                if n in back or n in (a, c):
                    continue
                q = XY(F.cg["nodes"][n]["lat"], F.cg["nodes"][n]["lon"])
                d = np.array([np.hypot(*(s - q).T).min() for s in shapes])
                i = int(d.argmin())
                if d[i] <= NEAR_KM and i < len(L) - 1:
                    pts.append((i, n))
            pts.sort()
            seq = [p for j, p in enumerate(pts) if j == 0 or p[0] > pts[j - 1][0]]   # one node per split point, in order
            if not seq:
                out.append(c); continue
            # the old key stays: another route may use the same edge
            prev, i0 = a, 0
            for i, n in seq:
                extra[f"{prev}-{n}"] = L[i0:i + 1]; prev, i0 = n, i + 1
                out.append(n); added.append(n)
            extra[f"{prev}-{c}"] = L[i0:]
            out.append(c)
        if added:
            bf.write_text(json.dumps(out), encoding="utf-8")
            print(f"{b} buses R{k}: return calls again at {[lab(n) or n for n in added]} (passed on its own side)")
    (DATA / "review_extra_edges.json").write_text(json.dumps(extra), encoding="utf-8")


if __name__ == "__main__":
    main()
