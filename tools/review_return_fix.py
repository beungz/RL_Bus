"""Straighten a stretch of a route's return trip (user review, 1 Dec 2026) -> data/review_backs/b<budget>_R<k>.json and
review-only edges in data/review_extra_edges.json (tools/review_edges.py)

    py RL_Bus/tools/review_return_fix.py
    py RL_Bus/tools/review_return_fix.py --skip-spurs   # option: the return leaves dead-end stops to the outbound

For each case: return legs first..last (leg j runs from return stop j-1 to return stop j, as numbered in the
animations; return stop 0 is the route's end), widened at either end to the nearest named stop (an unnamed junction
node may sit on the wrong carriageway). That stretch is replaced by one road path, taken from the road network
(data/network.npz), from the road node of return stop first-1 to that of return stop last, which
- passes within NEAR_KM of every named stop of the stretch, in order (the bus serves them from its own side of the road);
- makes no U-turn;
- drives no road link the round trip drives elsewhere (outbound, or the rest of the return).
Each waypoint picks the road node near the stop that gives the shortest such path so far (greedy, in order); a stop
the return can't reach that way (e.g. on a dead-end road, where both directions must drive in and out) keeps its
original return legs in and out, as the user allowed for Big C, and the pieces before and after it are straightened.
If the stretch can't be straightened as flagged, it is widened to the nearest named stop at either end. The path
becomes a review-only candidate edge (stop first-1 -> stop last); the return's node list skips the stops in between.
Cases are the user's flags on the routes left as trained (figures/review_anim/unchanged_*.gif).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "sim")); sys.path.insert(0, str(ROOT / "tools"))
import fast  # noqa: E402
import review_edges  # noqa: E402

NEAR_KM = 0.08
UNNAMED = ("", "corridor", "junction")
CASES = [("200", 4, 3, 8), ("300", 2, 4, 7), ("300", 4, 13, 16)]   # budget, route number, first and last return leg


def main():
    """straighten the flagged return stretches (CASES) -> data/review_backs/, data/review_extra_edges.json"""
    F = fast.Fast(); review_edges.install(F)
    links = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
    net = np.load(DATA / "network.npz"); ra, rb, km = net["a"].astype(int), net["b"].astype(int), net["km"]
    lab = lambda n: F.cg["nodes"][n]["label"]
    cl = np.cos(np.radians(7.95)); XY = lambda la, lo: np.array([lo * 111.2 * cl, la * 111.2])
    N = int(max(ra.max(), rb.max())) + 1
    pos = {}
    for l in range(len(ra)):
        g = links[l]["geom"]; pos[int(ra[l])] = XY(*g[0]); pos[int(rb[l])] = XY(*g[-1])
    lk = {(a, b): l for l, (a, b) in enumerate(zip(ra, rb))}
    near = lambda m: [x for x, q in pos.items() if np.hypot(*(q - XY(F.cg["nodes"][m]["lat"], F.cg["nodes"][m]["lon"]))) < NEAR_KM]
    X = json.loads((DATA / "review_fixed.json").read_text(encoding="utf-8"))
    extra = json.loads((DATA / "review_extra_edges.json").read_text(encoding="utf-8")) if (DATA / "review_extra_edges.json").exists() else {}

    def clean(rev, i, j, used):
        """one road path from return stop i to return stop j through the named stops between them (from their own side),
        no U-turn, no link in used: (links, named stops it could not reach) or None"""
        keep = np.array([l not in used for l in range(len(ra))])
        G = csr_matrix((km[keep].astype(float), (ra[keep], rb[keep])), shape=(N, N))
        cur = F.cg["nodes"][rev[i]]["road_node"]; L = []; skipped = []
        for m in [n for n in rev[i + 1:j] if lab(n) not in UNNAMED] + [rev[j]]:
            tg = near(m) if m != rev[j] else [F.cg["nodes"][m]["road_node"]]
            d, pr = dijkstra(G, directed=True, indices=[cur], return_predecessors=True); best = None
            for x in tg:
                if not np.isfinite(d[0, x]) or x == cur:
                    continue
                q = [x]
                while q[-1] != cur:
                    q.append(int(pr[0, q[-1]]))
                seg = [lk[(u, v)] for u, v in zip(q[::-1], q[::-1][1:])]; cand = L + seg
                if any(ra[u] == rb[v] and rb[u] == ra[v] for u, v in zip(cand, cand[1:])) or len(set(cand)) != len(cand):
                    continue
                if best is None or d[0, x] < best[0]:
                    best = (d[0, x], seg, x)
            if best is None and m == rev[j]:
                return None
            if best is None:
                skipped.append(m); continue
            L += best[1]; cur = best[2]
        return L, skipped

    def fix(rev, i, j, used, depth=0):
        """return stops i..j as a list of pieces: ("edge", a, b, links) for a straightened piece, ("keep", a, b) for an
        original leg (kept into and out of a stop that only an in-and-out run can serve, like Big C)"""
        if j - i <= 1:
            return [("keep", rev[i], rev[j])]
        r = clean(rev, i, j, used)
        if r is None:
            return None
        L, skipped = r
        if not skipped or depth > 4 or "--skip-spurs" in sys.argv:     # --skip-spurs: the return leaves such a stop
                                                                          # to the outbound (an option for the user)
            return [("edge", rev[i], rev[j], L)]
        im = rev.index(skipped[0], i + 1)                     # keep the original legs into and out of that stop,
        left = right = None                                   # out to the nearest stops from which the pieces before
        for lo in range(im - 1, i - 1, -1):                   # and after it can be straightened (a stop's own road
            left = fix(rev, i, lo, used, depth + 1) if lo > i else []   # point may sit on the wrong carriageway)
            if left is not None:
                break
        for hi in range(im + 1, j + 1):
            right = fix(rev, hi, j, used, depth + 1) if j > hi else []
            if right is not None:
                break
        if left is None or right is None:
            return None
        return left + [("keep", rev[x], rev[x + 1]) for x in range(lo, hi)] + right

    for b, k, first0, last0 in CASES:
        ns = X[b]["network"][k - 1]["nodes"]
        bf = DATA / f"review_backs/b{b}_R{k}.json"; snap = DATA / f"review_backs/options/b{b}_R{k}_before_return_fix.json"
        if not snap.exists():                    # leg numbers refer to the return the user reviewed: keep it once
            snap.write_text(bf.read_text(encoding="utf-8") if bf.exists() else json.dumps(ns[::-1]), encoding="utf-8")
        rev = json.loads(snap.read_text(encoding="utf-8"))
        windows = [(first0, last0)]
        f_, l_ = first0, last0
        while f_ > 1 and lab(rev[f_ - 1]) in UNNAMED:          # else widen to named stops at the ends: an unnamed
            f_ -= 1                                            # junction node may sit on the wrong carriageway
        while l_ < len(rev) - 1 and lab(rev[l_]) in UNNAMED:
            l_ += 1
        windows += [(f_, last0), (first0, l_), (f_, l_)]
        for first, last in dict.fromkeys(windows):
            used = {l for a, c in zip(ns, ns[1:]) for l in F.edge[(a, c)]}
            used |= {l for a, c in zip(rev[:first], rev[1:first]) for l in F.edge[(a, c)]}
            used |= {l for a, c in zip(rev[last:], rev[last + 1:]) for l in F.edge[(a, c)]}
            pieces = fix(rev, first - 1, last, used)
            if pieces:
                break
        if not pieces:
            print(f"{b} buses R{k}: no clean road path for return legs {first0}-{last0}"); continue
        mid = []; Lall = []
        for pc in pieces:
            if pc[0] == "edge":
                extra[f"{pc[1]}-{pc[2]}"] = [int(l) for l in pc[3]]; Lall += pc[3]
            else:
                Lall += F.edge[(pc[1], pc[2])]
            mid.append(pc[2])
        back = rev[:first] + mid
        back += rev[last + 1:]
        bf.write_text(json.dumps(back), encoding="utf-8")
        old = [l for a, c in zip(rev[first - 1:last], rev[first:last + 1]) for l in F.edge[(a, c)]]
        P = np.array([XY(*q) for l in Lall for q in links[l]["geom"]])
        dist = {lab(m): round(float(np.hypot(*(P - XY(F.cg["nodes"][m]["lat"], F.cg["nodes"][m]["lon"])).T).min()) * 1000)
                for m in rev[first:last] if lab(m) not in UNNAMED}
        kept = [lab(pc[2]) for pc in pieces if pc[0] == "keep" and lab(pc[2]) not in UNNAMED]
        print(f"{b} buses R{k}, return legs {first}-{last}: {lab(rev[first - 1])} -> {lab(rev[last])} now {km[Lall].sum():.2f} km "
              f"(was {km[old].sum():.2f} km); passes {dist} m"
              + (f"; original legs kept into and out of {kept} (a stop only an in-and-out run serves)" if kept else
                 "; no U-turn, no road side driven twice"), flush=True)
    (DATA / "review_extra_edges.json").write_text(json.dumps(extra), encoding="utf-8")


if __name__ == "__main__":
    main()
