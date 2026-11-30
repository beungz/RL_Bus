"""Prototype: two-sided stops and no road reuse within a direction -> figures/two_sided_demo.png

    py RL_Bus/tools/two_sided_demo.py

For a few routes (the candidate-node sequences the agent chose), compare
- today: each leg is the candidate edge's fastest road path; one point per place, so the return uses the same points;
- prototype: each direction is traced on the road network leg by leg, link by link, with
  1. two-sided stops: a stop is any road link passing within STOP_R km of the place, so on a divided road the outbound
     bus stops on its own carriageway and the return bus on the other;
  2. no road reuse within a direction: a link is not used if its road (both directions, and both carriageways of a
     divided road) was already driven in this direction; no U-turn (turn > 150 deg, in one step or over a short link);
     the first and last TERM_KM of a direction may reuse road (a terminal turnaround);
  3. a place the bus can't reach without reuse is served from the nearest stop it can reach, within WALK_KM, and the
     walk is drawn.
The candidate graph, the evaluators and training are unchanged; this only shows what the routes would look like.
"""
import heapq
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "data"
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["font.family"] = ["Leelawadee UI", "Tahoma", "DejaVu Sans"]

STOP_R, WALK_KM, TERM_KM, PAIR_KM, DETOUR, DETOUR_KM = 0.06, 0.8, 0.3, 0.045, 1.5, 1.0
CL = math.cos(math.radians(7.95)); KM = lambda q: (q[1] * 111.2 * CL, q[0] * 111.2)
LINKS = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
NET = np.load(DATA / "network.npz"); A, B, LKM = NET["a"].astype(int), NET["b"].astype(int), NET["km"]
CG = json.loads((DATA / "cand_graph.json").read_text(encoding="utf-8"))
NL = len(A)
GEO = [np.array([KM(q) for q in l["geom"]]) for l in LINKS]
OUT = {}
for l in range(NL):
    OUT.setdefault(int(A[l]), []).append(l)


def unit(v):
    """unit vector of v"""
    n = math.hypot(*v) or 1e-9
    return (v[0] / n, v[1] / n)


HEAD0 = [unit(GEO[l][1] - GEO[l][0]) for l in range(NL)]
HEAD1 = [unit(GEO[l][-1] - GEO[l][-2]) for l in range(NL)]
MID = np.array([GEO[l][len(GEO[l]) // 2] for l in range(NL)])
DIRV = np.array([unit(GEO[l][-1] - GEO[l][0]) for l in range(NL)])


def road_keys():
    """physical road of each link: its two directions share a key, and so do the two carriageways of a divided road
    (anti-parallel links whose midpoints lie within PAIR_KM)"""
    parent = list(range(NL))

    def find(x):
        """union-find root of x"""
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    byend = {}
    for l in range(NL):
        byend.setdefault((min(A[l], B[l]), max(A[l], B[l])), []).append(l)
    for ls in byend.values():
        for m in ls[1:]:
            parent[find(m)] = find(ls[0])
    for l in range(NL):
        d = np.hypot(*(MID - MID[l]).T)
        for m in np.flatnonzero((d < PAIR_KM) & (DIRV @ DIRV[l] < -0.8)):
            parent[find(int(m))] = find(l)
    return [find(l) for l in range(NL)]


KEY = road_keys()


def seg_dist(P, p):
    """distance (km) from point p to polyline P"""
    best = 1e9
    for a, b in zip(P, P[1:]):
        ab = b - a; t = max(0.0, min(1.0, float((p - a) @ ab) / (float(ab @ ab) or 1e-12)))
        best = min(best, float(np.hypot(*(a + t * ab - p))))
    return best


def stop_links(node, r):
    """road links within r km of a candidate node, with their distances"""
    p = np.array(KM((CG["nodes"][node]["lat"], CG["nodes"][node]["lon"])))
    near = np.flatnonzero(np.hypot(*(MID - p).T) < r + 0.6)
    return {int(l): seg_dist(GEO[l], p) for l in near if seg_dist(GEO[l], p) <= r}


def uturn(l, m, p):
    """link m reverses link l (or the link p before it): a U-turn"""
    c = math.cos(math.radians(150))
    if HEAD1[l][0] * HEAD0[m][0] + HEAD1[l][1] * HEAD0[m][1] < c or int(B[m]) == int(A[l]):
        return True
    return p is not None and LKM[l] < 0.12 and (HEAD1[p][0] * HEAD0[m][0] + HEAD1[p][1] * HEAD0[m][1] < c)


def leg(src_links, targets, used, allow_reuse, cap=1e9):
    """shortest path (km) of links from any link in src_links to any link in targets, no used road and no U-turn;
    at a route end (allow_reuse) the bus may turn round and reuse road; paths longer than cap km are not taken"""
    pq = []; best = {}; prev = {}
    for l in src_links:
        best[l] = 0.0; heapq.heappush(pq, (0.0, l))
    while pq:
        d, l = heapq.heappop(pq)
        if d > best.get(l, 1e18) or d > cap:
            continue
        if l in targets and l not in src_links:
            path = [l]
            while path[-1] in prev:
                path.append(prev[path[-1]])
            return path[::-1][1:] if path[-1] in src_links else path[::-1]
        p = prev.get(l)
        for m in OUT.get(int(B[l]), []):
            if (uturn(l, m, p) and not allow_reuse) or (KEY[m] in used and not allow_reuse):
                continue
            nd = d + LKM[m]
            if nd < best.get(m, 1e18):
                best[m] = nd; prev[m] = l; heapq.heappush(pq, (nd, m))
    return None


EDGE = {}
for _x in CG["edges"]:
    EDGE[(_x["a"], _x["b"])] = _x["km_ab"]; EDGE[(_x["b"], _x["a"])] = _x["km_ba"]


def trace(ns):
    """one direction: list of links, stops [(link, node, walk_km)], and nodes served by walking"""
    first = stop_links(ns[0], STOP_R) or stop_links(ns[0], WALK_KM)
    cur = {min(first, key=first.get)}; links = list(cur); used = {KEY[l] for l in cur}; stops = [(next(iter(cur)), ns[0], first[min(first, key=first.get)])]
    total = sum(LKM[l] for l in links)
    prev_n = ns[0]
    for i, n in enumerate(ns[1:], start=1):
        term = i == len(ns) - 1
        cap = DETOUR * EDGE.get((prev_n, n), 5.0) + DETOUR_KM          # a leg may not be much longer than today's
        path = None
        for r, tag in ((STOP_R, "stop"), (WALK_KM, "walk")):
            T = stop_links(n, r)
            path = leg(cur, set(T), used, allow_reuse=False, cap=cap)
            if path is None and term:
                path = leg(cur, set(T), used, allow_reuse=True, cap=cap)      # turning round at the route's end
            if path:
                break
        if not path:
            stops.append((None, n, None)); continue                   # place not served by this route
        links += path; used |= {KEY[l] for l in path}; cur = {path[-1]}
        stops.append((path[-1], n, T[path[-1]])); total += sum(LKM[l] for l in path); prev_n = n
    return links, stops, total


def reversals(links):
    """turnarounds in the drawn path: the same road driven twice in this direction"""
    seen = {}; rep = []
    for i, l in enumerate(links):
        if KEY[l] in seen and i - seen[KEY[l]] > 1:
            rep.append(l)
        seen.setdefault(KEY[l], i)
    return rep


def ll_of(links):
    """(lat, lon) points along road links, without repeats"""
    out = []
    for l in links:
        for q in LINKS[l]["geom"]:
            if not out or out[-1] != q:
                out.append(q)
    return out


def offset(ll, d=0.02):
    """a polyline shifted d km to its right (to draw a return beside its outbound)"""
    P = [KM(q) for q in ll]; out = []
    for i, p in enumerate(P):
        a, b = P[max(0, i - 1)], P[min(len(P) - 1, i + 1)]; L = math.dist(a, b) or 1e-9
        nx, ny = (b[1] - a[1]) / L, -(b[0] - a[0]) / L
        out.append(((p[1] + d * ny) / 111.2, (p[0] + d * nx) / (111.2 * CL)))
    return out


def arrows(ax, ll, color, every):
    """draw direction arrows every so many km along a polyline"""
    P = [KM(q) for q in ll]
    if len(P) < 2:
        return
    c = [0.0]
    for a, b in zip(P, P[1:]):
        c.append(c[-1] + math.dist(a, b))
    s = every / 2
    while s < c[-1] - 0.05:
        i = max(1, int(np.searchsorted(c, s)))
        q0, q1 = ll[i - 1], ll[i]
        ax.annotate("", xy=(q1[1], q1[0]), xytext=(q0[1], q0[0]),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2, mutation_scale=22), zorder=8)
        s += every


def edge_links(ns, back=False):
    """road links of a node sequence (reversed for the return)"""
    e = {}
    for x in CG["edges"]:
        e[(x["a"], x["b"])] = x["ab"]; e[(x["b"], x["a"])] = x["ba"]
    seq = ns[::-1] if back else ns
    return [l for a, b in zip(seq, seq[1:]) for l in e[(a, b)]]


def main():
    """draw the example routes with their road sides -> figures/two_sided_demo.png"""
    cases = []
    r3 = json.loads((DATA / "rl_run_b200_cap_shape2/best.json").read_text(encoding="utf-8"))["network"][2]["nodes"]
    i = r3.index(5); cases.append(("200 buses R3, around Big C", r3[max(0, i - 2):i + 4]))
    net = json.loads((DATA / "rl_run_b300_cap_shape2/best.json").read_text(encoding="utf-8"))["network"]
    cases += [("300 buses R6", net[5]["nodes"]), ("300 buses R8", net[7]["nodes"])]
    roads = [l["geom"] for l in LINKS]
    fig, axs = plt.subplots(len(cases), 2, figsize=(22, 9.5 * len(cases)))
    for row, (title, ns) in enumerate(cases):
        today_o, today_r = edge_links(ns), edge_links(ns, back=True)
        po, so, ko = trace(ns); pr, sr, kr = trace(ns[::-1])
        variants = [("Today", today_o, today_r, None, None), ("Prototype: two-sided stops, no road reuse", po, pr, so, sr)]
        allp = ll_of(today_o) + ll_of(po) + ll_of(pr)
        la = [p[0] for p in allp]; lo = [p[1] for p in allp]; pad = 0.003
        span = max(max(la) - min(la), (max(lo) - min(lo)) * CL) * 111.2
        for col, (name, o, r, st_o, st_r) in enumerate(variants):
            ax = axs[row][col]
            for c in roads:
                ax.plot([p[1] for p in c], [p[0] for p in c], color="#e1e3df", lw=0.7, zorder=0)
            lo_, lr_ = ll_of(o), offset(ll_of(r))
            ax.plot([p[1] for p in lo_], [p[0] for p in lo_], color="#d7263d", lw=2.6, zorder=3)
            ax.plot([p[1] for p in lr_], [p[0] for p in lr_], color="#2e86ab", lw=2.0, zorder=4)
            arrows(ax, lo_, "#d7263d", max(0.4, span / 8)); arrows(ax, lr_, "#2e86ab", max(0.4, span / 8))
            rep_o, rep_r = reversals(o), reversals(r)
            for l in rep_o + rep_r:
                g = LINKS[l]["geom"]; ax.plot([p[1] for p in g], [p[0] for p in g], color="black", lw=7, alpha=0.25, zorder=2)
            for n in ns:
                nd = CG["nodes"][n]; ax.scatter(nd["lon"], nd["lat"], s=60, marker="*", color="black", zorder=9)
                lab = nd["label"] if nd["label"] not in ("corridor", "junction") else ""
                if lab:
                    ax.annotate(lab[:22], (nd["lon"], nd["lat"]), fontsize=8, xytext=(5, 5), textcoords="offset points", zorder=9)
            ax.annotate("start", (CG["nodes"][ns[0]]["lon"], CG["nodes"][ns[0]]["lat"]), fontsize=10, weight="bold", xytext=(-30, -14), textcoords="offset points")
            ax.annotate("end", (CG["nodes"][ns[-1]]["lon"], CG["nodes"][ns[-1]]["lat"]), fontsize=10, weight="bold", xytext=(-22, -14), textcoords="offset points")
            walks = 0
            if st_o is not None:
                for sts, colr in ((st_o, "#d7263d"), (st_r, "#2e86ab")):
                    for l, n, w in sts:
                        if l is None:
                            continue
                        g = LINKS[l]["geom"]; q = g[len(g) // 2]
                        ax.scatter(q[1], q[0], s=70, marker="s", color=colr, edgecolors="white", zorder=10)
                        if w and w > STOP_R:
                            walks += 1; nd = CG["nodes"][n]
                            ax.plot([q[1], nd["lon"]], [q[0], nd["lat"]], color="#555", lw=1.2, ls=":", zorder=9)
            km_o = sum(LKM[l] for l in o); km_r = sum(LKM[l] for l in r)
            miss = sum(1 for sts in (st_o, st_r) if sts for l, n, w in sts if l is None) if st_o is not None else 0
            extra = f" · places reached by a walk: {walks}, not served: {miss}" if st_o is not None else ""
            ax.set_title(f"{title} · {name}\noutbound {km_o:.1f} km, return {km_r:.1f} km · road driven twice in one direction: "
                         f"outbound {len(rep_o)} links, return {len(rep_r)} links{extra}", fontsize=11, loc="left")
            ax.set_xlim(min(lo) - pad, max(lo) + pad); ax.set_ylim(min(la) - pad, max(la) + pad); ax.set_aspect(1 / CL)
            ax.set_xticks([]); ax.set_yticks([])
    fig.text(0.01, 0.004, "Red: outbound (start to end); blue: return (end to start), drawn just right of its road; arrows: direction of travel. "
             "Stars: the places the agent chose. Squares: stops (red outbound, blue return). Dotted: walk from a stop on the main road. "
             "Grey band: road driven twice in the same direction.", fontsize=11)
    fig.tight_layout(rect=(0, 0.012, 1, 1)); fig.savefig(ROOT / "figures/two_sided_demo.png", dpi=85)
    print("wrote figures/two_sided_demo.png")


if __name__ == "__main__":
    main()
