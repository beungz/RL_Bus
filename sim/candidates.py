"""Candidate node graph for the RL agent (phase 3) -> RL_Bus/data/cand_graph.json

    py RL_Bus/sim/candidates.py

Routes are built node by node on a small graph instead of the 4,000-node road network, which keeps the action space
small (README section 2.3).
Nodes (in priority order, each kept only if no kept node lies within SPACING km, DENSE_SPACING in dense areas):
  0. the LRT stations (sim/lrt.py), so that bus routes can feed the LRT;
  1. hubs and popular places (raw/places.csv, >= HUB_MIN trip-ends a day, ranked by trip-ends), snapped to the
     nearest node of any road but a link (unclassified roads included: town loops, piers, Patong's back streets);
  2. junctions of those roads (3 or more road directions meet), ranked by road class.
Edges: two candidates are neighbours when their road "Voronoi cells" touch: every road node belongs to the
candidate it is fastest to reach (multi-source Dijkstra, free-flow time), and a road link joining two cells joins
their candidates. Each edge keeps the fastest road path in each direction (link list, km, free-flow minutes).
Benchmark corridors (CORRIDOR_SETS): the roads of OTP's routes and of the town routes of Siridhara and Wongchavalitkul (2018) (sim/routes.py link paths) are added so
that the agent can use every road they use and the benchmarks can be traced exactly: along each route direction,
every candidate it passes is an anchor, and a new node is added at a road junction whenever the route has run
SPLIT_KM (DENSE_SPLIT_KM in dense areas) since the last anchor; consecutive anchors are joined by the route's own
links. Where that pair is already joined by another road, a node is added halfway along the route's links, so every
edge keeps one road per direction. The return direction of a new edge is the route's own return links where a route
runs that way, else the fastest path. The traced benchmark routes are saved with the graph ("benchmarks").
"""
import csv
import heapq
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import assign  # noqa: E402
import model as MD  # noqa: E402
import bus  # noqa: E402

HUB_MIN = 1000.0                   # the stop rule's popular-place threshold (sim/bus.py pop_min)
SPACING, DENSE_SPACING = 0.7, 0.4
MAIN = {"primary": 3, "secondary": 2, "tertiary": 1}
CORRIDOR_SETS = ("otp", "mahidol")
SPLIT_KM, DENSE_SPLIT_KM = 1.5, 0.8


def main():
    """build the candidate graph for the agent (nodes at popular places, junctions and benchmark corridors; edges = fastest road paths) -> data/cand_graph.json"""
    p = json.loads((DATA / "base_params.json").read_text(encoding="utf-8"))
    M = MD.Model(p); G = M.G; R = G.nroad
    links = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
    la, lo = np.asarray(M.net["node_lat"]), np.asarray(M.net["node_lon"])
    km_ = lambda a, b, c, d: 111.2 * np.hypot(a - c, (b - d) * math.cos(math.radians(7.95)))
    # main-road nodes, their class and degree
    rank = defaultdict(int); nbr = defaultdict(set); dense = defaultdict(bool); snap_set = set()
    for i in range(R):
        c = MAIN.get(links[i]["cls"], 0)
        if links[i]["cls"] != "link":
            for x in (int(G.a[i]), int(G.b[i])):
                snap_set.add(x); dense[x] = dense[x] or bool(M.dense[i])
        if c:
            a, b = int(G.a[i]), int(G.b[i])
            for x, y in ((a, b), (b, a)):
                rank[x] = max(rank[x], c); nbr[x].add(y)
                dense[x] = dense[x] or bool(M.dense[i])
    main_nodes = np.array(sorted(rank)); snap_nodes = np.array(sorted(snap_set))
    cand = []                                            # (priority, node, label, trip-ends)
    with open(DATA / "raw/places.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            te = float(r["trip_ends_per_day"])
            if te >= HUB_MIN:
                q = (float(r["lat"]), float(r["lon"]))
                d = km_(la[snap_nodes], lo[snap_nodes], q[0], q[1]); k = int(d.argmin())
                if d[k] <= 0.4:
                    cand.append((1e9 + te, int(snap_nodes[k]), r["name"], te))
    lrt_f = DATA / "routes_lrt.json"                       # LRT stations (sim/lrt.py): always nodes, for bus - LRT transfers
    if lrt_f.exists():
        for nm, y, x in json.loads(lrt_f.read_text(encoding="utf-8"))["routes"][0]["stations"]:
            d = km_(la[snap_nodes], lo[snap_nodes], y, x); k = int(d.argmin())
            cand.append((1e12, int(snap_nodes[k]), "LRT " + nm, 0.0))
    for n in main_nodes:
        if len(nbr[n]) >= 3:
            cand.append((rank[n] * 1e3 + len(nbr[n]), int(n), "junction", 0.0))
    cand.sort(key=lambda x: -x[0])
    keep, labels, te_ = [], [], []
    for _, n, lab, te in cand:
        sp = DENSE_SPACING if dense[n] else SPACING
        if keep and not lab.startswith("LRT") and km_(la[keep], lo[keep], la[n], lo[n]).min() < sp:
            continue
        if n in keep:
            continue
        keep.append(n); labels.append(lab); te_.append(te)
    keep = np.array(keep); C = len(keep)
    print(C, "candidate nodes")
    # multi-source Dijkstra (free-flow, directed road graph) -> owner of each road node
    cost = G.t0.copy(); cost[R:] = 1e9
    owner = np.full(G.n, -1); dist = np.full(G.n, np.inf)
    hq = [(0.0, int(n), k) for k, n in enumerate(keep)]
    for _, n, k in hq:
        dist[n] = 0; owner[n] = k
    heapq.heapify(hq)
    while hq:
        d, u, k = heapq.heappop(hq)
        if d > dist[u]:
            continue
        for e in range(G.off[u], G.off[u + 1]):
            li = G.adj[e]
            if li >= R:
                continue
            v = int(G.b[li]); nd = d + cost[li]
            if nd < dist[v]:
                dist[v] = nd; owner[v] = k; heapq.heappush(hq, (nd, v, k))
    pairs = set()
    for i in range(R):
        a, b = owner[G.a[i]], owner[G.b[i]]
        if a >= 0 and b >= 0 and a != b:
            pairs.add((min(a, b), max(a, b)))
    # paths
    def tree(src):
        """shortest path tree from candidate node src on the road graph"""
        dd = np.empty(G.n); pr = np.empty(G.n, np.int64)
        assign._dijkstra(src, G.n, G.off, G.adj, G.b, cost, dd, pr)
        return dd, pr
    trees = {}
    def path(s, t):
        """road links of the shortest path between candidate nodes s and t (cached trees)"""
        if s not in trees:
            trees[s] = tree(int(keep[s]))
        dd, pr = trees[s]; out, v = [], int(keep[t])
        while v != keep[s] and pr[v] >= 0:
            out.append(int(pr[v])); v = int(G.a[pr[v]])
        return out[::-1] if v == keep[s] else None
    edges = []
    for a, b in sorted(pairs):
        pab, pba = path(a, b), path(b, a)
        if not pab or not pba:
            continue
        kab, kba = float(G.km[pab].sum()), float(G.km[pba].sum())
        crow = float(km_(la[keep[a]], lo[keep[a]], la[keep[b]], lo[keep[b]]))
        if kab > 4 * crow + 3 or kba > 4 * crow + 3:          # cells touching only through a long detour
            continue
        edges.append({"a": int(a), "b": int(b), "ab": pab, "ba": pba, "km_ab": round(kab, 3), "km_ba": round(kba, 3),
                      "min_ab": round(float(G.t0[pab].sum()), 2), "min_ba": round(float(G.t0[pba].sum()), 2)})
    # benchmark corridors
    keep = [int(x) for x in keep]; labels = list(labels); te_ = list(te_)
    node_of = {n: k for k, n in enumerate(keep)}
    E = {}                                                 # (a, b) -> [links, is_default]
    for e in edges:
        E[(e["a"], e["b"])] = [e["ab"], False]; E[(e["b"], e["a"])] = [e["ba"], False]
    deg_road = defaultdict(set)
    for i in range(R):
        if links[i]["cls"] != "link":
            deg_road[int(G.a[i])].add(int(G.b[i])); deg_road[int(G.b[i])].add(int(G.a[i]))
    def fastest(u, v):
        """road links of the fastest path from candidate node u to v"""
        dd = np.empty(G.n); pr = np.empty(G.n, np.int64)
        assign._dijkstra(int(keep[u]), G.n, G.off, G.adj, G.b, cost, dd, pr)
        out, x = [], int(keep[v])
        while x != keep[u] and pr[x] >= 0:
            out.append(int(pr[x])); x = int(G.a[pr[x]])
        return out[::-1] if x == keep[u] else None
    def add_node(n):
        """index of road node n as a candidate node, adding it as a corridor node if new"""
        if n not in node_of:
            node_of[n] = len(keep); keep.append(n); labels.append("corridor"); te_.append(0.0)
        return node_of[n]
    def resolve(u, v, sub, roadnodes):
        """join anchors u -> v by the links sub (road nodes roadnodes[0..len(sub)]); returns candidate sequence"""
        if u == v and not sub:
            return [u]
        if u != v:
            cur = E.get((u, v))
            if cur is None:
                E[(u, v)] = [sub, False]
                if (v, u) not in E:
                    back = fastest(v, u)
                    E[(v, u)] = [back if back else sub[::-1], True]
                return [u, v]
            if cur[0] == sub:
                return [u, v]
            if cur[1]:                                     # a default return path: the route's own links win
                cur[0] = sub; cur[1] = False
                return [u, v]
        if len(sub) < 2:
            mismatch.append((keep[u], keep[v])); return [u, v]
        m = len(sub) // 2; w = add_node(int(roadnodes[m]))
        if w in (u, v):
            mismatch.append((keep[u], keep[v])); return [u, v]
        return resolve(u, w, sub[:m], roadnodes[:m + 1])[:-1] + resolve(w, v, sub[m:], roadnodes[m:])
    mismatch = []; bench = {}
    for key in CORRIDOR_SETS:
        bench[key] = []
        for r in bus.load_set(key):
            seqs = []
            for path_ in r["dirs"][:2]:
                rn_ = [int(G.a[l]) for l in path_] + [int(G.b[path_[-1]])]
                anchors = [0]; run = 0.0
                for i in range(1, len(rn_)):
                    run += float(G.km[path_[i - 1]])
                    lim = DENSE_SPLIT_KM if dense[rn_[i]] else SPLIT_KM
                    if i == len(rn_) - 1 or rn_[i] in node_of or (run >= lim and len(deg_road[rn_[i]]) >= 3):
                        anchors.append(i); run = 0.0
                for i in anchors:
                    add_node(rn_[i])
                seq = [node_of[rn_[anchors[0]]]]
                for i, j in zip(anchors, anchors[1:]):
                    seq += resolve(node_of[rn_[i]], node_of[rn_[j]], path_[i:j], rn_[i:j + 1])[1:]
                seqs.append(seq)
            bench[key].append({"route": str(r["route"]), "name": r["name"], "headway": r["headway_min"], "loop": bool(r.get("loop")), "nodes": seqs[0],
                               "back": seqs[1] if len(seqs) > 1 else None})
    print(len(keep) - C, "corridor nodes added;", len(mismatch), "anchor pairs left on another road")
    C = len(keep); keep = np.array(keep)
    for n in keep:
        dense[int(n)] = bool(dense[int(n)])
    edges = []
    for (a_, b_), (pab, dflt) in sorted(E.items()):
        if a_ < b_ and (b_, a_) in E:
            pba = E[(b_, a_)][0]
            edges.append({"a": int(a_), "b": int(b_), "ab": pab, "ba": pba, "km_ab": round(float(G.km[pab].sum()), 3),
                          "km_ba": round(float(G.km[pba].sum()), 3), "min_ab": round(float(G.t0[pab].sum()), 2),
                          "min_ba": round(float(G.t0[pba].sum()), 2)})
    deg = np.bincount([e["a"] for e in edges] + [e["b"] for e in edges], minlength=C)
    print(len(edges), "edges; degree mean", round(float(deg.mean()), 2), "isolated", int((deg == 0).sum()))
    out = {"nodes": [{"id": k, "road_node": int(n), "lat": round(float(la[n]), 6), "lon": round(float(lo[n]), 6), "label": labels[k],
                      "trip_ends": te_[k], "dense": bool(dense[n])} for k, n in enumerate(keep)],
           "edges": edges, "benchmarks": bench,
           "params": {"hub_min": HUB_MIN, "spacing_km": SPACING, "dense_spacing_km": DENSE_SPACING, "corridor_sets": CORRIDOR_SETS,
                      "split_km": SPLIT_KM, "dense_split_km": DENSE_SPLIT_KM}}
    (DATA / "cand_graph.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
