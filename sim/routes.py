"""Bus route sets (the phase 2 benchmarks) placed on our road network -> RL_Bus/data/routes_<set>.json

    py RL_Bus/sim/routes.py [otp|mahidol|existing ...] [--diag]      (no argument: all three)

Sets (waypoint files in data/raw/):
  otp       otp_2567_route_waypoints.json       OTP FY2566 Phuket plan: 10 proposed EV bus routes (Appendix D)   benchmark 1
  mahidol   mahidol_2018_route_waypoints.json   Siridhara and Wongchavalitkul (2018), RDG60T0016: 4 town routes   benchmark 2
  existing  existing_2567_route_waypoints.json  DLT routes in service (OTP Phuket volume Table 4.1-1): pothong
                                                (category 1) and songthaew / bus (category 4)                    benchmark 3

A waypoint [name, lat, lon, road] lies on that road (OSM name contains `road`, or OSM ref equals it); without a road,
on any road. For each waypoint the candidate nodes are the road's nodes within 250 m of the nearest one plus any road
node within 300 m (the other carriageway of a divided road is often untagged); the one with the least free-flow cost
from the previous waypoint plus on to the next is used, so routes do not U-turn on divided roads. Consecutive
waypoints are joined by the fastest free-flow path (zone connectors excluded).
Directions: an out-and-back route runs the waypoints forward and then reversed; a loop runs forward and back to its
first waypoint; a loop with both_directions also runs the reverse loop. Each direction is its own link path.
Lengths are compared with the source's round-trip km (ref_km).
Existing routes: where tools/phuketbus_extract.py has the line (data/raw/phuketbus_stops.json, _shapes.json, from the
phuketbus.cloud live map), each direction is traced through points on the line's shape every SHAPE_STEP_KM, with
roads off the shape (SHAPE_KM) costing SHAPE_PEN x their time, or, without a shape, through its stops in order, and the line's real stops are kept with the route (stop_lists: bus.py uses them
instead of its stop rule). Routes the site lacks (1817 Koh Siray, 8360 Ao Chalong) keep their waypoint trace.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import assign  # noqa: E402
import model as MD  # noqa: E402

SETS = {"otp": "otp_2567_route_waypoints.json", "mahidol": "mahidol_2018_route_waypoints.json",
        "existing": "existing_2567_route_waypoints.json"}


class Tracer:
    """traces routes given as waypoints onto the road graph"""
    def __init__(self):
        """road graph, positions and link costs for tracing"""
        p = json.loads((DATA / "base_params.json").read_text(encoding="utf-8"))
        M = MD.Model(p); self.G = G = M.G; self.R = R = G.nroad
        self.la, self.lo = np.asarray(M.net["node_lat"]), np.asarray(M.net["node_lon"])
        self.road_nodes = np.unique(np.concatenate([G.a[:R], G.b[:R]]))
        self.links = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
        self.cost = G.t0.copy(); self.cost[R:] = 1e6
        self._road = {}

    def road(self, name):
        """road nodes on roads whose name or number matches name (cached)"""
        if name not in self._road:
            rl = name.lower(); L = self.links
            ix = [i for i in range(self.R) if rl in (L[i]["name"] or "").lower() or name in (L[i]["ref"] or "").split(";")]
            if not ix:
                print("   no road", name)
            self._road[name] = np.unique(np.concatenate([self.G.a[ix], self.G.b[ix]])) if ix else self.road_nodes
        return self._road[name]

    def cands(self, w):
        """candidate road nodes for a waypoint (on its named road where given)"""
        la, lo, rn = self.la, self.lo, self.road_nodes
        nd = self.road(w[3]) if len(w) > 3 and w[3] else rn
        d = 111.2 * np.hypot(la[nd] - w[1], (lo[nd] - w[2]) * np.cos(np.radians(w[1])))
        c = nd[d <= d.min() + 0.25]
        if len(w) > 3 and w[3]:
            a0 = nd[np.argmin(d)]
            d2 = 111.2 * np.hypot(la[rn] - la[a0], (lo[rn] - lo[a0]) * np.cos(np.radians(w[1])))
            c = np.unique(np.concatenate([c, rn[d2 <= 0.30]]))
        return c

    def tree(self, src):
        """shortest path tree from road node src"""
        G = self.G
        dist = np.empty(G.n); pred = np.empty(G.n, np.int64)
        assign._dijkstra(src, G.n, G.off, G.adj, G.b, self.cost, dist, pred)
        return dist, pred

    def polyline_km(self, pts):
        """length (km) of a polyline of (lat, lon) points"""
        a = np.asarray(pts)
        return float((111.2 * np.hypot(a[1:, 0] - a[:-1, 0], (a[1:, 1] - a[:-1, 1]) * np.cos(np.radians(a[1:, 0])))).sum())

    def trace_corridor(self, via, shape, diag=False):
        """stops in order, joined by the fastest path that keeps to the line's shape: road links whose two ends are not
        both within SHAPE_KM of the shape cost SHAPE_PEN x their free-flow time (no shape: plain trace)"""
        if not shape:
            return self.trace(via, diag)
        sp = np.asarray(shape); seg = []
        for a, b in zip(sp, sp[1:]):                       # shape densified to ~20 m
            n = max(1, int(111.2 * np.hypot(*(a - b)) / 0.02))
            seg.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
        sp = np.vstack(seg + [sp[-1:]])
        G, R = self.G, self.R
        def near(nodes):
            """distance (km) from each node to the traced shape"""
            d = np.full(len(nodes), np.inf)
            for k in range(0, len(sp), 400):
                q = sp[k:k + 400]
                dd = 111.2 * np.hypot(self.la[nodes][:, None] - q[None, :, 0], (self.lo[nodes][:, None] - q[None, :, 1]) * 0.9904)
                d = np.minimum(d, dd.min(1))
            return d <= SHAPE_KM
        ok = np.zeros(G.n, bool); ok[:len(self.la)] = near(np.arange(len(self.la)))
        old = self.cost
        self.cost = old.copy(); bad = ~(ok[G.a[:R]] & ok[G.b[:R]]); self.cost[:R][bad] *= SHAPE_PEN
        try:
            return self.trace(via, diag)
        finally:
            self.cost = old

    def trace(self, via, diag=False):
        """link path through the waypoints"""
        G, la, lo = self.G, self.la, self.lo
        cur = int(self.cands(via[0])[0]); path = []
        if len(via) > 1:                                   # first waypoint: the candidate best placed for the second
            c0 = self.cands(via[0]); c1 = self.cands(via[1])
            cur = int(c0[np.argmin([self.tree(int(x))[0][c1].min() for x in c0])])
        for k, w in enumerate(via[1:], 1):
            dist, pred = self.tree(cur)
            c = self.cands(w); score = dist[c].copy()
            if k + 1 < len(via) and len(c) > 1:
                c2 = self.cands(via[k + 1])
                score += np.array([self.tree(int(x))[0][c2].min() for x in c])
            nxt = int(c[np.argmin(score)])
            if nxt == cur:
                continue
            seg, v = [], nxt
            while v != cur and pred[v] >= 0:
                seg.append(int(pred[v])); v = int(G.a[pred[v]])
            seg = seg[::-1]; path += seg
            crow = 111.2 * np.hypot(la[cur] - la[nxt], (lo[cur] - lo[nxt]) * np.cos(np.radians(la[cur])))
            skm = float(G.km[seg].sum())
            if diag and skm > max(1.6 * crow, crow + 1.0):
                print(f"     detour {via[k - 1][0]} -> {w[0]}: {skm:.1f} km vs {crow:.1f} crow-fly")
            cur = nxt
        return path


SHAPE_KM, SHAPE_PEN = 0.06, 20.0    # roads farther than SHAPE_KM from a line's shape cost SHAPE_PEN x their time
SHAPE_STEP_KM = 1.0                 # waypoints along a line's shape


def phuketbus():
    """stops and shapes of today's routes from phuketbus.cloud, when the local files exist"""
    f1, f2 = DATA / "raw/phuketbus_stops.json", DATA / "raw/phuketbus_shapes.json"
    if not (f1.exists() and f2.exists()):
        return None
    st = json.loads(f1.read_text(encoding="utf-8")); sh = json.loads(f2.read_text(encoding="utf-8"))["shapes"]
    S = {s["id"]: s for s in st["stops"]}
    out = {}
    for rid, r in st["routes"].items():
        if not r["modelled"]:
            continue
        dirs = []
        for d in ("out", "in"):
            seq = r[d]
            if not seq or len(seq) < 4:
                continue
            stops = [[S[i]["name_en"] or S[i]["name_th"], S[i]["lat"], S[i]["lon"]] for i in seq]
            shape = sh.get(rid, {}).get(d)
            if shape:                                       # waypoints on the shape every SHAPE_STEP_KM (the stops are
                pts = [shape[0]]; acc = 0.0                 # placed on the traced path afterwards, bus.listed_stops)
                for p0, p1 in zip(shape, shape[1:]):
                    acc += 111.2 * np.hypot(p0[0] - p1[0], (p0[1] - p1[1]) * np.cos(np.radians(p0[0])))
                    if acc >= SHAPE_STEP_KM:
                        pts.append(p1); acc = 0.0
                if pts[-1] != shape[-1]:
                    pts.append(shape[-1])
                via = [["shape", y, x] for y, x in pts]
            else:
                via = [[nm, y, x] for nm, y, x in stops]
            dirs.append({"via": via, "via_stops": [[nm, y, x] for nm, y, x in stops], "stops": stops, "shape": shape})
        if dirs:
            out[rid] = dirs
    return out


def build(T, name, diag=False):
    """trace one route set onto the roads -> data/routes_<name>.json"""
    W = json.loads((DATA / "raw" / SETS[name]).read_text(encoding="utf-8"))
    G, links = T.G, T.links
    out = []
    print(f"== {name}: {W['title']}")
    PB = phuketbus() if name == "existing" else None
    for r in W["routes"]:
        via = list(r["via"])
        pb = PB.get(str(r["route"])) if PB else None
        if pb:
            dirs = [d["via"] + ([d["via"][0]] if r["loop"] and d["via"][0][1:3] != d["via"][-1][1:3] else []) for d in pb]
        elif r["loop"]:
            fwd = via + ([via[0]] if via[0][1:3] != via[-1][1:3] else [])
            dirs = [fwd] + ([fwd[::-1]] if r.get("both_directions") else [])
        else:
            dirs = [via, via[::-1]]
        if pb:                      # with a shape: through shape points or through the stops, whichever is nearer its length
            paths = []
            for v, d in zip(dirs, pb):
                cand = [T.trace_corridor(v, d["shape"], diag)]
                if d["shape"]:
                    vs = d["via_stops"] + ([d["via_stops"][0]] if r["loop"] else [])
                    cand.append(T.trace_corridor(vs, d["shape"], diag))
                    sk = T.polyline_km(d["shape"])
                    cand.sort(key=lambda pth: abs(float(G.km[pth].sum()) - sk))
                paths.append(cand[0])
        else:
            paths = [T.trace(d, diag) for d in dirs]
        km = [float(G.km[pth].sum()) for pth in paths]
        rt = sum(km); ref = r.get("ref_km")
        rec = {k: r[k] for k in r if k not in ("via",)}
        if pb:
            rec["stop_lists"] = [d["stops"] for d in pb]
            rec["geometry_source"] = "phuketbus.cloud " + ("shape" if all(d["shape"] for d in pb) else "stops")
            rec["shape_km"] = [round(T.polyline_km(d["shape"]), 2) if d["shape"] else None for d in pb]
        rec.update({"via": [w[0] for w in r["via"]], "dirs": paths, "km_dirs": [round(x, 2) for x in km], "km_round_trip": round(rt, 1),
                    "coords": [[[round(x, 5), round(y, 5)] for x, y in links[i]["geom"]] for i in paths[0]] +
                              ([[[round(x, 5), round(y, 5)] for x, y in links[i]["geom"]] for i in paths[1]] if len(paths) > 1 else [])})
        out.append(rec)
        shp = f"  shape {sum(rec['shape_km']):5.1f}" if pb and all(rec["shape_km"]) else ""
        print(f"  {str(r['route']):>6s} {r['name'][:48]:48s} traced {rt:6.1f} km" + (f"  ref {ref:6.1f}  ratio {rt / ref:.2f}" if ref else "") + shp
              + (f"  [{rec['geometry_source']}, {sum(len(x) for x in rec['stop_lists'])} stops]" if pb else "  [waypoints]"))
    meta = {k: W[k] for k in W if k != "routes"}
    (DATA / f"routes_{name}.json").write_text(json.dumps({**meta, "routes": out}, ensure_ascii=False), encoding="utf-8")


def main():
    """trace the route sets named on the command line (all by default)"""
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(SETS)
    T = Tracer()
    for n in names:
        build(T, n, "--diag" in sys.argv)


if __name__ == "__main__":
    main()
