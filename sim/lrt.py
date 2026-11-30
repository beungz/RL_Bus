"""Phuket LRT phase 1 (Airport - Chalong) traced onto the road network -> RL_Bus/data/routes_lrt.json

    py RL_Bus/sim/lrt.py

The line (data/raw/lrt_phuket_phase1.json) is traced station to station along the fastest free-flow road path
(its alignment follows Hwy 4031, 402, Thepsrisin Rd and 4021), one link path per direction. The links only place the
stations and measure the km: the LRT runs on its own right of way, at its own speed, and adds no PCU to the roads.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import assign  # noqa: E402
import model as MD  # noqa: E402

ANCHOR_M = 300


def main():
    """trace LRT phase 1 (Airport - Chalong) onto the road graph -> data/routes_lrt.json"""
    p = json.loads((DATA / "base_params.json").read_text(encoding="utf-8"))
    M = MD.Model(p); G = M.G; R = G.nroad
    links = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
    la, lo = np.asarray(M.net["node_lat"]), np.asarray(M.net["node_lon"])
    src = json.loads((DATA / "raw/lrt_phuket_phase1.json").read_text(encoding="utf-8"))
    ok = np.zeros(G.n, bool)
    for i in range(R):
        if links[i]["cls"] in ("primary", "secondary", "tertiary", "trunk", "link"):
            ok[int(G.a[i])] = ok[int(G.b[i])] = True
    idx = np.where(ok)[0]
    km_ = lambda a, b, c, d: 111.2 * np.hypot(a - c, (b - d) * math.cos(math.radians(7.95)))
    snap = []
    for nm, y, x in src["stations"]:
        d = km_(la[idx], lo[idx], y, x); snap.append((int(idx[d.argmin()]), float(d.min())))
    cost = G.t0.copy(); cost[R:] = 1e9
    def path(s, t):
        """road links of the shortest path between road nodes s and t"""
        dd = np.empty(G.n); pr = np.empty(G.n, np.int64)
        assign._dijkstra(s, G.n, G.off, G.adj, G.b, cost, dd, pr)
        out, v = [], t
        while v != s and pr[v] >= 0:
            out.append(int(pr[v])); v = int(G.a[pr[v]])
        return out[::-1]
    # alignment: fastest road path through the stations that lie on a main road (snap <= ANCHOR_M) and the
    # Bang Khu junction (OTP floating-car point on Hwy 402); every station is then placed at its nearest point of it
    anchors = [n for k, (n, d) in enumerate(snap) if d <= ANCHOR_M / 1000 or k in (0, len(snap) - 1)]
    bk = int(idx[km_(la[idx], lo[idx], 7.95575, 98.38011).argmin()])
    anchors.insert(3, bk)                                  # after S01-S03, before Phuket Town
    def thread(seq):
        """road links and nodes of a path through the road nodes seq in order"""
        L = [l for a, b in zip(seq, seq[1:]) for l in path(a, b)]
        vn = [int(G.a[L[0]])] + [int(G.b[l]) for l in L]
        return L, vn
    fwd, vn = thread(anchors)
    bwd, _ = thread(anchors[::-1])
    st = []
    for (nm, y, x) in src["stations"]:
        d = km_(la[vn], lo[vn], y, x); k = int(d.argmin()); st.append([nm, float(la[vn[k]]), float(lo[vn[k]])])
        print(f"{nm:35s} moved {d.min() * 1000:4.0f} m onto the alignment")
    km = float(G.km[fwd].sum()), float(G.km[bwd].sum())
    print(f"traced {km[0]:.1f} km / {km[1]:.1f} km (MRTA 41.7 km)")
    out = {"set": "lrt", "title": src["name"], "source": src["source"], "note": src["note"],
           "routes": [{"route": "LRT", "name": src["name"], "mode": "lrt", "loop": False, "headway_min": src["headway_min"],
                       "speed_kmh": src["speed_kmh"], "cap": src["cap"], "fare_baht": 15,
                       "stations": st,
                       "dirs": [fwd, bwd], "km_dirs": [round(k, 2) for k in km]}]}
    (DATA / "routes_lrt.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
