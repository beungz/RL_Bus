"""Observed counts for calibration, matched to network links -> RL_Bus/data/counts.json

    py RL_Bus/sim/counts.py

1. DOH 2568 AADT by vehicle class (data/raw/doh_aadt_2568_phuket.csv), located by the parent study
   (data/raw/count_points.json: km post or route midpoint). Classes: car = sedans + 4-wheel pickups; van = cars over 7 seats;
   bus = small + medium + large buses; truck = 6-wheel and heavier; moto = motorcycles and tricycles.
2. DRR 2569 rural roads: total vehicles only.
3. Siridhara and Wongchavalitkul (2018), ch. 4 (counted in 2017): peak-hour PCU at 10 mid-block points (07:00-19:00 surveys); located by road
   name near the named landmark (approximate points, below).
A point is matched to the nearest network link whose name/ref matches (within MATCH_KM), and the link in the opposite
direction is added (counts are two-way).
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
MATCH_KM = 0.8
# 2017 -> 2025 growth for the 2017 counts of Siridhara and Wongchavalitkul (2018), measured on the Phuket DOH stations counted in both 2560 and 2568
# (data/raw/doh_aadt_phuket_2560_2568.csv, from tools/doh_series.py), in PCU so motorcycles count as in those counts:
#   growth = sum_s (veh_s,2568 + 0.33 moto_s,2568) / sum_s (veh_s,2560 + 0.33 moto_s,2560)


def doh_growth(y0=2560, y1=2568, moto_pcu=0.33):
    """traffic growth y0 -> y1 (PCU, motorbikes at moto_pcu) over the Phuket DOH stations counted in both years"""
    d = {}
    with open(DATA / "raw/doh_aadt_phuket_2560_2568.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d.setdefault((r["route"], r["control"], r["km"]), {})[int(r["year_be"])] = int(r["vehicles"]) + moto_pcu * int(r["motorcycles"])
    both = [v for v in d.values() if y0 in v and y1 in v]
    return sum(v[y1] for v in both) / sum(v[y0] for v in both), len(both)


GROWTH_2017_2025, GROWTH_STATIONS = doh_growth()
# 2017 mid-block peak-hour counts of Siridhara and Wongchavalitkul (2018), ch. 4 (PCU/h, both directions); points placed from the landmark names (approximate)
MB = [("MB01", "Chao Fa East Rd, Ban Na Bon school", ["Chaofa", "Chao Fa", "4021"], 7.8590, 98.3690, 3338, "08-09"),
      ("MB02", "402 at Siam Niramit", ["402", "Thep Krasattri"], 7.9235, 98.3880, 4298, "peak"),
      ("MB03", "Sri Sutat Rd, Ko Sire monkey hill", ["Suthat", "Sri Sutat", "Si Suthat"], 7.8790, 98.4100, 1322, "peak"),
      ("MB08", "Sakdidet Rd, The Wide hotel", ["Sakdidej", "Sakdidet", "4023"], 7.8760, 98.3830, 1239, "peak"),
      ("MB10", "Bangkok Rd", ["Bangkok Road"], 7.8820, 98.3900, 1650, "peak"),
      ("MB11", "Ranong Rd", ["Ranong", "Rasada"], 7.8840, 98.3860, 1038, "peak"),
      ("MB12", "Mae Luan Rd, Wat Khunchi", ["Mae Luan", "Maeluan"], 7.8930, 98.3880, 1482, "peak"),
      ("MB13", "Thepkasattri Rd, Wat Sapam", ["Thep Krasattri", "402"], 7.9480, 98.3930, 3280, "peak"),
      ("MB14", "4020 (Phuket - Kathu), Phae Ma Nam restaurant", ["4020", "Wichit Songkhram"], 7.8950, 98.3560, 2174, "peak"),
      ("MB16", "4021 at Phuket Bird Park", ["4021", "Chaofa", "Chao Fa"], 7.8660, 98.3680, 3176, "peak")]


def num(x):
    """a number from a table cell (commas removed); 0 when empty or not a number"""
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return 0.0


def main():
    """collect the DOH, DRR and 2017 town counts, locate each on the road links -> data/counts.json"""
    links = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
    net = np.load(DATA / "network.npz"); A, B = net["a"], net["b"]
    mid = np.array([l["geom"][len(l["geom"]) // 2] for l in links])
    cos0 = math.cos(math.radians(7.95))
    pair = {}
    for i, (a, b) in enumerate(zip(A, B)):
        pair.setdefault((int(a), int(b)), i)

    G = [np.array(l["geom"]) for l in links]

    def seg_d(i, lat, lon):
        """distance (km) from a point to link i's geometry"""
        g = G[i]; P = np.stack([(g[:, 0] - lat) * 110.57, (g[:, 1] - lon) * 111.32 * cos0], 1)
        a_, b_ = P[:-1], P[1:]; ab = b_ - a_; L2 = (ab ** 2).sum(1).clip(1e-12)
        t = (-(a_ * ab).sum(1) / L2).clip(0, 1); q = a_ + t[:, None] * ab
        return float(np.sqrt((q ** 2).sum(1)).min())

    def bearing(i):
        """bearing of link i from its first to its last point (radians)"""
        g = G[i]; return math.atan2((g[-1, 0] - g[0, 0]) * 110.57, (g[-1, 1] - g[0, 1]) * 111.32 * cos0)

    def match(lat, lon, keys, lim=MATCH_KM):
        """the road links of a count point: the nearest links named by one of the keys, within lim km"""
        d0 = np.hypot((mid[:, 0] - lat) * 110.57, (mid[:, 1] - lon) * 111.32 * cos0)
        cand = [i for i in np.argsort(d0)[:400] if d0[i] <= lim + 2 and any(k and (k in links[i]["ref"].split(";") or k in links[i]["name"]) for k in keys)]
        if not cand:
            return None, None
        dd = {i: seg_d(i, lat, lon) for i in cand}
        i = min(cand, key=dd.get)
        if dd[i] > lim:
            return None, None
        # the other direction: the reverse link, or the nearest matching link of the other carriageway (bearing ~180 deg off)
        j = pair.get((int(B[i]), int(A[i])))
        if j is None:
            bi = bearing(i)
            opp = [k for k in cand if k != i and dd[k] <= dd[i] + 0.15 and math.cos(bearing(k) - bi) < -0.5]
            j = min(opp, key=dd.get) if opp else None
        return [int(i)] + ([int(j)] if j is not None else []), round(dd[i], 3)

    # DOH points the study could only place at the route midpoint: re-locate by km post along the OSM route, km 0 at the
    # anchor (the end nearest to it); anchors: town / Chalong / Kathu for routes that start there, else the end on Route 402
    ANCHOR = {"4020": (7.8840, 98.3890), "4021": (7.8800, 98.3850), "4022": (7.8870, 98.3730), "4028": (7.8445, 98.3395), "4029": (7.9120, 98.3330)}

    def along_route(ref, km):
        """the road position at a given km post along a numbered highway (for DOH stations)"""
        idx = [i for i, l in enumerate(links) if ref in l["ref"].split(";")]
        if not idx:
            return None
        import collections
        adj = collections.defaultdict(list)
        for i in idx:
            adj[int(A[i])].append((int(B[i]), links[i]["km"], i)); adj[int(B[i])].append((int(A[i]), links[i]["km"], i))
        ends = [n for n, e in adj.items() if len({m for m, _, _ in e}) == 1]
        if not ends:
            return None
        def nxy(n):
            """latitude and longitude of road node n"""
            return float(net["node_lat"][n]), float(net["node_lon"][n])
        if ref in ANCHOR:
            a0 = min(ends, key=lambda n: math.dist(nxy(n), ANCHOR[ref]))
        else:
            r402 = np.array([links[i]["geom"][0] for i, l in enumerate(links) if "402" in l["ref"].split(";")])
            a0 = min(ends, key=lambda n: np.hypot(*(r402 - np.array(nxy(n))).T).min())
        import heapq
        dist, prev = {a0: 0.0}, {}; h = [(0.0, a0)]
        while h:
            d, u = heapq.heappop(h)
            if d > dist[u]:
                continue
            for v, w, i in adj[u]:
                if d + w < dist.get(v, 1e9):
                    dist[v] = d + w; prev[v] = (u, i); heapq.heappush(h, (d + w, v))
        # the node pair whose span contains km, on the longest branch
        far = max(dist, key=dist.get)
        path = [far]
        while path[-1] != a0:
            path.append(prev[path[-1]][0])
        path = path[::-1]
        for u, v in zip(path, path[1:]):
            if dist[v] >= km:
                f = (km - dist[u]) / max(dist[v] - dist[u], 1e-6)
                (la1, lo1), (la2, lo2) = nxy(u), nxy(v)
                return la1 + f * (la2 - la1), lo1 + f * (lo2 - lo1)
        return nxy(path[-1])

    CP = json.loads((DATA / "raw/count_points.json").read_text(encoding="utf-8"))
    for cp in CP:
        if cp["source"] == "DOH" and cp["located"] == "route midpoint":
            q = along_route(cp["route"], float(cp["km"]))
            if q:
                cp["lat"], cp["lon"] = round(q[0], 6), round(q[1], 6); cp["located"] = "km post along OSM route (RL_Bus)"
    doh = list(csv.reader(open(DATA / "raw/doh_aadt_2568_phuket.csv", encoding="utf-8-sig")))
    hdr, rows = doh[0], [r for r in doh[1:] if len(r) > 19 and "ภูเก็ต" in r[19]]
    out = []
    for cp in CP:
        if cp["source"] == "DOH":
            r = next((r for r in rows if r[0].strip() == cp["route"] and r[2].strip() == cp["name"] and abs(num(r[3].replace("+", ".").split(".")[0]) - int(cp["km"])) <= 1), None)
            cls = None
            if r:
                v = [num(x) for x in r[4:18]]
                cls = {"car": v[0] + v[5], "van": v[1], "bus": v[2] + v[3] + v[4], "truck": sum(v[6:10]), "moto": v[13]}
            keys = [cp["route"]]
        else:
            cls = None; keys = [cp["route"], re.sub(r"\D", "", cp["route"])]
        li, dkm = match(cp["lat"], cp["lon"], keys, MATCH_KM if cp["located"] != "route midpoint" else 2.0)
        out.append({"id": f"{cp['source']} {cp['route']} km {cp.get('km')}", "source": cp["source"], "name": cp["name"], "lat": cp["lat"], "lon": cp["lon"],
                    "located": cp["located"], "aadt": cp["aadt"], "classes": cls, "links": li, "match_km": dkm, "unit": "veh/day"})
    for code, nm, keys, la, lo, pcu, hr in MB:
        li, dkm = match(la, lo, keys, 1.5)
        out.append({"id": code, "source": "Mahidol 2017", "name": nm, "lat": la, "lon": lo, "located": "approximate (landmark)",
                    "pcu_peak": pcu, "pcu_peak_2025": round(pcu * GROWTH_2017_2025), "growth": round(GROWTH_2017_2025, 3), "hour": hr, "links": li, "match_km": dkm, "unit": "PCU/h"})
    (DATA / "counts.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = [c for c in out if c["links"]]
    print(f"{len(ok)} of {len(out)} counts matched;", "unmatched:", [c["id"] for c in out if not c["links"]])


if __name__ == "__main__":
    main()
