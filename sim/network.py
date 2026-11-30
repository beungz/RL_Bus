"""Phuket road network for the traffic simulation: directed graph between intersections, with capacity and speed.

    py RL_Bus/sim/network.py          # -> RL_Bus/data/network.npz, network_links.json

Source: OSM highway = trunk, primary, secondary, tertiary, unclassified and their _link roads (Overpass, with node ids,
cached in RL_Bus/data/osm_roads_nodes.json). Residential streets are not modelled; zones connect to the nearest
intersections by connectors (local-street speed).

A node is kept where ways meet, where a way ends, or where the road class changes; the chain of OSM nodes between two
kept nodes becomes one link per direction (both directions unless oneway).

Link attributes (assumptions, flagged in ASSUME; calibrated later against counts):
  lanes per direction: OSM `lanes` / 2 for two-way roads (rounded up, at least 1), all lanes for oneway; when missing,
    the class default.
  capacity per lane (PCU/h): mid-block capacity reduced for junctions and side friction (Thai urban roads).
  free-flow speed: OSM maxspeed if given, else the class default. Dense-area slowdowns (frontage, parking, side
    friction) are applied later in model.py, from zone density.
"""
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests
import truststore

truststore.inject_into_ssl()
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
DATA.mkdir(exist_ok=True)
UA = {"User-Agent": "transit-demand-study/0.1 (personal research script)"}

ASSUME = {
    # class: (default lanes per direction, capacity per lane PCU/h, free-flow km/h)
    # free-flow speeds: below the legal limits (Ministerial Regulation on vehicle speed, B.E. 2564 (2021): cars 90 km/h on
    # highways outside towns, 80 km/h in municipal areas); a lower class stands for more frontage access and bends
    "trunk": (2, 1900, 80), "primary": (2, 1800, 70), "secondary": (1, 1300, 60), "tertiary": (1, 1000, 50),
    "unclassified": (1, 800, 40), "link": (1, 1300, 40),
    # dense-area speed and capacity factors are applied in model.py (zones with high trip-end density, fitted to the
    # floating-car speeds by speeds.py); kept at 1.0 here
    "urban_speed": 1.0,
    "urban_capacity": 1.0,
    "min_speed_kmh": 20,
}
# dense areas (centre lat, lon, radius km)
URBAN = [("Phuket Town", 7.8840, 98.3900, 3.0), ("Patong", 7.8960, 98.2990, 1.8), ("Kata-Karon", 7.8320, 98.2990, 1.5),
         ("Chalong", 7.8460, 98.3380, 1.2), ("Kathu", 7.9120, 98.3330, 1.0), ("Rawai", 7.7790, 98.3250, 1.0)]


def fetch():
    """OSM roads of Phuket from the Overpass API, cached as data/osm_roads_nodes.json"""
    f = DATA / "osm_roads_nodes.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    q = ('[out:json][timeout:300];area["ISO3166-2"="TH-83"]->.a;'
         'way(area.a)[highway~"^(motorway|trunk|primary|secondary|tertiary|unclassified)(_link)?$"];out body;>;out skel qt;')
    for k in range(8):
        try:
            r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q}, headers=UA, timeout=400)
            d = r.json(); break
        except Exception as e:
            print("retry", str(e)[:60], flush=True); time.sleep(30)
    f.write_text(json.dumps(d), encoding="utf-8")
    return d


def hav(a, b, c, d):
    """great-circle distance (km) between two points"""
    p = math.radians
    h = math.sin(p(c - a) / 2) ** 2 + math.cos(p(a)) * math.cos(p(c)) * math.sin(p(d - b) / 2) ** 2
    return 12742.0 * math.asin(math.sqrt(h))


def cls_of(hw):
    """road class of an OSM highway tag (links grouped as 'link')"""
    if hw.endswith("_link"):
        return "link"
    return {"motorway": "trunk"}.get(hw, hw)


def build():
    """directed road graph from the OSM roads: nodes at junctions, links with km, lanes, capacity and speed"""
    d = fetch()
    nodes = {e["id"]: (e["lat"], e["lon"]) for e in d["elements"] if e["type"] == "node"}
    ways = [e for e in d["elements"] if e["type"] == "way"]
    use = defaultdict(int)
    for w in ways:
        for i, n in enumerate(w["nodes"]):
            use[n] += 1 if 0 < i < len(w["nodes"]) - 1 else 2
    keep = {n for n, c in use.items() if c >= 2}
    links = []
    for w in ways:
        t = w["tags"]; c = cls_of(t["highway"])
        dl, cap, ff = ASSUME[c]
        ow = t.get("oneway") in ("yes", "1", "-1") or t.get("junction") == "roundabout"
        rev = t.get("oneway") == "-1"
        try:
            lanes_tot = int(str(t.get("lanes", "")).split(";")[0])
        except (ValueError, IndexError):
            lanes_tot = None
        lanes = (lanes_tot if ow else max(1, math.ceil(lanes_tot / 2))) if lanes_tot else dl
        try:
            vmax = float(str(t.get("maxspeed", "")).split()[0])
        except (ValueError, IndexError):
            vmax = None
        seq = w["nodes"]
        start = 0
        for i in range(1, len(seq)):
            if seq[i] in keep or i == len(seq) - 1:
                pts = [nodes[n] for n in seq[start:i + 1] if n in nodes]
                if len(pts) >= 2:
                    km = sum(hav(*pts[k], *pts[k + 1]) for k in range(len(pts) - 1))
                    a, b = seq[start], seq[i]
                    mid = pts[len(pts) // 2]
                    urb = next((u[0] for u in URBAN if hav(mid[0], mid[1], u[1], u[2]) <= u[3]), None)
                    v = (vmax or ff) * (ASSUME["urban_speed"] if urb else 1.0)
                    v = max(ASSUME["min_speed_kmh"], min(v, ff * 1.1))
                    capd = lanes * cap * (ASSUME["urban_capacity"] if urb else 1.0)
                    base = dict(cls=c, hw=t["highway"], name=t.get("name:en") or t.get("name", ""), ref=t.get("ref", ""),
                                km=round(km, 4), lanes=lanes, cap=round(capd), v0=round(v, 1), urban=urb or "", way=w["id"])
                    dirs = [(b, a)] if rev else ([(a, b)] if ow else [(a, b), (b, a)])
                    for (x, y) in dirs:
                        g = pts if (x, y) == (a, b) else pts[::-1]
                        links.append(dict(base, a=x, b=y, geom=[[round(p[0], 5), round(p[1], 5)] for p in g]))
                start = i
    # node index: keep the largest strongly connected component
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    ids = sorted({l["a"] for l in links} | {l["b"] for l in links})
    ix = {n: i for i, n in enumerate(ids)}
    A = sp.coo_matrix((np.ones(len(links)), ([ix[l["a"]] for l in links], [ix[l["b"]] for l in links])), shape=(len(ids), len(ids)))
    nc, lab = connected_components(A, directed=True, connection="strong")
    big = np.bincount(lab).argmax()
    ok = {ids[i] for i in range(len(ids)) if lab[i] == big}
    links = [l for l in links if l["a"] in ok and l["b"] in ok]
    ids = sorted(ok); ix = {n: i for i, n in enumerate(ids)}
    for l in links:
        l["ia"], l["ib"] = ix[l["a"]], ix[l["b"]]
    xy = np.array([nodes[n] for n in ids])
    np.savez_compressed(DATA / "network.npz", node_osm=np.array(ids), node_lat=xy[:, 0], node_lon=xy[:, 1],
                        a=np.array([l["ia"] for l in links]), b=np.array([l["ib"] for l in links]),
                        km=np.array([l["km"] for l in links]), cap=np.array([l["cap"] for l in links], float),
                        v0=np.array([l["v0"] for l in links]), lanes=np.array([l["lanes"] for l in links]))
    (DATA / "network_links.json").write_text(json.dumps([{k: l[k] for k in ("cls", "hw", "name", "ref", "km", "lanes", "cap", "v0", "urban", "way", "geom")}
                                                          for l in links], ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    print(f"{len(ids)} nodes, {len(links)} directed links, {sum(l['km'] for l in links) / 2:.0f} km of road (both directions / 2); "
          f"dropped {nc - 1} small pieces; classes {Counter(l['cls'] for l in links)}")


if __name__ == "__main__":
    build()
