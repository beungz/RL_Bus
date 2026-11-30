"""Interactive map of the base-year traffic and the final RL bus network -> RL_Bus/map/phuket_map.html

    python RL_Bus/sim/make_map.py

Layers: road links coloured by peak-hour V/C, flow, speed or delay; count points (model vs observed); the OTP
floating-car speed routes; zones (trip-ends, population, dense areas); transport hubs; the final RL network (README section 10.6). One self-contained
HTML file: data inline, Leaflet from cdnjs, its stylesheet inlined from map/assets/; no map tiles (land from the OSM
coastline).
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
sys.path.insert(0, str(HERE))
import calibrate as CB  # noqa: E402
import model as MD  # noqa: E402


def simplify(pts, tol=0.00008):
    """Douglas-Peucker simplification of a polyline of (lat, lon) points with tolerance tol (degrees)"""
    if len(pts) < 3:
        return pts
    a, b = np.array(pts[0]), np.array(pts[-1]); P = np.array(pts)
    ab = b - a; L = float(np.hypot(*ab))
    d = np.abs(np.cross(ab, P - a)) / L if L > 0 else np.hypot(*(P - a).T)
    i = int(d.argmax())
    if d[i] > tol:
        return simplify(pts[: i + 1], tol)[:-1] + simplify(pts[i:], tol)
    return [pts[0], pts[-1]]


RL_COLORS = ["#d7263d", "#1b998b", "#f46036", "#2e86ab", "#8e44ad", "#c0a000", "#e84393", "#2d6a4f", "#6c5ce7", "#a0522d"]
UNNAMED = ("", "corridor", "junction")


def final_designs():
    """the final RL network (README section 10.6): the second-version 300-bus network after the clean-up,
    each route with its own return trip where the clean-up gave it one (data/review_backs/), and their full-model
    scores (data/review_full_check.json)"""
    cg = json.loads((DATA / "cand_graph.json").read_text(encoding="utf-8"))
    links = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
    nodes = cg["nodes"]; edge = {}
    for e in cg["edges"]:
        edge[(e["a"], e["b"])] = e["ab"]; edge[(e["b"], e["a"])] = e["ba"]
    X = json.loads((DATA / "review_fixed.json").read_text(encoding="utf-8"))
    J = json.loads((DATA / "review_full_check.json").read_text(encoding="utf-8"))

    def line(ns, paths=None):
        """a route direction as a simplified (lat, lon) polyline; paths: per leg, its own road links"""
        L = [l for k, (a, b) in enumerate(zip(ns, ns[1:])) for l in ((paths[k] if paths and paths[k] else None) or edge[(a, b)])]
        ll = [q for l in L for q in links[l]["geom"]]
        return [[round(q[0], 5), round(q[1], 5)] for q in simplify([tuple(q) for q in ll])]

    def name(ns):
        """route name: the named places at its two ends (one name for a one-way loop)"""
        lab = lambda n: nodes[n]["label"]
        first = next((lab(n) for n in ns if lab(n) not in UNNAMED), "?")
        last = next((lab(n) for n in reversed(ns) if lab(n) not in UNNAMED), "?")
        return first if (len(ns) >= 3 and ns[0] == ns[-1]) else (first if first == last else f"{first} – {last}")
    out = []
    for b in ("300",):
        res = J[f"{b} buses, all fixed + return trips"]; ev = {x["route"]: x for x in res["routes"]}
        routes = []
        for k, r in enumerate(X[b]["network"]):
            ns = r["nodes"]; loop = len(ns) >= 3 and ns[0] == ns[-1]
            f = DATA / f"review_backs/b{b}_R{k + 1}.json"
            d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
            back = (d["back"], d["back_paths"]) if d else (ns[::-1], None)
            x = ev.get(f"R{k + 1}", {})
            routes.append({"id": f"R{k + 1}", "n": name(ns), "col": RL_COLORS[k % len(RL_COLORS)], "hw": r["headway"], "loop": loop,
                           "km": x.get("km_round_trip"), "via": [nodes[n]["label"] for n in dict.fromkeys(ns) if nodes[n]["label"] not in UNNAMED],
                           "ev": {k2: x.get(k2) for k2 in ("boardings_day", "fleet", "peak_load_pax_h", "peak_capacity_pax_h")},
                           "c": [line(ns)] if loop else [line(ns), line(*back)]})
        out.append({"title": f"Final {b}-bus network ({res['fleet']} buses, {res['full_saved']:.1f} PCU-h)", "budget": int(b),
                    "saved": res["full_saved"], "trips": round(res["full_pcu_trips_removed_peak"]), "pcukm": res["full_pcu_km_removed_peak"],
                    "fleet": res["fleet"], "riders": res["riders_day"], "routes": routes})
    return out


def main():
    """build the map's data from the base year, the counts and the final RL network, and write the HTML"""
    p = json.loads((DATA / "base_params.json").read_text(encoding="utf-8"))
    M = MD.Model(p); G = M.G; R = G.nroad
    flow = np.load(DATA / "base_flow.npy")[:R]; time = np.load(DATA / "base_time.npy")
    links = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
    cap, t0, km = G.cap[:R], G.t0[:R], G.km[:R]
    # ---- road segments: both directions of a stretch together
    grp = defaultdict(list)
    for i, l in enumerate(links):
        a, b = int(G.a[i]), int(G.b[i])
        grp[(min(a, b), max(a, b), l["way"])].append(i)
    segs = []
    for (_, _, _), ix in grp.items():
        l = links[ix[0]]
        vc = [float(flow[i] / cap[i]) for i in ix]
        spd = [float(km[i] / time[i] * 60) for i in ix]
        ff = [float(km[i] / t0[i] * 60) for i in ix]
        dly = sum(float(flow[i] * (time[i] - t0[i]) / 60 + flow[i] * G.tsig[i] / 60) for i in ix)
        segs.append({"c": [[round(x, 5), round(y, 5)] for x, y in simplify([tuple(q) for q in l["geom"]])],
                     "n": l["name"], "r": l["ref"], "k": l["cls"], "ln": l["lanes"], "km": round(float(km[ix[0]]), 3),
                     "cap": [round(float(cap[i])) for i in ix], "f": [round(float(flow[i])) for i in ix],
                     "vc": round(max(vc), 3), "sp": round(min(spd), 1), "ff": round(max(ff), 1),
                     "sr": round(min(s / f for s, f in zip(spd, ff)), 3), "d": round(dly, 2),
                     "dn": bool(M.dense[ix[0]]), "two": len(ix) > 1})
    segs.sort(key=lambda s: s["vc"])
    # ---- count points
    counts = {c["id"]: c for c in json.loads((DATA / "counts.json").read_text(encoding="utf-8"))}
    od = json.loads((DATA / "odme.json").read_text(encoding="utf-8"))
    pts = []
    for r in od["points"]:
        c = counts[r["id"]]
        if r["source"] == "Mahidol 2017":
            m, o, unit = r["model_pcu_peak"], r["obs_pcu_peak"], f"PCU in the peak hour (2017 count x {c.get('growth', 1):.2f}, DOH-measured growth)"
        else:
            m, o, unit = r["model_total"], r["obs_total"], "vehicles a day"
        src = "2017 town count (Siridhara and Wongchavalitkul 2018)" if r["source"] == "Mahidol 2017" else r["source"]
        pts.append({"id": r["id"], "src": src, "nm": c.get("name", ""), "ll": [c["lat"], c["lon"]], "m": m, "o": o,
                    "u": unit, "geh": r["geh"], "loc": c["located"]})
    # ---- floating-car routes
    la, lo = M.net["node_lat"], M.net["node_lon"]
    near = lambda q: int(np.argmin((la - q[0]) ** 2 + (lo - q[1]) ** 2))
    chk = od.get("checks", {}).get("speeds", [])
    routes = []
    for k, (name, a, b, dkm, obs) in enumerate(CB.SPEED_ROUTES):
        if a is None:
            path = [i for i, l in enumerate(links) if "4026" in l["ref"].split(";") and l["geom"][-1][0] > l["geom"][0][0]]
        else:
            path = G.path(near(a), near(b), time)
        coords = [[[round(x, 5), round(y, 5)] for x, y in links[i]["geom"]] for i in path if i < R]
        s = chk[k] if k < len(chk) else {}
        routes.append({"n": name, "c": coords, "obs": obs, "m": s.get("model_peak_kmh"), "ff": s.get("model_free_flow_kmh")})
    # ---- zones
    import h3
    Z = json.loads((DATA / "zones.json").read_text(encoding="utf-8"))
    zones = []
    for z in Z:
        dens = z["activity"] / 0.737
        zones.append({"b": [[round(x, 5), round(y, 5)] for x, y in h3.cell_to_boundary(z["h3"])], "te": z["activity"],
                      "pop": round(z["population"]), "st": z["tourist_stay"], "dn": dens >= p["dense_te_km2"]})
    # ---- hubs and big places
    hubs = []
    with open(DATA / "raw/places.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            te = float(r["trip_ends_per_day"])
            if (r["group"] == "transport" and te >= 1000) or te >= 8000:
                hubs.append({"n": r["name"], "ll": [float(r["lat"]), float(r["lon"])], "k": r["kind"], "te": round(te)})
    land = json.loads((DATA / "raw/land.json").read_text(encoding="utf-8"))["rings"]
    summ = json.loads((DATA / "base_summary.json").read_text(encoding="utf-8"))["summary"]
    ren = lambda k: k.replace("Mahidol_peak_pcu_2025", "2017_town_counts_peak_pcu").replace("Mahidol_town", "2017_town_counts")
    fit = {ren(k): v for k, v in od["history"][-1]["fit"].items()}          # 2017 town counts: Siridhara and Wongchavalitkul (2018)
    payload = {"rl": final_designs(), "segs": segs, "pts": pts, "routes": routes, "zones": zones, "hubs": hubs, "land": land, "summary": summ,
               "fit": fit, "checks": {ren(k): v for k, v in od.get("checks", {}).items()}, "params": {k: p[k] for k in ("peak", "res_time_scale", "town_speed", "town_cap", "dense_te_km2")}}
    tpl = (ROOT / "map/template.html").read_text(encoding="utf-8")
    css = (ROOT / "map/assets/leaflet-1.9.4.css").read_text(encoding="utf-8")
    html = tpl.replace("/*LEAFLET_CSS*/", css).replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    out = ROOT / "map/phuket_map.html"
    out.write_text(html, encoding="utf-8")
    print(f"{out}  {len(html) / 1e6:.2f} MB; {len(segs)} road segments, {len(pts)} count points, {len(zones)} zones")


if __name__ == "__main__":
    main()
