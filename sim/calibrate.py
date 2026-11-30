"""Calibrate the base-year model to Phuket counts and report the checks -> data/base_params.json, data/calibration.json

    py RL_Bus/sim/calibrate.py [rounds] [--fresh] [--beta=0.12]
       --fresh: start from model.PARAMS instead of base_params.json; --beta: skip the grid, use this tourist beta

What is fitted, and to what (all Phuket data):
  0. residents' time scale on the OTP impedance cost (res_time_scale): each round,
     scale <- scale x (mean vehicle trip km / 10.54)^3, so the mean vehicle trip length equals OTP FY2566
     (4,449,635 vehicle-km / 422,277 trips a day, Table 6.3-116);
  1. tourist distance decay beta (the only distribution parameter without a Phuket survey value): grid search over
     BETA_GRID; for each value the class factors (step 2) are fitted, and the beta with the lowest weighted log error
     on the DOH class counts is kept.
  2. one factor per vehicle class (car incl. taxi, van, motorbike, bus, truck) = weighted geometric mean of
     observed / modelled daily vehicles over the DOH 2568 count points, iterated `rounds` times. This corrects the
     assumed occupancies, mode shares and trip rates of that class together.
Residents' distribution keeps the shape of the OTP FY2566 Phuket gravity function (X1, X2 by purpose); only the cost
scale (step 0) is fitted, because OTP does not state the unit of its cost.

Checks reported (not fitted):
  - mean motorised trip length of residents inside Phuket City Municipality vs Siridhara and Wongchavalitkul (2018), s. 4.4.2: 2.13 km
  - peak-hour speeds on the 3 OTP FY2566 floating-car routes (Table 6.3-121)
  - DRR 2569 counts and the 2017 peak-hour PCU counts of Siridhara and Wongchavalitkul (2018)
Fit statistics: GEH on hourly flows, R2 and RMSE% of daily totals, sum model / sum observed.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import model as MD  # noqa: E402

CLASSES = ("car", "van", "moto", "bus", "truck")
WEIGHT = {"by km post": 1.0, "km post along OSM route (RL_Bus)": 0.6, "road midpoint": 0.4}
BETA_GRID = (0.08, 0.12, 0.18, 0.25)
OTP_TRIP_KM = 4449635 / 422277
MAHIDOL_TOWN_KM = 2.13
# OTP FY2566 Table 6.3-121 floating-car speeds: (name, from lat/lon, to lat/lon, km, observed km/h)
SPEED_ROUTES = [("402 Heroines Monument - Bang Khu junction", (7.98099, 98.36392), (7.95575, 98.38011), 4.2, 45.0),
                ("4026 airport road", None, None, 4.1, 61.5),
                ("Chao Fa / Suan Luang, King Power - Phramahachanok Bridge", (7.87337, 98.36182), (7.86944, 98.39161), 3.3, 32.5)]


def model_classes(M, links):
    """modelled daily vehicles by class (car, van, motorbike, bus, truck) on a count point's links"""
    pk = M.p["peak"]; cf = M.class_flow
    g = lambda k: float(sum(cf[k][i] for i in links)) / pk
    ext = g("external")
    return {"car": g("car") + g("taxi") + 0.75 * ext, "van": g("van"), "moto": g("moto") + 0.15 * ext, "bus": g("transit"),
            "truck": g("truck") + 0.10 * ext}


def geh(m, c):
    """GEH statistic of a modelled value m against a count c"""
    return math.sqrt(2 * (m - c) ** 2 / max(m + c, 1e-9))


def evaluate(M, counts):
    """model against every located count: one row per count point with modelled and observed values"""
    rows = []
    for c in counts:
        if not c["links"]:
            continue
        mc = model_classes(M, c["links"])
        tot = sum(mc.values())
        pcu = float(sum(M.flow[i] for i in c["links"]))
        r = {"id": c["id"], "source": c["source"], "located": c["located"], "model_total": round(tot), "model_pcu_peak": round(pcu),
             "model": {k: round(v) for k, v in mc.items()}}
        if c["source"] == "Mahidol 2017":
            o = c.get("pcu_peak_2025", c["pcu_peak"])
            r["obs_pcu_peak"] = o; r["geh"] = round(geh(pcu, o), 1)
        else:
            r["obs_total"] = c["aadt"]; r["obs"] = c["classes"]
            r["geh"] = round(geh(tot * M.p["peak"], c["aadt"] * M.p["peak"]), 1)
        rows.append(r)
    return rows


def stats(rows, key_m, key_o, src):
    """fit statistics (n, R2, error, model / observed, GEH shares) of the rows from the given sources"""
    R = [r for r in rows if r["source"] in src and r.get(key_o)]
    m = np.array([r[key_m] for r in R], float); o = np.array([r[key_o] for r in R], float)
    if len(R) < 2:
        return {}
    r2 = 1 - ((m - o) ** 2).sum() / ((o - o.mean()) ** 2).sum()
    return {"n": len(R), "r2": round(float(r2), 2), "rmse_pct": round(float(np.sqrt(((m - o) ** 2).mean()) / o.mean() * 100), 1),
            "sum_model_over_obs": round(float(m.sum() / o.sum()), 2), "geh_under_5": round(float(np.mean([r["geh"] < 5 for r in R])), 2),
            "geh_under_10": round(float(np.mean([r["geh"] < 10 for r in R])), 2)}


def class_ratios(rows):
    """observed / modelled ratio per vehicle class at the DOH stations (weighted geometric mean), and the errors"""
    doh = [r for r in rows if r["source"] == "DOH" and r.get("obs")]
    out, err = {}, []
    for c in CLASSES:
        rr = [(math.log(r["obs"][c] / r["model"][c]), WEIGHT.get(r["located"], 0.5)) for r in doh if r["model"][c] > 50 and r["obs"][c] > 50]
        out[c] = math.exp(sum(a * w for a, w in rr) / sum(w for _, w in rr)) if rr else 1.0
    for r in doh:      # error of the total after the class factors: what is left for the distribution to explain
        w = WEIGHT.get(r["located"], 0.5)
        err.append((w, math.log(max(r["obs_total"], 1) / max(r["model_total"], 1))))
    lr = [e for _, e in err]; ws = [w for w, _ in err]
    mu = sum(w * e for w, e in err) / sum(ws)
    return out, math.sqrt(sum(w * (e - mu) ** 2 for w, e in zip(ws, lr)) / sum(ws))


def in_municipality(M):
    """zones inside the Phuket City Municipality boundary (point in polygon)"""
    ring = json.loads((DATA / "raw/phuket_city_municipality.json").read_text())["rings"][0]
    la, lo = M.Z["lat"], M.Z["lon"]
    inside = np.zeros(len(la), bool)
    for k in range(len(la)):
        c = False; j = len(ring) - 1
        for i in range(len(ring)):
            yi, xi = ring[i]; yj, xj = ring[j]
            if (yi > la[k]) != (yj > la[k]) and lo[k] < (xj - xi) * (la[k] - yi) / (yj - yi + 1e-15) + xi:
                c = not c
            j = i
        inside[k] = c
    return inside


def mean_trip_km(M):
    """vehicle-weighted mean road km of all vehicle trips (residents, tourists, hubs, trucks, external), as OTP's VKT / trips"""
    km = M.G.skim_km(M.time); km = np.where(km > 1e17, 0, km)
    veh = sum(M.veh.values()) + M.trucks_od + M.ext_od
    np.fill_diagonal(veh, 0)
    return float((veh * km).sum() / veh.sum())


def checks(M):
    """calibration checks: trip lengths, town trips and floating-car speeds against their observed values"""
    p = M.p; G = M.G
    km = G.skim_km(M.time); km = np.where(km > 1e17, 0, km)
    pcu = M.od_peak / p["peak"]
    veh = sum(M.veh.values()) + M.trucks_od + M.ext_od
    np.fill_diagonal(veh, 0)
    out = {"mean_vehicle_trip_km": round(float((veh * km).sum() / veh.sum()), 2), "OTP_FY2566_mean_trip_km": round(OTP_TRIP_KM, 2),
           "pcu_trips_per_day": round(float(pcu.sum())), "OTP_FY2566_pcu_trips_per_day": 422277,
           "vehicle_km_per_day": round(float((veh * km).sum())), "OTP_FY2566_vehicle_km_per_day": 4449635}
    ins = in_municipality(M)
    R = sum(M.veh[m] for m in ("car", "moto", "taxi"))
    sub = R[np.ix_(ins, ins)]; ksub = km[np.ix_(ins, ins)].copy()
    np.fill_diagonal(ksub, 0.35 * 1.3)
    out["town_internal_vehicle_trip_km"] = round(float((sub * ksub).sum() / sub.sum()), 2)
    out["town_internal_vehicle_trips_per_day"] = round(float(sub.sum()))
    out["Mahidol_town_trip_km"] = MAHIDOL_TOWN_KM; out["Mahidol_town_trips_per_day"] = 51000; out["zones_in_municipality"] = int(ins.sum())
    # floating-car speeds
    la, lo = M.net["node_lat"], M.net["node_lon"]
    near = lambda q: int(np.argmin((la - q[0]) ** 2 + (lo - q[1]) ** 2))
    links = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
    sp = []
    for name, a, b, dkm, obs in SPEED_ROUTES:
        if a is None:          # 4026: all links of route 4026 in the airport direction, from Route 402
            idx = [i for i, l in enumerate(links) if "4026" in l["ref"].split(";")]
            ends = sorted(idx, key=lambda i: -links[i]["geom"][0][0])
            path = [i for i in idx if links[i]["geom"][-1][0] > links[i]["geom"][0][0]]
        else:
            path = G.path(near(a), near(b), M.time)
        L = float(G.km[path].sum()); T = float(M.time[path].sum()); T0 = float(G.t0[path].sum())
        sp.append({"route": name, "OTP_km": dkm, "model_km": round(L, 2), "OTP_floating_car_kmh": obs,
                   "model_peak_kmh": round(L / T * 60, 1), "model_free_flow_kmh": round(L / T0 * 60, 1)})
    out["speeds"] = sp
    return out


def fit_classes(p, counts, rounds):
    """fit the vehicle-class factors to the DOH counts by repeated model runs (rounds), returning the parameters and history"""
    hist = []
    for k in range(rounds + 1):
        M = MD.Model(p).run(feedback=2, fw_iters=25, verbose=False)
        rows = evaluate(M, counts)
        ratio, err = class_ratios(rows)
        mkm = mean_trip_km(M)
        st = {"DOH": stats(rows, "model_total", "obs_total", ("DOH",)), "DRR": stats(rows, "model_total", "obs_total", ("DRR",)),
              "Mahidol_peak_pcu": stats(rows, "model_pcu_peak", "obs_pcu_peak", ("Mahidol 2017",))}
        hist.append({"round": k, "class_ratio_obs_over_model": {c: round(v, 2) for c, v in ratio.items()}, "log_error_sd": round(err, 3), "mean_vehicle_trip_km": round(mkm, 2),
                     "res_time_scale": round(p["res_time_scale"], 3),
                     "fit": st, "summary": M.summary()})
        print(f"   round {k}: ratios {hist[-1]['class_ratio_obs_over_model']} sd {err:.3f} trip km {mkm:.2f} scale {p['res_time_scale']:.2f} | DOH {st['DOH']}", flush=True)
        if k == rounds:
            return M, rows, hist, err
        for m_, c in (("car", "car"), ("taxi", "car"), ("van", "van"), ("moto", "moto"), ("transit", "bus")):
            p["veh_scale"][m_] *= ratio[c]
        p["truck_scale"] *= ratio["truck"]
        p["res_time_scale"] = float(np.clip(p["res_time_scale"] * (mkm / OTP_TRIP_KM) ** 3, 0.2, 20))


def main(rounds=3):
    """fit the residents' cost scale, tourist decay and class factors; write data/base_params.json and the base year"""
    counts = json.loads((DATA / "counts.json").read_text(encoding="utf-8"))
    base = json.loads(json.dumps(MD.PARAMS))
    if (DATA / "base_params.json").exists() and "--fresh" not in sys.argv:
        old = json.loads((DATA / "base_params.json").read_text(encoding="utf-8"))
        for k in ("beta", "veh_scale", "truck_scale", "res_time_scale", "walk_km", "town_speed", "town_cap"):
            if k in old:
                base[k] = old[k]
    base.setdefault("veh_scale", {k: 1.0 for k in ("car", "taxi", "van", "moto", "transit")}); base.setdefault("truck_scale", 1.0)
    grid = []
    betas = [float(a.split("=")[1]) for a in sys.argv if a.startswith("--beta=")] or BETA_GRID
    for b in betas:
        p = json.loads(json.dumps(base)); p["beta"] = {"tour_for": b, "tour_thai": b}
        print(f"tourist beta {b}", flush=True)
        M, rows, hist, err = fit_classes(p, counts, rounds)
        grid.append((err, b, p, M, rows, hist))
    err, b, p, M, rows, hist = min(grid, key=lambda g: g[0])
    print(f"best tourist beta {b} (log error sd {err:.3f})")
    ch = checks(M)
    print(json.dumps(ch, indent=1))
    M.save("base")
    (DATA / "base_params.json").write_text(json.dumps(p, indent=1), encoding="utf-8")
    (DATA / "calibration.json").write_text(json.dumps({"tourist_beta_grid": [{"beta": g[1], "log_error_sd": round(g[0], 4)} for g in grid],
                                                       "tourist_beta": b, "history": hist, "checks": ch, "points": rows},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 3)
