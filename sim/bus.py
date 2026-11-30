"""Bus network evaluator (phase 2, the RL environment) and the three benchmarks -> RL_Bus/data/bus_<scenario>.json

    py RL_Bus/sim/bus.py                 (all benchmarks)
    py RL_Bus/sim/bus.py otp mahidol     (some)

Scenarios (route sets from sim/routes.py):
  existing   benchmark 3: the 19 DLT routes in service (pothong + songthaew / buses). The reference: the mode-choice
             constants are calibrated so that this network carries the base-year transit trips.
  otp        benchmark 1: OTP's 10 proposed EV bus routes, replacing the existing services.
  mahidol    the 4 town routes proposed by Siridhara and Wongchavalitkul (2018, s. 5.2), replacing the 3 Phuket Town pothong routes (1-1, 1-2, 1-3); the
             Patong pothong loops and the provincial songthaew and bus routes (category 4) stay.

Steps for a network of routes (each route: one link path per direction, peak headway, fare):
 1. Stops: a stop at every popular place (>= POP_MIN trip-ends a day, raw/places.csv) within 250 m of
    the route, at its nearest point on the route, plus both ends; stops closer than 200 m merged into the busier;
    gaps longer than 400 m (dense areas) or 600 m (elsewhere) filled with evenly spaced stops.
 2. Bus run time: congested base-year link time x 1.1 (at least the time at 50 km/h) + 25 s dwell per stop.
 3. Transit network: zone -> stop (walk, crow-fly x 1.3 at 4.5 km/h, at most 800 m, weight 2), board (wait = half
    the headway, weight 1.75, + transfer penalty), ride, alight, stop -> zone (walk), transfer walk between stops of
    different routes within 250 m. Generalised time GT(o, d) by Dijkstra (scipy), minus one transfer penalty.
 4. Mode choice (Siridhara and Wongchavalitkul 2018, Table 5-1; binary logit bus vs own vehicle, among the
    motorised trips that the base model does not walk):
        U_bus  = ASC_g + b_time,g x GT + b_fare,g x fare
        U_priv,m = b_time,g x t_road(o, d) + b_fare,g x cost_m(km_road(o, d))
    group g: residents (b_time -0.0254, b_fare -0.2394), Thai tourists (-0.01867, -0.0379), foreign tourists and hub
    trips (-0.0689, -0.0362). One binary logit per own mode m of the segment (bus vs that mode), with the perceived
    cost per traveller of that mode (COSTS below): residents' own car and motorbike = fuel only; tourists' rental car
    and motorbike = rental (with basic insurance) + fuel; taxi / ride-hailing = market fare; van = shared-van fare. The
    segment's bus probability is the share-weighted mean over its own modes, and the riders of each mode come from
    that mode (taxi users, who pay most, switch most).
    ASC_g is calibrated on the existing network so that it carries the fixed-route share of every segment: residents
    their survey share; tourists and hub travellers a factor f of their "public transport" share, with f set so that
    the existing network carries the observed-scale ridership (DLT fleet x 45.75 passengers per vehicle a day,
    fixed_route_shares); the rest of that share is hired songthaew / tuk-tuk, kept on the road as vehicles.
 5. Traffic: transit trips gained (P_m,scenario - P_m,existing) x share_m x trips leave each own mode m; vehicles via
    occupancy, deadhead and class factor, PCU (DOH table), x peak share. The model's implicit transit vehicles are
    replaced by the route buses as fixed link load (60 / headway buses per hour per direction x route PCU: EV bus and
    the large Smart Bus / airport buses 2.1 (DOH heavy bus), pothong and songthaew 1.5 (medium bus)).
    Frank-Wolfe re-assignment.
 6. Results: riders and boardings by route, transit share by segment, peak load vs capacity, PCU trips removed,
    peak-hour delay (PCU-h, traffic + buses), PCU-km, bus-km a day, fleet.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import model as MD  # noqa: E402

P = {"pop_min": 1000.0, "place_km": 0.25, "merge_km": 0.20, "gap_dense_km": 0.40, "gap_rural_km": 0.60,
     "walk_kmh": 4.5, "detour": 1.3, "walk_max_km": 0.80, "walk_min_km": 0.25, "w_walk": 1.0, "w_wait": 1.0,
     "transfer_min": 7.5, "transfer_km": 0.25, "dwell_s": 25.0, "bus_time_factor": 1.1, "bus_vmax": 50.0,
     "pcu_bus": 2.1, "pcu_pothong": 1.5, "fare": 15.0, "peak_hours": 4.0, "offpeak_hours": 11.0, "layover": 0.10,
     "cap_bus": 60.0, "cap_pothong": 40.0, "pax_per_vehicle_day": 45.75, "new_service_constants": True,
     "capacity_limit": True}             # cap_bus: OTP Phuket plan s.7.7; capacity_limit: see capacity_restraint
# stated-preference constants of the bus (Siridhara and Wongchavalitkul 2018, Table 5-1) (relative to the own vehicle) for a new scheduled service:
# residents 0 (no constant in their model), Thai tourists 2.4963 - 2.8567, foreign tourists 1.0261
SP_ASC = {"res": 0.0, "thai": 2.4963 - 2.8567, "for": 1.0261}
GROUPS = {"res": {"b_time": -0.0254, "b_fare": -0.2394},
          "thai": {"b_time": -0.01867, "b_fare": -0.0379},
          "for": {"b_time": -0.0689, "b_fare": -0.0362}}
# perceived private cost (README 3.5). Vehicle costs are shared by the travellers in the vehicle (base_params occ).
COSTS = {
    "fuel_baht_l": 38.0,             # Gasohol 95, Thairath daily fuel price report, November 2026 (37.4-41.5)
    "km_per_l": {"car": 11.6, "moto": 37.65},   # in-use fleet, gasoline (Selvakkumaran & Limmeechokchai 2015, BAU)
    # baht per vehicle = a + b km, least-squares lines through 2026 quotes (README 3.5):
    # ride-hailing (Grab / Bolt): 3 km in Patong 80-130, Patong - Karon 5 km 250-350, Patong - Town 13 km 280-380,
    #   Patong - Kata 15 km 180-280, airport - Patong 38 km 570-850, airport - Kata 42 km 680-720
    # street taxi / tuk-tuk / airport counter: within Patong 200, Patong - Karon 400-500, Patong - Town 500-700,
    #   airport fare card Town 650 (30 km), Patong 800 (38 km), Kata 1,000 (47 km)
    "ride_hailing": (119.0, 14.2),
    "street_taxi": (300.0, 14.1),
    # rental with basic insurance, baht a day (Phuket shops 2025-26: compact car 900-1,500, 125 cc scooter 150-300),
    # spread over the km a vehicle runs a day (assumed: car 19,787 km/yr, motorcycle 7,114 km/yr)
    "rent_day": {"car": 1200.0, "moto": 250.0},
    "rent_km_day": {"car": 19787 / 365, "moto": 7114 / 365},
    "van_km": 240 / 38,              # shared minivan, airport - Patong 180-300 baht a person (38 km)
}
# own modes: vehicle mode -> cost kind; tourists rent cars and motorbikes, except the Thai tourists who drive in with
# their own car (0.344 of their 0.453 car share, model.py) and the residents among hub travellers (hub_split 0.2)
# "taxi / App Driver" (OTP visitor survey, one category) is split half street taxi, half ride-hailing (assumed);
# residents' taxis (motorbike taxis, apps) are priced like ride-hailing; hired songthaew / tuk-tuk like street taxis
TAXI_SPLIT = {"street": 0.5, "ride": 0.5}
COST_KIND = {"res": {"car": {"fuel": 1.0}, "moto": {"fuel": 1.0}, "taxi": {"ride": 1.0}},
             "tour_thai": {"car": {"fuel": 0.344 / 0.453, "rent": 0.109 / 0.453}, "moto": {"rent": 1.0}, "taxi": TAXI_SPLIT},
             "tour_for": {"car": {"rent": 1.0}, "moto": {"rent": 1.0}, "taxi": TAXI_SPLIT},
             "hub": {"car": {"fuel": 0.2, "rent": 0.8}, "moto": {"fuel": 0.2, "rent": 0.8}, "taxi": TAXI_SPLIT}}


def mode_cost(p, m, kind):
    """perceived cost per traveller of own mode m: (baht fixed, baht per km)"""
    c = COSTS
    if m in ("taxi", "hired"):                               # hired songthaew / tuk-tuk: street-taxi prices
        a, b = c["ride_hailing"] if kind == "ride" else c["street_taxi"]
        return a / p["occ"]["taxi"], b / p["occ"]["taxi"]
    if m == "van":
        return 0.0, c["van_km"]
    fuel = c["fuel_baht_l"] / c["km_per_l"][m]
    if kind == "rent":
        return 0.0, (c["rent_day"][m] / c["rent_km_day"][m] + fuel) / p["occ"][m]
    return 0.0, fuel / p["occ"][m]


def submodes(p, share):
    """per segment: list of (vehicle mode, cost kind, weight among the own modes, fixed baht, baht/km)"""
    out = {}
    for s in SEG_GROUP:
        own = {m: v for m, v in p["modes"][s].items() if m != "transit"}
        hired = p["modes"][s].get("transit", 0) - share[s]
        if hired > 1e-9:
            own["hired"] = hired
        tot = sum(own.values()); kinds = COST_KIND["res" if s.startswith("res") else s]; L = []
        for m, sh in own.items():
            for kind, f in kinds.get(m, {"-": 1.0}).items():
                a, b = mode_cost(p, m, kind)
                L.append((m, kind, sh / tot * f, a, b))
        out[s] = L
    return out
SEG_GROUP = {"res_car": "res", "res_moto": "res", "res_none": "res", "tour_thai": "thai", "tour_for": "for", "hub": "for"}
KM = lambda la1, lo1, la2, lo2: 111.2 * np.hypot(la1 - la2, (lo1 - lo2) * math.cos(math.radians(7.95)))


class Base:
    """calibrated base year: network, zones, persons, peak skims"""
    def __init__(self):
        """load the base-year parameters, model, skims, OD matrices and person trips"""
        self.p = json.loads((DATA / "base_params.json").read_text(encoding="utf-8"))
        self.M = M = MD.Model(self.p); self.G = G = M.G; self.R = G.nroad
        self.Z = M.Z; self.n = M.n
        self.time = np.load(DATA / "base_time.npy")
        self.od = np.load(DATA / "base_od_peak.npy")
        self.persons = {s: np.load(DATA / f"base_persons_{s}.npy").astype(float) for s in SEG_GROUP}
        self.links = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
        self.la, self.lo = np.asarray(M.net["node_lat"]), np.asarray(M.net["node_lon"])
        sk = G.skim(self.time); self.t_road = np.where(sk > 1e17, np.nan, sk)
        self.km_road = G.skim_km(self.time)
        # motorised trips (the base model's walk share removed), per segment
        self.motor = {}
        for s, T in self.persons.items():
            w = MD.walk_share(M.D, self.p["walk_km"]["res" if s.startswith("res") else "tour"]) if s != "hub" else np.zeros_like(M.D)
            np.fill_diagonal(w, 1.0)
            self.motor[s] = T * (1 - w)
        pl = []
        with open(DATA / "raw/places.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                te = float(r["trip_ends_per_day"])
                if te >= P["pop_min"]:
                    pl.append((float(r["lat"]), float(r["lon"]), te, r["name"]))
        self.places = pl
        self.pla = np.array([x[0] for x in pl]); self.plo = np.array([x[1] for x in pl]); self.pte = np.array([x[2] for x in pl])


def stops_on(B, path):
    """stops along one direction of a route: list of (km from start, lat, lon, name, popular)"""
    G, L = B.G, B.links
    vla, vlo, vkm, vt = [], [], [], []
    s0 = t0 = 0.0
    for i in path:
        g = np.asarray(L[i]["geom"]); seg = KM(g[1:, 0], g[1:, 1], g[:-1, 0], g[:-1, 1]); geo = max(seg.sum(), 1e-6)
        cum = np.concatenate([[0], np.cumsum(seg)]) / geo * G.km[i]
        tb = max(B.time[i] * P["bus_time_factor"], G.km[i] / P["bus_vmax"] * 60)
        vla += list(g[:, 0]); vlo += list(g[:, 1]); vkm += list(s0 + cum); vt += list(t0 + cum / max(G.km[i], 1e-9) * tb)
        s0 += G.km[i]; t0 += tb
    vla, vlo, vkm, vt = map(np.asarray, (vla, vlo, vkm, vt))
    dense = np.concatenate([[bool(B.M.dense[i])] * len(L[i]["geom"]) for i in path])
    # popular places within 250 m
    d = KM(B.pla[:, None], B.plo[:, None], vla[None, :], vlo[None, :])
    near = d.min(1) <= P["place_km"]
    cand = [(float(vkm[d[k].argmin()]), B.pte[k], B.places[k][3]) for k in np.where(near)[0]]
    cand += [(0.0, 0.0, "start"), (float(vkm[-1]), 0.0, "end")]
    cand.sort()
    st = []
    for c in cand:
        if st and c[0] - st[-1][0] < P["merge_km"]:
            if c[1] > st[-1][1] or c[2] == "end":
                st[-1] = c
        else:
            st.append(c)
    out = []
    for a, b in zip(st, st[1:] + [None]):
        out.append(a)
        if b is None:
            break
        mid = (a[0] + b[0]) / 2
        gmax = P["gap_dense_km"] if dense[min(np.searchsorted(vkm, mid), len(vkm) - 1)] else P["gap_rural_km"]
        k = int(math.ceil((b[0] - a[0]) / gmax)) - 1
        for j in range(1, k + 1):
            out.append((a[0] + (b[0] - a[0]) * j / (k + 1), 0.0, ""))
    res = []
    for s, te, nm in out:
        res.append({"km": s, "lat": float(np.interp(s, vkm, vla)), "lon": float(np.interp(s, vkm, vlo)),
                    "t": float(np.interp(s, vkm, vt)), "name": nm, "popular": te > 0})
    return res


LRT_KM = 41.7                                          # MRTA phase 1 length: run times are scaled to it
# LRT fare in OTP's cases 2-3: the fares of the earlier study (OTP report s. 5.2, "rates of past studies"): OTP's
# Phuket mass transit study, 18 baht + 2.5 baht/km, 21-168 baht (MGR Online, 29 Sep 2023)
LRT_FARE = (18.0, 2.5)
# minutes of generalised time per baht for each group (b_fare / b_time): fares inside the transit graph
FMIN = {g: c["b_fare"] / c["b_time"] for g, c in GROUPS.items()}


def has_lrt(routes):
    """True when the route set includes the LRT"""
    return any(r.get("mode") == "lrt" for r in routes)


def trip_fare(routes, fare):
    """fare in U_bus. With the LRT in the network every trip pays min(bus fare, LRT boarding fare) there; the rest of
    each boarding's fare (bus: fare - that, LRT: 18 - that + 2.5 baht/km) is a cost on the transit graph, so an LRT
    trip pays the LRT fare and a bus trip the bus fare (a bus + LRT trip pays the larger boarding fare, + 2.5/km)."""
    return min(fare, LRT_FARE[0]) if has_lrt(routes) else fare


def listed_stops(B, path, listed):
    """a route's own stops (phuketbus.cloud) on its link path: each at its nearest point of the path, in order (a stop
    is not placed behind the previous one); bus run time as in stops_on; the path's ends are stops too"""
    G, L = B.G, B.links
    vla, vlo, vkm, vt = [], [], [], []
    s0 = t0 = 0.0
    for i in path:
        g = np.asarray(L[i]["geom"]); seg = KM(g[1:, 0], g[1:, 1], g[:-1, 0], g[:-1, 1]); geo = max(seg.sum(), 1e-6)
        cum = np.concatenate([[0], np.cumsum(seg)]) / geo * G.km[i]
        tb = max(B.time[i] * P["bus_time_factor"], G.km[i] / P["bus_vmax"] * 60)
        vla += list(g[:, 0]); vlo += list(g[:, 1]); vkm += list(s0 + cum); vt += list(t0 + cum / max(G.km[i], 1e-9) * tb)
        s0 += G.km[i]; t0 += tb
    vla, vlo, vkm, vt = map(np.asarray, (vla, vlo, vkm, vt))
    out = [(0.0, "start")]; k0 = 0
    for nm, y, x in listed:
        d = KM(vla[k0:], vlo[k0:], y, x); k = k0 + int(d.argmin())
        if d.min() <= 0.3:
            out.append((float(vkm[k]), nm)); k0 = k
    out.append((float(vkm[-1]), "end"))
    res = []
    for km_, nm in out:
        if res and km_ - res[-1]["km"] < 0.05:
            continue
        res.append({"km": km_, "lat": float(np.interp(km_, vkm, vla)), "lon": float(np.interp(km_, vkm, vlo)),
                    "t": float(np.interp(km_, vkm, vt)), "name": nm, "popular": nm not in ("start", "end")})
    return res


def lrt_stops(B, r, di):
    """stations of the LRT in direction di, at their nearest point of the traced path; time at the LRT's own speed,
    km scaled to the MRTA length (the road path is longer than the rail alignment)"""
    G, L = B.G, B.links
    path = r["dirs"][di]
    vla, vlo, vkm = [], [], []; s0 = 0.0
    for i in path:
        g = np.asarray(L[i]["geom"]); seg = KM(g[1:, 0], g[1:, 1], g[:-1, 0], g[:-1, 1]); geo = max(seg.sum(), 1e-6)
        cum = np.concatenate([[0], np.cumsum(seg)]) / geo * G.km[i]
        vla += list(g[:, 0]); vlo += list(g[:, 1]); vkm += list(s0 + cum); s0 += G.km[i]
    vla, vlo, vkm = map(np.asarray, (vla, vlo, vkm))
    scale = LRT_KM / max(vkm[-1], 1e-6)
    st = r["stations"] if di == 0 else r["stations"][::-1]
    out = []
    for nm, y, x in st:
        k = int(KM(vla, vlo, y, x).argmin())
        out.append({"km": float(vkm[k]), "lat": float(y), "lon": float(x), "t": float(vkm[k] * scale / r["speed_kmh"] * 60),
                    "fkm": float(vkm[k] * scale), "name": nm, "popular": True})
    out.sort(key=lambda z: z["km"])
    return out


def route_penalty(r, pen):
    """service-quality term on the walk to the first stop (units of the time coefficient): existing routes the
    existing-route term, new EV routes and the LRT their own
    (Bmax - B_route, quality_scheme)"""
    if r.get("mode") == "lrt":
        return P.get("pen_lrt", 0.0)
    if r.get("category") in (1, 4):
        return pen
    return P.get("pen_ev", 0.0)


def build_network(B, routes, pen=0.0, fmin=0.0, fare=None):
    """transit graph; returns csr matrix, node meta and per-direction stop lists.
    pen: service-quality term of an existing (songthaew / pothong) route, paid once a trip (route_penalty).
    fmin, fare: with the LRT, the boarding fares above trip_fare and the LRT's 2.5 baht/km, in minutes (fmin per baht)"""
    fare = P["fare"] if fare is None else fare
    f0 = trip_fare(routes, fare)
    Zn = B.n - 1                                       # zones without the external (bridge) zone
    zla, zlo = B.Z["lat"][:Zn], B.Z["lon"][:Zn]
    dirs = []                                          # (route index, dir, stops, headway)
    for ri, r in enumerate(routes):
        for di, path in enumerate(r["dirs"]):
            if path:
                lrt = r.get("mode") == "lrt"
                st = lrt_stops(B, r, di) if lrt else (listed_stops(B, path, r["stop_lists"][di])
                                                      if r.get("stop_lists") and di < len(r["stop_lists"]) else stops_on(B, path))
                xf = ((LRT_FARE[0] if lrt else fare) - f0) * fmin          # boarding fare above the trip fare
                dirs.append((ri, di, st, r["headway_min"], xf, LRT_FARE[1] * fmin if lrt else 0.0, route_penalty(r, pen)))
    nst = sum(len(x[2]) for x in dirs)
    # node ids: zones [0, Zn); then per stop: A (access/boarding platform), V (on vehicle), E (alighting platform)
    A0 = Zn; V0 = A0 + nst; E0 = V0 + nst; N = E0 + nst
    rows, cols, w = [], [], []
    def add(a, b, c):
        """add one directed edge (a -> b, cost c) to the transit graph"""
        rows.append(a); cols.append(b); w.append(c)
    sla, slo, sdir, sidx, qst = [], [], [], [], []
    k = 0
    for d_i, (ri, di, st, hw, pn, fk, q) in enumerate(dirs):
        for j, s in enumerate(st):
            sla.append(s["lat"]); slo.append(s["lon"]); sdir.append(d_i); sidx.append(j); qst.append(q)
            if j < len(st) - 1:
                add(A0 + k, V0 + k, P["w_wait"] * hw / 2 + P["transfer_min"] + pn)
                add(V0 + k, V0 + k + 1, st[j + 1]["t"] - s["t"] + P["dwell_s"] / 60 + fk * (st[j + 1].get("fkm", 0) - s.get("fkm", 0)))
            if j > 0:
                add(V0 + k, E0 + k, 1e-3)
            k += 1
        if routes[ri].get("wrap") and len(st) > 2:      # one-way loop (RL designs): riders may stay on through the
            run = st[-1]["t"] + len(st) * P["dwell_s"] / 60   # terminus (its last stop is its first) after the layover
            add(V0 + k - 1, V0 + k - len(st), run * P["layover"] + P["dwell_s"] / 60)
    sla, slo, sdir = np.array(sla), np.array(slo), np.array(sdir)
    wmin = 60 * P["detour"] / P["walk_kmh"] * P["w_walk"]
    dz = KM(zla[:, None], zlo[:, None], sla[None, :], slo[None, :])
    # the service-quality term (route_penalty) sits on the walk from the origin to the first stop, so it is paid once a
    # trip, by the first service boarded; transfers (stop -> stop walks below) pay only the transfer penalty
    zi, si = np.where(dz <= P["walk_max_km"])
    for z, s in zip(zi, si):
        c = max(dz[z, s], P["walk_min_km"]) * wmin
        add(int(z), A0 + int(s), c + qst[s]); add(E0 + int(s), int(z), c)
    for s in range(nst):                               # every stop reaches its own nearest zone
        z = int(dz[:, s].argmin())
        if dz[z, s] > P["walk_max_km"]:
            c = dz[z, s] * wmin; add(z, A0 + s, c + qst[s]); add(E0 + s, z, c)
    ds = KM(sla[:, None], slo[:, None], sla[None, :], slo[None, :])
    ti, tj = np.where((ds <= P["transfer_km"]) & (sdir[:, None] != sdir[None, :]))
    for a, b in zip(ti, tj):
        add(E0 + int(a), A0 + int(b), ds[a, b] * P["detour"] * wmin)
    Gt = csr_matrix((np.array(w), (np.array(rows), np.array(cols))), shape=(N, N))
    meta = {"Zn": Zn, "A0": A0, "V0": V0, "E0": E0, "N": N, "sdir": sdir, "dirs": dirs}
    return Gt, meta


@njit(cache=True)
def _load(dist, pred, dem, Zn, A0, V0, E0):
    """load demand from one origin down its shortest-path tree: boardings and ride flows per stop"""
    N = dist.shape[0]
    board = np.zeros(E0 - V0); ride_in = np.zeros(E0 - V0)
    load = np.zeros(N)
    load[:Zn] = dem
    order = np.argsort(-dist)
    for v in order:
        if not np.isfinite(dist[v]) or load[v] == 0:
            continue
        u = pred[v]
        if u < 0:
            continue
        if V0 <= v < E0:
            if A0 <= u < V0:
                board[v - V0] += load[v]
            elif V0 <= u < E0:
                ride_in[v - V0] += load[v]
        load[u] += load[v]
    return board, ride_in


@njit(cache=True)
def _od_factor(dist, pred, fseg, Zn, V0, E0):
    """share of each OD pair's riders that fits: the smallest segment factor (fseg, per ride into a stop) on its path"""
    out = np.ones((dist.shape[0], Zn))
    N = dist.shape[1]
    for o in range(dist.shape[0]):
        d = dist[o]; pr = pred[o]; fn = np.ones(N)
        for v in np.argsort(d):
            if not np.isfinite(d[v]):
                break
            u = pr[v]
            if u < 0:
                continue
            val = fn[u]
            if V0 <= v < E0 and V0 <= u < E0 and fseg[v - V0] < val:
                val = fseg[v - V0]
            fn[v] = val
        out[o, :] = fn[:Zn]
    return out


def route_cap(r):
    """passengers per vehicle: the LRT's own, pothong / songthaew 40, bus 60 (OTP: "Low-Floor 60 passengers EV Bus")"""
    if r.get("mode") == "lrt":
        return r["cap"]
    return P["cap_pothong"] if (r.get("category") in (1, 4) or str(r["route"]).startswith("M")) else P["cap_bus"]


def capacity_restraint(B, routes, trees, dem, iters=12):
    """capacity limit on the transit assignment: riders whose path uses a stretch of route above its peak-hour
    capacity (passengers per vehicle x vehicles an hour) are cut back to what fits, and the rest stay with their own
    mode. Each stretch gets a factor; an OD pair keeps the smallest factor on its path; the factors are updated from
    the carried load (f <- min(1, f x capacity / load), so a stretch freed by cuts elsewhere takes riders back) until
    they settle. trees: {key: (meta, dist, pred)}, one shortest-path tree per skim key (same stops in every key);
    dem: {key: demand of the segments on that key}. Returns ({key: OD factor}, board, ride, info)."""
    p = B.p; meta0 = next(iter(trees.values()))[0]
    Zn, A0, V0, E0 = meta0["Zn"], meta0["A0"], meta0["V0"], meta0["E0"]
    cap = np.full(E0 - V0, np.inf); off = 0
    for (ri, di, st, hw, _, _, _) in meta0["dirs"]:
        cap[off + 1:off + len(st)] = 60.0 / hw * route_cap(routes[ri]); off += len(st)
    f = np.ones(E0 - V0)

    def load(f):
        """load the demand scaled by the stretch factors f on its shortest paths: (OD factors, boardings, ride loads)"""
        F = {}; board = np.zeros(E0 - V0); ride = np.zeros(E0 - V0)
        for k, (meta, dist, pred) in trees.items():
            F[k] = _od_factor(dist, pred, f, Zn, V0, E0)
            dk = dem[k] * F[k]
            for o in range(Zn):
                if dk[o].sum() > 0:
                    b, r = _load(dist[o], pred[o].astype(np.int64), np.nan_to_num(dk[o]), Zn, A0, V0, E0)
                    board += b; ride += r
        return F, board, ride

    for it in range(iters):
        F, board, ride = load(f)
        peak = ride * p["peak"]
        over = float(np.maximum(peak - cap, 0).sum())
        if over < 1.0 and np.all((f >= 1) | (peak >= 0.99 * cap)):
            break
        f = np.where(peak > 0, np.minimum(1.0, f * cap / np.maximum(peak, 1e-9)), 1.0)
    F, board, ride = load(f)
    peak = ride * p["peak"]
    return F, board, ride, {"iterations": it + 1, "excess_pax_h": round(float(np.maximum(peak - cap, 0).sum()), 1),
                            "stretches_cut": int((f < 0.999).sum())}


def skim_and_load(B, routes, demand=None, pen=0.0, fmin=0.0, fare=None):
    """transit generalised time GT (zone x zone); with a demand matrix, also the boardings and ride loads per stop"""
    Gt, meta = build_network(B, routes, pen, fmin, fare)
    Zn = meta["Zn"]
    dist, pred = dijkstra(Gt, directed=True, indices=np.arange(Zn), return_predecessors=True)
    GT = dist[:, :Zn] - P["transfer_min"]
    GT[~np.isfinite(GT)] = np.nan
    np.fill_diagonal(GT, np.nan)
    if demand is None:
        return GT, meta, None, None
    nst = meta["E0"] - meta["V0"]
    board = np.zeros(nst); ride = np.zeros(nst)
    for o in range(Zn):
        dem = np.nan_to_num(demand[o, :Zn])
        if dem.sum() <= 0:
            continue
        b, r = _load(dist[o], pred[o].astype(np.int64), dem, Zn, meta["A0"], meta["V0"], meta["E0"])
        board += b; ride += r
    return GT, meta, board, ride


def probs_modes(B, GT, asc, fare, only=None):
    """bus probability against each own mode, per segment: {s: [Z x Z per submode]} (zones without the external one)"""
    out = {}
    for s, g in SEG_GROUP.items():
        if only and s not in only:
            continue
        c = GROUPS[g]; GTs = GT[s] if isinstance(GT, dict) else GT; Zn = GTs.shape[0]
        tr = np.nan_to_num(B.t_road[:Zn, :Zn], nan=999); km = B.km_road[:Zn, :Zn]
        ubus = asc[s] + c["b_time"] * GTs + c["b_fare"] * fare
        L = []
        for (m, kind, w, a, b) in B.sub[s]:
            upriv = c["b_time"] * tr + c["b_fare"] * (a + b * km)
            pb = 1 / (1 + np.exp(np.clip(upriv - ubus, -50, 50)))
            L.append(np.where(np.isfinite(GTs), pb, 0.0))
        out[s] = L
    return out


def probs(B, GT, asc, fare, only=None):
    """bus probability among motorised trips, per segment (share-weighted over the own modes)"""
    return {s: sum(x[2] * P_ for x, P_ in zip(B.sub[s], L)) for s, L in probs_modes(B, GT, asc, fare, only).items()}


def fixed_route_shares(B, routes):
    """share of motorised trips on fixed bus routes, per segment.
    Target riders on the existing network = sum over DLT routes of mid fleet x 45.75 passengers per vehicle a day
    (Siridhara and Wongchavalitkul 2018, Table 4.5.1-1: 65, 40, 30 passengers per vehicle a day on 7, 7, 6 pothong). Residents keep their
    survey share (PARAMS modes); tourists' and hub travellers' "public transport" share is scaled by f so that the
    total meets the target; the rest of it (1 - f) is hired songthaew / tuk-tuk, which stays on the road as vehicles."""
    Zn = B.n - 1
    fleet = sum((r["dlt_fleet"][0] + r["dlt_fleet"][1]) / 2 for r in routes if r.get("dlt_fleet"))
    target = fleet * P["pax_per_vehicle_day"]
    base = {s: B.p["modes"][s].get("transit", 0) * B.motor[s][:Zn, :Zn].sum() for s in SEG_GROUP}
    res = sum(v for s, v in base.items() if s.startswith("res")); tour = sum(v for s, v in base.items() if not s.startswith("res"))
    f = min(max((target - res) / tour, 0.0), 1.0)
    share = {s: B.p["modes"][s].get("transit", 0) * (1.0 if s.startswith("res") else f) for s in SEG_GROUP}
    B.sub = submodes(B.p, share)
    return share, {"target_riders_day": round(target), "dlt_fleet_mid": fleet, "tourist_hub_factor": round(f, 4),
                   "base_transit_trips_day": {s: round(v) for s, v in base.items()}}


def calibrate_asc(B, GT, fare, share):
    """ASC per segment so that the network carries the fixed-route share of the motorised trips"""
    Zn = GT.shape[0]; asc = {}
    for s, g in SEG_GROUP.items():
        T = B.motor[s][:Zn, :Zn]; target = share[s] * T.sum()
        lo_, hi_ = -30.0, 30.0
        for _ in range(60):
            m = (lo_ + hi_) / 2
            pb = probs(B, GT, {**{k: 0 for k in SEG_GROUP}, s: m}, fare, only=(s,))[s]
            if (pb * T).sum() > target:
                hi_ = m
            else:
                lo_ = m
        asc[s] = (lo_ + hi_) / 2
    return asc


# new-service scale: one factor on every group's time coefficient (not a travel time), fitted so that OTP's
# proposed network at the 15-baht fare used here carries the midpoint of OTP's two forecasts for that network
# (OTP FY2566 Phuket volume, s. 5.2, Table 5.2-3, 2580): case 3, fare 30 baht, 133,235 trips a day (10.38%), and
# case 4, the same network free of charge, 153,594 (12.22%)
OTP_CASES = {"case3": {"riders_day": 133235, "fare": 30.0}, "case4": {"riders_day": 153594, "fare": 0.0}}
OTP_FORECAST = {"riders_day": 133235, "fare": 30.0}          # case 3: EV routes at 30 baht + the LRT
# OTP cases include the LRT: case 2 (existing plan = the Phuket mass transit line Airport - Chalong, Table 5.2-1)
# 100,462; case 1 (do nothing) 24,811. The LRT is fitted to the difference.
LRT_TARGET = {"riders_gain_day": 100462 - 24811, "fare": 15.0}
BONUS_FILE = DATA / "new_service.json"


def quality_scheme(asc_cal, bonus=None, bonus_lrt=None):
    """new scheduled services. B_E (new EV bus route) and B_L (the LRT) are scale factors on each group's time
    coefficient: a trip whose first service is a new EV route gets the constant ASC_cal,g + B_E x |b_time,g|, an LRT
    trip ASC_cal,g + B_L x |b_time,g|, a trip on today's routes ASC_cal,g. One scale for all groups; the shift of the
    constant (utility) differs by group because b_time does (README 8). B is not a travel time.
    Implementation: every trip gets ASC_cal + Bmax |b_time| (Bmax = max(B_E, B_L)) and the walk to the first stop
    carries Bmax (existing route), Bmax - B_E (EV route) or Bmax - B_L (LRT) in the same units, so it is paid once a
    trip, by the first service boarded. Returns (constants, existing-route term per segment); sets P pen_ev, pen_lrt."""
    if bonus is None or bonus_lrt is None:
        f = json.loads(BONUS_FILE.read_text()) if (P["new_service_constants"] and BONUS_FILE.exists()) else {}
        bonus = f.get("B_E", 0.0) if bonus is None else bonus
        bonus_lrt = f.get("B_L", 0.0) if bonus_lrt is None else bonus_lrt
    if not P["new_service_constants"]:
        bonus = bonus_lrt = 0.0
    bm = max(bonus, bonus_lrt)
    P["pen_ev"] = bm - bonus; P["pen_lrt"] = bm - bonus_lrt
    asc = {s: asc_cal[s] + bm * -GROUPS[g]["b_time"] for s, g in SEG_GROUP.items()}
    return asc, {s: bm for s in SEG_GROUP}


def _riders(B, routes, asc_cal, be, bl, fare):
    """daily transit riders of a route set for given new-service scales B_E, B_L and fare (used to fit B_E, B_L)"""
    Zn = B.n - 1
    asc, pen = quality_scheme(asc_cal, be, bl)
    GT = skims(B, routes, pen, fare)
    Pb = probs(B, GT, asc, trip_fare(routes, fare))
    return float(sum((Pb[s] * B.motor[s][:Zn, :Zn]).sum() for s in SEG_GROUP))


def fit_bonus(B, S, asc_cal, rounds=4, steps=18):
    """two scales (B_E, B_L), fitted in turn by bisection:
      B_L so that the existing network + LRT carries LRT_TARGET more riders than the existing network (OTP case 2 -
          case 1: the existing plan, i.e. the LRT, adds 100,462 - 24,811 = 75,651 trips a day; MRTA: up to 70,000);
      B_E so that OTP's EV routes (30 baht) + the LRT (18 + 2.5 baht/km) carry OTP case 3, 133,235 a day."""
    fare = LRT_TARGET["fare"]
    ex = S["existing"]; lrt = S["lrt_only"]; otp = S["otp"]
    be, bl = 50.0, 50.0
    def bis(f, target, lo_=0.0, hi_=600.0):
        """bisection: the value in [lo_, hi_] at which f reaches target (f increasing)"""
        for _ in range(steps):
            m = (lo_ + hi_) / 2
            if f(m) > target:
                hi_ = m
            else:
                lo_ = m
        return (lo_ + hi_) / 2
    hist = []
    for k in range(rounds):
        base = lambda b_l: _riders(B, ex, asc_cal, be, b_l, fare)
        bl = bis(lambda m: _riders(B, lrt, asc_cal, be, m, fare) - base(m), LRT_TARGET["riders_gain_day"])
        be = bis(lambda m: _riders(B, otp, asc_cal, m, bl, OTP_FORECAST["fare"]), OTP_FORECAST["riders_day"])
        r_l = _riders(B, lrt, asc_cal, be, bl, fare) - _riders(B, ex, asc_cal, be, bl, fare)
        r_o = _riders(B, otp, asc_cal, be, bl, OTP_FORECAST["fare"])
        hist.append({"round": k, "B_E": round(be, 2), "B_L": round(bl, 2), "lrt_gain": round(r_l), "otp_lrt_riders": round(r_o)})
        print("   fit", hist[-1], flush=True)
    dasc = lambda b: {g: round(b * -c["b_time"], 3) for g, c in GROUPS.items()}
    out = {"B_E": round(be, 2), "B_L": round(bl, 2), "delta_asc_ev": dasc(be), "delta_asc_lrt": dasc(bl),
           "note": "B_E, B_L: scale on each group's |b_time|; delta_asc = shift of the bus constant (utility) per group",
           "targets": {"otp_ev_plus_lrt_15_baht": OTP_FORECAST,
           "lrt_gain": LRT_TARGET, "otp_cases": OTP_CASES}, "history": hist,
           "otp_riders_by_fare": {f: round(_riders(B, otp, asc_cal, be, bl, float(f))) for f in (15, 30)},
           "asc_calibrated": asc_cal, "asc_new": quality_scheme(asc_cal, be, bl)[0]}
    BONUS_FILE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def skim_key(routes, pen, s):
    """cache key of a segment's transit skim: its service-quality term and, with the LRT, its fare group"""
    return (round(pen[s], 6), SEG_GROUP[s] if has_lrt(routes) else None)


def skims(B, routes, pen, fare=None):
    """GT per segment, one Dijkstra per distinct (penalty, fare group): fares are on the graph only with the LRT"""
    cache = {}
    for s in SEG_GROUP:
        k = skim_key(routes, pen, s)
        if k not in cache:
            cache[k] = skim_and_load(B, routes, pen=pen[s], fmin=FMIN[k[1]] if k[1] else 0.0, fare=fare)[0]
    return {s: cache[skim_key(routes, pen, s)] for s in SEG_GROUP}


LARGE_BUS = {"8357", "8411", "8580", "8581"}         # Smart Bus and airport buses (DOH heavy bus)


def route_pcu(r):
    """EV bus and large buses 2.1 (DOH heavy bus); pothong (category 1, and the M routes of Siridhara and Wongchavalitkul 2018) and songthaew 1.5; the LRT
    runs on its own right of way (0)"""
    if r.get("mode") == "lrt":
        return 0.0
    if str(r["route"]) in LARGE_BUS:
        return P["pcu_bus"]
    if r.get("category") in (1, 4) or str(r["route"]).startswith("M"):
        return P["pcu_pothong"]
    return P["pcu_bus"]


def bus_preload(B, routes):
    """fixed link loads of the route buses (PCU per hour), both directions"""
    pre = np.zeros(B.G.L)
    for r in routes:
        for path in r["dirs"]:
            pre[path] += 60.0 / r["headway_min"] * route_pcu(r)
    return pre


def evaluate(B, routes, asc, P_ref, name, share, pen):
    """full evaluation of one network against the reference bus probabilities P_ref (existing network)"""
    p = B.p; Zn = B.n - 1
    GTs = skims(B, routes, pen)
    Pm = probs_modes(B, GTs, asc, trip_fare(routes, P["fare"]))
    Pb = {s: sum(x[2] * P_ for x, P_ in zip(B.sub[s], L)) for s, L in Pm.items()}
    riders = {s: Pb[s] * B.motor[s][:Zn, :Zn] for s in SEG_GROUP}
    demand_total = float(sum(riders.values()).sum())
    keys = sorted({skim_key(routes, pen, s) for s in SEG_GROUP}, key=str)
    trees = {}
    for k in keys:                                     # one shortest-path tree per graph (penalty, fare group)
        Gt, meta = build_network(B, routes, k[0], FMIN[k[1]] if k[1] else 0.0)
        dist, pred = dijkstra(Gt, directed=True, indices=np.arange(Zn), return_predecessors=True)
        trees[k] = (meta, dist, pred)
    dem = {k: sum(riders[s] for s in SEG_GROUP if skim_key(routes, pen, s) == k) for k in keys}
    if P["capacity_limit"]:
        # riders who do not fit stay with their own mode (capacity_restraint); fcar[s] = carried share per OD pair
        Fk, board, ride, cap_info = capacity_restraint(B, routes, trees, dem)
        fcar = {s: Fk[skim_key(routes, pen, s)] for s in SEG_GROUP}
    else:
        board = ride = 0.0; cap_info = None; fcar = {s: 1.0 for s in SEG_GROUP}
        for k, (meta_k, dist, pred) in trees.items():
            for o in range(Zn):
                if dem[k][o].sum() > 0:
                    b, r_ = _load(dist[o], pred[o].astype(np.int64), np.nan_to_num(dem[k][o]), Zn, meta_k["A0"], meta_k["V0"], meta_k["E0"])
                    board = board + b; ride = ride + r_
    meta = trees[keys[0]][0]
    riders = {s: riders[s] * fcar[s] for s in SEG_GROUP}
    total = sum(riders.values())
    # traffic: trips gained by transit leave the segment's own-vehicle modes (carried riders only: the overflow of a
    # full route stays in its own mode)
    dpcu = np.zeros((B.n, B.n)); veh_removed = {}
    from_mode = {}
    for s in SEG_GROUP:
        for (m, kind, w, a, b), P1, P0 in zip(B.sub[s], Pm[s], P_ref[s]):
            gain = np.zeros((B.n, B.n)); gain[:Zn, :Zn] = w * (P1 * fcar[s] - P0) * B.motor[s][:Zn, :Zn]
            v = "transit" if m == "hired" else m                    # hired songthaew / tuk-tuk: transit vehicle factors
            dv = gain / p["occ"][v] * p["deadhead"][v] * p.get("veh_scale", {}).get(v, 1.0)
            veh_removed[m] = veh_removed.get(m, 0.0) + float(dv.sum())
            key = f"{s}:{m}" + (f":{kind}" if kind != "-" else "")
            from_mode[key] = round(float(gain.sum()))
            dpcu += dv * p["pcu"][m]
    # the base model's implicit fixed-route transit vehicles are replaced by the explicit buses (hired ones stay)
    implicit = np.zeros((B.n, B.n))
    for s, T in B.motor.items():
        sh = share[s]
        implicit += T * sh / p["occ"]["transit"] * p["deadhead"]["transit"] * p.get("veh_scale", {}).get("transit", 1.0) * p["pcu"]["transit"]
    od = B.od - p["peak"] * (dpcu + implicit); np.fill_diagonal(od, 0); od = np.maximum(od, 0)
    pre = bus_preload(B, routes)
    # gap 1e-4: at the default 1e-3 the delay of two networks differs by up to +-30 PCU-h of Frank-Wolfe noise
    x, t, _, info = B.G.equilibrium(od, iters=200, gap_tol=1e-4, fixed=pre)
    G = B.G; R = B.R
    delay = G.delay(x + pre); pkm = float(((x + pre)[:R] * G.km[:R]).sum())
    vc = (x + pre)[:R] / G.cap[:R]
    # per route
    per = []; off = 0
    for (ri, di, st, hw, _, _, _) in meta["dirs"]:
        n_ = len(st); b = board[off:off + n_]; rd = ride[off:off + n_]; off += n_
        r = routes[ri]
        per.append({"ri": ri, "dir": di, "stops": n_, "km": st[-1]["km"], "run_min": st[-1]["t"] + n_ * P["dwell_s"] / 60,
                    "boardings_day": float(b.sum()), "max_load_day": float(rd.max()) if n_ else 0.0, "hw": hw,
                    "stop_list": [[round(s["lat"], 5), round(s["lon"], 5), s["name"]] for s in st]})
    out_routes = []
    for ri, r in enumerate(routes):
        ds = [x_ for x_ in per if x_["ri"] == ri]
        hw = r["headway_min"]; trips = P["peak_hours"] * 60 / hw + P["offpeak_hours"] * 60 / (2 * hw)
        cycle = sum(d["run_min"] for d in ds) * (1 + P["layover"])
        if r["loop"] and len(ds) == 2:            # loops run both ways: one fleet per direction
            fleet = sum(math.ceil(d["run_min"] * (1 + P["layover"]) / hw) for d in ds)
        else:
            fleet = math.ceil(cycle / hw)
        cap = route_cap(r)
        peak_load = max((d["max_load_day"] for d in ds), default=0) * p["peak"]
        out_routes.append({"route": str(r["route"]), "name": r["name"], "headway_min": hw, "km_round_trip": round(sum(d["km"] for d in ds), 1),
                           "stops": sum(d["stops"] for d in ds), "boardings_day": round(sum(d["boardings_day"] for d in ds)),
                           "peak_load_pax_h": round(peak_load), "peak_capacity_pax_h": round(60 / hw * cap),
                           "fleet": fleet, "bus_km_day": round(sum(d["km"] for d in ds) * trips),
                           "run_min_round_trip": round(sum(d["run_min"] for d in ds), 1),
                           "stops_dirs": [d["stop_list"] for d in ds]})
    seg = {s: {"riders_day": round(float(riders[s].sum())), "share_of_motorised": round(float(riders[s].sum() / B.motor[s][:Zn, :Zn].sum()), 4)}
           for s in SEG_GROUP}
    served = np.isfinite(GTs["res_car"])
    return {"scenario": name, "params": P, "asc": asc, "old_route_penalty_min": pen,
            "riders_day": round(float(total.sum())), "riders_demand_day": round(demand_total),
            "capacity_limit": cap_info, "boardings_day": round(float(board.sum())),
            "transfers_per_rider": round(float(board.sum() / max(total.sum(), 1)) - 1, 3), "segments": seg,
            "od_pairs_served_share": round(float(served.mean()), 3),
            "trips_served_share": round(float(sum((B.motor[s][:Zn, :Zn] * served).sum() for s in SEG_GROUP) / sum(B.motor[s][:Zn, :Zn].sum() for s in SEG_GROUP)), 3),
            "pcu_trips_removed_peak": round(float(p["peak"] * dpcu.sum()), 1), "vehicles_removed_day": {m: round(v) for m, v in veh_removed.items()},
            "riders_gained_by_mode_day": from_mode,
            "bus_pcu_km_peak": round(float((pre[:R] * G.km[:R]).sum())),
            "delay_pcu_h_peak": round(delay, 1), "pcu_km_peak": round(pkm), "km_vc_over_0_9": round(float(G.km[:R][vc > 0.9].sum()), 1),
            "max_vc": round(float(vc.max()), 2), "fw": info,
            "fleet": sum(r["fleet"] for r, r0 in zip(out_routes, routes) if r0.get("mode") != "lrt"),
            "bus_km_day": sum(r["bus_km_day"] for r, r0 in zip(out_routes, routes) if r0.get("mode") != "lrt"),
            "lrt_riders_boardings_day": sum(r["boardings_day"] for r, r0 in zip(out_routes, routes) if r0.get("mode") == "lrt"),
            "routes": out_routes, "flow": (x + pre)[:R]}


def load_set(key):
    """routes of a traced route set (data/routes_<key>.json, from sim/routes.py)"""
    return json.loads((DATA / f"routes_{key}.json").read_text(encoding="utf-8"))["routes"]


def scenarios():
    """existing: today's network (the reference). lrt_only: existing + the LRT (OTP case 2). otp: OTP's EV routes + the
    LRT (OTP case 3, which includes the LRT); otp_no_lrt: OTP's EV routes alone. mahidol: the town routes of Siridhara and Wongchavalitkul (2018), no LRT."""
    ex = load_set("existing"); lrt = load_set("lrt")
    return {"existing": ex, "lrt_only": ex + lrt,
            "otp": load_set("otp") + lrt, "otp_no_lrt": load_set("otp"),
            "mahidol": load_set("mahidol") + [r for r in ex if r.get("category") == 4 or str(r["route"]).startswith("P-")]}


def main():
    """evaluate the benchmark scenarios named on the command line (all by default) -> data/bus_<scenario>.json"""
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or ["existing", "lrt_only", "otp", "otp_no_lrt", "mahidol"]
    tag = ""
    if "--no_capacity" in sys.argv:            # sensitivity: no capacity limit (every predicted rider carried)
        P["capacity_limit"] = False; tag += "_nocap"
    if "--no_quality" in sys.argv:              # sensitivity: new routes valued like the existing songthaew
        P["new_service_constants"] = False; tag = "_noquality"
    for a in sys.argv[1:]:                     # sensitivity: --vot_res=50 sets the residents' value of time (baht/h)
        if a.startswith("--vot_res="):
            v = float(a.split("=")[1]); GROUPS["res"]["b_fare"] = GROUPS["res"]["b_time"] * 60 / v; tag = f"_vot{int(v)}"
    B = Base(); S = scenarios()
    GT_ex, _, _, _ = skim_and_load(B, S["existing"])
    share, cal = fixed_route_shares(B, S["existing"])
    print("fixed-route calibration", cal, {k: round(v, 5) for k, v in share.items()})
    asc_cal = calibrate_asc(B, GT_ex, P["fare"], share)
    if P["new_service_constants"] and ("--fit_bonus" in sys.argv or not BONUS_FILE.exists()):
        fb = fit_bonus(B, S, asc_cal)
        print("new-service scale B_E", fb["B_E"], "B_L", fb["B_L"], "constant shift EV", fb["delta_asc_ev"], "LRT", fb["delta_asc_lrt"], "OTP + LRT riders by fare", fb["otp_riders_by_fare"])
    asc, pen = quality_scheme(asc_cal)
    P_ref = probs_modes(B, skims(B, S["existing"], pen), asc, P["fare"])
    print("ASC calibrated", {k: round(v, 3) for k, v in asc_cal.items()})
    print("ASC used", {k: round(v, 3) for k, v in asc.items()}, "existing-route penalty min", {k: round(v, 1) for k, v in pen.items()})
    res = {}
    for nm in ["existing"] + [n for n in names if n != "existing"]:
        r = evaluate(B, S[nm], asc, P_ref, nm, share, pen)
        r["calibration"] = {**cal, "fixed_route_share": share, "asc_calibrated": asc_cal}
        res[nm] = r
    ref = res["existing"]
    for nm, r in res.items():
        r["vs_existing"] = {"riders_day": r["riders_day"] - ref["riders_day"],
                            "delay_pcu_h_peak": round(r["delay_pcu_h_peak"] - ref["delay_pcu_h_peak"], 1),
                            "pcu_km_peak": r["pcu_km_peak"] - ref["pcu_km_peak"],
                            "pcu_trips_removed_peak": round(r["pcu_trips_removed_peak"] - ref["pcu_trips_removed_peak"], 1),
                            "fleet": r["fleet"] - ref["fleet"], "bus_km_day": r["bus_km_day"] - ref["bus_km_day"]}
        flow = r.pop("flow")
        np.save(DATA / f"bus_{nm}{tag}_flow.npy", flow.astype(np.float32))
        (DATA / f"bus_{nm}{tag}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        print(f"{nm:9s} riders/day {r['riders_day']:7,d}  boardings {r['boardings_day']:7,d}  served trips {r['trips_served_share']:.2f}  "
              f"PCU trips removed (peak) {r['pcu_trips_removed_peak']:7.1f}  delay {r['delay_pcu_h_peak']:7.1f} PCU-h "
              f"({r['vs_existing']['delay_pcu_h_peak']:+.1f})  PCU-km {r['vs_existing']['pcu_km_peak']:+,d}  fleet {r['fleet']}  bus-km/day {r['bus_km_day']:,}")
        for x in r["routes"]:
            print(f"     {x['route']:>5s} {x['name'][:40]:40s} hw {x['headway_min']:>4}  stops {x['stops']:4d}  board/day {x['boardings_day']:6d}  "
                  f"peak load {x['peak_load_pax_h']:5d}/{x['peak_capacity_pax_h']:<5d} fleet {x['fleet']:3d}")


if __name__ == "__main__":
    main()
