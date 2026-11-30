"""Phuket base-year traffic model (weekday morning peak hour): demand -> distribution -> mode split -> PCU -> equilibrium.

    py RL_Bus/sim/model.py            # base year with PARAMS -> RL_Bus/data/base_*.npy, base_summary.json

Zones: the 716 H3 cells built by sim/zones.py (data/zones.json) + 1 external zone at the Sarasin Bridge.
Person trips a day, by segment (formulas in README section 3):
  residents: 1,288,808 trips a day (OTP FY2566 Phuket household survey) by purpose HBW / HBE / HBO / NHB; home ends in
    proportion to population, other ends in proportion to the place trip-ends (work: all non-home activity; school:
    schools and universities; other: shops, services, food, attractions); doubly-constrained gravity with the OTP
    Phuket combined impedance F(t) = t^X1 exp(X2 t); split into car-available / motorbike-only / no-vehicle.
  tourists: productions = hotel trip-ends; attractions = attractions + 0.5 food and nightlife + 0.3 shops;
    F(t) = exp(-beta t), beta fitted to the counts (calibrate.py); split foreign / Thai.
  hub trips: airport, piers and bus terminal trip-ends sent to hotels (80%) and homes (20%) with a weak distance decay.
Mode split (base year): fixed shares per segment, walking for short trips by a logistic on distance. Vehicles = persons
x share / occupancy x deadhead x class factor (calibrate.py); PCU by mode.
Trucks: gravity OD on shops + services + 2 x transport hubs; external: Sarasin Bridge vehicles (DOH 402 km 11.2).
Peak hour = daily x PEAK (0.087, OTP FY2566 counts). Assignment: user equilibrium (assign.py), with feedback of the
congested times to the distribution (method of successive averages on the skims).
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


def tourist_split():
    """Thai / foreign shares of tourist-days in Phuket (MOTS 2568, data/raw/mots_2568_phuket_visitors.csv):
    days_n = visitors_n (Jan-Dec) x tourists_n / visitors_n (Jan-Mar) x average stay_n (Jan-Mar), n = thai, foreign.
    Nationality is split in the quarterly tables only for Jan-Mar, so the overnight share and the stay come from Q1."""
    import csv
    with open(DATA / "raw/mots_2568_phuket_visitors.csv", encoding="utf-8-sig") as f:
        v = {(r["item"], r["period"]): (float(r["thai"]), float(r["foreign"])) for r in csv.DictReader(f)}
    days = [v[("visitors", "Jan-Dec 2025")][k] * v[("tourists (overnight)", "Jan-Mar 2025")][k] / v[("visitors", "Jan-Mar 2025")][k]
            * v[("average length of stay", "Jan-Mar 2025")][k] for k in (0, 1)]
    return {"tour_for": round(days[1] / sum(days), 3), "tour_thai": round(days[0] / sum(days), 3)}

PARAMS = {
    # peak-hour share of daily PCU: OTP FY2566 Table 6.3-119, survey AM peak / daily PCU at 11 DOH stations in Phuket = 0.087
    "peak": 0.087,
    # residents: OTP FY2566 (Phuket household survey, Table 6.3-110) person trips a day by purpose
    "res_trips_per_day": 1288808,
    "res_purpose": {"HBW": 0.371, "HBE": 0.023, "HBO": 0.485, "NHB": 0.122},
    # combined impedance F(c) = c^X1 exp(X2 c), c = travel time (min); OTP FY2566 Table 6.3-113, calibrated on the survey
    "res_impedance": {"HBW": [-0.8137, -0.0507], "HBE": [-0.6820, -0.0449], "HBO": [-0.9830, -0.0443], "NHB": [-0.9456, -0.0395]},
    # car-available / motorbike-only / no vehicle: solved so the segment mode shares below give the OTP FY2566 household
    # survey mode split for Phuket (Phuket volume Table 4.2-1, 1,200 households: car 37.9%, motorbike 61.5%,
    # public transport 0.6% of person trips); see README 3.2
    # c = res_time_scale x congested time: one factor on the OTP cost, fitted so the mean vehicle trip = 10.54 km (OTP)
    "res_time_scale": 1.0,
    "res_split": {"res_car": 0.3673, "res_moto": 0.5827, "res_none": 0.05},
    "tour_split": tourist_split(),                      # foreign 0.898, Thai 0.102 of tourist-days (MOTS 2568)
    "beta": {"tour_for": 0.05, "tour_thai": 0.05},     # tourists: F = exp(-beta t); fitted to the counts (calibrate.py)
    # base-year mode shares of motorised trips per segment
    "modes": {
        "res_car": {"car": 0.983, "moto": 0.015, "transit": 0.002},
        "res_moto": {"moto": 0.993, "car": 0.005, "transit": 0.002},
        "res_none": {"moto": 0.62, "car": 0.30, "taxi": 0.05, "transit": 0.03},   # lifts, motorbike taxis, songthaew
        # tourists: OTP visitor survey, Phuket, Feb 2567 (data/raw/otp_2567_phuket_visitor_modes.csv): taxi / app 25.0%,
        # rental vehicle 21.8%, public transport 18.8%, others (car and motorbike) 34.4%; not split by nationality.
        # Assumed (not in the survey): rental half car, half motorbike; "others" = own car for Thai tourists (most drive
        # in from nearby provinces) and hotel shuttle / tour-operator van for foreign tourists. README 3.4
        "tour_for": {"taxi": 0.25, "car": 0.109, "moto": 0.109, "transit": 0.188, "van": 0.344},
        "tour_thai": {"taxi": 0.25, "car": 0.453, "moto": 0.109, "transit": 0.188},
        # trips to / from the airport, piers and bus terminal (mostly tourists with luggage)
        "hub": {"taxi": 0.45, "van": 0.30, "car": 0.12, "transit": 0.08, "moto": 0.05},
    },
    "hub_split": {"tourist": 0.80, "resident": 0.20},    # airport ~90% tourists; piers ~95%; bus terminal mostly residents
    "hub_decay_km": 30.0,
    # persons per vehicle (driver included where the driver is a traveller): car 1.5 and motorbike 1.2 (assumed, typical
    # values for Thai cities); van 5.2 (public van) and transit 9.6 (small bus / songthaew)
    # from OTP 2011 Bangkok bridge counts (GIZ 2016 Table 3-20); taxi 1.8 passengers (assumed, tourist parties)
    "occ": {"car": 1.5, "moto": 1.2, "taxi": 1.8, "van": 5.2, "transit": 9.6},
    "deadhead": {"car": 1.0, "moto": 1.15, "taxi": 1.3, "van": 1.3, "transit": 1.0},
    # PCU: DOH table (passenger car <= 7 and > 7 seats 1.0, light truck 1.0, light / medium bus 1.5, heavy bus 2.1,
    # medium truck 2.1, heavy truck / trailers 2.5, motorcycle 0.333). transit = the base model's songthaew / pothong
    # (medium bus); hired = hired songthaew / tuk-tuk (light truck); truck = DOH 2568 Phuket mix of 6-wheel (37%) and
    # heavier (63%) trucks; external = DOH 402 km 11+206 vehicle mix (PCU per vehicle, motorcycles included)
    "pcu": {"car": 1.0, "moto": 0.333, "taxi": 1.0, "van": 1.0, "transit": 1.5, "hired": 1.0, "truck": 2.354, "external": 1.024},
    # 50% walk at this distance (logistic, scale 0.25 km). Residents: Siridhara and Wongchavalitkul (2018), Fig. 5-1 - Phuket residents
    # "hardly ever walk, at any distance" -> 0.4 km (only very short trips); tourists walk more (Fig. 5-3)
    "walk_km": {"res": 0.4, "tour": 0.8},
    "trucks_per_day": 30000,
    "external_veh_per_day": 30152,                # DOH 402 km 11.2 (Sarasin side), both directions
    "demand_scale": 1.0,
    # dense areas: road links whose midpoint lies in a zone with >= dense_te_km2 trip-ends a day per km2 (top quarter of
    # zones: Phuket Town, Patong, Kata-Karon, Chalong, Kathu, Rawai, Cherng Talay, Kamala, airport); their free-flow
    # speed x town_speed and capacity x town_cap (frontage, parking, side friction); fitted by speeds.py
    "dense_te_km2": 10000,
    "town_speed": 0.75,
    "town_cap": 0.85,
}
EXTERNAL = (8.2050, 98.3000)


def load_zones():
    """zones (data/zones.json) plus the external zone: positions and trip-ends by activity"""
    cells = json.loads((DATA / "zones.json").read_text(encoding="utf-8"))      # sim/zones.py
    lat = np.array([c["lat"] for c in cells] + [EXTERNAL[0]]); lon = np.array([c["lon"] for c in cells] + [EXTERNAL[1]])
    g = lambda k: np.array([c[k] for c in cells] + [0.0], float)
    Z = dict(lat=lat, lon=lon, residents=g("residents"), stay=g("tourist_stay"), attr=g("attractions"), food=g("food_night"),
             retail=g("retail"), services=g("services"), transport=g("transport"), pop=g("population"), edu=g("education"))
    return Z


def furness(P, A, F, it=40):
    """doubly-constrained gravity by iterative row/column scaling: rows sum to P, columns to A (scaled to sum(P))"""
    A = A * P.sum() / max(A.sum(), 1e-9)
    T = P[:, None] * A[None, :] * F
    for _ in range(it):
        r = T.sum(1); T *= np.where(r > 0, P / np.maximum(r, 1e-12), 0)[:, None]
        c = T.sum(0); T *= np.where(c > 0, A / np.maximum(c, 1e-12), 0)[None, :]
    r = T.sum(1); T *= np.where(r > 0, P / np.maximum(r, 1e-12), 0)[:, None]      # end on the production side
    return T


def walk_share(dkm, d50):
    """share of trips walked at distance dkm (logistic, 50% at d50 km)"""
    return 1.0 / (1.0 + np.exp((dkm - d50) / 0.25))


class Model:
    """four-step demand model of the base year: trips, modes, vehicles, PCU and equilibrium assignment"""
    def __init__(self, params=None):
        """load zones and the road network (with dense-area factors) for the given parameters"""
        self.p = json.loads(json.dumps(params or PARAMS))
        self.Z = load_zones(); n = len(self.Z["lat"]); self.n = n
        net = dict(np.load(DATA / "network.npz")); self.net = net
        net = self.dense_factors(net)
        self.G = assign.Graph(net, self.Z["lat"], self.Z["lon"])
        la, lo = self.Z["lat"], self.Z["lon"]
        cos0 = math.cos(math.radians(7.95))
        self.D = np.hypot((la[:, None] - la[None, :]) * 110.57, (lo[:, None] - lo[None, :]) * 111.32 * cos0)
        np.fill_diagonal(self.D, 0.35)

    def dense_factors(self, net):
        """flag road links in dense zones and apply the town speed / capacity factors (on a copy of the network)"""
        links = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
        mid = np.array([l["geom"][len(l["geom"]) // 2] for l in links])
        la, lo = self.Z["lat"][:-1], self.Z["lon"][:-1]
        dens = (self.Z["residents"] + self.Z["stay"] + self.Z["attr"] + self.Z["food"] + self.Z["retail"] + self.Z["services"]
                + self.Z["transport"])[:-1] / 0.737                    # H3 res-8 hexagon = 0.737 km2
        cos0 = math.cos(math.radians(7.95))
        d = np.hypot((mid[:, None, 0] - la[None, :]) * 110.57, (mid[:, None, 1] - lo[None, :]) * 111.32 * cos0)
        k = d.argmin(1)
        dense = (dens[k] >= self.p["dense_te_km2"]) & (d[np.arange(len(k)), k] <= 0.5)
        net = dict(net); self.dense = dense
        net["v0"] = np.where(dense, net["v0"] * self.p["town_speed"], net["v0"])
        net["cap"] = np.where(dense, net["cap"] * self.p["town_cap"], net["cap"])
        return net

    # ---- person trips a day by segment (Z x Z)
    def person_trips(self, skim):
        """person trips a day by segment (residents by purpose, tourists, hub trips) at the given travel-time skim"""
        p, Z = self.p, self.Z
        t = np.where(skim > 1e17, 1e4, skim); np.fill_diagonal(t, 4.0)          # intrazonal ~4 min
        tc = np.maximum(t * p.get("res_time_scale", 1.0), 1.0)
        out = {}
        # residents by purpose (OTP FY2566 Phuket model): productions at home for home-based purposes, at activity places
        # for NHB; attractions = workplaces (all non-home activity), schools, or shops/services/food/attractions
        work = Z["services"] + Z["retail"] + Z["food"] + Z["attr"] + Z["stay"] + Z["transport"]
        other = Z["services"] - Z["edu"] + Z["retail"] + Z["food"] + Z["attr"]
        PA = {"HBW": (Z["pop"], work), "HBE": (Z["pop"], Z["edu"]), "HBO": (Z["pop"], other), "NHB": (work, work)}
        R = np.zeros((self.n, self.n))
        for k, sh in p["res_purpose"].items():
            P, A = PA[k]; x1, x2 = p["res_impedance"][k]
            R += furness(P / P.sum() * p["res_trips_per_day"] * sh, A, tc ** x1 * np.exp(x2 * tc))
        for s, sh in p["res_split"].items():
            out[s] = R * sh * p["demand_scale"]
        tour_P = Z["stay"]
        tour_A = Z["attr"] + 0.5 * Z["food"] + 0.3 * Z["retail"]
        for s, sh in p["tour_split"].items():
            out[s] = furness(tour_P * sh, tour_A, np.exp(-p["beta"][s] * t)) * p["demand_scale"]
        # hub trips: each hub cell's transport trip-ends go to hotels (tourists) and homes (residents), weak distance decay;
        # half each way. Taken out of the hotel and home ends used above? No: those are trips of other purposes.
        H = np.zeros((self.n, self.n)); tr = Z["transport"]
        dec = np.exp(-self.D * 1.3 / p["hub_decay_km"])
        for w_, sh in ((Z["stay"], p["hub_split"]["tourist"]), (Z["residents"], p["hub_split"]["resident"])):
            g = w_[None, :] * dec                                      # hub i -> cell j
            g = g / np.maximum(g.sum(1, keepdims=True), 1e-12)
            H += (tr * sh)[:, None] * g / 2
        out["hub"] = (H + H.T) * p["demand_scale"]
        return out

    def vehicles(self, persons):
        """vehicle trips a day by mode (Z x Z) and PCU a day"""
        p = self.p
        veh = {m: np.zeros((self.n, self.n)) for m in p["occ"]}
        walk = {}
        for s, T in persons.items():
            w = walk_share(self.D, p["walk_km"]["res" if s.startswith("res") else "tour"]) if s != "hub" else np.zeros_like(self.D)
            np.fill_diagonal(w, 1.0)                                   # intrazonal: walk / not on the main roads
            walk[s] = float((T * w).sum())
            Tm = T * (1 - w)
            for m, sh in p["modes"][s].items():
                veh[m] += Tm * sh / p["occ"][m] * p["deadhead"][m] * p.get("veh_scale", {}).get(m, 1.0)
        return veh, walk

    def trucks(self, skim):
        """truck trips a day (gravity on retail, services and transport activity)"""
        Z, p = self.Z, self.p
        w = Z["retail"] + Z["services"] + 2 * Z["transport"]
        t = np.where(skim > 1e17, 1e4, skim)
        T = furness(w / w.sum() * p["trucks_per_day"] * p.get("truck_scale", 1.0), w, np.exp(-0.03 * t))
        np.fill_diagonal(T, 0)
        return T

    def external(self, skim):
        """trips a day to and from the external zone (the bridge to the mainland)"""
        Z, p = self.Z, self.p
        e = self.n - 1
        w = Z["residents"] + Z["stay"] + Z["services"] + Z["retail"] + Z["transport"]
        t = np.where(skim > 1e17, 1e4, skim)
        g = w * np.exp(-0.01 * t[e]); g[e] = 0
        X = np.zeros((self.n, self.n))
        X[e, :] = g / g.sum() * p["external_veh_per_day"] / 2; X[:, e] = g / g.sum() * p["external_veh_per_day"] / 2
        return X

    def pcu_od(self, veh, trucks, ext):
        """daily PCU OD from vehicles by mode, trucks and external trips"""
        p = self.p
        daily = sum(veh[m] * p["pcu"][m] for m in veh) + trucks * p["pcu"]["truck"] + ext * p["pcu"].get("external", 1.2)
        return daily

    def run(self, feedback=3, fw_iters=30, verbose=True):
        """run the demand model with feedback rounds of Frank-Wolfe assignment; sets flows, times and OD"""
        skim = self.G.skim()
        for k in range(feedback):
            persons = self.person_trips(skim)
            veh, walk = self.vehicles(persons)
            trucks = self.trucks(skim); ext = self.external(skim)
            od_peak = self.pcu_od(veh, trucks, ext) * self.p["peak"]
            np.fill_diagonal(od_peak, 0)
            x, t, skim_new, info = self.G.equilibrium(od_peak, iters=fw_iters)
            skim = skim_new if k == 0 else 0.5 * skim + 0.5 * skim_new      # MSA on skims
            if verbose:
                print(f" feedback {k}: PCU/h {od_peak.sum():,.0f}, FW {info}")
        self.persons, self.veh, self.trucks_od, self.ext_od, self.od_peak = persons, veh, trucks, ext, od_peak
        self.flow, self.time, self.skim, self.info = x, t, skim, info
        # class flows on links (final times, all-or-nothing per class with the same costs): for count comparison
        self.class_flow = {}
        for m in veh:
            f, _ = self.G.aon(veh[m] * self.p["peak"], t); self.class_flow[m] = f
        f, _ = self.G.aon(trucks * self.p["peak"], t); self.class_flow["truck"] = f
        f, _ = self.G.aon(ext * self.p["peak"], t); self.class_flow["external"] = f
        return self

    def summary(self):
        """peak-hour totals: PCU trips, PCU-km, travel time, delay and congestion"""
        G = self.G; R = G.nroad
        x, t = self.flow[:R], self.time[:R]
        vc = x / G.cap[:R]
        delay = G.delay(self.flow)
        tt = (x * t).sum() / 60
        pkm = (x * G.km[:R]).sum()
        return {"pcu_trips_peak_hour": round(float(self.od_peak.sum())), "pcu_km_peak": round(float(pkm)),
                "pcu_hours_peak": round(float(tt)), "pcu_hours_delay_peak": round(float(delay)),
                "links_vc_over_0.9": int((vc > 0.9).sum()), "km_vc_over_0.9": round(float(G.km[:R][vc > 0.9].sum()), 1),
                "max_vc": round(float(vc.max()), 2),
                "person_trips_per_day": {s: round(float(T.sum())) for s, T in self.persons.items()},
                "vehicle_trips_per_day": {m: round(float(v.sum())) for m, v in self.veh.items()},
                "mean_trip_min": {s: round(float((T * np.where(self.skim > 1e17, 0, self.skim)).sum() / T.sum()), 1) for s, T in self.persons.items()},
                "fw": self.info}

    def save(self, tag="base"):
        """save flows, times, OD and person trips as data/<tag>_*"""
        np.save(DATA / f"{tag}_flow.npy", self.flow); np.save(DATA / f"{tag}_time.npy", self.time)
        np.save(DATA / f"{tag}_od_peak.npy", self.od_peak)
        for s, T in self.persons.items():
            np.save(DATA / f"{tag}_persons_{s}.npy", T.astype(np.float32))
        np.savez_compressed(DATA / f"{tag}_class_flow.npz", **self.class_flow)
        (DATA / f"{tag}_summary.json").write_text(json.dumps({"params": self.p, "summary": self.summary()}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    import time
    t0 = time.time()
    M = Model().run()
    print(json.dumps(M.summary(), indent=1)); M.save()
    print(f"{time.time() - t0:.0f} s")
