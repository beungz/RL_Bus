"""Fast bus network evaluator for RL training (phase 3) -> data/fast_cache.npz (built once)

    py RL_Bus/sim/fast.py            build the cache and time a sample evaluation
    py RL_Bus/sim/fast.py --check    compare with the full evaluator (sim/bus.py) on sample networks

A network is a list of routes on the candidate graph (sim/candidates.py): node sequence + headway; every route runs
both directions. Approximations of sim/bus.py (same parameters, constants, calibration and reference network):
- stops: the bus.py stop rule applied to every candidate edge (each direction) once, cached; a route's stops are its
  edges' stops in order; candidate nodes are always stops;
- transit time GT(o, d) = walk to a stop + half the headway + ride + walk from a stop, best route and direction, or
  with one transfer at a candidate node shared by two routes (+ the second half headway + the bus.py transfer
  penalty); transfers between nearby stops of different routes that share no node are not counted;
- route loads: each OD's riders are loaded on their best path (one route, or two legs) -> peak load per route,
  checked against capacity (bus.py cap_bus x buses an hour);
- mode choice: the bus.py logit per own mode with its constants and costs (new-service constants; the reference is
  the existing network), evaluated on the served OD pairs only;
- traffic: the PCU OD change is loaded on the base-year shortest paths (OD x link incidence, cached), buses are
  added to their links, and the delay is recomputed on every link with the BPR curve at the new flow (no re-routing);
  the linear version, reported as delay_saved_linear_pcu_h, changes each link's delay by its marginal delay:
      d delay = sum_l dx_l x (MC_l - t0_l) / 60,   MC_l = t_l + x_l dt_l/dx_l  (BPR: t0 (1 + 0.75 (x/c)^4) ... )
  so a PCU removed from a link at V/C 1.2 saves about 33 times one removed at V/C 0.5 (README section 6).
Reward terms returned: delay saved against the existing network (PCU-h, peak hour), riders, fleet, bus-km; and the
unweighted totals: PCU trips removed and net PCU-km removed in the peak hour (traffic removed minus buses added).
A route may carry "back": its own node list for the return direction (benchmark routes on one-way pairs), and
"back_paths": per return leg, its own road path (list of road links) or None for the candidate edge (route review);
RL routes
run both ways on the same nodes.
The planned LRT (Airport - Chalong, sim/lrt.py) can be added to every network evaluated here (with_lrt, off: the
LRT is used only to separate OTP's bus ridership from its cases): its stations
are candidate nodes, so bus routes calling there give bus - LRT transfers; it adds no PCU to the roads and no buses.
Boardings carry the bonus penalties of bus.quality_scheme (EV route Bmax - B_E, LRT Bmax - B_L).
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import assign  # noqa: E402
import bus  # noqa: E402

KMAX = 16          # stops reachable on foot from one zone (most reached first)


def build_incidence(B):
    """sparse (Zn*Zn) x R incidence of base-year shortest paths (base congested times)"""
    G = B.G; R = G.nroad; Zn = B.n - 1
    cost = B.time.copy()
    rows, cols = [], []
    dist = np.empty(G.n); pred = np.empty(G.n, np.int64)
    for o in range(Zn):
        assign._dijkstra(int(G.orig[o]), G.n, G.off, G.adj, G.b, cost, dist, pred)
        for d in range(Zn):
            if d == o:
                continue
            v = int(G.dest[d]); k = o * Zn + d
            while pred[v] >= 0 and v != G.orig[o]:
                li = int(pred[v])
                if li < R:
                    rows.append(k); cols.append(li)
                v = int(G.a[li])
    data = np.ones(len(rows), np.float32)
    return csr_matrix((data, (np.array(rows, np.int64), np.array(cols, np.int32))), shape=(Zn * Zn, R))


class Fast:
    """fast evaluator for training: same parameters as the full model, one transfer, base-year paths (no re-routing)"""
    def __init__(self, rebuild=False):
        """load the base year, candidate graph and reference network, and precompute the incidence and weights (rebuild: redo the cache)"""
        self.B = B = bus.Base(); G = B.G; self.R = R = G.nroad; self.Zn = Zn = B.n - 1
        self.cg = json.loads((DATA / "cand_graph.json").read_text(encoding="utf-8"))
        self.C = len(self.cg["nodes"])
        # reference (existing network) as in bus.main
        S = bus.scenarios(); self.existing = S["existing"]
        GT_ex = bus.skim_and_load(B, S["existing"])[0]
        self.share, _ = bus.fixed_route_shares(B, S["existing"])
        asc_cal = bus.calibrate_asc(B, GT_ex, bus.P["fare"], self.share)
        self.asc, self.pen = bus.quality_scheme(asc_cal)
        self.P_ref = bus.probs_modes(B, bus.skims(B, S["existing"], self.pen), self.asc, bus.P["fare"])
        self.T = {s: B.motor[s][:Zn, :Zn] for s in bus.SEG_GROUP}
        # utility pieces per segment and own mode: U_bus - U_priv,m = asc + b_t GT + b_f fare - U_priv,m
        # PCU (per day) removed per trip gained from own mode m (its weight, occupancy, deadhead, class factor, PCU)
        p = B.p; self.k0 = {}; self.wk = {}; self.pk = {}
        tr = np.nan_to_num(B.t_road[:Zn, :Zn], nan=999); km = B.km_road[:Zn, :Zn]
        self.dpcu_ref = np.zeros((Zn, Zn), np.float32)          # - PCU of the reference riders (added back where served)
        for s, g in bus.SEG_GROUP.items():
            c = bus.GROUPS[g]; self.k0[s] = []; self.wk[s] = []; self.pk[s] = []
            for (m, kind, w, a, b), P0 in zip(B.sub[s], self.P_ref[s]):
                upriv = c["b_time"] * tr + c["b_fare"] * (a + b * km)
                self.k0[s].append((self.asc[s] + c["b_fare"] * bus.P["fare"] - upriv).astype(np.float32))
                v = "transit" if m == "hired" else m
                pk = w / p["occ"][v] * p["deadhead"][v] * p.get("veh_scale", {}).get(v, 1.0) * p["pcu"][m]
                self.wk[s].append(w); self.pk[s].append(pk)
                self.dpcu_ref -= (P0 * self.T[s] * pk).astype(np.float32)
        # marginal delay per PCU on each road link (PCU-h), base equilibrium
        self.xfull = np.load(DATA / "base_flow.npy"); self.D0 = G.delay(self.xfull)
        x = self.xfull[:R]; t = B.time[:R]; t0 = G.t0[:R]; cap = G.cap[:R]
        mc = t0 * (1 + 0.15 * 5 * (x / cap) ** 4)              # d(x t)/dx for BPR(0.15, 4)
        self.mdelay = ((mc - t0) / 60).astype(np.float32)
        self.mdelay_total = ((mc - t0 + G.tsig[:R]) / 60).astype(np.float32)
        f = DATA / "fast_inc.npz"
        if f.exists() and not rebuild:
            z = np.load(f); self.inc = csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        else:
            t1 = time.time(); self.inc = build_incidence(B)
            np.savez_compressed(f, data=self.inc.data, indices=self.inc.indices, indptr=self.inc.indptr, shape=self.inc.shape)
            print(f"incidence built in {time.time() - t1:.0f} s, nnz {self.inc.nnz:,}")
        self.incT = self.inc.T.tocsr()
        # stops per candidate edge direction
        self.edge = {}
        for e in self.cg["edges"]:
            for a_, b_, key in ((e["a"], e["b"], "ab"), (e["b"], e["a"], "ba")):
                self.edge[(a_, b_)] = e[key]
        self._stops = {}
        zla, zlo = B.Z["lat"][:Zn], B.Z["lon"][:Zn]
        self.zla, self.zlo = zla, zlo
        self.wmin = 60 * bus.P["detour"] / bus.P["walk_kmh"] * bus.P["w_walk"]
        # existing network preload and reference delay terms
        self.pre_ex = bus.bus_preload(B, self.existing)[:R]
        # the LRT: stops and times per direction (as bus.py), stations -> candidate nodes
        self.lrt = bus.load_set("lrt")[0]
        cla = np.array([n["lat"] for n in self.cg["nodes"]]); clo = np.array([n["lon"] for n in self.cg["nodes"]])
        self.lrt_dirs = []
        for di in (0, 1):
            st = bus.lrt_stops(B, self.lrt, di)
            T = np.array([x["t"] for x in st]); T = T + np.arange(len(T)) * bus.P["dwell_s"] / 60
            LA = np.array([x["lat"] for x in st]); LO = np.array([x["lon"] for x in st])
            nodes = [int(bus.KM(cla, clo, y, x).argmin()) for y, x in zip(LA, LO)]
            self.lrt_dirs.append({"T": T, "LA": LA, "LO": LO, "nodes": nodes, "pos": list(range(len(T)))})
        self.with_lrt = False          # RL designs are bus-only; the LRT is used only to read OTP's cases (bus.py)

    def stops(self, a, b):
        """stops on candidate edge a -> b (excluding the end node b): (t minutes from a, lat, lon)"""
        k = (a, b)
        if k not in self._stops:
            st = bus.stops_on(self.B, self.edge[k])
            self._stops[k] = (np.array([s["t"] for s in st[:-1]]), np.array([s["lat"] for s in st[:-1]]),
                              np.array([s["lon"] for s in st[:-1]]), float(st[-1]["t"]), float(st[-1]["km"]))
        return self._stops[k]

    def stops_path(self, links):
        """stops on an explicit road path (a route's own leg, "back_paths"): as stops()"""
        k = ("path",) + tuple(links)
        if k not in self._stops:
            st = bus.stops_on(self.B, list(links))
            self._stops[k] = (np.array([s["t"] for s in st[:-1]]), np.array([s["lat"] for s in st[:-1]]),
                              np.array([s["lon"] for s in st[:-1]]), float(st[-1]["t"]), float(st[-1]["km"]))
        return self._stops[k]

    def route_dir(self, nodes, paths=None):
        """stops of a route direction: arrays t (cumulative minutes incl. dwell), lat, lon; links; km. paths: per leg,
        an explicit road path (list of road links) or None for the candidate edge's own path"""
        T, LA, LO, links, pos = [], [], [], [], []
        t0 = 0.0; km = 0.0; n_ = 0
        for j, (a, b) in enumerate(zip(nodes, nodes[1:])):
            own = paths[j] if paths and j < len(paths) and paths[j] else None
            t, la, lo, tend, kend = self.stops_path(own) if own else self.stops(a, b)
            pos.append(n_); n_ += len(t)
            T.append(t0 + t); LA.append(la); LO.append(lo); links += list(own) if own else self.edge[(a, b)]
            t0 += tend; km += kend
        pos.append(n_)
        n = self.cg["nodes"][nodes[-1]]
        T.append([t0]); LA.append([n["lat"]]); LO.append([n["lon"]])
        T = np.concatenate(T); LA = np.concatenate(LA); LO = np.concatenate(LO)
        T = T + np.arange(len(T)) * bus.P["dwell_s"] / 60
        return T, LA, LO, links, km, pos

    def access(self, LA, LO):
        """per zone, up to KMAX nearest stops within walking range: (index, minutes), -1 / inf padded"""
        d = bus.KM(self.zla[:, None], self.zlo[:, None], LA[None, :], LO[None, :])
        d = np.maximum(d, bus.P["walk_min_km"])
        d[d > bus.P["walk_max_km"]] = np.inf
        idx = np.argsort(d, axis=1)[:, :KMAX]
        w = np.take_along_axis(d, idx, axis=1) * self.wmin
        idx = np.where(np.isfinite(w), idx, -1)
        return idx.astype(np.int32), w.astype(np.float32)

    def gt_network(self, routes):
        """GT (Zn x Zn, inf where unserved) with at most one transfer, and the best path of every OD for loading"""
        Zn = self.Zn
        GT = np.full((Zn, Zn), np.inf, np.float32)
        BI = np.full((Zn, Zn), -1, np.int32); BJ = np.full((Zn, Zn), -1, np.int32)   # global boarding / alighting stop
        dirs = []; off = 0
        on = {}                                                 # candidate node -> routes calling there
        pen_ev, pen_lrt = bus.P.get("pen_ev", 0.0), bus.P.get("pen_lrt", 0.0)
        for k, r in enumerate(routes):
            for nodes, own in ([(r["nodes"], None)] if is_loop(r) else
                               ((r["nodes"], None), (r.get("back") or r["nodes"][::-1], r.get("back_paths") if r.get("back") else None))):
                T, LA, LO, links, km, pos = self.route_dir(nodes, own)
                fold = None; tour_T = T[-1]
                if is_loop(r):
                    # one-way loop: riders may ride on past the start (wrap-around, after the terminus layover). The
                    # tour's stops are listed twice (the second time without the start), so a ride from a stop to an
                    # earlier one is a ride forward into the second copy; loads on both copies of a stretch are added
                    # up (fold) before the capacity limit. Fleet, bus-km and bus PCU count the tour once.
                    n1 = len(T)
                    T, LA, LO, _, _, pos = self.route_dir(nodes + nodes[1:-1])
                    T[n1:] += tour_T * bus.P["layover"]
                    g = np.arange(len(T) - 1); fold = np.where(g < n1 - 1, g, g - (n1 - 1))
                    nodes = nodes + nodes[1:-1]
                idx, w = self.access(LA, LO)
                d = {"T": T, "links": links, "km": km, "hw": r["headway"], "nstops": len(T), "off": off, "idx": idx, "w": w,
                     "route": k, "nodes": nodes, "pos": pos, "pen": pen_ev, "fold": fold, "tour_T": float(tour_T)}
                _gt_dir(idx, w, T.astype(np.float32), np.float32(r["headway"] / 2 * bus.P["w_wait"] + pen_ev), np.int32(off), GT, BI, BJ)
                dirs.append(d); off += len(T)
            for n in r["nodes"] + (r.get("back") or []):
                on.setdefault(n, set()).add(k)
        if self.with_lrt:
            k = len(routes); hw = self.lrt["headway_min"]
            for L in self.lrt_dirs:
                idx, w = self.access(L["LA"], L["LO"])
                d = {"T": L["T"], "links": [], "km": 0.0, "hw": hw, "nstops": len(L["T"]), "off": off, "idx": idx, "w": w,
                     "route": k, "nodes": L["nodes"], "pos": L["pos"], "pen": pen_lrt}
                _gt_dir(idx, w, L["T"].astype(np.float32), np.float32(hw / 2 * bus.P["w_wait"] + pen_lrt), np.int32(off), GT, BI, BJ)
                dirs.append(d); off += len(L["T"])
                for n in L["nodes"]:
                    on.setdefault(n, set()).add(k)
        S = off
        dir_of = np.zeros(S, np.int32); Tg = np.zeros(S, np.float32)
        for q, d in enumerate(dirs):
            dir_of[d["off"]:d["off"] + d["nstops"]] = q; Tg[d["off"]:d["off"] + d["nstops"]] = d["T"]
        tn = sorted(n for n, ks in on.items() if len(ks) >= 2)  # transfer nodes
        BN = np.full((Zn, Zn), -1, np.int32)
        POS = np.full((len(dirs), max(len(tn), 1)), -1, np.int32)
        Aarg = np.zeros((1, 1), np.int32); Earg = np.zeros((1, 1), np.int32)
        if tn:
            ti = {n: k for k, n in enumerate(tn)}
            for q, d in enumerate(dirs):
                for n, p_ in zip(d["nodes"], d["pos"]):
                    if n in ti and POS[q, ti[n]] < 0:               # first call (a loop lists its nodes twice)
                        POS[q, ti[n]] = d["off"] + p_
            A = np.full((Zn, len(tn)), np.inf, np.float32); Aarg = np.full((Zn, len(tn)), -1, np.int32)
            E = np.full((len(tn), Zn), np.inf, np.float32); Earg = np.full((len(tn), Zn), -1, np.int32)
            for q, d in enumerate(dirs):
                _node_legs(d["idx"], d["w"], Tg, np.int32(d["off"]), POS[q], np.float32(d["hw"] / 2 * bus.P["w_wait"]),
                           np.float32(bus.P["transfer_min"]), np.float32(d["pen"]), A, Aarg, E, Earg)
            _transfer(A, E, GT, BN)
        GT[np.arange(Zn), np.arange(Zn)] = np.inf
        return GT, dirs, {"BI": BI, "BJ": BJ, "BN": BN, "Aarg": Aarg, "Earg": Earg, "POS": POS, "dir_of": dir_of, "S": S}

    def evaluate(self, routes):
        """routes: [{"nodes": [candidate ids], "headway": minutes}] -> dict of results (fast approximation)"""
        B = self.B; p = B.p; Zn = self.Zn
        GT, dirs, paths = self.gt_network(routes)
        served = np.isfinite(GT); oi, di = np.nonzero(served); gt = GT[oi, di]
        rd = np.zeros(len(oi), np.float32); pc = np.zeros(len(oi), np.float32); rseg = {}
        for s, g in bus.SEG_GROUP.items():
            bt = bus.GROUPS[g]["b_time"]; T = self.T[s][oi, di]; rs = np.zeros(len(oi), np.float32)
            for k0, w, pk in zip(self.k0[s], self.wk[s], self.pk[s]):
                pb = 1 / (1 + np.exp(-np.clip(k0[oi, di] + bt * gt, -50, 50)))
                rs += w * pb * T; pc += pk * pb * T
            rseg[s] = rs; rd += rs
        RD = np.zeros((Zn, Zn), np.float32); RD[oi, di] = rd
        args = (paths["BI"], paths["BJ"], paths["BN"], paths["Aarg"], paths["Earg"], paths["POS"], paths["dir_of"])
        # stop loads of the demand (every predicted rider): the env shortens the headways of routes above capacity
        diff = np.zeros(paths["S"] + 1, np.float64)
        ntr = _load_paths(RD, *args, diff)
        load_dem = fold_loads(dirs, np.cumsum(diff)[:-1])
        # capacity limit, as bus.capacity_restraint: each stretch (leaving a stop) holds at most its peak-hour capacity;
        # an OD pair keeps the smallest factor on its path, the rest stay in their own mode; factors updated from the
        # carried load until they settle
        capg = np.full(paths["S"], np.inf)
        for d in dirs:
            if d["route"] < len(routes):
                capg[d["off"]:d["off"] + d["nstops"] - 1] = 60.0 / d["hw"] * bus.P["cap_bus"]
        fod = np.ones((Zn, Zn), np.float32); load = load_dem
        if bus.P.get("capacity_limit", True):
            fseg = np.ones(paths["S"]); peak = load_dem * p["peak"]
            for _ in range(10):
                if float(np.maximum(peak - capg, 0).sum()) < 1.0 and np.all((fseg >= 1) | (peak >= 0.99 * capg)):
                    break
                fseg = np.where(peak > 0, np.minimum(1.0, fseg * capg / np.maximum(peak, 1e-9)), 1.0)
                fod = _od_factor_paths(*args, fseg)
                diff = np.zeros(paths["S"] + 1, np.float64)
                ntr = _load_paths(RD * fod, *args, diff)
                load = fold_loads(dirs, np.cumsum(diff)[:-1]); peak = load * p["peak"]
        f_s = fod[oi, di]
        seg = {s: float((rs * f_s).sum()) for s, rs in rseg.items()}
        riders = sum(seg.values()); riders_demand = float(rd.sum())
        dpcu = self.dpcu_ref.copy(); dpcu[oi, di] += pc * f_s
        dx = self.incT @ (dpcu.ravel() * p["peak"])            # PCU/h removed from each link
        pre = np.zeros(self.R)
        fleet = 0; buskm = 0.0
        for d in dirs:
            pre[d["links"]] += 60.0 / d["hw"] * bus.P["pcu_bus"]
        for k, r in enumerate(routes):
            ds = [d for d in dirs if d["route"] == k]                # a loop has one direction, other routes two
            cycle = sum(d["tour_T"] for d in ds) * (1 + bus.P["layover"])
            fleet += math.ceil(cycle / r["headway"])
            trips = bus.P["peak_hours"] * 60 / r["headway"] + bus.P["offpeak_hours"] * 60 / (2 * r["headway"])
            buskm += sum(d["km"] for d in ds) * trips
        dbus = pre - self.pre_ex
        saved_lin = float((dx * self.mdelay).sum() - (dbus * self.mdelay).sum())
        # exact BPR delay on each link at the new flow (paths fixed: no re-routing), so the delay added by buses on a
        # jammed link grows with (V/C)^4 as in the full model, not linearly
        xn = self.xfull.copy(); xn[:self.R] = np.maximum(self.xfull[:self.R] - dx + dbus, 0.0)
        saved = float(self.D0 - self.B.G.delay(xn))
        km = self.B.G.km[:self.R]
        pcu_km = float((dx * km).sum() - (dbus * km).sum())     # unweighted: net PCU-km removed, peak hour
        # route loads: peak load per route (both directions), of the demand (peak_load: what the env compares with
        # capacity to shorten headways) and of the carried riders (overload_pax_h: what is still above capacity)
        peak_load = [0.0] * (len(routes) + 1); peak_car = [0.0] * (len(routes) + 1)
        for d in dirs:
            sl = slice(d["off"], d["off"] + d["nstops"])
            peak_load[d["route"]] = max(peak_load[d["route"]], float(load_dem[sl].max()) * p["peak"])
            peak_car[d["route"]] = max(peak_car[d["route"]], float(load[sl].max()) * p["peak"])
        lrt_peak = peak_load.pop(); peak_car.pop()
        lrt_board = float(sum(diff[d["off"]:d["off"] + d["nstops"]].clip(min=0).sum() for d in dirs if d["route"] == len(routes))) if self.with_lrt else 0.0
        cap = [60.0 / r["headway"] * bus.P["cap_bus"] for r in routes]
        return {"delay_saved_pcu_h": saved, "riders_day": float(riders), "riders_demand_day": riders_demand,
                "segments": seg, "fleet": fleet, "bus_km_day": buskm, "peak_load_carried": peak_car,
                "pcu_trips_removed_peak": float(dpcu.sum() * p["peak"]), "pcu_km_removed_peak": pcu_km, "delay_saved_linear_pcu_h": saved_lin,
                "served_od_share": float(served.mean()), "transfers_day": float(ntr), "peak_load": peak_load, "capacity": cap,
                "overload_pax_h": float(sum(max(0.0, l - c) for l, c in zip(peak_car, cap))),
                "lrt_peak_load": lrt_peak, "lrt_boardings_day": lrt_board}


def is_loop(r):
    """a one-way loop route: its node list ends where it starts (sim/env.py closes a loop at its start node)"""
    ns = r["nodes"]
    return len(ns) >= 3 and ns[0] == ns[-1]


def fold_loads(dirs, load):
    """loop routes list their stops twice (wrap-around); the load leaving a stop is the sum over both copies"""
    if not any(d.get("fold") is not None for d in dirs):
        return load
    load = load.copy()
    for d in dirs:
        fd = d.get("fold")
        if fd is not None:
            s = slice(d["off"], d["off"] + d["nstops"] - 1)
            tot = np.zeros(int(fd.max()) + 1); np.add.at(tot, fd, load[s]); load[s] = tot[fd]
    return load


@njit(parallel=True, cache=True)
def _gt_dir(idx, w, T, wait, off, GT, BI, BJ):
    """one route direction: GT[o, d] = min over stops i < j reachable from o and d of w[o,i] + T[j] - T[i] + wait + w[d,j]"""
    Zn, K = idx.shape
    for o in prange(Zn):
        if idx[o, 0] < 0:
            continue
        for d in range(Zn):
            if idx[d, 0] < 0 or d == o:
                continue
            best = GT[o, d]; bi = -1; bj = -1
            for a in range(K):
                i = idx[o, a]
                if i < 0:
                    break
                for b in range(K):
                    j = idx[d, b]
                    if j < 0:
                        break
                    if j > i:
                        v = w[o, a] + T[j] - T[i] + wait + w[d, b]
                        if v < best:
                            best = v; bi = i; bj = j
            if bi >= 0:
                GT[o, d] = best; BI[o, d] = bi + off; BJ[o, d] = bj + off


@njit(cache=True)
def _node_legs(idx, w, Tg, off, pos, wait, pen, qp, A, Aarg, E, Earg):
    """one route direction: A[o, n] best time from zone o to transfer node n (walk, service-quality term qp, wait,
    ride); E[n, d] from node n to zone d (transfer penalty, wait, ride, walk; no quality term: paid once a trip).
    Tg: global stop times; pos[n]: global stop of node n on this direction"""
    Zn, K = idx.shape
    for n in range(len(pos)):
        p = pos[n]
        if p < 0:
            continue
        for o in range(Zn):
            for a in range(K):
                i = idx[o, a]
                if i < 0:
                    break
                gi = i + off
                if gi < p:
                    v = w[o, a] + qp + wait + Tg[p] - Tg[gi]
                    if v < A[o, n]:
                        A[o, n] = v; Aarg[o, n] = gi
                elif gi > p:
                    v = pen + wait + Tg[gi] - Tg[p] + w[o, a]
                    if v < E[n, o]:
                        E[n, o] = v; Earg[n, o] = gi


@njit(parallel=True, cache=True)
def _transfer(A, E, GT, BN):
    """GT[o, d] = min(single ride, min over transfer nodes n of A[o, n] + E[n, d])"""
    Zn, N = A.shape
    for o in prange(Zn):
        for d in range(Zn):
            if d == o:
                continue
            best = GT[o, d]; bn = -1
            for n in range(N):
                v = A[o, n] + E[n, d]
                if v < best:
                    best = v; bn = n
            if bn >= 0:
                GT[o, d] = best; BN[o, d] = bn


@njit(cache=True)
def _load_paths(RD, BI, BJ, BN, Aarg, Earg, POS, dir_of, diff):
    """daily riders RD on their best paths -> diff of stop loads (cumulative sum = load leaving each stop); transfers"""
    Zn = RD.shape[0]; ntr = 0.0
    for o in range(Zn):
        for d in range(Zn):
            r = RD[o, d]
            if r <= 0:
                continue
            n = BN[o, d]
            if n >= 0:
                i = Aarg[o, n]; t1 = POS[dir_of[i], n]; j = Earg[n, d]; t2 = POS[dir_of[j], n]
                diff[i] += r; diff[t1] -= r; diff[t2] += r; diff[j] -= r; ntr += r
            elif BI[o, d] >= 0:
                diff[BI[o, d]] += r; diff[BJ[o, d]] -= r
    return ntr


@njit(cache=True)
def _od_factor_paths(BI, BJ, BN, Aarg, Earg, POS, dir_of, fseg):
    """capacity limit: share of each OD pair's riders that fits = smallest factor fseg over the stretches of its best
    path (fseg[g]: the stretch leaving global stop g; a leg from stop i to stop j rides stretches i .. j-1)"""
    Zn = BI.shape[0]
    out = np.ones((Zn, Zn), np.float32)
    for o in range(Zn):
        for d in range(Zn):
            n = BN[o, d]
            if n >= 0:
                i = Aarg[o, n]; t1 = POS[dir_of[i], n]; j = Earg[n, d]; t2 = POS[dir_of[j], n]
                v = 1.0
                for g in range(i, t1):
                    if fseg[g] < v:
                        v = fseg[g]
                for g in range(t2, j):
                    if fseg[g] < v:
                        v = fseg[g]
                out[o, d] = v
            elif BI[o, d] >= 0:
                v = 1.0
                for g in range(BI[o, d], BJ[o, d]):
                    if fseg[g] < v:
                        v = fseg[g]
                out[o, d] = v
    return out


def sample_network(F, rng, k=3, length=12):
    """random walks on the candidate graph (for timing and checks)"""
    nb = {i: [] for i in range(F.C)}
    for e in F.cg["edges"]:
        nb[e["a"]].append(e["b"]); nb[e["b"]].append(e["a"])
    routes = []
    for _ in range(k):
        n = int(rng.integers(F.C)); path = [n]
        for _ in range(length):
            opts = [x for x in nb[path[-1]] if x not in path]
            if not opts:
                break
            path.append(int(rng.choice(opts)))
        routes.append({"nodes": path, "headway": int(rng.choice([10, 15]))})
    return routes


def to_full(F, routes, with_lrt=None):
    """candidate-graph routes -> bus.py route dicts (+ the LRT, as in the fast evaluation)"""
    out = [F.lrt] if (F.with_lrt if with_lrt is None else with_lrt) else []
    for k, r in enumerate(routes):
        back = r.get("back") or r["nodes"][::-1]
        fwd = [l for a, b in zip(r["nodes"], r["nodes"][1:]) for l in F.edge[(a, b)]]
        bp = r.get("back_paths") if r.get("back") else None             # a return's own road paths, per leg
        bwd = [] if is_loop(r) else [l for j, (a, b) in enumerate(zip(back, back[1:]))
                                     for l in (bp[j] if bp and j < len(bp) and bp[j] else F.edge[(a, b)])]
        out.append({"route": r.get("route", f"R{k + 1}"), "name": r.get("name", f"agent route {k + 1}"), "headway_min": r["headway"],
                    "loop": r.get("loop", False) or is_loop(r), "wrap": is_loop(r), "dirs": [fwd, bwd]})
    return out


def main():
    """time the fast evaluator on random networks and, with --check, compare it with the full model"""
    F = Fast(rebuild="--rebuild" in sys.argv)
    rng = np.random.default_rng(1)
    nets = [sample_network(F, rng, k=k, length=L) for k, L in ((3, 15), (4, 12), (5, 20))]
    F.evaluate(nets[0])
    t1 = time.time()
    for n in nets:
        F.evaluate(n)
    print(f"fast evaluation: {(time.time() - t1) / len(nets) * 1000:.0f} ms per network")
    if "--check" in sys.argv:
        B = F.B
        ref = bus.evaluate(B, F.existing, F.asc, F.P_ref, "existing", F.share, F.pen)
        for n in nets:
            fr = F.evaluate(n)
            full = bus.evaluate(B, to_full(F, n), F.asc, F.P_ref, "check", F.share, F.pen)
            print(f"  fast: riders {fr['riders_day']:8.0f}  delay saved {fr['delay_saved_pcu_h']:7.1f}  fleet {fr['fleet']:3d}   "
                  f"full: riders {full['riders_day']:8.0f}  delay saved {ref['delay_pcu_h_peak'] - full['delay_pcu_h_peak']:7.1f}  fleet {full['fleet']:3d}")


if __name__ == "__main__":
    main()
