"""OD matrix estimation from the counts (spatial calibration) -> RL_Bus/data/od_factor.npy and the calibrated base year

    py RL_Bus/sim/odme.py [iterations]

Starts from the calibrated prior (calibrate.py: trip lengths and vehicle-class totals). Each iteration:
  1. for every OD pair, the count sites its equilibrium shortest path crosses (bit mask, numba);
  2. site ratio r = observed / modelled vehicles a day (DOH and DRR sites, clipped to [1/R_CLIP, R_CLIP]);
  3. OD factor *= (weighted geometric mean of r over the sites on its path) ^ DAMP (OD pairs crossing no site are left
     alone); the total factor stays within [F_MIN, F_MAX] of the prior, so the gravity pattern is only corrected, not
     replaced;
  4. the same factor applies to every segment and vehicle class of that OD pair (person trips included, so the bus
     model sees the calibrated demand); reassign.
The 2017 peak-hour PCU counts of Siridhara and Wongchavalitkul (2018) (town streets) are used too, scaled to 2025 (counts.GROWTH_2017_2025), compared
with the modelled peak-hour PCU. Weights: DOH by km post 1.0; relocated along the OSM route 0.6; DRR 0.4 (road
midpoints); 2017 town counts 0.5 (placed from landmark names). The floating-car speeds stay an independent check.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import assign  # noqa: E402
import calibrate as CB  # noqa: E402
import model as MD  # noqa: E402

DAMP, R_CLIP, F_MIN, F_MAX = 0.6, 4.0, 0.33, 3.0
W = {"by km post": 1.0, "km post along OSM route (RL_Bus)": 0.6, "road midpoint": 0.4, "approximate (landmark)": 0.5}


@njit(cache=True)
def _masks(orig_nodes, dest_nodes, n, off, adj, link_a, link_b, cost, site_of_link):
    """per OD pair, a bit mask of the count sites its shortest path crosses"""
    Z = orig_nodes.shape[0]
    out = np.zeros((Z, Z), np.uint64)
    dist = np.empty(n); pred = np.empty(n, np.int64); mask = np.zeros(n, np.uint64)
    for zo in range(Z):
        assign._dijkstra(orig_nodes[zo], n, off, adj, link_b, cost, dist, pred)
        order = np.argsort(dist)
        for i in range(n):
            mask[i] = 0
        for ii in range(n):
            v = order[ii]
            if dist[v] >= 1e17:
                break
            e = pred[v]
            if e < 0:
                continue
            m = mask[link_a[e]]
            s = site_of_link[e]
            if s >= 0:
                m = m | (np.uint64(1) << np.uint64(s))
            mask[v] = m
        for zd in range(Z):
            out[zo, zd] = mask[dest_nodes[zd]]
    return out


def site_flows(M, sites):
    """DOH / DRR: vehicles a day; 2017 town counts: PCU in the peak hour"""
    pk = M.p["peak"]
    tot = sum(M.class_flow[k] for k in M.class_flow)
    return np.array([float(M.flow[s["links"]].sum()) if s["source"] == "Mahidol 2017" else float(tot[s["links"]].sum()) / pk
                     for s in sites])


def reassign(M, F, fw_iters=25):
    """apply OD factor F to the model's fixed person trips, trucks and external; re-run the assignment"""
    p = M.p
    persons = {s: T * F for s, T in M.persons0.items()}
    veh, _ = M.vehicles(persons)
    trucks, ext = M.trucks0 * F, M.ext0 * F
    od = M.pcu_od(veh, trucks, ext) * p["peak"]; np.fill_diagonal(od, 0)
    x, t, skim, info = M.G.equilibrium(od, iters=fw_iters)
    M.persons, M.veh, M.trucks_od, M.ext_od, M.od_peak = persons, veh, trucks, ext, od
    M.flow, M.time, M.skim, M.info = x, t, skim, info
    M.class_flow = {}
    for m in veh:
        M.class_flow[m], _ = M.G.aon(veh[m] * p["peak"], t)
    M.class_flow["truck"], _ = M.G.aon(trucks * p["peak"], t)
    M.class_flow["external"], _ = M.G.aon(ext * p["peak"], t)
    return M


def main(iters=6):
    """OD matrix estimation: correct OD pairs crossing count points towards the counts (within bounds) -> data/odme.json"""
    p = json.loads((DATA / "base_params.json").read_text(encoding="utf-8"))
    counts = json.loads((DATA / "counts.json").read_text(encoding="utf-8"))
    sites = [c for c in counts if c["links"] and c["source"] in ("DOH", "DRR", "Mahidol 2017")]
    assert len(sites) <= 64
    M = MD.Model(p).run(feedback=2, fw_iters=25, verbose=False)
    M.persons0 = {s: T.copy() for s, T in M.persons.items()}; M.trucks0 = M.trucks_od.copy(); M.ext0 = M.ext_od.copy()
    G = M.G
    sol = np.full(G.L, -1, np.int64)
    for k, s in enumerate(sites):
        for e in s["links"]:
            sol[e] = k
    obs = np.array([s["pcu_peak_2025"] if s["source"] == "Mahidol 2017" else s["aadt"] for s in sites], float)
    w = np.array([W.get(s["located"], 0.5) for s in sites])
    F = np.ones((M.n, M.n))
    hist = []

    def report(tag):
        """print and return the fit to the counts at this stage"""
        rows = CB.evaluate(M, counts)
        st = {"DOH": CB.stats(rows, "model_total", "obs_total", ("DOH",)), "DRR": CB.stats(rows, "model_total", "obs_total", ("DRR",)),
              "Mahidol_peak_pcu_2025": CB.stats(rows, "model_pcu_peak", "obs_pcu_peak", ("Mahidol 2017",))}
        print(tag, json.dumps(st), flush=True)
        return rows, st

    rows, st = report("prior")
    hist.append({"iter": 0, "fit": st, "summary": M.summary()})
    for it in range(1, iters + 1):
        mod = site_flows(M, sites)
        r = np.clip(obs / np.maximum(mod, 1.0), 1 / R_CLIP, R_CLIP)
        lr = np.log(r) * w
        masks = _masks(G.orig, G.dest, G.n, G.off, G.adj, G.a, G.b, M.time, sol)
        num = np.zeros((M.n, M.n)); den = np.zeros((M.n, M.n))
        for k in range(len(sites)):
            on = (masks >> np.uint64(k)) & np.uint64(1)
            on = on.astype(bool)
            num[on] += lr[k]; den[on] += w[k]
        g = np.where(den > 0, np.exp(num / np.maximum(den, 1e-12)), 1.0) ** DAMP
        F = np.clip(F * g, F_MIN, F_MAX)
        reassign(M, F)
        rows, st = report(f"iter {it}")
        hist.append({"iter": it, "fit": st, "summary": M.summary(),
                     "od_factor": {"mean_weighted": round(float((F * M.persons0['res_moto']).sum() / M.persons0['res_moto'].sum()), 3),
                                   "p05": round(float(np.percentile(F, 5)), 2), "p95": round(float(np.percentile(F, 95)), 2)}})
    np.save(DATA / "od_factor.npy", F.astype(np.float32))
    M.save("base")
    ch = CB.checks(M); print(json.dumps(ch))
    at_bound = float(((F <= F_MIN + 1e-9) | (F >= F_MAX - 1e-9)).mean())
    (DATA / "odme.json").write_text(json.dumps({"params": {"DAMP": DAMP, "R_CLIP": R_CLIP, "F_MIN": F_MIN, "F_MAX": F_MAX, "weights": W},
                                                "history": hist, "checks": ch,
                                                "share_of_od_pairs_at_bounds": round(at_bound, 3), "points": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
