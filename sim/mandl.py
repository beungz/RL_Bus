"""The same RL agent (graph policy + masked PPO, sim/rl.py) on the Mandl benchmark -> data/mandl_run_s<seed>/

    py RL_Bus/sim/mandl.py check                  evaluator checks: lower bound, literature route sets
    py RL_Bus/sim/mandl.py train [episodes] [--seed=1]

Mandl's Swiss network (Mandl 1980): 15 nodes, 21 links (travel times, minutes), symmetric demand 15,570 trips;
data from Arbex's TransitNetworkDesign repository (Mandl1; Ahern, Paz and Corry 2020, QUT, CC BY), in
data/raw/mandl/. Standard rules (Mumford 2013; Holliday and Dudek 2025): S = 6 routes, 2-8 stops each, no node
twice in a route, routes run both ways; a passenger takes the path of least time with a 5-minute penalty per
transfer; average trip time ATT = demand-weighted mean of that time over all OD pairs; operator cost = sum of the
route times, one way. d0, d1, d2 = % of demand with 0, 1, 2 transfers; d_un = the rest (more transfers or no path).
Reward: when a route is finished, the decrease of C = ATT with unserved pairs counted at 2 x the longest
shortest-path time (Holliday and Dudek's convention); the episode return is C(empty network) - C(final).
--improve=K: after the S routes, K improvement steps, each chosen by the policy: pick a node (the oldest route through
it is dropped), then build a new route; the reward is again the decrease of C, so a bad replacement costs reward.
No accept / reject rule: the policy alone decides (RL only, no search).
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, shortest_path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import rl  # noqa: E402

RAW = DATA / "raw" / "mandl"
S_ROUTES, MIN_STOPS, MAX_STOPS, TRANSFER = 6, 2, 8, 5.0
N_ACT_EXTRA = 2 + 5                                   # END, STOP and rl.Policy's 5 headway outputs (unused here)


def load():
    """Mandl's network: travel times (15 x 15), demand and node coordinates"""
    n = 15
    T = np.full((n, n), np.inf); np.fill_diagonal(T, 0)
    with open(RAW / "mandl1_links.txt") as f:
        for r in csv.DictReader(f):
            T[int(r["from"]) - 1, int(r["to"]) - 1] = float(r["travel_time"])
    D = np.zeros((n, n))
    with open(RAW / "mandl1_demand.txt") as f:
        for r in csv.DictReader(f):
            D[int(r["from"]) - 1, int(r["to"]) - 1] = float(r["demand"])
    xy = []
    with open(RAW / "mandl1_nodes.txt") as f:
        for r in csv.DictReader(f):
            xy.append((float(r["lat"]), float(r["lon"])))
    return T, D, np.array(xy)


class Mandl:
    """Mandl's benchmark: shortest paths and the standard ATT evaluation of a route set"""
    def __init__(self):
        """load the network and demand and compute all shortest paths"""
        self.T, self.D, self.xy = load()
        self.n = len(self.T)
        W = np.where(np.isfinite(self.T), self.T, 0)
        self.SP = shortest_path(csr_matrix(W), directed=True)
        self.big = 2 * self.SP.max()
        self.Dt = self.D.sum()

    def evaluate(self, routes):
        """routes: lists of node ids (0-based). -> dict ATT, C (with unserved penalty), d0..dun, operator cost"""
        n = self.n
        inst = [(k, v) for k, r in enumerate(routes) for v in r]   # stop instances
        m = len(inst); N = 2 * n + m                               # origin nodes, destination nodes, stop instances
        rows, cols, w = [], [], []
        def add(a, b, c):
            """add one directed edge (a -> b, cost c) to the transit graph"""
            rows.append(a); cols.append(b); w.append(c)
        off = 0
        for k, r in enumerate(routes):
            for p, v in enumerate(r):
                s = 2 * n + off + p
                add(v, s, TRANSFER)                                 # board (a transfer penalty, removed once)
                add(s, n + v, 0.0)                                  # alight to the destination copy
                if p + 1 < len(r):
                    t = self.T[v, r[p + 1]]
                    add(s, s + 1, t); add(s + 1, s, t)
            off += len(r)
        # transfers: alight at node v (destination copy) and board again from the origin copy of v
        for v in range(n):
            add(n + v, v, 0.0)
        G = csr_matrix((np.array(w) + 1e-9, (rows, cols)), shape=(N, N))
        dist, pred = dijkstra(G, directed=True, indices=np.arange(n), return_predecessors=True)
        tt = dist[:, n:2 * n] - TRANSFER
        ntr = np.full((n, n), -1)
        for o in range(n):
            for d in range(n):
                if d == o or not np.isfinite(dist[o, n + d]):
                    continue
                b = 0; x = n + d
                while x != o and x >= 0:
                    y = pred[o, x]
                    if y < n and x >= 2 * n:                        # an edge origin-copy -> stop: a boarding
                        b += 1
                    x = y
                ntr[o, d] = b - 1
        off_d = ~np.eye(n, dtype=bool)
        served = np.isfinite(tt) & off_d
        Dm = self.D * off_d
        att = float((Dm * np.where(served, tt, 0)).sum() / max((Dm * served).sum(), 1e-9))
        C = float((Dm * np.where(served, tt, self.big)).sum() / self.Dt)
        pct = lambda mask: float(100 * (Dm * mask).sum() / self.Dt)
        d0, d1, d2 = (pct(served & (ntr == k)) for k in (0, 1, 2))
        op = float(sum(self.T[a, b] for r in routes for a, b in zip(r, r[1:])))
        return {"ATT": att, "C": C, "d0": d0, "d1": d1, "d2": d2, "dun": 100 - d0 - d1 - d2, "operator_cost": op}


class Env:
    """route-building environment with the attributes sim/rl.observe reads"""
    def __init__(self, M, improve=0):
        """environment on Mandl's network; improve = drop-and-rebuild steps after the 6 routes"""
        self.M = M; self.C = C = M.n; self.improve = improve
        self.nb = [[j for j in range(C) if j != i and np.isfinite(M.T[i, j])] for i in range(C)]
        self.END, self.STOP, self.HW0 = C, C + 1, C + 2
        self.A = C + N_ACT_EXTRA
        z = np.zeros(C, bool); self.fam_start = [z, z, z]; self.fam_end = [z, z, z]
        self.budget = 1.0; self.cache = {}
        self.C_empty = M.evaluate([])["C"]

    def reset(self):
        """start a new episode with no routes; returns the action mask"""
        self.routes = []; self.cur = None; self.phase = "start"; self.fleet = 0; self.cost = self.C_empty; self.n_imp = 0
        return self.mask()

    def k(self):
        """number of routes built so far"""
        return len(self.routes)

    def mask(self):
        """legal actions in the current phase as a boolean array"""
        m = np.zeros(self.A, bool)
        if self.phase in ("start", "headway"):                # "headway" = drop phase (rl.observe's third phase slot)
            m[:self.C] = True
        else:
            r = self.cur["nodes"]
            if len(r) < MAX_STOPS:
                for v in self.nb[r[-1]]:
                    if v not in r:
                        m[v] = True
            if len(r) >= MIN_STOPS:
                m[self.END] = True
        return m

    def evaluate(self):
        """evaluation of the current routes (cached)"""
        key = tuple(tuple(r["nodes"]) for r in self.routes)
        if key not in self.cache:
            self.cache[key] = self.M.evaluate([list(r) for r in key])
        return self.cache[key]

    def network(self):
        """the routes as lists of 1-based node numbers"""
        return [[v + 1 for v in r["nodes"]] for r in self.routes]

    def step(self, a):
        """apply action a; returns (mask, reward, done)"""
        r = 0.0; done = False
        if self.phase == "headway":                          # drop the oldest route through node a
            k = next((i for i, x in enumerate(self.routes) if int(a) in x["nodes"]), 0)
            self.routes.pop(k); res = self.evaluate(); r = self.cost - res["C"]; self.cost = res["C"]
            self.phase = "start"; self.n_imp += 1
        elif self.phase == "start":
            self.cur = {"nodes": [int(a)], "km": 7.5}; self.phase = "extend"
        elif a == self.END:
            self.routes.append({"nodes": self.cur["nodes"]}); self.cur = None; self.phase = "start"
            res = self.evaluate(); r = self.cost - res["C"]; self.cost = res["C"]
            if self.k() >= S_ROUTES:
                if self.n_imp < self.improve:
                    self.phase = "headway"
                else:
                    done = True
        else:
            self.cur["nodes"].append(int(a)); self.cur["km"] += 7.5
        return self.mask(), r, done


def static_features(M):
    """node features for the policy: position, demand and degree"""
    lat, lon = M.xy[:, 0], M.xy[:, 1]
    dem = M.D.sum(1) + M.D.sum(0)
    x = np.stack([(lat - lat.mean()) / lat.std(), (lon - lon.mean()) / lon.std(), np.log1p(dem) / 8,
                  np.array([len([j for j in range(M.n) if j != i and np.isfinite(M.T[i, j])]) for i in range(M.n)]) / 5,
                  np.zeros(M.n), np.zeros(M.n), np.zeros(M.n)], 1)
    src, dst, ef = [], [], []
    for i in range(M.n):
        for j in range(M.n):
            if i != j and np.isfinite(M.T[i, j]):
                src.append(i); dst.append(j); ef.append([M.T[i, j] / 10, M.D[i, j] / 400, (M.D[i, j] + M.D[j, i]) / 800])
    return (torch.tensor(x, dtype=torch.float32), torch.tensor(src), torch.tensor(dst), torch.tensor(ef, dtype=torch.float32))


def check():
    """check the evaluator: the lower bound and the published route sets' ATT"""
    M = Mandl()
    D = M.D * ~np.eye(M.n, dtype=bool)
    print(f"demand {M.D.sum():.0f}; lower bound (all-pairs shortest path) ATT {float((D * M.SP).sum() / D.sum()):.4f} (published 10.0058)")
    sols = {}; cur = None
    for line in (RAW / "literature_solutions_for_mandl1_20181025.txt").read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line[0].isdigit() and "-" in line:
            sols[cur].append([int(v) - 1 for v in line.split("-")])
        elif not line.isdigit():
            cur = line; sols[cur] = []
    out = {}
    for nm, rs in sols.items():
        if len(rs) == S_ROUTES:
            e = M.evaluate(rs); out[nm] = e
            print(f"  {nm:48s} ATT {e['ATT']:6.2f}  d0 {e['d0']:6.2f} d1 {e['d1']:5.2f} d2 {e['d2']:5.2f} dun {e['dun']:5.2f}  op {e['operator_cost']:4.0f}")
    (DATA / "mandl_literature_check.json").write_text(json.dumps(out, indent=1))


def train(episodes=6000, seed=1, batch=16, improve=0):
    """train the agent on Mandl's benchmark (same policy and PPO as sim/rl.py) -> data/mandl_run_s<seed>/"""
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(1)
    out = DATA / (f"mandl_run_s{seed}" + (f"_imp{improve}" if improve else "")); out.mkdir(exist_ok=True)
    M = Mandl(); env = Env(M, improve)
    xs, src, dst, ef = static_features(M)
    pol = rl.Policy(xs.shape[1], ef.shape[1]); opt = torch.optim.Adam(pol.parameters(), lr=3e-4)
    best = {"ATT_cost": 1e9}; log = []; t0 = time.time(); ep = 0
    obs = lambda: rl.observe(env)
    while ep < episodes:
        buf = {k: [] for k in ("dyn", "g", "cur", "mask", "a", "logp", "v", "r", "done")}
        rets = []
        for _ in range(batch):
            m = env.reset(); done = False; R = 0.0
            while not done:
                dyn, g, cur = obs()
                with torch.no_grad():
                    lg, v = pol(xs, src, dst, ef, torch.tensor(dyn)[None], torch.tensor(g)[None], torch.tensor([cur]))
                lg = lg[0].masked_fill(~torch.tensor(m), -1e9)
                dist = torch.distributions.Categorical(logits=lg); a = int(dist.sample())
                for k_, x_ in (("dyn", dyn), ("g", g), ("cur", cur), ("mask", m), ("a", a), ("logp", float(dist.log_prob(torch.tensor(a)))), ("v", float(v))):
                    buf[k_].append(x_)
                m, r, done = env.step(a); R += r
                buf["r"].append(r); buf["done"].append(done)
            ep += 1; rets.append(R)
            res = env.evaluate()
            if res["C"] < best["ATT_cost"]:
                best = {"ATT_cost": res["C"], "episode": ep, "routes": env.network(), **res}
                (out / "best.json").write_text(json.dumps(best, indent=1))
        r = np.array(buf["r"]); v = np.array(buf["v"]); dn = np.array(buf["done"])
        adv = np.zeros_like(r); last = 0.0
        for t in range(len(r) - 1, -1, -1):
            nv = 0.0 if dn[t] else v[t + 1]
            last = r[t] + nv - v[t] + 0.95 * (0.0 if dn[t] else last); adv[t] = last
        ret = adv + v; adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        Dd = torch.tensor(np.array(buf["dyn"])); Gv = torch.tensor(np.array(buf["g"])); Cu = torch.tensor(buf["cur"])
        Mk = torch.tensor(np.array(buf["mask"])); A = torch.tensor(buf["a"]); LP = torch.tensor(buf["logp"])
        AD = torch.tensor(adv, dtype=torch.float32); RT = torch.tensor(ret, dtype=torch.float32)
        n = len(A)
        for _ in range(4):
            for idx in torch.randperm(n).split(256):
                lg, val = pol(xs, src, dst, ef, Dd[idx], Gv[idx], Cu[idx])
                lg = lg.masked_fill(~Mk[idx], -1e9); dist = torch.distributions.Categorical(logits=lg)
                ratio = torch.exp(dist.log_prob(A[idx]) - LP[idx])
                loss = (-torch.min(ratio * AD[idx], torch.clamp(ratio, 0.8, 1.2) * AD[idx]).mean()
                        + 0.5 * ((val - RT[idx]) ** 2).mean() - rl.ENT * dist.entropy().mean())
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 0.5); opt.step()
        row = {"episodes": ep, "mean_return": round(float(np.mean(rets)), 3), "max_return": round(float(np.max(rets)), 3),
               "best_ATT": round(best["ATT"], 3), "minutes": round((time.time() - t0) / 60, 1)}
        log.append(row)
        if len(log) % 20 == 0:
            print(row, flush=True)
    with open(out / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    torch.save(pol.state_dict(), out / "policy.pt")
    m = env.reset(); done = False                     # greedy network of the trained policy
    while not done:
        dyn, g, cur = obs()
        with torch.no_grad():
            lg, _ = pol(xs, src, dst, ef, torch.tensor(dyn)[None], torch.tensor(g)[None], torch.tensor([cur]))
        m, _, done = env.step(int(lg[0].masked_fill(~torch.tensor(m), -1e9).argmax()))
    greedy = {"routes": env.network(), **env.evaluate()}
    (out / "greedy.json").write_text(json.dumps(greedy, indent=1))
    print("best", {k: round(v, 2) for k, v in best.items() if isinstance(v, float)}, "\ngreedy", {k: round(v, 2) for k, v in greedy.items() if isinstance(v, float)})


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    seed = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--seed=")), 1))
    if args and args[0] == "check":
        check()
    else:
        imp = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--improve=")), 0))
        train(int(args[1]) if len(args) > 1 else 6000, seed, improve=imp)
