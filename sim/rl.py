"""RL agent for the trunk routes (phase 3): graph policy + masked PPO -> data/rl_run/

    py RL_Bus/sim/rl.py [episodes] [--seed=1] [--budget=200]      (output: data/rl_run_b<budget>/)

Policy (PyTorch, CPU): node features (static: position, trip-ends and resident / tourist demand within walking
distance, congestion weight of the roads at the node; dynamic: on the current route, the current node, on earlier
routes, in the family's start / end area) plus a global vector (route index, phase, length so far, fleet so far)
-> 3 rounds of message passing over the candidate graph with edge features (km, free-flow minutes, marginal delay
per PCU along the edge) -> scores: one per node (start or next node), END / STOP from the current node and the
pooled graph, 4 headway scores, and a value. Illegal actions are masked (sim/env.py).
PPO: GAE (gamma 1, lambda 0.95), clip 0.2, 4 epochs per batch of 16 episodes, entropy bonus 0.02.
Output: data/rl_run/log.csv (per batch), best.json (best network found, by fast reward), policy.pt,
ckpt.pt (optimizer state, torch RNG state and episode count, for resuming).

Resume a finished or stopped run and train on to a new total number of episodes:

    py RL_Bus/sim/rl.py 4000 --budget=150 --improve=6 --resume=rl_run_b150_imp6 [--out=rl_run_b150_imp6_ext]

--resume names the folder in data/ to continue from (policy.pt, best.json, log.csv, and ckpt.pt if it exists).
Output goes to --out (default: <resume folder>_ext), so the source run is never overwritten. Budget and
--improve must match the source run. Without ckpt.pt (runs started before it existed) the optimizer restarts.

--shape=mask|penalty: loops and branches over the limit are blocked (default) or penalised (sim/env.py);
--penalty=P sets the penalty in PCU-h per loop or branch over the limit (default 2).
A run whose policy collapses (see COLLAPSE_* below) stops with COLLAPSED.txt and exit code 3; --no_collapse_stop turns this off.

--device=cuda runs the policy network and PPO updates on the GPU (needs a CUDA build of torch). The evaluator stays
on the CPU, and actions are still sampled with the CPU RNG. Results differ slightly from a CPU run (floating point),
so a GPU run is not bit-comparable with a CPU run of the same seed. Default: --device=cpu, unchanged.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import bus  # noqa: E402
import env as E  # noqa: E402
import fast  # noqa: E402

OUT = DATA / "rl_run"
ENT = 0.02
H = 64
GD = 11                     # global vector: route index (5), phase (start / extend / headway / drop), km, fleet


def static_features(F, env):
    """node features (position, demand within 800 m, congestion weight, dense area) and edge features of the candidate graph"""
    C = F.C; Zn = F.Zn
    tot = sum(F.T[s] for s in bus.SEG_GROUP)
    res = sum(F.T[s] for s in ("res_car", "res_moto", "res_none")); tour = tot - res
    d = bus.KM(env.lat[:, None], env.lon[:, None], F.zla[None, :], F.zlo[None, :]) <= 0.8
    gen_res = d @ (res.sum(1) + res.sum(0)); gen_tour = d @ (tour.sum(1) + tour.sum(0))
    te = np.array([n["trip_ends"] for n in F.cg["nodes"]])
    cong = np.zeros(C)
    for e in F.cg["edges"]:
        w = F.mdelay[e["ab"]].sum() + F.mdelay[e["ba"]].sum()
        cong[e["a"]] += w; cong[e["b"]] += w
    x = np.stack([(env.lat - 7.95) / 0.15, (env.lon - 98.35) / 0.07, np.log1p(te) / 10, np.log1p(gen_res) / 12,
                  np.log1p(gen_tour) / 12, np.log1p(cong * 1000) / 8,
                  np.array([n["dense"] for n in F.cg["nodes"]], float)], 1)
    src, dst, ef = [], [], []
    for e in F.cg["edges"]:
        for a, b, k in ((e["a"], e["b"], "ab"), (e["b"], e["a"], "ba")):
            src.append(a); dst.append(b)
            ef.append([e["km_" + k] / 5, e["min_" + k] / 10, np.log1p(F.mdelay[e[k]].sum() * 1000) / 8])
    return (torch.tensor(x, dtype=torch.float32), torch.tensor(src), torch.tensor(dst), torch.tensor(ef, dtype=torch.float32))


def observe(env):
    """dynamic node features, global features and the current node for the policy"""
    C = env.C; k = env.k(); fam = min(k, len(E.FAMILIES) - 1)
    dyn = np.zeros((C, 5), np.float32)
    if env.cur:
        dyn[env.cur["nodes"], 0] = 1; dyn[env.cur["nodes"][-1], 1] = 1
    for r in env.routes:
        if r:
            dyn[r["nodes"], 2] += 1
    if k < len(E.FAMILIES):
        dyn[:, 3] = env.fam_start[fam]; dyn[:, 4] = env.fam_end[fam]
    g = np.zeros(GD, np.float32)
    g[min(k, 4)] = 1                                       # route index, 5th slot = route 5 or later
    g[5 + ["start", "extend", "headway", "drop"].index(env.phase)] = 1
    g[9] = (env.cur["km"] / E.MAX_KM) if env.cur else 0; g[10] = env.fleet / env.budget
    cur = env.cur["nodes"][-1] if env.cur else -1
    return dyn, g, cur


class Policy(nn.Module):
    """graph policy: 3 rounds of message passing, then heads for nodes, END / STOP, headways and the value"""
    def __init__(self, nx, ne):
        """layers for nx node features and ne edge features"""
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(nx + 5 + GD, H), nn.ReLU(), nn.Linear(H, H))
        self.msg = nn.ModuleList([nn.Linear(2 * H + ne, H) for _ in range(3)])
        self.upd = nn.ModuleList([nn.Linear(2 * H, H) for _ in range(3)])
        self.node_head = nn.Sequential(nn.Linear(2 * H + GD, H), nn.ReLU(), nn.Linear(H, 1))
        self.end_head = nn.Sequential(nn.Linear(2 * H + GD, H), nn.ReLU(), nn.Linear(H, 2))
        self.hw_head = nn.Sequential(nn.Linear(2 * H + GD, H), nn.ReLU(), nn.Linear(H, len(E.HEADWAYS)))
        self.value = nn.Sequential(nn.Linear(2 * H + GD, H), nn.ReLU(), nn.Linear(H, 1))

    def forward(self, xs, src, dst, ef, dyn, g, cur):
        """batched: dyn (B, C, 5), g (B, GD), cur (B,) -> logits (B, A), value (B,)"""
        Bn, C, _ = dyn.shape; dv = xs.device
        x = torch.cat([xs.expand(Bn, -1, -1), dyn, g[:, None, :].expand(-1, C, -1)], 2)
        h = self.inp(x)
        deg = torch.zeros(C, device=dv).index_add_(0, dst, torch.ones(len(dst), device=dv)).clamp(min=1)
        for m, u in zip(self.msg, self.upd):
            msg = torch.relu(m(torch.cat([h[:, src], h[:, dst], ef.expand(Bn, -1, -1)], 2)))
            agg = torch.zeros(Bn, C, H, device=dv).index_add_(1, dst, msg) / deg[None, :, None]
            h = torch.relu(u(torch.cat([h, agg], 2))) + h
        pool = h.mean(1)
        hc = torch.where((cur >= 0)[:, None], h[torch.arange(Bn, device=dv), cur.clamp(min=0)], torch.zeros(Bn, H, device=dv))
        gl = torch.cat([hc, pool, g], 1)
        nl = self.node_head(torch.cat([h, hc[:, None, :].expand(-1, C, -1), g[:, None, :].expand(-1, C, -1)], 2)).squeeze(2)
        logits = torch.cat([nl, self.end_head(gl), self.hw_head(gl)], 1)
        return logits, self.value(gl).squeeze(1)


# early policy collapse (route-shape runs, 30 Nov 2026): after COLLAPSE_MIN_EP episodes, if the last COLLAPSE_WINDOW
# episodes use on average less than COLLAPSE_SHARE of the fleet budget, write COLLAPSED.txt and exit with code 3.
# On by default; --no_collapse_stop turns it off. Same rule as tools/collapse_watch.py.
COLLAPSE_STOP, COLLAPSE_MIN_EP, COLLAPSE_WINDOW, COLLAPSE_SHARE = True, 600, 200, 0.20
EP_FIELDS = ["episode", "return", "value", "delay_saved_pcu_h", "pcu_trips_removed_peak", "pcu_km_removed_peak",
             "riders_day", "fleet", "routes", "loops_total", "loops_max", "branches_total", "branches_max", "penalty"]


def episode_row(env, ep, R):
    """one row of episodes.csv: the network's scores without any penalty (fast evaluator) and its route shape"""
    res = env.evaluate(); live = [r for r in env.routes if r]
    lo = [r.get("loops", 0) for r in live]; br = [r.get("branches", 0) for r in live]
    pen = (E.SHAPE_PENALTY * sum(max(0, a - E.MAX_LOOPS) + max(0, b - E.MAX_BRANCHES) for a, b in zip(lo, br))
           if E.SHAPE_RULES and E.SHAPE_MODE == "penalty" else 0.0)
    return [ep, round(R, 3), round(res["value"], 3), round(res["delay_saved_pcu_h"], 3), round(res.get("pcu_trips_removed_peak", 0.0), 1),
            round(res.get("pcu_km_removed_peak", 0.0), 1), round(res["riders_day"]), res["fleet"], len(live),
            sum(lo), max(lo, default=0), sum(br), max(br, default=0), round(pen, 2)]


def run(episodes=1500, seed=1, batch=16, budget=None, improve=0, resume=None, out=None, device="cpu"):
    """train with masked PPO; writes best.json, greedy.json, policy, checkpoint and logs to data/<out>/"""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    dev = torch.device(device)
    global OUT
    if budget:
        OUT = DATA / (f"rl_run_b{budget}" + (f"_imp{improve}" if improve else ""))
    if resume:
        SRC = DATA / resume
        OUT = DATA / (out or f"{resume}_ext")
        if OUT.resolve() == SRC.resolve():
            sys.exit("--out must differ from --resume, so the source run is kept")
    elif out:
        OUT = DATA / out
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    F = fast.Fast(); env = E.Env(F, budget, improve)
    xs, src, dst, ef = (t.to(dev) for t in static_features(F, env))
    pol = Policy(xs.shape[1], ef.shape[1]).to(dev); opt = torch.optim.Adam(pol.parameters(), lr=3e-4)
    best = {"return": -1e9}; log = []
    t0 = time.time(); ep = 0
    if resume:
        pol.load_state_dict(torch.load(SRC / "policy.pt", map_location=dev))
        best = json.loads((SRC / "best.json").read_text(encoding="utf-8"))
        with open(SRC / "log.csv", newline="") as f:
            log = [{k: (int(v) if k in ("episodes", "steps", "cache") else float(v)) for k, v in row.items()}
                   for row in csv.DictReader(f)]
        ep = log[-1]["episodes"]; t0 = time.time() - log[-1]["minutes"] * 60
        if (SRC / "ckpt.pt").exists():
            ck = torch.load(SRC / "ckpt.pt", map_location=dev, weights_only=False)
            if ck["episodes"] != ep:
                sys.exit(f"ckpt.pt is at episode {ck['episodes']} but log.csv at {ep}")
            opt.load_state_dict(ck["opt"]); torch.set_rng_state(ck["rng"].cpu())
            if dev.type == "cuda" and ck.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
            print(f"resumed {SRC.name} at episode {ep} (policy, optimizer, RNG)", flush=True)
        else:
            print(f"resumed {SRC.name} at episode {ep} (policy only; no ckpt.pt, optimizer restarts)", flush=True)
        if ep >= episodes:
            sys.exit(f"source run already has {ep} episodes; ask for more than that")
        (OUT / "best.json").write_text(json.dumps(best, indent=1, default=float), encoding="utf-8")
    fleets = []                         # every episode's fleet, for the collapse stop (this session's episodes only)
    # every episode's network: return (with any penalty) and its scores without penalty (weighted and straight sum)
    epf = OUT / "episodes.csv"; new = not epf.exists()
    epw = csv.writer(open(epf, "a", newline="", buffering=1)); epw.writerow(EP_FIELDS) if new else None
    while ep < episodes:
        buf = {k: [] for k in ("dyn", "g", "cur", "mask", "a", "logp", "v", "r", "done")}
        rets = []
        for _ in range(batch):
            m = env.reset(); done = False; R = 0.0
            while not done:
                dyn, g, cur = observe(env)
                with torch.no_grad():
                    lg, v = pol(xs, src, dst, ef, torch.tensor(dyn, device=dev)[None], torch.tensor(g, device=dev)[None],
                                torch.tensor([cur], device=dev))
                lg = lg[0].cpu().masked_fill(~torch.tensor(m), -1e9)       # sampling stays on the CPU RNG
                dist = torch.distributions.Categorical(logits=lg); a = int(dist.sample())
                buf["dyn"].append(dyn); buf["g"].append(g); buf["cur"].append(cur); buf["mask"].append(m)
                buf["a"].append(a); buf["logp"].append(float(dist.log_prob(torch.tensor(a)))); buf["v"].append(float(v))
                m, r, done = env.step(a); R += r
                buf["r"].append(r); buf["done"].append(done)
            ep += 1; rets.append(R); row_ = episode_row(env, ep, R); epw.writerow(row_); fleets.append(row_[7])
            if R > best["return"]:
                res = env.evaluate()
                best = {"return": R, "episode": ep, "network": env.network(), "fast": res}
                (OUT / "best.json").write_text(json.dumps(best, indent=1, default=float), encoding="utf-8")
        # GAE
        r = np.array(buf["r"]); v = np.array(buf["v"]); dn = np.array(buf["done"])
        adv = np.zeros_like(r); last = 0.0
        for t in range(len(r) - 1, -1, -1):
            nv = 0.0 if dn[t] else v[t + 1]
            delta = r[t] + nv - v[t]
            last = delta + 0.95 * (0.0 if dn[t] else last)
            adv[t] = last
        ret = adv + v
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        D = torch.tensor(np.array(buf["dyn"])); Gv = torch.tensor(np.array(buf["g"])); Cu = torch.tensor(buf["cur"])
        Mk = torch.tensor(np.array(buf["mask"])); A = torch.tensor(buf["a"]); LP = torch.tensor(buf["logp"])
        AD = torch.tensor(adv, dtype=torch.float32); RT = torch.tensor(ret, dtype=torch.float32)
        D, Gv, Cu, Mk, A, LP, AD, RT = (t.to(dev) for t in (D, Gv, Cu, Mk, A, LP, AD, RT))
        n = len(A)
        for _ in range(4):
            for idx in torch.randperm(n).split(256):
                idx = idx.to(dev)
                lg, val = pol(xs, src, dst, ef, D[idx], Gv[idx], Cu[idx])
                lg = lg.masked_fill(~Mk[idx], -1e9)
                dist = torch.distributions.Categorical(logits=lg)
                lp = dist.log_prob(A[idx]); ratio = torch.exp(lp - LP[idx])
                l1 = ratio * AD[idx]; l2 = torch.clamp(ratio, 0.8, 1.2) * AD[idx]
                loss = -torch.min(l1, l2).mean() + 0.5 * ((val - RT[idx]) ** 2).mean() - ENT * dist.entropy().mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 0.5); opt.step()
        row = {"episodes": ep, "mean_return": round(float(np.mean(rets)), 2), "max_return": round(float(np.max(rets)), 2),
               "best": round(best["return"], 2), "steps": n, "minutes": round((time.time() - t0) / 60, 1), "cache": len(env.cache)}
        log.append(row); print(row, flush=True)
        with open(OUT / "log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerows(log)
        torch.save({k: t.cpu() for k, t in pol.state_dict().items()}, OUT / "policy.pt")   # CPU tensors: portable
        if COLLAPSE_STOP and ep >= COLLAPSE_MIN_EP and len(fleets) >= COLLAPSE_WINDOW:      # early policy collapse
            share = sum(fleets[-COLLAPSE_WINDOW:]) / COLLAPSE_WINDOW / env.budget
            if share < COLLAPSE_SHARE:
                torch.save({"opt": opt.state_dict(), "rng": torch.get_rng_state(), "episodes": ep, "device": str(dev),
                            "cuda_rng": torch.cuda.get_rng_state() if dev.type == "cuda" else None}, OUT / "ckpt.pt")
                msg = (f"COLLAPSED at episode {ep}: last {COLLAPSE_WINDOW} episodes used {share:.0%} of the budget "
                       f"(threshold {COLLAPSE_SHARE:.0%} after {COLLAPSE_MIN_EP} episodes); training stopped")
                (OUT / "COLLAPSED.txt").write_text(msg + "\n", encoding="utf-8"); print(msg, flush=True)
                sys.exit(3)
        torch.save({"opt": opt.state_dict(), "rng": torch.get_rng_state(), "episodes": ep, "device": str(dev),
                    "cuda_rng": torch.cuda.get_rng_state() if dev.type == "cuda" else None}, OUT / "ckpt.pt")
    # greedy design with the trained policy
    m = env.reset(); done = False
    while not done:
        dyn, g, cur = observe(env)
        with torch.no_grad():
            lg, _ = pol(xs, src, dst, ef, torch.tensor(dyn, device=dev)[None], torch.tensor(g, device=dev)[None],
                        torch.tensor([cur], device=dev))
        a = int(lg[0].cpu().masked_fill(~torch.tensor(m), -1e9).argmax()); m, _, done = env.step(a)
    greedy = {"network": env.network(), "fast": env.evaluate()}
    (OUT / "greedy.json").write_text(json.dumps(greedy, indent=1, default=float), encoding="utf-8")
    print("greedy", greedy["fast"]["value"], "best", best["return"])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    seed = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--seed=")), 1))
    budget = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--budget=")), 0)) or None
    improve = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--improve=")), 0))
    resume = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--resume=")), None)
    out = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--out=")), None)
    device = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--device=")), "cpu")
    E.SHAPE_MODE = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--shape=")), E.SHAPE_MODE)
    assert E.SHAPE_MODE in ("mask", "penalty"), "--shape must be mask or penalty"
    E.SHAPE_PENALTY = float(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--penalty=")), E.SHAPE_PENALTY))
    if "--no_collapse_stop" in sys.argv:
        COLLAPSE_STOP = False
    print("route shape rules:", "off" if not E.SHAPE_RULES else E.SHAPE_MODE +
          (f", penalty {E.SHAPE_PENALTY} PCU-h per loop or branch over the limit" if E.SHAPE_MODE == "penalty" else "") +
          (f"; sides: each road side (directed road link) at most once per round trip, junction allowance {E.JUNCTION_KM} km, terminal turnaround <= {E.TERM_KM} km, loops <= {E.MAX_LOOPS}"
           f"{f'; one-way loop routes (free routes): tour {E.LOOP_MIN_KM}-{E.MAX_KM} km, no road link twice' if E.LOOP_ROUTES else ''}"
           if E.SIDE_RULE else
           f"; {'geometric' if E.SHAPE_GEOMETRIC else 'first version'}, loops <= {E.MAX_LOOPS}, branches <= {E.MAX_BRANCHES}"
           f"{f', return roads apart > {E.DIV_R} km count as a loop' if E.SHAPE_GEOMETRIC else ''}") +
          f"; directness {E.DIRECT} x + {E.DIRECT_SLACK} km",
          flush=True)
    run(int(args[0]) if args else 1500, seed, budget=budget, improve=improve, resume=resume, out=out, device=device)
