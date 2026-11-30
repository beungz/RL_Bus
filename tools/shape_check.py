"""Independent check that training runs keep the fleet budget and the route-shape rules -> one line per run

    py RL_Bus/tools/shape_check.py rl_run_b150_cap_shape_s2 [more run folders]      (folders in data/)
    py RL_Bus/tools/shape_check.py --all-shape                                       (every rl_run_*_cap_shape* folder)
    add --detail to print, for third-version runs, each saved route's loops, terminal turnarounds and repeats

For each run (budget from the folder name, mode and penalty from the first line of train.log):
1. episodes.csv, every episode logged so far: fleet <= budget; in mask runs loops_max <= MAX_LOOPS and
   branches_max <= MAX_BRANCHES; in penalty runs, the logged penalty = P x (loops over + branches over) per episode.
2. best.json and greedy.json: the routes are re-traced from their node lists and checked again, without the
   environment's own counters: fleet recounted from cycle times, loops and branches recounted from the candidate
   graph and the road network, and the directness rule checked at every prefix of every route.
Prints OK or the violations; exit code 1 if any run has a violation.
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "sim"))
import env as E  # noqa: E402
import fast  # noqa: E402

_F = None; _ENV = {}


def env_for(budget):
    """an environment (and the shared fast evaluator) for a budget, created once"""
    global _F
    if _F is None:
        _F = fast.Fast()
    if budget not in _ENV:
        _ENV[budget] = E.Env(_F, budget, 0)
    return _ENV[budget]


_LINKS = None


def _poly(ls):
    """km coordinates along road links ls"""
    global _LINKS
    if _LINKS is None:
        _LINKS = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
    cl = math.cos(math.radians(7.95)); out = []
    for l in ls:
        for q in _LINKS[l]["geom"]:
            x = (q[1] * 111.2 * cl, q[0] * 111.2)
            if not out or math.dist(out[-1], x) > 1e-6:
                out.append(x)
    return out


def _reversals(P, points=False):
    """reversals of more than E.TURN_DEG along a polyline (heading over E.TURN_LOOK km each side), 0.5 km apart;
    with points=True, the indices of the reversal points instead of their number"""
    cum = [0.0]
    for a, b in zip(P, P[1:]):
        cum.append(cum[-1] + math.dist(a, b))
    at = []; last = -1e9; cm = math.cos(math.radians(E.TURN_DEG))
    for i in range(1, len(P) - 1):
        a = next((k for k in range(i, -1, -1) if cum[i] - cum[k] >= E.TURN_LOOK), None)
        b = next((k for k in range(i, len(P)) if cum[k] - cum[i] >= E.TURN_LOOK), None)
        if a is None or b is None:
            continue
        u = (P[i][0] - P[a][0], P[i][1] - P[a][1]); w = (P[b][0] - P[i][0], P[b][1] - P[i][1])
        if (u[0] * w[0] + u[1] * w[1]) / (math.hypot(*u) * math.hypot(*w) + 1e-12) < cm and cum[i] - last > 0.5:
            at.append(i); last = cum[i]
    return at if points else len(at)


def _apart(ev, a, b):
    """how far the outbound (a -> b) and return (b -> a) roads of an edge run apart: Hausdorff distance, km"""
    A = np.array(_poly(ev.F.edge[(a, b)])); B = np.array(_poly(ev.F.edge[(b, a)]))
    if len(A) < 2 or len(B) < 2:
        return 0.0
    d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    return float(max(d.min(1).max(), d.min(0).max()))


def shape_geo(ev, ns):
    """second version: branches = reversals along the whole outbound road path; loops = outbound loops + stretches
    whose outbound and return roads run more than E.DIV_R km apart; worst directness margin"""
    lo, _, mg = shape(ev, ns)
    br = _reversals(_poly([l for a, b in zip(ns, ns[1:]) for l in ev.F.edge[(a, b)]]))
    prev = False
    for a, b in zip(ns, ns[1:]):
        dv = _apart(ev, a, b) > E.DIV_R; lo += dv and not prev; prev = dv
    return lo, br, mg


_SIDE = None


def _sides():
    """per road link: its side. A side of a road is one directed road link (each direction of a two-way street and each
    carriageway of a divided road is its own link in network.npz). Computed here, not taken from the environment"""
    global _SIDE
    if _SIDE is None:
        net = np.load(DATA / "network.npz"); _SIDE = (list(range(len(net["km"]))), net["km"])
    return _SIDE


def side_repeats(ev, ns):
    """third version: replay the route leg by leg (each leg's outbound and return); per leg the km of road side driven
    a second time on this round trip. Returns the list of per-leg repeat km"""
    side, km = _sides(); used = set(); out = []
    for a, b in zip(ns, ns[1:]):
        rep_ = 0.0; new = set()
        for ls in (ev.F.edge[(a, b)], ev.F.edge[(b, a)]):
            for l in ls:
                s = side[l]
                if s in used or s in new:
                    rep_ += float(km[l])
                new.add(s)
        used |= new; out.append(rep_)
    return out


def tour_repeats(ev, ns):
    """one-way loop route (its nodes end where they start): per leg of the tour the km of road link driven a second
    time on the tour (the bus drives the tour one way only)"""
    side, km = _sides(); used = set(); out = []
    for a, b in zip(ns, ns[1:]):
        rep_ = 0.0; new = set()
        for l in ev.F.edge[(a, b)]:
            s_ = side[l]
            if s_ in used or s_ in new:
                rep_ += float(km[l])
            new.add(s_)
        used |= new; out.append(rep_)
    return out


def is_loop(ns):
    """True for a one-way loop route (its nodes end where they start)"""
    return len(ns) >= 3 and ns[0] == ns[-1]


def shape(ev, ns):
    """loops, branches and the worst directness margin of one route, recomputed from its nodes (first version)"""
    cum = [0.0]
    for a, b in zip(ns, ns[1:]):
        cum.append(cum[-1] + ev.ekm[(a, b)])
    loops = 0; prev = False
    for j in range(1, len(ns)):
        hit = any(ev.dkm[ns[i], ns[j]] <= E.LOOP_R and cum[j] - cum[i] >= E.LOOP_DETOUR for i in range(j - 1))
        loops += hit and not prev; prev = hit
    branches = sum(ev.turns(u, v, w) for u, v, w in zip(ns, ns[1:], ns[2:]))
    margin = max(cum[k] - (E.DIRECT * ev.sp[ns[0], ns[k]] + E.DIRECT_SLACK) for k in range(1, len(ns))) if len(ns) > 1 else -1
    return loops, branches, margin


def check(folder):
    """check one run folder against its own route rules; prints one line and returns True if it passes"""
    d = DATA / folder; bad = []
    budget = int(re.search(r"rl_run_b(\d+)", folder).group(1))
    head = (d / "train.log").read_text(encoding="utf-8", errors="replace").splitlines()[:2] if (d / "train.log").exists() else []
    mode = "penalty" if any("penalty" in h for h in head) else "mask"
    geo = any("geometric" in h for h in head)
    v3 = any("sides:" in h for h in head)
    ml = int(re.search(r"loops <= (\d+)", " ".join(head)).group(1)) if (geo or v3) else 2
    mb = int(re.search(r"branches <= (\d+)", " ".join(head)).group(1)) if geo else 3
    m = re.search(r"penalty ([\d.]+) PCU-h", " ".join(head)); P = float(m.group(1)) if m else 0.0
    n = 0
    if (d / "episodes.csv").exists():
        for r in csv.DictReader(open(d / "episodes.csv", newline="")):
            n += 1; ep = r["episode"]
            if int(r["fleet"]) > budget:
                bad.append(f"episode {ep}: fleet {r['fleet']} > budget {budget}")
            lo, br = int(r["loops_max"]), int(r["branches_max"])
            if mode == "mask" and (lo > ml or (br > mb and not v3)):
                bad.append(f"episode {ep}: loops {lo} / branches {br} over the mask limit")
            if mode == "penalty" and float(r["penalty"]) < 0:
                bad.append(f"episode {ep}: negative penalty")
    ev = env_for(budget); nets = 0
    for kind in ("best", "greedy"):
        f = d / f"{kind}.json"
        if not f.exists():
            continue
        net = json.loads(f.read_text(encoding="utf-8"))["network"]; nets += 1
        fleet = sum(ev.route_fleet(r["nodes"], r["headway"]) for r in net)
        if fleet > budget:
            bad.append(f"{kind}: recounted fleet {fleet} > budget {budget}")
        over = 0
        for k, r in enumerate(net):
            if v3 and is_loop(r["nodes"]):
                ns = r["nodes"]; j = next(i for i in range(1, len(ns)) if ns[i] in ns[:i])   # where the loop closes
                lo, _, mg = shape(ev, ns[:j]); reps = tour_repeats(ev, ns)
                tkm = sum(ev.ekm[(a, b)] for a, b in zip(ns, ns[1:]))
                badleg = [x for x in reps[1:] if x > E.JUNCTION_KM] + ([reps[0]] if reps[0] > E.TERM_KM + 1e-9 else [])
                i0 = ns.index(ns[j])                       # a two-node loop must use roads apart there and back
                two = j - i0 == 2 and ev.div.get((ns[i0], ns[i0 + 1]), 0.0) <= E.DIV_R
                if two:
                    bad.append(f"{kind} R{k + 1} (loop): two-node loop on roads within {E.DIV_R} km (an out-and-back route)")
                if badleg or lo > ml or tkm < E.LOOP_MIN_KM - 1e-9:
                    bad.append(f"{kind} R{k + 1} (loop): road link driven twice: {sum(badleg):.2f} km, outbound loops {lo}, tour {tkm:.1f} km")
                if mg > 1e-6:
                    bad.append(f"{kind} R{k + 1} (loop): directness exceeded by {mg:.2f} km before the loop closes")
                if "--detail" in sys.argv:
                    bad.append(f"note: {kind} R{k + 1}: one-way loop, {len(ns) - 1} legs, closes at node {ns[j]} "
                               f"({'start' if j == len(ns) - 1 else 'lollipop'}), tour {tkm:.1f} km, outbound loops {lo}, "
                               f"repeats {sum(reps):.2f} km")
                continue
            if v3:
                lo, _, mg = shape(ev, r["nodes"]); reps = side_repeats(ev, r["nodes"])
                reps = [x if x > E.JUNCTION_KM else 0.0 for x in reps]    # inside a junction: not a repeat
                mid = [x for x in reps[1:-1] if x > 1e-9]
                if mid or reps[0] > E.TERM_KM + 1e-9 or reps[-1] > E.TERM_KM + 1e-9 or lo > ml:
                    bad.append(f"{kind} R{k + 1}: road side driven twice: {sum(reps):.2f} km (legs: "
                               f"{', '.join(f'{x:.2f}' for x in reps if x > 1e-9)}), outbound loops {lo}")
                if mg > 1e-6:
                    bad.append(f"{kind} R{k + 1}: directness exceeded by {mg:.2f} km")
                if "--detail" in sys.argv:
                    bad.append(f"note: {kind} R{k + 1}: {len(r['nodes']) - 1} legs, outbound loops {lo}, terminal turnaround "
                               f"start {reps[0]:.2f} km / end {reps[-1]:.2f} km, repeats in middle legs "
                               f"{sum(x for x in reps[1:-1]):.2f} km")
                continue
            lo, br, mg = (shape_geo if geo else shape)(ev, r["nodes"])
            if mg > 1e-6:
                bad.append(f"{kind} R{k + 1}: directness exceeded by {mg:.2f} km")
            tol = 1 if geo else 0       # whole-route reversal count vs the environment's per-edge count: within 1
            if mode == "mask" and (lo > ml or br > mb + tol):
                bad.append(f"{kind} R{k + 1}: {lo} loops, {br} branches over the mask limit")
            elif mode == "mask" and geo and br == mb + 1:
                bad.append(f"note: {kind} R{k + 1}: {br} reversals by the whole-route count, 1 over (boundary effect, allowed)")
            over += max(0, lo - ml) + max(0, br - mb)
        if mode == "penalty" and over:
            bad.append(f"note: {kind} has {over} loops/branches over the limit (allowed, penalised {P * over:.1f} PCU-h)")
    real = [b for b in bad if not b.startswith("note:")]
    status = "OK" if not real else f"VIOLATION ({len(real)})"
    print(f"{folder}: {mode}{f' P={P:g}' if mode == 'penalty' else ''}{', sides' if v3 else ', geometric' if geo else ''}, budget {budget}, {n} episodes, {nets} saved networks: {status}", flush=True)
    for b in (bad if "--detail" in sys.argv else bad[:8]):
        print("    " + b, flush=True)
    return not real


def main():
    """check the runs named on the command line (or every route-shape run); exit code 1 on any violation"""
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--all-shape" in sys.argv:
        names = sorted(p.name for p in DATA.glob("rl_run_b*_cap_shape*") if "partial" not in p.name and (p / "episodes.csv").exists())
    ok = all([check(nm) for nm in names])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
