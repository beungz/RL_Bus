"""Route-building environment for the RL agent (phase 3, trunk routes)

An episode builds up to MAX_ROUTES trunk routes on the candidate graph (sim/candidates.py), one after another:
  routes 1-3: one per corridor family (README section 1), start and end masked to the family's areas
      1 east corridor   north (airport / Thalang / Route 402)  ->  Chalong / Rawai
      2 west coast      airport / Surin / Kamala              ->  Kata / Rawai
      3 east-west       Old Town / Chalong                    ->  Patong
  routes 4-10: optional, any start, any end; the agent may stop the network instead.
Phases inside a route: choose the start node -> extend to a neighbouring node, again and again -> END (allowed once
the route is at least MIN_KM long and, for routes 1-3, at the family's end area) -> choose the headway.
Masks: no node twice in a route; route length <= MAX_KM (60 km one way: OTP's airport - Rawai routes run 47-59 km);
at most MAX_OVERLAP of a route's edges on earlier routes; the fleet of the whole network <= FLEET_BUDGET (headways
that would break it are masked).
Capacity: after each route, any route whose peak demand load (fast evaluator, riders on their best paths incl. one
transfer) is above its capacity (60 passengers x buses an hour) gets the next shorter headway, as long as the fleet
budget allows, and the network is evaluated again (up to 4 rounds). Riders who still do not fit are not carried: the
fast evaluator, like the full model (bus.capacity_restraint), cuts each OD pair to the share that fits on the
fullest stretch of its path, and the rest stay in their own mode (and on the road). The old proportional cut,
saved x (1 - overload / peak riders), is kept but overload is now what remains above capacity after that (about 0).
Reward (shaped): when a route is finished, the increase of the network's capacity-adjusted peak-hour delay saved
(fast evaluator, PCU-hours against the existing network, minus what the planned LRT alone saves: every network
includes the LRT, and the agent is scored on what its bus routes add); the sum over an episode is the final
network's value.
Operating cost is not priced: the fleet budget (buses in the peak) is the constraint, and runs at several budgets
trace the delay saved per bus.
Actions: one discrete space = C node actions + END + STOP + len(HEADWAYS) headway actions, masked by phase.
Improvement steps (improve = K > 0, sim/rl.py --improve=K): when the network is built (MAX_ROUTES or STOP), the episode
goes on for up to K steps; each is chosen by the policy: in the "drop" phase it picks a node on the network (the oldest
route through that node is removed; the corridor families no longer apply) or STOP (keep the network and end), then it
builds a new route as before. Every step is rewarded by the change of the network's value, so a removal or a worse
replacement costs reward; there is no accept / reject rule (RL only). The return is still the final network's value.
"""
import json
import math
from pathlib import Path
import bus

import numpy as np

MAX_ROUTES = 10                   # 3 corridor-family trunks + up to 7 free routes (OTP: 10 routes)
MIN_KM, MAX_KM = 8.0, 60.0
MAX_OVERLAP = 0.5
FLEET_BUDGET = 200                # buses in the peak; set per run (sim/rl.py --budget=)
HEADWAYS = (6, 8, 10, 12, 15)
LAMBDA = 0.0                      # no operating-cost term: the fleet budget is the cost control (README 6)
# route shape (added 30 Nov 2026; runs before that had neither rule). Set SHAPE_RULES = False to reproduce them.
SHAPE_RULES = True
SHAPE_MODE = "mask"               # loops and branches: "mask" blocks the step over the limit; "penalty" allows it and
SHAPE_PENALTY = 2.0               # subtracts SHAPE_PENALTY (PCU-h) per loop or branch over the limit when the route is
                                  # finished (sim/rl.py --shape=penalty). Directness is a mask in both modes.
MAX_LOOPS = 1                     # loops per route: a step that comes back within LOOP_R km of an earlier route node,
LOOP_R, LOOP_DETOUR = 0.8, 2.0    # after at least LOOP_DETOUR km of route since that node, closes a loop
DIRECT, DIRECT_SLACK = 1.6, 3.0   # route km so far <= DIRECT x shortest road km from its start + DIRECT_SLACK
MAX_BRANCHES = 2                  # branches per route: a reversal of more than TURN_DEG, anywhere along the route's roads
TURN_DEG, TURN_LOOK = 150.0, 0.15 # reversal: heading change > TURN_DEG between the TURN_LOOK km before and after a point,
                                  # inside a candidate edge's road path or where one edge meets the next (a spur, U-turn)
DIV_R = 0.8                       # outbound and return roads of an edge more than DIV_R km apart (Hausdorff) form a loop
SHAPE_GEOMETRIC = True            # second version (30 Nov 2026): branches and loops from road geometry (above). False = the 30 Nov rules:
                                  # branches only as an exact turn-back between edges, loops only on the outbound path,
                                  # with MAX_LOOPS = 2 and MAX_BRANCHES = 3
SIDE_RULE = True                  # third version (30 Nov 2026), out-and-back routes: over the bus's whole round trip
                                  # (outbound and return), each side of each road is driven at most once. A side is one
                                  # directed road link (each direction of a street and each carriageway of a divided road
                                  # is its own link), so the bus may pass a place once on each side of the road. A repeat
                                  # of up to TERM_KM is allowed only on the first leg, or on a final leg after which the
                                  # route must end (a turnaround at a terminus). Replaces the branch and return-loop rules
                                  # of the second version; outbound loops stay limited to MAX_LOOPS. SIDE_RULE = False
                                  # gives the second version.
TERM_KM = 0.3                     # terminal turnaround allowance
JUNCTION_KM = 0.06                # a leg's repeat up to this length is the inside of a junction, not a repeat
LOOP_ROUTES = True                # one-way loop routes (30 Nov 2026, with SIDE_RULE): a free route (4-10, or any route in
                                  # an improvement step) may end by stepping to an earlier node of its own: to its start (a
                                  # loop), or to a later node, after which the route goes back along its first legs to the
                                  # start (a lollipop: a stem driven once each way and a loop at its end). A loop may have
                                  # only two nodes when the road paths there and back run more than DIV_R km apart (else it
                                  # would be a short out-and-back route below MIN_KM) (e.g. Jungle Xtrem - Wat
                                  # Chalong: out of Soi Jaofa 69 by a left turn and a U-turn near the fruit market, back
                                  # directly). The bus runs the tour one way only (no return) and riders may stay
                                  # on through the start. No leg of the closing tail may drive a road link the tour has
                                  # already driven (junction allowance as above); the tail is exempt from directness; the
                                  # tour is at least LOOP_MIN_KM and at most MAX_KM. Legs before it are checked as for an
                                  # out-and-back route. False: out-and-back routes only.
LOOP_MIN_KM = 6.0                 # shortest loop tour: a loop's tour is its whole trip (an out-and-back route of MIN_KM
                                  # one way drives 2 x MIN_KM a round trip)

FAMILIES = [
    {"name": "east corridor", "start": lambda la, lo: la >= 8.00, "end": lambda la, lo: la <= 7.86 and lo <= 98.37},
    {"name": "west coast", "start": lambda la, lo: 7.93 <= la <= 8.12 and lo <= 98.315, "end": lambda la, lo: la <= 7.83 and lo <= 98.34},
    {"name": "east-west", "start": lambda la, lo: 7.84 <= la <= 7.90 and lo >= 98.36, "end": lambda la, lo: 7.87 <= la <= 7.92 and lo <= 98.31},
]


class Env:
    """route-building environment: phases, masks (budget, route rules), capacity-driven headways and the shaped reward"""
    def __init__(self, F, budget=None, improve=0):
        """candidate graph, corridor families, shortest paths and route-shape tables for a fleet budget; improve = drop-and-rebuild steps"""
        self.F = F; cg = F.cg; self.C = C = F.C; self.budget = budget or FLEET_BUDGET; self.improve = improve
        self.lat = np.array([n["lat"] for n in cg["nodes"]]); self.lon = np.array([n["lon"] for n in cg["nodes"]])
        self.nb = [[] for _ in range(C)]; self.ekm = {}; self.emin = {}
        for e in cg["edges"]:
            a, b = e["a"], e["b"]
            self.nb[a].append(b); self.nb[b].append(a)
            self.ekm[(a, b)] = e["km_ab"]; self.ekm[(b, a)] = e["km_ba"]
            self.emin[(a, b)] = e["min_ab"]; self.emin[(b, a)] = e["min_ba"]
        self.fam_start = [np.array([f["start"](self.lat[i], self.lon[i]) for i in range(C)]) for f in FAMILIES]
        self.fam_end = [np.array([f["end"](self.lat[i], self.lon[i]) for i in range(C)]) for f in FAMILIES]
        # shortest road km between candidate nodes (directness rule) and straight-line km (loop rule)
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import shortest_path
        ij = list(self.ekm)
        G = csr_matrix(([self.ekm[k] for k in ij], ([k[0] for k in ij], [k[1] for k in ij])), shape=(C, C))
        self.sp = shortest_path(G, directed=True)
        cl = math.cos(math.radians(7.95))
        self.dkm = 111.2 * np.hypot(self.lat[:, None] - self.lat[None, :], (self.lon[:, None] - self.lon[None, :]) * cl)
        # road stretches of each candidate edge, for the branch rule (a turn back along the road just driven)
        net = np.load(Path(__file__).resolve().parents[1] / "data/network.npz"); ra, rb = net["a"], net["b"]
        self.segs = {k: {(int(ra[l]), int(rb[l])) for l in v} for k, v in F.edge.items()}
        self.geo_shape(); self.side_init()
        self.END, self.STOP, self.HW0 = C, C + 1, C + 2
        self.A = C + 2 + len(HEADWAYS)
        self.cache = {}
        # the planned LRT is in every network (fast.py with_lrt): the agent is scored on what its bus routes add to it
        self.base = F.evaluate([]) if F.with_lrt else {"delay_saved_pcu_h": 0.0, "riders_day": 0.0}

    # ---- episode
    def reset(self):
        """start a new episode with an empty network; returns the action mask"""
        self.routes = []; self.cur = None; self.phase = "start"; self.saved = 0.0; self.fleet = 0
        self.used_edges = set(); self.done = False; self.improving = False; self.n_imp = 0
        return self.mask()

    def k(self):
        """number of routes built or given up so far"""
        return len(self.routes)

    def mask(self):
        """legal actions in the current phase (start, extend, headway, drop) as a boolean array"""
        m = np.zeros(self.A, bool); k = self.k(); C = self.C
        if self.phase == "drop":
            for r in self.routes:
                if r:
                    m[r["nodes"]] = True
            m[self.STOP] = True
        elif self.phase == "start":
            if self.improving:
                m[:C] = True
            elif k < len(FAMILIES):
                m[:C] = self.fam_start[k]
            else:
                m[:C] = True; m[self.STOP] = True
        elif self.phase == "extend":
            path = self.cur["nodes"]; last = path[-1]
            can_close = (LOOP_ROUTES and SHAPE_RULES and SIDE_RULE and len(path) >= 2 and not self.cur.get("must_end")
                         and (self.improving or k >= len(FAMILIES)))
            for v in self.nb[last]:
                if v in path:
                    if can_close and self.close_tail(v) is not None:
                        m[v] = True                                   # close a loop (or lollipop) at v
                    continue
                if self.cur["km"] + self.ekm[(last, v)] > MAX_KM:
                    continue
                e = (min(last, v), max(last, v))
                ov = self.cur["overlap"] + (1 if e in self.used_edges else 0)
                if ov > MAX_OVERLAP * max(len(path), 4):
                    continue
                if SHAPE_RULES:
                    nk = self.cur["km"] + self.ekm[(last, v)]
                    if nk > DIRECT * self.sp[path[0], v] + DIRECT_SLACK:      # wandering away from a direct line
                        continue
                    if SIDE_RULE:
                        if self.cur.get("must_end"):
                            continue                                          # a terminal turnaround: the route ends here
                        if self.cur["loops"] + int(self.closes(v, nk) and not self.cur["inloop"]) > MAX_LOOPS:
                            continue
                        rk = self.side_repeat(last, v)
                        if rk > TERM_KM or (rk > JUNCTION_KM and len(path) > 1 and self.cur["km"] + self.ekm[(last, v)] < MIN_KM):
                            continue                                          # a road side driven twice (or a turnaround
                                                                              # that would end the route below MIN_KM)
                    elif SHAPE_MODE == "mask":
                        dl, db, _, _ = self.shape_step(v, nk)
                        if self.cur["loops"] + dl > MAX_LOOPS or self.cur["branches"] + db > MAX_BRANCHES:
                            continue                                          # a third loop or a fourth branch
                m[v] = True
            if self.cur["km"] >= MIN_KM and (self.improving or k >= len(FAMILIES) or self.fam_end[k][last]):
                m[self.END] = True
            if not m.any():                                   # dead end: give up this route
                m[self.END] = True
        elif self.phase == "headway":
            for j, h in enumerate(HEADWAYS):
                if self.fleet + self.route_fleet(self.cur["nodes"], h) <= self.budget:
                    m[self.HW0 + j] = True
            if not m.any():                                   # no headway fits the budget: the route is given up
                m[self.STOP] = True                           # (it used to get 15 min anyway and overrun the budget)
        return m

    def geo_shape(self):
        """per directed candidate edge, from the road geometry: reversals inside its path (uin), its heading over the
        first and last TURN_LOOK km (head, tail), and how far its outbound and return roads run apart (div, km)"""
        links = json.loads((Path(__file__).resolve().parents[1] / "data/network_links.json").read_text(encoding="utf-8"))
        cl = math.cos(math.radians(7.95))

        def pts(ls):
            """km coordinates along road links ls, without repeated points"""
            out = []
            for l in ls:
                for q in links[l]["geom"]:
                    x = (q[1] * 111.2 * cl, q[0] * 111.2)
                    if not out or math.dist(out[-1], x) > 1e-6:
                        out.append(x)
            return out

        def unit(a, b):
            """unit vector from point a to point b"""
            d = math.dist(a, b) or 1e-9
            return ((b[0] - a[0]) / d, (b[1] - a[1]) / d)

        def ends(P):
            """heading at the start and at the end of a polyline, over the first and last TURN_LOOK km"""
            cum = [0.0]
            for a, b in zip(P, P[1:]):
                cum.append(cum[-1] + math.dist(a, b))
            i = next((k for k in range(len(P)) if cum[k] >= min(TURN_LOOK, cum[-1])), len(P) - 1)
            j = next((k for k in range(len(P) - 1, -1, -1) if cum[-1] - cum[k] >= min(TURN_LOOK, cum[-1])), 0)
            return unit(P[0], P[max(i, 1)]), unit(P[min(j, len(P) - 2)], P[-1]), cum

        def reversals(P, cum):
            """number of reversals of more than TURN_DEG along a polyline (cum: km along it)"""
            n = 0; last = -1e9; cosmax = math.cos(math.radians(TURN_DEG))
            for i in range(1, len(P) - 1):
                a = next((k for k in range(i, -1, -1) if cum[i] - cum[k] >= TURN_LOOK), None)
                b = next((k for k in range(i, len(P)) if cum[k] - cum[i] >= TURN_LOOK), None)
                if a is None or b is None:
                    continue
                u, w = unit(P[a], P[i]), unit(P[i], P[b])
                if u[0] * w[0] + u[1] * w[1] < cosmax and cum[i] - last > 0.5:
                    n += 1; last = cum[i]
            return n
        self.uin, self.head, self.tail, self.div = {}, {}, {}, {}
        for k, ls in self.F.edge.items():
            P = pts(ls)
            if len(P) < 2:
                self.uin[k] = 0; self.head[k] = self.tail[k] = (0.0, 0.0); continue
            self.head[k], self.tail[k], cum = ends(P)
            self.uin[k] = reversals(P, cum)
        for (a, b), ls in self.F.edge.items():
            if (a, b) in self.div or (b, a) not in self.F.edge:
                continue
            A = np.array(pts(ls)); B = np.array(pts(self.F.edge[(b, a)]))
            if len(A) < 2 or len(B) < 2:
                h = 0.0
            else:
                d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)); h = float(max(d.min(1).max(), d.min(0).max()))
            self.div[(a, b)] = self.div[(b, a)] = h

    def side_init(self):
        """road sides: a side of a road is one directed road link (each direction of a two-way street and each
        carriageway of a divided road is its own directed link). Per directed candidate edge the km of each link its
        road path drives, and the km it repeats by itself (its outbound and its return sharing a link, or a link driven
        twice inside one direction's path)"""
        rkm = np.load(Path(__file__).resolve().parents[1] / "data/network.npz")["km"]
        self.sides, self.self_rep = {}, {}
        for k, ls in self.F.edge.items():
            s = {}
            for l in ls:
                s[int(l)] = s.get(int(l), 0.0) + float(rkm[l])
            self.sides[k] = s
        for (a, b), sf in self.sides.items():
            sr = self.sides.get((b, a), {})
            rep_km = sum(min(sf[x], sr[x]) for x in sf if x in sr)                       # outbound and return share a link
            for ls in (self.F.edge[(a, b)], self.F.edge.get((b, a), [])):
                seen = set()
                for l in ls:                                                             # a link driven twice in one leg
                    rep_km += float(rkm[l]) if int(l) in seen else 0.0; seen.add(int(l))
            self.self_rep[(a, b)] = rep_km

    def close_tail(self, v):
        """closing the route at its earlier node v: the nodes appended (v, then back along the first legs to the start),
        or None when not allowed (a two-node loop whose road paths there and back are within DIV_R km, tour length, overlap with earlier routes, or a leg of
        the tail driving a road link the tour has already driven beyond the junction allowance)"""
        path = self.cur["nodes"]; i = path.index(v)
        if len(path) - i < 2 or (len(path) - i == 2 and self.div.get((v, path[-1]), 0.0) <= DIV_R):
            return None                                       # a two-node loop must use roads apart there and back
        tail = [v] + path[i - 1::-1] if i > 0 else [v]
        legs = list(zip([path[-1]] + tail[:-1], tail))
        km = self.cur["km"] + sum(self.ekm[e] for e in legs)
        ov = self.cur["overlap"] + sum(1 for a, b in legs if (min(a, b), max(a, b)) in self.used_edges)
        if not (LOOP_MIN_KM <= km <= MAX_KM) or ov > MAX_OVERLAP * max(len(path) + len(tail) - 1, 4):
            return None
        used = set(self.cur["out"])
        for e in legs:
            rep_km = 0.0
            for l, lk in self.sides[e].items():
                rep_km += lk if l in used else 0.0
            if rep_km + self.self_rep[e] > JUNCTION_KM:
                return None
            used |= set(self.sides[e])
        return tail

    def side_repeat(self, last, v):
        """km of road side the leg last -> v (and its return v -> last) would drive a second time on this route"""
        used = self.cur["sides"]; rep_km = self.self_rep.get((last, v), 0.0)
        for s in (self.sides[(last, v)], self.sides.get((v, last), {})):
            rep_km += sum(km for x, km in s.items() if x in used)
        return rep_km

    def shape_step(self, v, nk):
        """loops and branches that stepping from the current node to v (route km nk) adds, and the new loop states"""
        c = self.cur; last = c["nodes"][-1]
        cl = self.closes(v, nk); dl = int(cl and not c["inloop"])
        if not SHAPE_GEOMETRIC:
            db = int(len(c["nodes"]) >= 2 and self.turns(c["nodes"][-2], last, v))
            return dl, db, cl, False
        dv = self.div.get((last, v), 0.0) > DIV_R; dl += int(dv and not c["indiv"])
        db = self.uin.get((last, v), 0)
        if len(c["nodes"]) >= 2:
            t, h = self.tail[(c["nodes"][-2], last)], self.head[(last, v)]
            if t[0] * h[0] + t[1] * h[1] < math.cos(math.radians(TURN_DEG)):
                db += 1
        return dl, db, cl, dv

    def closes(self, v, nk):
        """stepping to v (route km nk) comes back near an earlier node after a detour: closes a loop"""
        c = self.cur
        return any(self.dkm[u, v] <= LOOP_R and nk - k >= LOOP_DETOUR for u, k in zip(c["nodes"][:-1], c["cum"][:-1]))

    def turns(self, u, v, w):
        """u -> v -> w leaves v back along road it arrived on: a branch (spur) to v"""
        return any((b, a) in self.segs[(u, v)] for a, b in self.segs[(v, w)])

    def route_fleet(self, nodes, h):
        # exact cycle time, as the fast evaluator counts the fleet (run time incl. dwell, both directions, + layover);
        # the earlier rough estimate undercounted buses by 35-55 % and let networks exceed the budget
        """buses a route needs at headway h: cycle time (both directions, or the tour of a loop) with layover / headway"""
        t = self.F.route_dir(nodes)[0][-1]
        if not (len(nodes) >= 3 and nodes[0] == nodes[-1]):                 # a one-way loop runs one direction only
            t += self.F.route_dir(nodes[::-1])[0][-1]
        return math.ceil(t * (1 + bus.P["layover"]) / h)

    def step(self, a):
        """returns (mask, reward, done)"""
        r = 0.0
        if self.phase == "drop":
            if a == self.STOP:
                self.done = True; return self.mask(), 0.0, True
            i = next(i for i, x in enumerate(self.routes) if x and int(a) in x["nodes"])
            self.routes.pop(i)
            self.used_edges = {(min(x, y), max(x, y)) for q in self.routes if q for x, y in zip(q["nodes"], q["nodes"][1:])}
            res = self.fit_capacity()
            r = res["value"] - self.saved; self.saved, self.fleet = res["value"], res["fleet"]
            self.phase = "start"
            return self.mask(), r, False
        if self.phase == "start":
            if a == self.STOP:
                if self.improve and any(self.routes):
                    self.improving = True; self.phase = "drop"; return self.mask(), 0.0, False
                self.done = True; return self.mask(), 0.0, True
            self.cur = {"nodes": [int(a)], "km": 0.0, "overlap": 0, "cum": [0.0], "loops": 0, "inloop": False, "indiv": False,
                        "branches": 0, "sides": set(), "must_end": False, "out": set(), "loop": False}
            self.phase = "extend"
        elif self.phase == "extend":
            if a == self.END:
                if self.cur["km"] < MIN_KM:                    # dead end before the minimum length: drop the route
                    self.routes.append(None); self.cur = None; self.phase = "start"
                    self.next_route()
                    return self.mask(), -1.0, self.done
                self.phase = "headway"
            else:
                if int(a) in self.cur["nodes"]:                       # closes a one-way loop: the route is complete
                    tail = self.close_tail(int(a)); c = self.cur
                    for x in tail:
                        y = c["nodes"][-1]; c["km"] += self.ekm[(y, x)]; c["nodes"].append(x); c["cum"].append(c["km"])
                        if (min(x, y), max(x, y)) in self.used_edges:
                            c["overlap"] += 1
                    c["loop"] = True; self.phase = "headway"
                    return self.mask(), 0.0, False
                last = self.cur["nodes"][-1]; e = (min(last, a), max(last, a))
                self.cur["overlap"] += 1 if e in self.used_edges else 0
                nk = self.cur["km"] + self.ekm[(last, int(a))]
                if SHAPE_RULES and SIDE_RULE:
                    cl = self.closes(int(a), nk); self.cur["loops"] += int(cl and not self.cur["inloop"]); self.cur["inloop"] = cl
                    rk = self.side_repeat(last, int(a))
                    if rk > JUNCTION_KM:                              # a terminal turnaround (<= TERM_KM)
                        self.cur["branches"] += 1
                        if len(self.cur["nodes"]) > 1:
                            self.cur["must_end"] = True               # only allowed as the final leg
                    self.cur["sides"] |= set(self.sides[(last, int(a))]) | set(self.sides.get((int(a), last), {}))
                    self.cur["out"] |= set(self.sides[(last, int(a))])
                else:
                    dl, db, cl, dv = self.shape_step(int(a), nk)
                    self.cur["loops"] += dl; self.cur["branches"] += db; self.cur["inloop"] = cl; self.cur["indiv"] = dv
                self.cur["km"] = nk; self.cur["nodes"].append(int(a)); self.cur["cum"].append(nk)
        elif self.phase == "headway":
            if a == self.STOP:                                # over budget at every headway: drop the route
                self.routes.append(None); self.cur = None; self.phase = "start"
                self.next_route()
                return self.mask(), -1.0, self.done
            h = HEADWAYS[a - self.HW0]; self.cur["headway"] = h
            self.routes.append(self.cur)
            for x, y in zip(self.cur["nodes"], self.cur["nodes"][1:]):
                self.used_edges.add((min(x, y), max(x, y)))
            res = self.fit_capacity()
            r = res["value"] - self.saved - LAMBDA * (res["fleet"] - self.fleet)
            if SHAPE_RULES and SHAPE_MODE == "penalty":                       # loops and branches over the limit
                r -= SHAPE_PENALTY * (max(0, self.cur["loops"] - MAX_LOOPS) + max(0, self.cur["branches"] - MAX_BRANCHES))
            self.saved, self.fleet = res["value"], res["fleet"]
            self.cur = None; self.phase = "start"
            self.next_route()
        return self.mask(), r, self.done

    def next_route(self):
        """after a route is finished (or given up): next route, improvement step or end"""
        if self.improving:
            self.n_imp += 1
            if self.n_imp < self.improve and any(self.routes):
                self.phase = "drop"
            else:
                self.done = True
        elif self.k() >= MAX_ROUTES:
            if self.improve:
                self.improving = True; self.phase = "drop"
            else:
                self.done = True

    def fit_capacity(self):
        """shorten the headway of overloaded routes while the fleet budget allows; value = capacity-adjusted saving"""
        res = self.evaluate()
        for _ in range(4):
            live = [r for r in self.routes if r]
            over = [r for r, l, c in zip(live, res["peak_load"], res["capacity"]) if l > c and r["headway"] > HEADWAYS[0]]
            if not over:
                break
            old = [r["headway"] for r in over]
            for r in over:
                r["headway"] = max(h for h in HEADWAYS if h < r["headway"])
            new = self.evaluate()
            if new["fleet"] > self.budget:
                for r, h in zip(over, old):
                    r["headway"] = h
                break
            res = new
        return res

    def network(self):
        """the finished routes as [{nodes, headway}]"""
        return [{"nodes": r["nodes"], "headway": r["headway"]} for r in self.routes if r]

    def evaluate(self):
        """fast-evaluator result of the current network (cached), with its value net of the LRT and any overload"""
        net = self.network()
        key = tuple((tuple(r["nodes"]), r["headway"]) for r in net)
        if key not in self.cache:
            if net:
                res = self.F.evaluate(net)
                peak_riders = max((res["riders_day"] - self.base["riders_day"]) * self.F.B.p["peak"], 1e-9)
                res["value"] = (res["delay_saved_pcu_h"] - self.base["delay_saved_pcu_h"]) * max(0.0, 1 - res["overload_pax_h"] / peak_riders)
            else:
                res = {"delay_saved_pcu_h": 0.0, "value": 0.0, "fleet": 0, "riders_day": 0.0, "peak_load": [], "capacity": [],
                       "overload_pax_h": 0.0}
            self.cache[key] = res
        return self.cache[key]
