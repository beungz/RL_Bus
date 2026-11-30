"""Animated bus runs for route checking -> figures/anim_<case>.gif

    py RL_Bus/tools/route_animation.py

A bus drives each route from its start to its end (outbound, red), then back from the end to the start (return,
blue), along the road paths the evaluator uses today (candidate edges' road paths). The trail shows where it has
been. Where the bus drives a road it has already driven in the same direction (both directions of a street and both
carriageways of a divided road count as one road), the trail turns black and the title says so.
Cases: 200 buses R3 around Big C (data/rl_run_b200_cap_shape2), 300 buses R6 and R8 (data/rl_run_b300_cap_shape2).
--review: the manual-review fixes of those routes (figures/anim_*_review.gif); a one-way loop is driven once round.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "tools"))
import two_sided_demo as T  # noqa: E402  (road network, road keys)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

CG = T.CG; LINKS = T.LINKS; KEY = T.KEY
EDGE = {}
for x in CG["edges"]:
    EDGE[(x["a"], x["b"])] = x["ab"]; EDGE[(x["b"], x["a"])] = x["ba"]
STEP_KM_FRAMES = 70            # frames per direction (speed adapts to route length)


SIDE_MARK = False              # --repaired: mark the same side of a road (directed link) driven again in the round trip


def samples(ns, back, trip_seen=None, paths=None):
    """points along one direction: (lat, lon, leg index, heading-to node, reused?)"""
    seq = ns[::-1] if back else ns
    seen = trip_seen if (SIDE_MARK and trip_seen is not None) else set(); prev_key = None; out = []
    for j, (a, b) in enumerate(zip(seq, seq[1:])):
        own = paths[j] if (paths and not back and j < len(paths) and paths[j]) else None   # a leg's own road path
        for l in (own or EDGE[(a, b)]):
            k = l if SIDE_MARK else KEY[l]; reused = k in seen and k != prev_key
            g = LINKS[l]["geom"]
            for q in g:
                out.append((q[0], q[1], j, b, reused))
            seen.add(k); prev_key = k
    return out


def resample(pts, n):
    """n points evenly spaced along a polyline, and its length (km)"""
    P = np.array([T.KM((p[0], p[1])) for p in pts]); d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    s = np.linspace(0, d[-1], n); idx = np.clip(np.searchsorted(d, s, side="right") - 1, 0, len(pts) - 1)
    return [pts[i] for i in idx], d[-1]


def animate(name, title, ns, extra=(), back=None, back_paths=None):
    """animated GIF of a bus driving route ns (outbound, then return or its own back) -> figures/anim_<name>.gif"""
    loop = len(ns) >= 3 and ns[0] == ns[-1]                  # a one-way loop: the tour, no return
    trip = set(); out = samples(ns, False, trip)
    ret = [] if loop else (samples(back, False, trip, back_paths) if back else samples(ns, True, trip))   # back: own return
    fo, ko = resample(out, STEP_KM_FRAMES * (2 if loop else 1))
    fr, kr = resample(ret, STEP_KM_FRAMES) if ret else ([], 0.0)
    frames = ([("out", p) for p in fo] + [("end", fo[-1])] * 12 if loop else
              [("out", p) for p in fo] + [("pause", fo[-1])] * 8 + [("ret", p) for p in fr] + [("end", fr[-1])] * 12)
    allp = out + ret; la = [p[0] for p in allp]; lo = [p[1] for p in allp]; pad = 0.003
    fig, ax = plt.subplots(figsize=(9, 10))
    for c in (l["geom"] for l in LINKS):
        ax.plot([p[1] for p in c], [p[0] for p in c], color="#e3e5e1", lw=0.8, zorder=0)
    ax.plot([p[1] for p in out], [p[0] for p in out], color="#d7263d", lw=1, alpha=0.15, zorder=1)
    for n in ns:
        nd = CG["nodes"][n]; ax.scatter(nd["lon"], nd["lat"], s=70, marker="*", color="black", zorder=6)
        lab = nd["label"] if nd["label"] not in ("corridor", "junction") else ""
        if lab:
            ax.annotate(lab[:24], (nd["lon"], nd["lat"]), fontsize=9, xytext=(5, 5), textcoords="offset points", zorder=6)
    for n in extra:                                          # places served by a stop on the way (not route nodes)
        nd = CG["nodes"][n]; ax.scatter(nd["lon"], nd["lat"], s=90, marker="o", facecolors="none", edgecolors="black", lw=2, zorder=6)
        ax.annotate(f"{nd['label'][:24]} (stop on the way)", (nd["lon"], nd["lat"]), fontsize=9, xytext=(6, -12),
                    textcoords="offset points", zorder=6)
    for n, lab in (((ns[0], "START and END"),) if loop else ((ns[0], "START"), (ns[-1], "END"))):
        nd = CG["nodes"][n]
        ax.annotate(lab, (nd["lon"], nd["lat"]), fontsize=12, weight="bold", xytext=(-40, -18), textcoords="offset points",
                    color="#111", zorder=7)
    ax.set_xlim(min(lo) - pad, max(lo) + pad); ax.set_ylim(min(la) - pad, max(la) + pad); ax.set_aspect(1 / T.CL)
    ax.set_xticks([]); ax.set_yticks([])
    trail_o, = ax.plot([], [], color="#d7263d", lw=3, zorder=3)
    trail_r, = ax.plot([], [], color="#2e86ab", lw=3, zorder=3)
    bad_o = ax.scatter([], [], s=14, color="black", zorder=4); bad_r = ax.scatter([], [], s=14, color="black", zorder=4)
    bus = ax.scatter([], [], s=260, marker="s", color="#d7263d", edgecolors="white", linewidths=2, zorder=8)
    head = fig.text(0.02, 0.975, "", fontsize=12, va="top", ha="left")
    hist = {"out": [], "ret": [], "bad_out": [], "bad_ret": []}

    def draw(i):
        """draw frame i: the bus, its trail and the reused road so far"""
        kind, p = frames[i]; lat, lon, j, to, reused = p
        if kind in ("out", "ret"):
            hist[kind].append((lon, lat))
            if reused:
                hist["bad_" + kind].append((lon, lat))
        if hist["out"]:
            trail_o.set_data([q[0] for q in hist["out"]], [q[1] for q in hist["out"]])
        if hist["ret"]:
            trail_r.set_data([q[0] for q in hist["ret"]], [q[1] for q in hist["ret"]])
        bad_o.set_offsets(np.array(hist["bad_out"]) if hist["bad_out"] else np.empty((0, 2)))
        bad_r.set_offsets(np.array(hist["bad_ret"]) if hist["bad_ret"] else np.empty((0, 2)))
        bus.set_offsets([[lon, lat]]); bus.set_color("#d7263d" if kind in ("out", "pause") else "#2e86ab")
        lab = CG["nodes"][to]["label"]; lab = lab if lab not in ("corridor", "junction") else f"stop {to}"
        if kind == "out":
            txt = (f"ONE-WAY LOOP · leg {j + 1} of {len(ns) - 1}, heading for {lab}" if loop else
                   f"OUTBOUND  start → end · leg {j + 1} of {len(ns) - 1}, heading for {lab}")
        elif kind == "ret":
            txt = f"RETURN  end → start · leg {j + 1} of {len(ns) - 1}, heading for {lab}"
        elif kind == "pause":
            txt = "Outbound finished at END · the bus turns round"
        else:
            txt = "Loop finished back at the start" if loop else "Return finished at START"
        msg = "driving a road side it already drove on this trip" if SIDE_MARK else "driving a road it already drove in this direction"
        warn = f"\n⚠ {msg}" if (kind in ("out", "ret") and reused) else "\n "
        head.set_text(f"{title}\n{txt}{warn}"); head.set_color("#b00" if warn.strip() else "black")
        return trail_o, trail_r, bad_o, bad_r, bus, head
    fig.text(0.02, 0.012, "Square: the bus (red outbound or loop, blue return). Trail: where it has driven.\nBlack dots on the trail: "
             + ("the same side of a road driven a second time on the trip (outbound and return together). " if SIDE_MARK else
                "road driven a second time in the same direction. ") + "Stars: the places on the route.", fontsize=9)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.06)
    anim = FuncAnimation(fig, draw, frames=len(frames), interval=120, blit=False)
    path = ROOT / f"figures/anim_{name}.gif"
    anim.save(path, writer=PillowWriter(fps=8)); plt.close(fig)
    nb_o = sum(1 for p in fo if p[4]); nb_r = sum(1 for p in fr if p[4])
    if loop:
        print(f"wrote {path.name}: one-way loop {ko:.1f} km; frames on reused road {nb_o}"); return
    print(f"wrote {path.name}: outbound {ko:.1f} km, return {kr:.1f} km; frames on reused road: outbound {nb_o}, return {nb_r}")


def main_review():
    """the manual-review fixes (1 Dec 2026) -> figures/anim_<case>_review.gif: 200 buses R3 starts at Lomprayah (its
    first node, the U-turn 0.53 km beyond, dropped; Big C kept with its repeat); 300 buses R6 as the one-way loop Jungle
    Xtrem - fruit market - Wat Chalong - Jungle Xtrem; 300 buses R8 without its first two nodes (around Central Floresta)"""
    r3 = json.loads((DATA / "rl_run_b200_cap_shape2/best.json").read_text(encoding="utf-8"))["network"][2]["nodes"]
    net = json.loads((DATA / "rl_run_b300_cap_shape2/best.json").read_text(encoding="utf-8"))["network"]
    i = r3.index(5)
    animate("bigc_review", "200 buses R3, starting at Lomprayah (Big C kept)", r3[i - 1:i + 4])
    animate("r6_review", "300 buses R6: one-way loop Jungle Xtrem - fruit market - Wat Chalong", [41, 13, 41], extra=[79])
    animate("r8_review", "300 buses R8 from Central Floresta to the night market, via Simon Cabaret", [2, 176, 323, 140, 324, 151, 144, 188, 187, 30, 69], extra=[15, 80])


def main():
    """animate the three example routes as trained"""
    r3 = json.loads((DATA / "rl_run_b200_cap_shape2/best.json").read_text(encoding="utf-8"))["network"][2]["nodes"]
    i = r3.index(5)
    net = json.loads((DATA / "rl_run_b300_cap_shape2/best.json").read_text(encoding="utf-8"))["network"]
    animate("bigc", "200 buses R3, the part around Big C", r3[max(0, i - 2):i + 4])
    animate("r6", "300 buses R6", net[5]["nodes"])
    animate("r8", "300 buses R8", net[7]["nodes"])


if __name__ == "__main__":
    if "--review" in sys.argv:
        SIDE_MARK = True; main_review()
    else:
        main()
