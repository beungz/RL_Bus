"""README figures of the final 300-bus network (section 10.6) -> figures/final_b300_network.png, final_b300_routes.png

    python RL_Bus/tools/final_figures.py

The network is the second-version 300-bus network after the clean-up (data/review_fixed.json, with each route's own
return trip from data/review_backs/ where the clean-up gave it one). Outbound in red, return in blue just beside it,
arrows for the direction of travel; a one-way loop (R6) has no return. Stars: route nodes with a name.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "tools"))
import route_animation as A  # noqa: E402
import two_sided_demo as T  # noqa: E402

UNNAMED = ("", "corridor", "junction")
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080", "#9a6324", "#800000", "#808000", "#000075"]


def network():
    """the final 300-bus network: list of (nodes, headway, return nodes or None, return road paths or None)"""
    X = json.loads((DATA / "review_fixed.json").read_text(encoding="utf-8"))["300"]["network"]
    out = []
    for k, r in enumerate(X):
        f = DATA / f"review_backs/b300_R{k + 1}.json"
        d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        if isinstance(d, list):
            d = {"back": d, "back_paths": None}
        out.append((r["nodes"], r["headway"], d["back"] if d else None, d["back_paths"] if d else None))
    return out


def name(ns):
    """route name: the named places at its two ends (the nearest named route node from each end)"""
    lab = lambda n: A.CG["nodes"][n]["label"]
    first = next((lab(n) for n in ns if lab(n) not in UNNAMED), "?")
    last = next((lab(n) for n in reversed(ns) if lab(n) not in UNNAMED), "?")
    if len(ns) >= 3 and ns[0] == ns[-1]:
        return first
    ends = [lab(ns[0]), lab(ns[-1])]
    if first == last:                          # only one named place: say which end is an unnamed junction
        return f"{first[:22]} – (junction)" if ends[1] in UNNAMED else f"(junction) – {last[:22]}"
    return f"{first[:22]} – {last[:22]}"


def lines(ns, back, paths):
    """(outbound points, return points) as (lat, lon) lists; the return is empty for a one-way loop"""
    trip = set(); A.SIDE_MARK = True
    out = [(p[0], p[1]) for p in A.samples(ns, False, trip)]
    if len(ns) >= 3 and ns[0] == ns[-1]:
        return out, []
    ret = [(p[0], p[1]) for p in (A.samples(back, False, trip, paths) if back else A.samples(ns, True, trip))]
    return out, ret


def roads(ax):
    """draw the road network in light grey"""
    for c in (l["geom"] for l in A.LINKS):
        ax.plot([p[1] for p in c], [p[0] for p in c], color="#e3e5e1", lw=0.5, zorder=0)


def main():
    """draw the whole final network and each route"""
    net = network()
    # the whole network
    fig, ax = plt.subplots(figsize=(14, 13)); roads(ax)
    allp = []
    for k, (ns, h, back, paths) in enumerate(net):
        out, ret = lines(ns, back, paths); allp += out + ret
        ax.plot([p[1] for p in out], [p[0] for p in out], color=COLORS[k], lw=2.4, zorder=3,
                label=f"R{k + 1} {name(ns)}, every {h} min" + (" (one-way loop)" if not ret else ""))
        if ret:
            r2 = T.offset(ret)
            ax.plot([p[1] for p in r2], [p[0] for p in r2], color=COLORS[k], lw=1.2, alpha=0.7, zorder=3)
    la = [p[0] for p in allp]; lo = [p[1] for p in allp]
    ax.set_xlim(min(lo) - 0.01, max(lo) + 0.01); ax.set_ylim(min(la) - 0.01, max(la) + 0.01); ax.set_aspect(1 / T.CL)
    ax.set_xticks([]); ax.set_yticks([]); ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9, framealpha=0.9)
    ax.set_title("Final 300-bus network (221 buses; 140.7 PCU-h saved in the model). Thin line: return trip", fontsize=11)
    fig.tight_layout(); fig.savefig(ROOT / "figures/final_b300_network.png", dpi=90); plt.close(fig)
    # each route on its own
    cols = 4; rows = (len(net) + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(5.0 * cols, 5.6 * rows))
    for k, ax in enumerate(axs.flat):
        if k >= len(net):
            ax.axis("off"); continue
        ns, h, back, paths = net[k]; out, ret = lines(ns, back, paths); roads(ax)
        pts = out + ret; la = [p[0] for p in pts]; lo = [p[1] for p in pts]; pad = 0.004
        ax.plot([p[1] for p in out], [p[0] for p in out], color="#d7263d", lw=2.2, zorder=3)
        span = max(max(la) - min(la), (max(lo) - min(lo)) * T.CL) * 111.2
        T.arrows(ax, out, "#d7263d", max(0.4, span / 7))
        if ret:
            r2 = T.offset(ret)
            ax.plot([p[1] for p in r2], [p[0] for p in r2], color="#2e86ab", lw=1.8, zorder=4)
            T.arrows(ax, r2, "#2e86ab", max(0.4, span / 7))
        for n in dict.fromkeys(ns + (back or [])):
            nd = A.CG["nodes"][n]
            if nd["label"] not in UNNAMED:
                ax.scatter(nd["lon"], nd["lat"], s=50, marker="*", color="black", zorder=6)
                ax.annotate(nd["label"][:22], (nd["lon"], nd["lat"]), fontsize=7, xytext=(4, 3), textcoords="offset points", zorder=6)
        ax.set_xlim(min(lo) - pad, max(lo) + pad); ax.set_ylim(min(la) - pad, max(la) + pad); ax.set_aspect(1 / T.CL)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"R{k + 1}: {name(ns)}\nevery {h} min" + (", one-way loop" if not ret else ""), fontsize=9, loc="left")
    fig.suptitle("Final 300-bus network, route by route. Red: outbound; blue: return, drawn beside it; arrows: direction",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(ROOT / "figures/final_b300_routes.png", dpi=80); plt.close(fig)
    print("wrote figures/final_b300_network.png and figures/final_b300_routes.png")


if __name__ == "__main__":
    main()
