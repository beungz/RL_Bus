"""Before / after animations of every route tools/review_fix.py changed -> figures/review_anim/b<budget>_R<k>.gif

    py RL_Bus/tools/review_animations.py             # the moves of tools/review_fix.py
    py RL_Bus/tools/review_animations.py --returns   # the return-trip fixes in data/review_backs/ (second review)

Left: the route as trained; right: after removing repeated runs. Both use tools/route_animation.py with the side-of-road
marker (black dots: a road side driven a second time in the round trip). Open circles on the right: named places the
route now passes without a route node there. The two halves play side by side; the shorter one holds its last frame.
"""
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "tools"))
import route_animation as A  # noqa: E402
import review_edges  # noqa: E402

UNNAMED = ("", "corridor", "junction")
OUT = ROOT / "figures/review_anim"


def frames(path):
    """the frames of a GIF as RGB images"""
    im = Image.open(path); out = []
    for i in range(im.n_frames):
        im.seek(i); out.append(im.convert("RGB").copy())
    return out


def pair(name, t_before, before, t_after, after, back_before=None, back_after=None, passed=()):
    """a side-by-side before / after animation of a route -> figures/review_anim/<name>.gif"""
    A.animate("tmp_before", t_before, before, back=back_before)
    A.animate("tmp_after", t_after, after, extra=passed, back=back_after)
    fa, fb = frames(ROOT / "figures/anim_tmp_before.gif"), frames(ROOT / "figures/anim_tmp_after.gif")
    n = max(len(fa), len(fb)); fa += [fa[-1]] * (n - len(fa)); fb += [fb[-1]] * (n - len(fb))
    w, h = fa[0].size; out = []
    for x, y in zip(fa, fb):
        c = Image.new("RGB", (2 * w, h), "white"); c.paste(x, (0, 0)); c.paste(y.resize((w, h)), (w, 0))
        out.append(c.resize((int(2 * w * 0.6), int(h * 0.6))).quantize(colors=48, method=Image.Quantize.MEDIANCUT))
    out = out[::2]                                                    # every second frame, small palette: a few MB
    p = OUT / f"{name}.gif"
    out[0].save(p, save_all=True, append_images=out[1:], duration=250, loop=0, optimize=True)
    print(f"wrote {p.relative_to(ROOT)}: {len(out)} frames", flush=True)


def zoom_return(name, out_nodes, back, focus, title, back_paths=None):
    """large animation of a return trip alone, zoomed to the focus nodes: outbound drawn faint for reference; black
    dots where the return drives a road side the round trip has already driven"""
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    trip = set(); out = A.samples(out_nodes, False, trip); ret = A.samples(back, False, trip, back_paths)
    la = [A.CG["nodes"][n]["lat"] for n in focus]; lo = [A.CG["nodes"][n]["lon"] for n in focus]; pad = 0.006
    box = (min(lo) - pad, max(lo) + pad, min(la) - pad, max(la) + pad)
    inside = [i for i, p in enumerate(ret) if box[0] <= p[1] <= box[1] and box[2] <= p[0] <= box[3]]
    seg = ret[max(0, inside[0] - 5):inside[-1] + 6]
    fig, ax = plt.subplots(figsize=(13, 13))
    for c in (l["geom"] for l in A.LINKS):
        ax.plot([q[1] for q in c], [q[0] for q in c], color="#d9dcd6", lw=1.2, zorder=0)
    ax.plot([q[1] for q in out], [q[0] for q in out], color="#d7263d", lw=2, alpha=0.35, zorder=1, label="outbound (for reference)")
    for n in dict.fromkeys(out_nodes + back):
        nd = A.CG["nodes"][n]
        if box[0] <= nd["lon"] <= box[1] and box[2] <= nd["lat"] <= box[3] and nd["label"] not in UNNAMED:
            ax.scatter(nd["lon"], nd["lat"], s=160, marker="*", color="black", zorder=6)
            ax.annotate(nd["label"][:30], (nd["lon"], nd["lat"]), fontsize=13, xytext=(8, 6), textcoords="offset points", zorder=6)
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3]); ax.set_aspect(1 / A.T.CL); ax.set_xticks([]); ax.set_yticks([])
    trail, = ax.plot([], [], color="#2e86ab", lw=5, zorder=3, label="return trip")
    bad = ax.scatter([], [], s=40, color="black", zorder=5, label="road side already driven on this round trip")
    bus = ax.scatter([], [], s=420, marker="s", color="#2e86ab", edgecolors="white", linewidths=2, zorder=8)
    head = fig.text(0.02, 0.975, "", fontsize=16, va="top")
    ax.legend(loc="lower left", fontsize=12)
    pts = [(p[1], p[0]) for p in seg]; hist = []; hb = []
    step = max(1, len(pts) // 120)
    fr = list(range(0, len(pts), step)) + [len(pts) - 1] * 10

    def draw(i):
        """draw frame i of the zoomed return-trip animation"""
        p = seg[i]; hist[:] = pts[:i + 1]; hb[:] = [(q[1], q[0]) for q in seg[:i + 1] if q[4]]
        trail.set_data([q[0] for q in hist], [q[1] for q in hist])
        bad.set_offsets(np.array(hb) if hb else np.empty((0, 2))); bus.set_offsets([[p[1], p[0]]])
        to = A.CG["nodes"][p[3]]["label"]
        head.set_text(f"{title}\nheading for {to if to not in UNNAMED else 'stop ' + str(p[3])}"
                      + ("   ⚠ this road side was already driven" if p[4] else ""))
        head.set_color("#b00" if p[4] else "black")
        return trail, bad, bus, head
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.01)
    anim = FuncAnimation(fig, draw, frames=fr, interval=150)
    path = OUT / f"{name}.gif"; anim.save(path, writer=PillowWriter(fps=7)); plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}; return points in view {len(seg)}, of them on a road side already driven {sum(1 for q in seg if q[4])}")


def main():
    """render the review animations chosen by the command-line flag"""
    A.SIDE_MARK = True; OUT.mkdir(exist_ok=True)
    for (a_, b_), L in review_edges.load().items():          # review-only edges (tools/review_edges.py)
        A.EDGE[(a_, b_)] = list(L)
    if "--zoom" in sys.argv:             # 300 buses R5, fixed return trip, around Lomprayah and Central Floresta
        X = json.loads((DATA / "review_fixed.json").read_text(encoding="utf-8"))
        ns = X["300"]["network"][4]["nodes"]; back = json.loads((DATA / "review_backs/b300_R5.json").read_text(encoding="utf-8"))
        zoom_return("b300_R5_return_zoom", ns, back, [54, 27, 78, 2, 56, 0],
                    "300 buses R5 return: Thaihua - Central Floresta - Lomprayah - Naka, southbound side, no U-turn")
        return
        for f in sorted((DATA / "review_backs/options").glob("b300_R5_*.json")):   # the options shown to the user
            zoom_return(f"{f.stem}_zoom", ns, json.loads(f.read_text(encoding="utf-8")), [54, 27, 78, 2, 56, 0],
                        f"300 buses R5 return, option {f.stem.split('_')[2]}: " + {"A": "call at Lomprayah (U-turn north of it)",
                        "B": "pass Lomprayah southbound, reach Naka via King Power", "C": "bypass Lomprayah and Naka on a parallel road",
                        "D": "Thaihua - Central Floresta - Lomprayah - Naka - Bantaladnua (your order)"}[f.stem.split("_")[2]])
        return
    if "--unchanged" in sys.argv:        # routes tools/review_fix.py left as trained (only in-and-out runs to named places)
        X = json.loads((DATA / "review_fixed.json").read_text(encoding="utf-8"))
        for b_, d in X.items():
            for k, nt in enumerate(d["notes"]):
                if nt.get("approved_by_user") or nt["moves"]:
                    continue
                ns = d["network"][k]["nodes"]
                A.animate("tmp_one", f"{b_} buses R{k + 1} (unchanged, as trained): {nt['km_before']} km, repeated road "
                          f"{nt['repeated_km_before']} km, every {d['network'][k]['headway']} min", ns)
                fr = frames(ROOT / "figures/anim_tmp_one.gif")
                fr = [f.resize((int(f.width * 0.8), int(f.height * 0.8))) for f in fr[::2]]
                for f in fr:
                    f.info.pop("transparency", None)
                p_ = OUT / f"unchanged_b{b_}_R{k + 1}.gif"
                fr[0].save(p_, save_all=True, append_images=fr[1:], duration=250, loop=0)
                print(f"wrote {p_.relative_to(ROOT)}", flush=True)
        (ROOT / "figures/anim_tmp_one.gif").unlink(missing_ok=True)
        return
    if "--returns" in sys.argv:          # the return-trip fixes of the second review (data/review_backs/)
        X = json.loads((DATA / "review_fixed.json").read_text(encoding="utf-8"))
        for f in sorted((DATA / "review_backs").glob("*.json")):
            b, rk = f.stem.split("_"); k = int(rk[1:]) - 1
            ns = X[b[1:]]["network"][k]["nodes"]; back = json.loads(f.read_text(encoding="utf-8"))
            passed = [n for n in dict.fromkeys(ns) if n not in back and A.CG["nodes"][n]["label"] not in UNNAMED]
            pair(f"{f.stem}_return", f"{b[1:]} buses {rk} BEFORE: return reverses the outbound", ns,
                 f"{b[1:]} buses {rk} FIXED: return serves stops from its own side", ns, back_after=back, passed=passed)
        for f in ("anim_tmp_before.gif", "anim_tmp_after.gif"):
            (ROOT / "figures" / f).unlink(missing_ok=True)
        return
    X = json.loads((DATA / "review_fixed.json").read_text(encoding="utf-8"))
    for b, d in X.items():
        for k, nt in enumerate(d["notes"]):
            if nt.get("approved_by_user") or not nt["moves"]:
                continue
            before, after = nt["before"], nt["after"]
            passed = [n for n in dict.fromkeys(before) if n not in after and A.CG["nodes"][n]["label"] not in UNNAMED]
            pair(f"b{b}_R{k + 1}", f"{b} buses R{k + 1} AS TRAINED: {nt['km_before']} km, repeated {nt['repeated_km_before']} km",
                 before, f"{b} buses R{k + 1} FIXED: {nt['km_after']} km, repeated {nt['repeated_km_after']} km", after, passed=passed)
    for f in ("anim_tmp_before.gif", "anim_tmp_after.gif"):
        (ROOT / "figures" / f).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
