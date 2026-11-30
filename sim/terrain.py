"""Hill and curve slowdowns for the network links -> updates v0 in RL_Bus/data/network.npz (keeps v0_flat)

    py RL_Bus/sim/terrain.py

Grade: ground heights (AWS terrain tiles, sim/elevation.py) every 50 m along the link, smoothed over 150 m; mean
absolute grade g (%), after a 250 m moving median (removes tree and building spikes) and a 350 m moving mean. Curvature: link length / straight-line length over 200 m windows (sinuosity s).
Free-flow speed x 1 / (1 + GRADE_K x max(0, g - GRADE_FREE)) x 1 / (1 + CURVE_K x (s - 1)), at least MIN_FACTOR. Assumption, to be checked
against the counts (e.g. the Patong and Kamala hill roads).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import elevation  # noqa: E402

GRADE_K, CURVE_K, MIN_FACTOR = 0.05, 1.5, 0.45
GRADE_FREE = 3.0      # % : grades below this are within DEM noise (SRTM on flat roads reads 1-3%) and do not slow traffic


def resample(g, step=0.05):
    """points every step km along a polyline"""
    pts = [g[0]]; acc = 0.0
    out = [g[0]]
    for a, b in zip(g[:-1], g[1:]):
        d = math.hypot((b[0] - a[0]) * 110.57, (b[1] - a[1]) * 110.3)
        if d == 0:
            continue
        t = step - acc
        while t <= d:
            f = t / d; out.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))); t += step
        acc = (acc + d) % step
    out.append(g[-1])
    return out


def main():
    """grade and curvature of every link from the elevation tiles, and the speed factors -> data/network.npz"""
    links = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
    net = dict(np.load(DATA / "network.npz"))
    dem = elevation.DEM()
    v0 = net.get("v0_flat", net["v0"]).copy()
    grade = np.zeros(len(links)); sinu = np.ones(len(links)); fac = np.ones(len(links))
    for i, l in enumerate(links):
        g = l["geom"]
        p = resample(g)
        if len(p) >= 4:
            h = np.array([dem.height(a, b) for a, b in p])
            m = 2; h = np.array([np.median(h[max(0, i - m): i + m + 1]) for i in range(len(h))])   # 250 m moving median
            k = 3; hs = np.convolve(np.pad(h, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
            grade[i] = float(np.abs(np.diff(hs)).mean() / 50 * 100)
            st = []
            for j in range(0, len(p) - 4, 2):
                ch = sum(math.hypot((p[q + 1][0] - p[q][0]) * 110.57, (p[q + 1][1] - p[q][1]) * 110.3) for q in range(j, j + 4))
                sl = math.hypot((p[j + 4][0] - p[j][0]) * 110.57, (p[j + 4][1] - p[j][1]) * 110.3)
                if sl > 0.05:
                    st.append(ch / sl)
            if st:
                sinu[i] = float(np.mean(st))
        fac[i] = max(MIN_FACTOR, 1 / (1 + GRADE_K * max(0.0, grade[i] - GRADE_FREE)) / (1 + CURVE_K * max(0.0, sinu[i] - 1)))
    net["v0_flat"] = v0; net["v0"] = np.maximum(15.0, v0 * fac); net["grade_pct"] = grade; net["sinuosity"] = sinu
    np.savez_compressed(DATA / "network.npz", **net)
    for l, gr, s, f in zip(links, grade, sinu, fac):
        l["grade_pct"] = round(float(gr), 1); l["sinuosity"] = round(float(s), 3); l["speed_factor"] = round(float(f), 2)
    (DATA / "network_links.json").write_text(json.dumps(links, ensure_ascii=False), encoding="utf-8")
    slow = sorted(range(len(links)), key=lambda i: fac[i])[:12]
    print("slowest:", [(links[i]["name"][:22], links[i]["ref"], round(grade[i], 1), round(sinu[i], 2), round(fac[i], 2)) for i in slow])
    print("km-weighted mean factor", round(float((fac * net["km"]).sum() / net["km"].sum()), 3))


if __name__ == "__main__":
    main()
