"""Signal delay and capacity at junctions -> network.npz fields cap (updated, keeps cap_mid) and tsig (minutes)

    py RL_Bus/sim/junctions.py

OSM traffic signals in Phuket (data/osm_signals.json). A divided junction is often mapped as 2-4 signal nodes, so signal
nodes closer than CLUSTER_M are merged into one junction (single linkage).
Approach link = a link whose end node is within SIG_M of a junction's signal nodes and whose start node is not
(links inside the junction box get no second delay). Approach: capacity x G_C (share of green for that approach) and a
fixed delay TSIG_MIN (Webster uniform delay d = C (1 - g/C)^2 / (2 (1 - g/C x x)) at cycle C = 120 s, g/C = 0.55,
low saturation x: about 0.3 min). Signalised pedestrian crossings on a link: capacity x 0.85, +0.1 min each.
The BPR curve adds the delay that rises with volume on top.
"""
import json
import math
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
SIG_M, CLUSTER_M, G_C, TSIG_MIN = 40, 60, 0.55, 0.30


def main():
    """merge OSM traffic-signal nodes into junctions and set signal capacity and delay on their approaches -> data/network.npz"""
    net = dict(np.load(DATA / "network.npz"))
    links = json.loads((DATA / "network_links.json").read_text(encoding="utf-8"))
    sig = json.loads((DATA / "osm_signals.json").read_text())["elements"]
    J = np.array([[e["lat"], e["lon"]] for e in sig if e["tags"].get("highway") == "traffic_signals"])
    X = np.array([[e["lat"], e["lon"]] for e in sig if e["tags"].get("highway") != "traffic_signals"])
    cos0 = math.cos(math.radians(7.95))
    dist_m = lambda P, q: np.hypot((P[:, 0] - q[0]) * 110.57, (P[:, 1] - q[1]) * 111.32 * cos0) * 1000
    # cluster signal nodes into junctions
    lab = -np.ones(len(J), int); nj = 0
    for i in range(len(J)):
        if lab[i] >= 0:
            continue
        stack = [i]; lab[i] = nj
        while stack:
            k = stack.pop()
            for m in np.where((dist_m(J, J[k]) <= CLUSTER_M) & (lab < 0))[0]:
                lab[m] = nj; stack.append(m)
        nj += 1
    cap = net.get("cap_mid", net["cap"]).astype(float).copy(); tsig = np.zeros(len(links))
    na = nx = 0
    for i, l in enumerate(links):
        g = np.array(l["geom"])
        de, ds = dist_m(J, g[-1]), dist_m(J, g[0])
        if de.min() <= SIG_M:
            jend = set(lab[de <= SIG_M]); jstart = set(lab[ds <= SIG_M])
            if not (jend & jstart):                    # an approach, not a link inside the junction box
                cap[i] *= G_C; tsig[i] += TSIG_MIN; na += 1
        if len(X):
            dx = np.hypot((X[:, None, 0] - g[None, :, 0]) * 110.57, (X[:, None, 1] - g[None, :, 1]) * 111.32 * cos0).min(1) * 1000
            k = int((dx <= 25).sum())
            if k:
                cap[i] *= 0.85 ** k; tsig[i] += 0.1 * k; nx += 1
    net["cap_mid"] = net.get("cap_mid", net["cap"]); net["cap"] = cap; net["tsig"] = tsig
    np.savez_compressed(DATA / "network.npz", **net)
    print(f"{len(J)} signal nodes -> {nj} signalised junctions; {na} approach links; {nx} links with signal crossings")


if __name__ == "__main__":
    main()
