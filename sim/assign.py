"""Static traffic assignment on the Phuket network: shortest paths (numba Dijkstra), all-or-nothing loading, and
user equilibrium by Frank-Wolfe with the BPR delay function.

Graph = road links + zone connectors. Each zone has an origin node (out-connectors only) and a destination node
(in-connectors only), so no path runs through a zone centroid.
"""
import math

import numpy as np
from numba import njit

BPR_A, BPR_B = 0.15, 4.0


@njit(cache=True)
def _dijkstra(src, n, off, adj_link, link_b, cost, dist, pred):
    """shortest path tree from node src over the link graph (CSR adjacency, binary heap): fills dist and pred (incoming link)"""
    for i in range(n):
        dist[i] = 1e18; pred[i] = -1
    dist[src] = 0.0
    hk = np.empty(n * 4 + 16); hv = np.empty(n * 4 + 16, np.int64); hs = 0
    hk[0] = 0.0; hv[0] = src; hs = 1
    while hs > 0:
        d = hk[0]; u = hv[0]
        hs -= 1
        if hs > 0:
            hk[0] = hk[hs]; hv[0] = hv[hs]
            i = 0
            while True:
                l = 2 * i + 1; r = l + 1; m = i
                if l < hs and hk[l] < hk[m]: m = l
                if r < hs and hk[r] < hk[m]: m = r
                if m == i: break
                hk[i], hk[m] = hk[m], hk[i]; hv[i], hv[m] = hv[m], hv[i]; i = m
        if d > dist[u]:
            continue
        for k in range(off[u], off[u + 1]):
            e = adj_link[k]; v = link_b[e]; nd = d + cost[e]
            if nd < dist[v]:
                dist[v] = nd; pred[v] = e
                if hs >= hk.shape[0]:
                    nk = np.empty(hk.shape[0] * 2); nv = np.empty(hk.shape[0] * 2, np.int64)
                    nk[:hs] = hk[:hs]; nv[:hs] = hv[:hs]; hk = nk; hv = nv
                j = hs; hk[j] = nd; hv[j] = v; hs += 1
                while j > 0:
                    p = (j - 1) // 2
                    if hk[p] <= hk[j]: break
                    hk[p], hk[j] = hk[j], hk[p]; hv[p], hv[j] = hv[j], hv[p]; j = p


@njit(cache=True)
def _aon(orig_nodes, dest_nodes, od, n, off, adj_link, link_a, link_b, cost, nlinks):
    """all-or-nothing: od[z_o, z_d] trips loaded on shortest paths; returns link flows and the skim (cost)"""
    flow = np.zeros(nlinks); Z = orig_nodes.shape[0]
    skim = np.empty((Z, Z))
    dist = np.empty(n); pred = np.empty(n, np.int64)
    node_load = np.zeros(n)
    for zo in range(Z):
        _dijkstra(orig_nodes[zo], n, off, adj_link, link_b, cost, dist, pred)
        for zd in range(Z):
            skim[zo, zd] = dist[dest_nodes[zd]]
        tot = 0.0
        for zd in range(Z):
            tot += od[zo, zd]
        if tot <= 0:
            continue
        for i in range(n):
            node_load[i] = 0.0
        for zd in range(Z):
            node_load[dest_nodes[zd]] += od[zo, zd]
        order = np.argsort(-dist)
        for ii in range(n):
            v = order[ii]
            if node_load[v] == 0.0 or dist[v] >= 1e17:
                continue
            e = pred[v]
            if e < 0:
                continue
            flow[e] += node_load[v]
            node_load[link_a[e]] += node_load[v]
    return flow, skim


@njit(cache=True)
def _skim_along(orig_nodes, dest_nodes, n, off, adj_link, link_a, link_b, cost, length):
    """length (e.g. km) along the least-cost path for every zone pair"""
    Z = orig_nodes.shape[0]
    out = np.empty((Z, Z))
    dist = np.empty(n); pred = np.empty(n, np.int64); acc = np.zeros(n)
    for zo in range(Z):
        _dijkstra(orig_nodes[zo], n, off, adj_link, link_b, cost, dist, pred)
        order = np.argsort(dist)
        for ii in range(n):
            v = order[ii]
            if dist[v] >= 1e17:
                acc[v] = 1e18
                continue
            e = pred[v]
            acc[v] = 0.0 if e < 0 else acc[link_a[e]] + length[e]
        for zd in range(Z):
            out[zo, zd] = acc[dest_nodes[zd]]
    return out


class Graph:
    """road links (from network.npz) + connectors to zones"""

    def __init__(self, net, zones_lat, zones_lon, k_conn=3, conn_kmh=20.0, max_conn_km=4.0):
        """road graph plus one origin and one destination connector node per zone (k_conn nearest road nodes, connector speed conn_kmh)"""
        self.N = len(net["node_lat"]); Z = len(zones_lat); self.Z = Z
        la, lo = net["node_lat"], net["node_lon"]
        a = list(net["a"]); b = list(net["b"]); km = list(net["km"]); cap = list(net["cap"]); v0 = list(net["v0"])
        self.nroad = len(a)
        self.orig = np.arange(Z) + self.N; self.dest = np.arange(Z) + self.N + Z
        cos0 = math.cos(math.radians(float(np.mean(la))))
        for z in range(Z):
            d = np.hypot((la - zones_lat[z]) * 110.57, (lo - zones_lon[z]) * 111.32 * cos0)
            near = np.argsort(d)[:k_conn]
            near = [i for i in near if d[i] <= max_conn_km] or [int(np.argmin(d))]
            for i in near:
                dk = max(0.2, float(d[i]) * 1.3)
                a.append(self.orig[z]); b.append(int(i)); km.append(dk); cap.append(1e9); v0.append(conn_kmh)
                a.append(int(i)); b.append(self.dest[z]); km.append(dk); cap.append(1e9); v0.append(conn_kmh)
        self.a = np.array(a, np.int64); self.b = np.array(b, np.int64)
        self.km = np.array(km); self.cap = np.array(cap, float); self.v0 = np.array(v0, float)
        tsig = list(net["tsig"]) if "tsig" in net else [0.0] * self.nroad
        self.tsig = np.array(tsig + [0.0] * (len(self.km) - self.nroad))
        self.t0 = self.km / self.v0 * 60.0 + self.tsig          # minutes (running + fixed signal delay)
        self.n = self.N + 2 * Z; self.L = len(self.a)
        order = np.argsort(self.a, kind="stable")
        self.adj = order.astype(np.int64)
        self.off = np.zeros(self.n + 1, np.int64)
        np.add.at(self.off, self.a + 1, 1); self.off = np.cumsum(self.off)

    def times(self, flow):
        """link travel times at the given flows (BPR)"""
        return self.t0 * (1.0 + BPR_A * (flow / self.cap) ** BPR_B)

    def delay(self, flow):
        """PCU-hours of delay over free-flow (incl. fixed signal delay) on road links"""
        R = self.nroad
        return float((flow[:R] * (self.times(flow)[:R] - self.t0[:R])).sum() / 60 + (flow[:R] * self.tsig[:R]).sum() / 60)

    def aon(self, od, cost):
        """all-or-nothing assignment of the OD matrix at the given link costs: (link flows, zone-to-zone skim)"""
        return _aon(self.orig, self.dest, od, self.n, self.off, self.adj, self.a, self.b, cost, self.L)

    def skim(self, cost=None):
        """zone-to-zone travel time skim at the given link costs (free-flow times by default)"""
        Z = self.Z
        _, s = self.aon(np.zeros((Z, Z)), self.t0 if cost is None else cost)
        return s

    def skim_km(self, cost):
        """road km along the least-cost (time) paths"""
        return _skim_along(self.orig, self.dest, self.n, self.off, self.adj, self.a, self.b, cost, self.km)

    def path(self, src, dst, cost):
        """links of the least-cost path between two graph nodes"""
        dist = np.empty(self.n); pred = np.empty(self.n, np.int64)
        _dijkstra(src, self.n, self.off, self.adj, self.b, cost, dist, pred)
        out, v = [], dst
        while v != src and pred[v] >= 0:
            out.append(int(pred[v])); v = int(self.a[pred[v]])
        return out[::-1]

    def equilibrium(self, od, iters=40, gap_tol=1e-3, fixed=None, verbose=False):
        """Frank-Wolfe UE. od: PCU per hour (Z x Z). fixed: preload PCU on links (e.g. buses). Returns flow, times, info"""
        pre = np.zeros(self.L) if fixed is None else fixed
        x, _ = self.aon(od, self.times(pre))
        gap = 1.0
        for it in range(iters):
            t = self.times(x + pre)
            y, skim = self.aon(od, t)
            tstt = float((x * t).sum()); sptt = float((y * t).sum())
            gap = (tstt - sptt) / max(tstt, 1e-9)
            if verbose:
                print(f"  FW {it:2d} gap {gap:.5f}")
            if gap < gap_tol:
                break
            d = y - x
            lo_, hi_ = 0.0, 1.0                                 # bisection on the Beckmann derivative
            for _ in range(20):
                m = (lo_ + hi_) / 2
                g = float((d * self.times(x + m * d + pre)).sum())
                if g > 0: hi_ = m
                else: lo_ = m
            x = x + (lo_ + hi_) / 2 * d
        t = self.times(x + pre)
        _, skim = self.aon(np.zeros_like(od), t)
        return x, t, skim, {"iterations": it + 1, "relative_gap": gap}
