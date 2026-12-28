"""Grow a compact, resilient railway from population cells and 50 peaks.

Usage: python entry.py city.json network.json
Deterministic; uses only numpy, scipy and networkx.
"""
import json
import math
import random
import sys

import numpy as np
import networkx as nx
from scipy.spatial import cKDTree, Delaunay
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, dijkstra

EPS = 0.998


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
def delaunay_pairs(P):
    tri = Delaunay(P)
    E = set()
    for s in tri.simplices:
        for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
            E.add((min(int(a), int(b)), max(int(a), int(b))))
    return sorted(E)


def is_2ec(edges, n):
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges)
    if not nx.is_connected(G):
        return False
    return len(list(nx.bridges(G))) == 0


def all_pairs(n, edges, nodes):
    INF = 1e9
    D = np.full((n, n), INF)
    np.fill_diagonal(D, 0.0)
    for a, b in edges:
        w = math.dist(nodes[a], nodes[b])
        if w < D[a, b]:
            D[a, b] = D[b, a] = w
    for k in range(n):
        D = np.minimum(D, D[:, k:k + 1] + D[k:k + 1, :])
    return D


def mean_detour(P, D):
    n = len(P)
    euc = cdist(P, P)
    iu = np.triu_indices(n, 1)
    return float(np.mean(D[iu] / euc[iu]))


def augment_mst(nodes, T, pool):
    """Greedy tree augmentation: add Delaunay chords covering tree bridges."""
    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))
    G.add_edges_from(T)
    Tset = set(tuple(sorted(e)) for e in T)
    chosen = list(T)
    pool = [e for e in pool if e not in Tset]
    paths = {}
    for (u, v) in pool:
        path = nx.shortest_path(G, u, v)
        paths[(u, v)] = [tuple(sorted((path[i], path[i + 1]))) for i in range(len(path) - 1)]
    while True:
        br = set(tuple(sorted(e)) for e in nx.bridges(G))
        if not br:
            break
        best, bv = None, 0.0
        for e in pool:
            if G.has_edge(*e):
                continue
            cov = sum(1 for t in paths[e] if t in br)
            if cov == 0:
                continue
            cost = math.dist(nodes[e[0]], nodes[e[1]])
            val = cov / cost
            if val > bv:
                bv, best = val, e
        if best is None:
            break
        chosen.append(best)
        G.add_edge(*best)
    return chosen


def greedy_detour_chords(P, edges, pool, target):
    """Add chords greedily maximizing mean-detour reduction per km."""
    n = len(P)
    edges = list(edges)
    D = all_pairs(n, edges, P)
    euc = cdist(P, P)
    iu = np.triu_indices(n, 1)
    euc_t = euc[iu]
    cur = float(np.mean(D[iu] / euc_t))
    inE = set(tuple(sorted(e)) for e in edges)
    pool = [e for e in pool if tuple(sorted(e)) not in inE]
    guard = 0
    while cur > target and guard < 400:
        guard += 1
        best, bg, bl = None, 0.0, 0.0
        for (u, v) in pool:
            w = euc[u, v]
            alt = np.minimum(D[:, u:u + 1] + w + D[v:v + 1, :],
                             D[:, v:v + 1] + w + D[u:u + 1, :])
            dn = np.minimum(D, alt)
            gain = (D[iu] - dn[iu]) / euc_t
            g = float(gain.mean())
            val = g / w
            if val > bg:
                bg, best, bl = val, (u, v), g
        if best is None or bg <= 0:
            break
        u, v = best
        w = euc[u, v]
        alt = np.minimum(D[:, u:u + 1] + w + D[v:v + 1, :],
                         D[:, v:v + 1] + w + D[u:u + 1, :])
        D = np.minimum(D, alt)
        edges.append((u, v))
        pool.remove(best)
        cur -= bl
    return edges, cur


def prune_edges(P, edges, target):
    """Remove edges (longest first) while keeping 2EC and detour <= target."""
    edges = list(edges)
    changed = True
    while changed:
        changed = False
        for e in sorted(edges, key=lambda e: -math.dist(P[e[0]], P[e[1]])):
            cand = [x for x in edges if x != e]
            if len(cand) < len(P):
                continue
            if not is_2ec(cand, len(P)):
                continue
            D = all_pairs(len(P), cand, P)
            if mean_detour(P, D) > target:
                continue
            edges = cand
            changed = True
    return edges


# ----------------------------------------------------------------------------
# Core LNS: 2-edge-connected spanner on the 50 peaks
# ----------------------------------------------------------------------------
def repair_core(P, edges, D, pool, euc):
    n = len(P)
    edges = list(edges)
    inE = set(tuple(sorted(e)) for e in edges)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges)
    # reconnect components first (removing several edges can split the graph)
    while True:
        comps = list(nx.connected_components(G))
        if len(comps) == 1:
            break
        comp_of = {u: i for i, c in enumerate(comps) for u in c}
        best, bw = None, 1e18
        for (u, v) in pool:
            if (u, v) in inE or comp_of[u] == comp_of[v]:
                continue
            w = euc[u, v]
            if w < bw:
                bw, best = w, (u, v)
        if best is None:
            raise RuntimeError("cannot reconnect")
        edges.append(best)
        inE.add(best)
        G.add_edge(*best)
    # cover every remaining tree bridge with chords
    guard = 0
    while True:
        br = set(tuple(sorted(e)) for e in nx.bridges(G))
        if not br:
            break
        best, bv = None, 0.0
        for (u, v) in pool:
            if (u, v) in inE:
                continue
            path = nx.shortest_path(G, u, v)
            cov = sum(1 for i in range(len(path) - 1)
                      if tuple(sorted((path[i], path[i + 1]))) in br)
            if cov == 0:
                continue
            val = cov / euc[u, v]
            if val > bv:
                bv, best = val, (u, v)
        if best is None:
            raise RuntimeError("cannot repair bridges")
        edges.append(best)
        inE.add(best)
        G.add_edge(*best)
        guard += 1
        if guard > 250:
            raise RuntimeError("bridge repair loop")
    edges, _ = greedy_detour_chords(P, edges,
                                    [e for e in pool if e not in inE], D)
    edges = prune_edges(P, edges, D)
    return edges


def core_lns(P, D, iters=100, seed=1):
    rng = random.Random(seed)
    n = len(P)
    euc = cdist(P, P)
    pool = delaunay_pairs(P)
    M = minimum_spanning_tree(euc).tocoo()
    T = [(int(a), int(b)) for a, b in zip(M.row, M.col)]
    cur = augment_mst(P, T, pool)
    cur, _ = greedy_detour_chords(P, cur, pool, D)
    cur = prune_edges(P, cur, D)

    def length(es):
        return float(sum(euc[a, b] for a, b in es))

    best = list(cur)
    bestL = length(cur)
    for it in range(iters):
        k = rng.choice([1, 2, 3, 4, 5, 6])
        es = sorted(cur, key=lambda e: -euc[e[0], e[1]])
        idxs = set()
        while len(idxs) < min(k, len(es) - n):
            r = rng.random()
            i = int((r ** 2.2) * len(es))
            idxs.add(i)
        removed = [es[i] for i in idxs]
        trial = [e for e in cur if e not in removed]
        try:
            cand = repair_core(P, trial, D, pool, euc)
        except Exception:
            continue
        if not is_2ec(cand, n):
            continue
        cL = length(cand)
        if cL < length(cur) - 1e-6:
            cur = cand
            if cL < bestL - 1e-6:
                best, bestL = list(cur), cL
    return best, bestL


# ----------------------------------------------------------------------------
# Fast grid masks: cells within EPS of a segment
# ----------------------------------------------------------------------------
class Grid:
    def __init__(self, X):
        self.X = X
        ys = X[:, 1].astype(float)
        order = np.argsort(ys, kind="stable")
        sy = ys[order]
        groups = []
        start = 0
        for i in range(1, len(sy) + 1):
            if i == len(sy) or sy[i] - sy[i - 1] > 0.05:
                groups.append((start, i))
                start = i
        row_y = np.array([sy[a:b].mean() for a, b in groups])
        self.row_y = row_y
        self.y0 = float(row_y[0])
        self.dy = float(np.median(np.diff(row_y))) if len(row_y) > 1 else 1.0
        rows = np.searchsorted(row_y, ys)
        rows = np.clip(rows, 0, len(row_y) - 1)
        prev = np.clip(rows - 1, 0, len(row_y) - 1)
        use_prev = np.abs(ys - row_y[prev]) < np.abs(ys - row_y[rows])
        rows = np.where(use_prev, prev, rows)
        self.nr = len(row_y)
        allrows = []
        for r in range(self.nr):
            sel = np.nonzero(rows == r)[0]
            sel = sel[np.argsort(X[sel, 0], kind="stable")]
            allrows.append(sel)
        self.ncols = max(len(s) for s in allrows)
        self.xg = np.full((self.nr, self.ncols), np.nan)
        self.cidx = np.full((self.nr, self.ncols), -1, dtype=int)
        for r, sel in enumerate(allrows):
            self.xg[r, :len(sel)] = X[sel, 0]
            self.cidx[r, :len(sel)] = sel

    def seg_cells(self, p, q, eps):
        x0, y0 = float(p[0]), float(p[1])
        x1, y1 = float(q[0]), float(q[1])
        ymin = min(y0, y1) - eps
        ymax = max(y0, y1) + eps
        r0 = int(np.searchsorted(self.row_y, ymin, side="left"))
        r1 = int(np.searchsorted(self.row_y, ymax, side="right")) - 1
        if r1 < r0:
            return np.zeros(0, int)
        xmin = min(x0, x1) - eps
        xmax = max(x0, x1) + eps
        xs = self.xg[r0:r1 + 1]
        ci = self.cidx[r0:r1 + 1]
        ok = (ci >= 0) & (xs >= xmin) & (xs <= xmax)
        if not ok.any():
            return np.zeros(0, int)
        ci = ci[ok]
        cxs = xs[ok]
        cys = np.broadcast_to(self.row_y[r0:r1 + 1, None], xs.shape)[ok]
        vx = x1 - x0
        vy = y1 - y0
        L2 = vx * vx + vy * vy
        wx = cxs - x0
        wy = cys - y0
        if L2 < 1e-14:
            d2 = wx * wx + wy * wy
        else:
            t = np.clip((wx * vx + wy * vy) / L2, 0.0, 1.0)
            d2 = (wx - t * vx) ** 2 + (wy - t * vy) ** 2
        return ci[d2 <= eps * eps]


def pairs_masks(grid, nodes, pairs, eps=EPS):
    rows, cols = [], []
    for k, (a, b) in enumerate(pairs):
        cs = grid.seg_cells(nodes[a], nodes[b], eps)
        if len(cs):
            rows.append(np.full(len(cs), k, np.int32))
            cols.append(cs.astype(np.int32))
    if rows:
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
    else:
        rows = np.zeros(0, np.int32)
        cols = np.zeros(0, np.int32)
    return csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                      shape=(len(pairs), len(grid.X)))


# ----------------------------------------------------------------------------
# Coverage growth + local search
# ----------------------------------------------------------------------------
class Engine:
    def __init__(self, city, n_cells=1600, radius=6.0):
        self.P = np.array(city["peaks"], float)
        X = np.array(city["people"], float)
        self.X = X
        self.pop = X[:, 2].astype(np.float64)
        self.tot = float(self.pop.sum())
        self.nc = len(X)
        self.grid = Grid(X)
        order = np.argsort(-self.pop, kind="stable")
        sel = []
        for i in order:
            if len(sel) >= n_cells:
                break
            if np.hypot(*(self.P - X[i, :2]).T).min() < 0.35:
                continue
            sel.append(int(i))
        self.cell_sel = np.array(sel, dtype=int)
        self.nodes = np.vstack([self.P, X[self.cell_sel, :2]])
        self.n = len(self.nodes)
        self.euc = cdist(self.nodes, self.nodes)
        tree = cKDTree(self.nodes)
        pairs = tree.query_pairs(radius, output_type="ndarray")
        pairs = pairs[pairs[:, 0] < pairs[:, 1]]
        if len(pairs):
            pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
        pairs = pairs.astype(np.int32)
        self.E = pairs
        self.L = self.euc[pairs[:, 0], pairs[:, 1]].astype(np.float64)
        self.M = pairs_masks(self.grid, self.nodes, pairs, EPS)
        self.edges_of = {(int(a), int(b)): k for k, (a, b) in enumerate(pairs)}
        self.mask_cache = {}

    def edge_mask_full(self, a, b):
        key = (min(a, b), max(a, b))
        m = self.mask_cache.get(key)
        if m is None:
            cs = self.grid.seg_cells(self.nodes[key[0]], self.nodes[key[1]], EPS)
            m = np.zeros(self.nc, bool)
            m[cs] = True
            self.mask_cache[key] = m
        return m

    def build_core(self, D, lns_seeds=(), lns_iters=100):
        P = self.P
        euc = cdist(P, P)
        pool = delaunay_pairs(P)
        M = minimum_spanning_tree(euc).tocoo()
        T = [(int(a), int(b)) for a, b in zip(M.row, M.col)]
        tree = augment_mst(P, T, pool)
        best, bestL = None, 1e18
        for db in (D - 0.06, D - 0.04, D - 0.02, D, D + 0.02):
            e, _ = greedy_detour_chords(P, tree, pool, db)
            e = prune_edges(P, e, D)
            if not is_2ec(e, len(P)):
                continue
            e = [(min(a, b), max(a, b)) for a, b in e]
            L = sum(euc[a, b] for a, b in e)
            if L < bestL - 1e-9:
                best, bestL = e, L
        for seed in lns_seeds:
            cand, cL = core_lns(P, D, iters=lns_iters, seed=seed)
            if not is_2ec(cand, len(P)):
                continue
            cand = [(min(a, b), max(a, b)) for a, b in cand]
            if cL < bestL - 1e-6:
                best, bestL = cand, cL
        return best

    def counts_from(self, edges):
        cnt = np.zeros(self.nc, np.int16)
        for a, b in edges:
            cnt += self.edge_mask_full(a, b)
        return cnt

    def covsum(self, cnt):
        return float(self.pop[cnt > 0].sum())

    def detour(self, edges):
        I = np.array([e[0] for e in edges] + [e[1] for e in edges], dtype=int)
        J = np.array([e[1] for e in edges] + [e[0] for e in edges], dtype=int)
        W = np.array([self.euc[e[0], e[1]] for e in edges] * 2, dtype=float)
        G = csr_matrix((W, (I, J)), shape=(self.n, self.n))
        Dm = dijkstra(G, directed=False, indices=np.arange(50))
        M = Dm[np.arange(50)[:, None], np.arange(50)[None, :]]
        if not np.all(np.isfinite(M)):
            return 99.0
        iu = np.triu_indices(50, 1)
        return float(np.mean(M[iu] / self.euc[:50, :50][iu]))

    def core_ok(self, edges):
        G = nx.Graph()
        G.add_nodes_from(range(self.n))
        G.add_edges_from(edges)
        comp = nx.node_connected_component(G, 0)
        if not all(i in comp for i in range(50)):
            return False
        Gp = G.subgraph(comp)
        br = list(nx.bridges(Gp))
        if not br:
            return True
        H = Gp.copy()
        H.remove_edges_from(br)
        part = {}
        for i, c in enumerate(nx.connected_components(H)):
            for u in c:
                part[u] = i
        T = nx.Graph()
        for u, v in br:
            T.add_edge(part[u], part[v])
        cnt = {}
        for i in range(50):
            cnt[part[i]] = cnt.get(part[i], 0) + 1
        for u, v in T.edges:
            seen = {u}
            stack = [u]
            while stack:
                x = stack.pop()
                for y in T[x]:
                    if y != v and y not in seen:
                        seen.add(y)
                        stack.append(y)
            a = sum(cnt.get(p, 0) for p in seen)
            if 0 < a < 50:
                return False
        return True

    def main_edges(self, edges):
        adj = {}
        for a, b in edges:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        seen = set(range(50))
        stack = [i for i in range(50) if i in adj]
        while stack:
            x = stack.pop()
            for y in adj.get(x, ()):
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        return [e for e in edges if e[0] in seen and e[1] in seen]

    def connected(self, edges):
        adj = {}
        for a, b in edges:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        if 0 not in adj:
            return False
        seen = {0}
        stack = [0]
        while stack:
            x = stack.pop()
            for y in adj.get(x, ()):
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        return len(seen) == len(adj)

    def grow(self, sel_edges, cnt, C, rng=None, temp=0.0):
        comp = np.zeros(self.n, bool)
        used = np.zeros(len(self.E), bool)
        for a, b in sel_edges:
            comp[a] = comp[b] = True
            k = self.edges_of.get((a, b))
            if k is not None:
                used[k] = True
        pop = self.pop
        tot = self.tot
        covsum = self.covsum(cnt)
        target = C * tot
        A = self.E[:, 0]
        B = self.E[:, 1]
        added = []
        Msp = self.M
        while covsum < target:
            w = np.where(cnt == 0, pop, 0.0).astype(np.float32)
            gains = Msp @ w
            elig = (~used) & (gains > 0) & (comp[A] | comp[B])
            if not elig.any():
                break
            ratio = np.full(len(self.E), -1.0)
            np.divide(gains, self.L, out=ratio, where=elig)
            ratio[~elig] = -1.0
            if rng is not None and temp > 0:
                nmax = min(6, int(elig.sum()))
                top = np.argpartition(-ratio, nmax - 1)[:nmax]
                top = top[ratio[top] > 0]
                if len(top) == 1:
                    k = int(top[0])
                else:
                    rr = ratio[top] / ratio[top].max()
                    pr = np.exp((rr - 1.0) / temp)
                    pr /= pr.sum()
                    k = int(rng.choices(list(top), weights=pr.tolist())[0])
            else:
                k = int(np.argmax(ratio))
                if ratio[k] <= 0:
                    break
            used[k] = True
            a, b = int(A[k]), int(B[k])
            sel_edges.append((a, b))
            added.append((a, b, k))
            comp[a] = comp[b] = True
            idx = Msp.getrow(k).indices
            cnt[idx] += 1
            covsum += pop[idx[cnt[idx] == 1]].sum()
        return added

    def prune(self, sel_edges, cnt, C, D):
        target = C * self.tot
        pop = self.pop
        covsum = self.covsum(cnt)
        changed = True
        while changed:
            changed = False
            for e in sorted(sel_edges, key=lambda e: -self.euc[e[0], e[1]]):
                m = self.edge_mask_full(*e)
                single = (cnt == 1) & m
                newcov = covsum - pop[single].sum()
                if newcov < target - 1e-6:
                    continue
                cand = [x for x in sel_edges if x != e]
                if not self.connected(cand):
                    continue
                if self.detour(cand) > D + 1e-9:
                    continue
                if not self.core_ok(cand):
                    continue
                cnt[m] -= 1
                covsum = newcov
                sel_edges.remove(e)
                changed = True
        return sel_edges, cnt

    def merge(self, sel_edges, cnt, C):
        target = C * self.tot
        pop = self.pop
        changed = True
        while changed:
            changed = False
            adj = {}
            for a, b in sel_edges:
                adj.setdefault(a, []).append(b)
                adj.setdefault(b, []).append(a)
            cands = [w for w, nb in adj.items() if w >= 50 and len(nb) == 2]
            cands.sort(key=lambda w: -(sum(self.euc[w, u] for u in adj[w]) -
                                       self.euc[adj[w][0], adj[w][1]]))
            for w in cands:
                u, v = adj[w]
                if u == v:
                    continue
                nu, nv = (min(u, v), max(u, v))
                if any((min(u, x), max(u, x)) == (nu, nv) for x in adj[u] if x != w):
                    continue
                if any((min(v, x), max(v, x)) == (nu, nv) for x in adj[v] if x != w):
                    continue
                old = self.euc[u, w] + self.euc[w, v]
                new = self.euc[u, v]
                if new > old + 1e-9:
                    continue
                m1 = self.edge_mask_full(u, w)
                m2 = self.edge_mask_full(w, v)
                m3 = self.edge_mask_full(u, v)
                c2 = cnt - m1 - m2 + m3
                newsum = float(pop[c2 > 0].sum())
                if newsum < target - 1e-6:
                    continue
                np.subtract(cnt, m1, out=cnt)
                np.subtract(cnt, m2, out=cnt)
                np.add(cnt, m3, out=cnt)
                sel_edges.remove((u, w) if (u, w) in sel_edges else (w, u))
                sel_edges.remove((w, v) if (w, v) in sel_edges else (v, w))
                sel_edges.append((nu, nv))
                changed = True
                break
        return sel_edges, cnt

    def solve(self, D=1.34, C=0.78, lns_iters=40, seed=12345,
              core_seeds=(0, 2, 3, 4, 7), core_iters=100):
        rng = random.Random(seed)
        core = self.build_core(D, lns_seeds=core_seeds, lns_iters=core_iters)
        core_set = set(core)
        sel = list(core)
        cnt = self.counts_from(sel)
        self.grow(sel, cnt, C)
        sel, cnt = self.prune(sel, cnt, C, D)
        sel, cnt = self.merge(sel, cnt, C)
        sel, cnt = self.prune(sel, cnt, C, D)
        best = list(sel)
        best_len = sum(self.euc[a, b] for a, b in best)
        for it in range(lns_iters):
            cov_edges = [e for e in best if e not in core_set]
            if not cov_edges:
                break
            frac = 0.18 + 0.22 * rng.random()
            rng.shuffle(cov_edges)
            nrem = max(1, int(frac * len(cov_edges)))
            removed = set(cov_edges[:nrem])
            trial = self.main_edges([e for e in best if e not in removed])
            cnt_t = self.counts_from(trial)
            temp = 0.0 if (it % 3 != 2) else (0.03 + 0.08 * rng.random())
            self.grow(trial, cnt_t, C, rng=rng if temp > 0 else None, temp=temp)
            trial, cnt_t = self.prune(trial, cnt_t, C, D)
            trial, cnt_t = self.merge(trial, cnt_t, C)
            tlen = sum(self.euc[a, b] for a, b in trial)
            if tlen < best_len - 1e-6:
                best, best_len = trial, tlen
        cnt = self.counts_from(best)
        best, cnt = self.prune(best, cnt, C, D)
        best, cnt = self.merge(best, cnt, C)
        best, cnt = self.prune(best, cnt, C, D)
        self.result = {"edges": best}
        return self.result

    def to_network(self):
        edges = self.result["edges"]
        used = sorted({v for e in edges for v in e})
        mp = {v: i for i, v in enumerate(used)}
        nodes = [[float(self.nodes[v][0]), float(self.nodes[v][1])] for v in used]
        links = [[int(mp[a]), int(mp[b])] for a, b in edges]
        return {"nodes": nodes, "links": links, "peaks": [int(mp[i]) for i in range(50)]}


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python entry.py city.json network.json")
    with open(sys.argv[1]) as f:
        city = json.load(f)
    engine = Engine(city, n_cells=1600, radius=6.0)
    engine.solve(D=1.34, C=0.78, lns_iters=40, seed=12345,
                 core_seeds=(0, 2, 3, 4, 7), core_iters=100)
    net = engine.to_network()
    with open(sys.argv[2], "w") as f:
        json.dump(net, f)


if __name__ == "__main__":
    main()
