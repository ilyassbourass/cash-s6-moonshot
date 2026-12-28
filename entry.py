"""Compact, resilient railway grown from population cells and 50 peaks.

Pipeline:
  1. Build a 2-edge-connected detour-bounded core over all 50 peaks (LNS).
  2. Subdivide core edges and grow a continuous coverage network to the
     highest-population cells, then improve it with spatial/random LNS.
  3. Post-optimize: prune redundant edges, merge degree-2 nodes, reparent
     bridge subtrees to closer points on the main network, and relocate
     non-peak nodes continuously (with exact-grid coverage/D checks).

Usage: python best_entry.py city.json network.json
Deterministic; uses only numpy, scipy and networkx.
"""
import collections
import json
import math
import random
import sys
import time

import numpy as np
import networkx as nx
from scipy.spatial import cKDTree, Delaunay
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree

EPS = 0.998
D_DEFAULT = 1.34
C_DEFAULT = 0.78


# ============================================================================
# Core (2-edge-connected detour spanner on the 50 peaks)
# ============================================================================
def _all_pairs_euc(n, edges, euc):
    D = np.full((n, n), 1e9)
    np.fill_diagonal(D, 0.0)
    for a, b in edges:
        w = euc[a, b]
        if w < D[a, b]:
            D[a, b] = D[b, a] = w
    for k in range(n):
        D = np.minimum(D, D[:, k:k + 1] + D[k:k + 1, :])
    return D


def _delaunay_pairs(P):
    tri = Delaunay(P)
    E = set()
    for s in tri.simplices:
        for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
            E.add((min(int(a), int(b)), max(int(a), int(b))))
    return sorted(E)


def _all_pool(P):
    n = len(P)
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def _greedy_chords(P, edges, pool, target, euc):
    n = len(P)
    edges = list(edges)
    D = _all_pairs_euc(n, edges, euc)
    iu = np.triu_indices(n, 1)
    i0, i1 = iu
    euc_t = euc[iu]
    cur = float(np.mean(D[iu] / euc_t))
    inE = set((min(a, b), max(a, b)) for a, b in edges)
    cand = [(min(a, b), max(a, b)) for a, b in pool if (min(a, b), max(a, b)) not in inE]
    guard = 0
    while cur > target and cand and guard < 2000:
        guard += 1
        U = np.array([c[0] for c in cand], dtype=int)
        V = np.array([c[1] for c in cand], dtype=int)
        W = euc[U, V]
        keep = W < D[U, V] - 1e-12
        if not keep.any():
            break
        cand = [cand[i] for i in np.nonzero(keep)[0]]
        U = U[keep]
        V = V[keep]
        W = W[keep]
        best_val, best_idx, best_gain = 0.0, -1, 0.0
        B = 96
        for s in range(0, len(U), B):
            u = U[s:s + B]
            v = V[s:s + B]
            w = W[s:s + B]
            Du = D[:, u][:, None, :]
            DvT = D[v, :].T[None, :, :]
            A1 = Du + w[None, None, :] + DvT
            A2 = D[:, v][:, None, :] + w[None, None, :] + D[u, :].T[None, :, :]
            alt = np.minimum(A1, A2)
            dn = np.minimum(D[:, :, None], alt)
            diff = (D[:, :, None] - dn)[i0, i1, :] / euc_t[:, None]
            gains = diff.mean(axis=0)
            vals = gains / w
            k = int(np.argmax(vals))
            if vals[k] > best_val:
                best_val = float(vals[k])
                best_idx = s + k
                best_gain = float(gains[k])
        if best_idx < 0 or best_val <= 0:
            break
        u, v, w = int(U[best_idx]), int(V[best_idx]), float(W[best_idx])
        alt = np.minimum(D[:, u:u + 1] + w + D[v:v + 1, :],
                         D[:, v:v + 1] + w + D[u:u + 1, :])
        D = np.minimum(D, alt)
        edges.append((u, v))
        cand.pop(best_idx)
        cur -= best_gain
    return edges


def _prune_core(P, edges, target, euc):
    edges = list(edges)
    n = len(P)
    iu = np.triu_indices(n, 1)
    changed = True
    while changed:
        changed = False
        for e in sorted(edges, key=lambda e: -euc[e[0], e[1]]):
            if len(edges) <= n:
                break
            cand = [x for x in edges if x != e]
            G = nx.Graph()
            G.add_nodes_from(range(n))
            G.add_edges_from(cand)
            if not nx.is_connected(G) or len(list(nx.bridges(G))) > 0:
                continue
            Dc = _all_pairs_euc(n, cand, euc)
            if float(np.mean(Dc[iu] / euc[iu])) > target:
                continue
            edges = cand
            changed = True
    return edges


def _bridge_tree_info(G):
    br = list(nx.bridges(G))
    H = G.copy()
    H.remove_edges_from(br)
    comps = list(nx.connected_components(H))
    comp_of = np.zeros(G.number_of_nodes(), dtype=int)
    for i, c in enumerate(comps):
        for u in c:
            comp_of[u] = i
    B = len(comps)
    T = [[] for _ in range(B)]
    for u, v in br:
        a, b = int(comp_of[u]), int(comp_of[v])
        T[a].append(b)
        T[b].append(a)
    dist = np.full((B, B), 99, dtype=np.int16)
    for s in range(B):
        dist[s, s] = 0
        stack = [s]
        while stack:
            x = stack.pop()
            for y in T[x]:
                if dist[s, y] > dist[s, x] + 1:
                    dist[s, y] = dist[s, x] + 1
                    stack.append(y)
    return comp_of, dist


def _repair_core(P, edges, Dtarget, euc, U, V, W):
    n = len(P)
    edges = list(edges)
    inE = set((min(a, b), max(a, b)) for a, b in edges)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges)
    while True:
        comps = list(nx.connected_components(G))
        if len(comps) == 1:
            break
        comp_of = np.zeros(n, dtype=int)
        for i, c in enumerate(comps):
            for u in c:
                comp_of[u] = i
        active = np.array([(a, b) not in inE for a, b in zip(U.tolist(), V.tolist())], dtype=bool)
        ok = active & (comp_of[U] != comp_of[V])
        if not ok.any():
            raise RuntimeError("cannot reconnect")
        idx = int(np.argmin(np.where(ok, W, 1e18)))
        a, b = int(U[idx]), int(V[idx])
        edges.append((a, b))
        inE.add((a, b))
        G.add_edge(a, b)
    guard = 0
    while True:
        br = list(nx.bridges(G))
        if not br:
            break
        comp_of, tdist = _bridge_tree_info(G)
        active = np.array([(a, b) not in inE for a, b in zip(U.tolist(), V.tolist())], dtype=bool)
        cov = tdist[comp_of[U], comp_of[V]].astype(float)
        val = np.where(active & (cov > 0), cov / W, -1.0)
        idx = int(np.argmax(val))
        if val[idx] <= 0:
            raise RuntimeError("cannot repair bridges")
        a, b = int(U[idx]), int(V[idx])
        edges.append((a, b))
        inE.add((a, b))
        G.add_edge(a, b)
        guard += 1
        if guard > 300:
            raise RuntimeError("bridge repair loop")
    pool_rest = [(a, b) for a, b in zip(U.tolist(), V.tolist()) if (a, b) not in inE]
    edges = _greedy_chords(P, edges, pool_rest, Dtarget, euc)
    edges = _prune_core(P, edges, Dtarget, euc)
    return edges


def _tsp_tour(P, euc, starts=8, seed=0):
    n = len(P)
    rng = random.Random(seed)
    best_t, best_l = None, 1e18
    for s in [0] + [rng.randrange(n) for _ in range(starts)]:
        unv = set(range(n))
        unv.remove(s)
        tour = [s]
        cur = s
        while unv:
            nxt = min(unv, key=lambda j: euc[cur, j])
            tour.append(nxt)
            unv.remove(nxt)
            cur = nxt
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    a, b = tour[i], tour[i + 1]
                    c, d = tour[j], tour[(j + 1) % n]
                    if euc[a, c] + euc[b, d] < euc[a, b] + euc[c, d] - 1e-9:
                        tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                        improved = True
        l = sum(euc[tour[i], tour[(i + 1) % n]] for i in range(n))
        if l < best_l:
            best_l, best_t = l, tour
    return [(min(best_t[i], best_t[(i + 1) % n]), max(best_t[i], best_t[(i + 1) % n])) for i in range(n)]


def _augment_mst(P, T, pool, euc):
    n = len(P)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(T)
    Tset = set((min(a, b), max(a, b)) for a, b in T)
    chosen = list(T)
    pool = [(min(a, b), max(a, b)) for a, b in pool if (min(a, b), max(a, b)) not in Tset]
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
            val = cov / euc[e[0], e[1]]
            if val > bv:
                bv, best = val, e
        if best is None:
            break
        chosen.append(best)
        G.add_edge(*best)
    return chosen


def _core_initial(P, Dtarget, euc, U, V, kind):
    n = len(P)
    if kind == "tsp":
        T = _tsp_tour(P, euc)
        e = _greedy_chords(P, T, _all_pool(P), Dtarget, euc)
        e = _prune_core(P, e, Dtarget, euc)
        return e
    del_pool = _delaunay_pairs(P)
    M = minimum_spanning_tree(euc).tocoo()
    T = [(int(a), int(b)) for a, b in zip(M.row, M.col)]
    cur = _augment_mst(P, T, del_pool, euc)
    cur = _greedy_chords(P, cur, _all_pool(P), Dtarget, euc)
    cur = _prune_core(P, cur, Dtarget, euc)
    return cur


def _core_lns(P, Dtarget, euc, U, V, W, iters=100, seed=1, start=None, kmax=8):
    rng = random.Random(seed)
    n = len(P)
    cur = list(start) if start is not None else _core_initial(P, Dtarget, euc, U, V, "mst")
    curL = float(sum(euc[a, b] for a, b in cur))
    best, bestL = list(cur), curL
    pool = list(zip(U.tolist(), V.tolist()))
    for it in range(iters):
        r = rng.random()
        if r < 0.20 and len(cur) > n:
            u = rng.randrange(n)
            inc = [e for e in cur if e[0] == u or e[1] == u]
            rng.shuffle(inc)
            k = len(inc) if rng.random() < 0.5 else rng.randint(1, len(inc))
            removed = set(inc[:k])
        elif r < 0.30 and len(cur) > n:
            e = rng.choice(cur)
            us = {e[0], e[1]}
            for _ in range(rng.choice([1, 2, 2, 3])):
                e2 = rng.choice(cur)
                us.add(e2[0])
                us.add(e2[1])
            rel = [x for x in cur if x[0] in us or x[1] in us]
            rng.shuffle(rel)
            removed = set(rel[:max(1, len(rel) // 2)])
        elif r < 0.45 and len(cur) > n:
            k = rng.randint(1, min(10, len(cur) - n))
            removed = set(rng.sample(cur, k))
        else:
            k = rng.choice([1, 1, 2, 2, 3, 4, 5, 6, kmax])
            es = sorted(cur, key=lambda e: -euc[e[0], e[1]])
            idxs = set()
            maxk = min(k, max(0, len(es) - n))
            while len(idxs) < maxk:
                rr = rng.random()
                idxs.add(int((rr ** 2.2) * len(es)))
            removed = {es[i] for i in idxs} if idxs else set()
        if not removed:
            continue
        trial = [e for e in cur if e not in removed]
        try:
            cand = _repair_core(P, trial, Dtarget, euc, U, V, W)
        except Exception:
            continue
        if len(cand) < n:
            continue
        cL = float(sum(euc[a, b] for a, b in cand))
        if cL < curL - 1e-7:
            cur, curL = cand, cL
            if cL < bestL - 1e-7:
                best, bestL = list(cur), cL
    return best, bestL


def build_core(P, D, seeds=(0, 2, 3, 4, 7), iters=100, kmax=8):
    n = len(P)
    euc = cdist(P, P)
    pool = _all_pool(P)
    U = np.array([e[0] for e in pool], dtype=int)
    V = np.array([e[1] for e in pool], dtype=int)
    W = euc[U, V]
    best, bestL = None, 1e18
    for st in ("mst", "tsp"):
        base = _core_initial(P, D, euc, U, V, st)
        bL = float(sum(euc[a, b] for a, b in base))
        if bL < bestL:
            best, bestL = base, bL
    for s in seeds:
        cand, cL = _core_lns(P, D, euc, U, V, W, iters=iters, seed=s, start=None, kmax=kmax)
        if cL < bestL - 1e-7:
            best, bestL = cand, cL
    return [(min(int(a), int(b)), max(int(a), int(b))) for a, b in best], bestL


# ============================================================================
# Exact grid geometry (no row-mean approximation)
# ============================================================================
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
        pad = 0.12
        ymin = min(y0, y1) - eps - pad
        ymax = max(y0, y1) + eps + pad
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
        cxs = self.X[ci, 0]
        cys = self.X[ci, 1]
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


# ============================================================================
# Integrated coverage solver
# ============================================================================
class Solver:
    def __init__(self, city, core, D=D_DEFAULT, C=C_DEFAULT, n_cells=1600,
                 radius=6.0, spacing=1.0, verbose=False):
        self.radius = radius
        self.t0 = time.time()
        self.verbose = verbose
        P = np.array(city["peaks"], float)
        X = np.array(city["people"], float)
        self.P = P
        self.X = X
        self.np = len(P)
        self.pop = X[:, 2].astype(np.float64)
        self.tot = float(self.pop.sum())
        self.nc = len(X)
        self.grid = Grid(X)
        self.D = D
        self.C = C
        self.core = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in core]
        eucP = cdist(P, P)
        self.coreL = float(sum(eucP[a, b] for a, b in self.core))
        if verbose:
            print(f"  core e={len(self.core)} L={self.coreL:.1f} t={time.time()-self.t0:.1f}s", flush=True)
        pts = []
        chain = []
        self.core_paths = []
        if spacing and spacing > 0:
            for a, b in self.core:
                L = float(np.hypot(*(P[a] - P[b])))
                m = max(1, int(round(L / spacing)))
                prev = int(a)
                path = []
                for k in range(1, m):
                    t = k / m
                    idx = self.np + len(pts)
                    pts.append(P[a] * (1 - t) + P[b] * t)
                    e = (min(prev, idx), max(prev, idx))
                    chain.append(e)
                    path.append(e)
                    prev = idx
                e = (min(prev, int(b)), max(prev, int(b)))
                chain.append(e)
                path.append(e)
                self.core_paths.append(path)
        else:
            for a, b in self.core:
                e = (min(int(a), int(b)), max(int(a), int(b)))
                chain.append(e)
                self.core_paths.append([e])
        nsplit = len(pts)
        order = np.argsort(-self.pop, kind="stable")
        sel = []
        for i in order:
            if len(sel) >= n_cells:
                break
            if np.hypot(*(P - X[i, :2]).T).min() < 0.35:
                continue
            sel.append(int(i))
        self.cell_sel = np.array(sel, dtype=int)
        base = [P] + ([np.array(pts)] if nsplit else []) + [X[self.cell_sel, :2]]
        self.n = sum(len(a) for a in base)
        self.pos = np.vstack(base)
        self.nsplit = nsplit
        self.ncore = self.np + nsplit
        self.chain = chain
        self.euc = cdist(self.pos, self.pos)
        tree = cKDTree(self.pos)
        pairs = tree.query_pairs(self.radius, output_type="ndarray")
        pairs = pairs[pairs[:, 0] < pairs[:, 1]]
        eset = set(map(tuple, pairs.tolist()))
        extra = [e for e in chain if e not in eset]
        if extra:
            pairs = np.vstack([pairs, np.array(extra)])
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
        pairs = pairs.astype(np.int32)
        self.E = pairs
        self.A = pairs[:, 0]
        self.B = pairs[:, 1]
        self.L = self.euc[pairs[:, 0], pairs[:, 1]].astype(np.float64)
        self.M = pairs_masks(self.grid, self.pos, pairs, EPS)
        self.edges_of = {(int(a), int(b)): k for k, (a, b) in enumerate(pairs)}
        self.mask_cache = {}
        if verbose:
            print(f"  cover graph n={self.n} E={len(self.E)} init t={time.time()-self.t0:.1f}s", flush=True)

    def edge_mask_pos(self, pa, pb):
        cs = self.grid.seg_cells(pa, pb, EPS)
        m = np.zeros(self.nc, bool)
        m[cs] = True
        return m

    def edge_mask_full(self, a, b):
        key = (a, b) if a < b else (b, a)
        m = self.mask_cache.get(key)
        if m is None:
            cs = self.grid.seg_cells(self.pos[key[0]], self.pos[key[1]], EPS)
            m = np.zeros(self.nc, bool)
            m[cs] = True
            self.mask_cache[key] = m
        return m

    def is_core(self, e):
        return e[0] < self.ncore and e[1] < self.ncore

    def counts_from(self, edges):
        cnt = np.zeros(self.nc, np.int16)
        for a, b in edges:
            cnt += self.edge_mask_full(a, b)
        return cnt

    def covsum(self, cnt):
        return float(self.pop[cnt > 0].sum())

    def length(self, edges):
        return float(sum(self.euc[a, b] for a, b in edges))

    def detour(self, edges):
        I = np.array([e[0] for e in edges] + [e[1] for e in edges], dtype=int)
        J = np.array([e[1] for e in edges] + [e[0] for e in edges], dtype=int)
        W = np.array([self.euc[e[0], e[1]] for e in edges] * 2, dtype=float)
        mx = int(max(I.max(), J.max())) + 1
        G = csr_matrix((W, (I, J)), shape=(mx, mx))
        Dm = dijkstra(G, directed=False, indices=np.arange(self.np))
        M = Dm[np.arange(self.np)[:, None], np.arange(self.np)[None, :]]
        if not np.all(np.isfinite(M)):
            return 99.0
        iu = np.triu_indices(self.np, 1)
        return float(np.mean(M[iu] / self.euc[:self.np, :self.np][iu]))

    def core_ok(self, edges):
        G = nx.Graph()
        G.add_edges_from(edges)
        if 0 not in G:
            return False
        comp = nx.node_connected_component(G, 0)
        if not all(i in comp for i in range(self.np)):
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
        held = {}
        for i in range(self.np):
            held[part[i]] = held.get(part[i], 0) + 1
        for u, v in T.edges:
            seen = {u}
            stack = [u]
            while stack:
                x = stack.pop()
                for y in T[x]:
                    if y != v and y not in seen:
                        seen.add(y)
                        stack.append(y)
            a = sum(held.get(p, 0) for p in seen)
            if 0 < a < self.np:
                return False
        return True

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

    def bigcomp_edges(self, edges):
        adj = {}
        for a, b in edges:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        if 0 not in adj:
            return []
        seen = {0}
        stack = [0]
        while stack:
            x = stack.pop()
            for y in adj.get(x, ()):
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        if not all(i in seen for i in range(self.np)):
            return None
        return [e for e in edges if e[0] in seen and e[1] in seen]

    def grow(self, sel_edges, cnt, C, rng=None, temp=0.0):
        comp = np.zeros(self.n, bool)
        used = np.zeros(len(self.E), bool)
        for a, b in sel_edges:
            comp[a] = comp[b] = True
            k = self.edges_of.get((a, b) if a < b else (b, a))
            if k is not None:
                used[k] = True
        pop = self.pop
        tot = self.tot
        covsum = self.covsum(cnt)
        target = C * tot
        A, B = self.A, self.B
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
            comp[a] = comp[b] = True
            idx = Msp.getrow(k).indices
            cnt[idx] += 1
            covsum += pop[idx[cnt[idx] == 1]].sum()
        return sel_edges

    def prune(self, sel_edges, cnt, C, D):
        target = C * self.tot
        pop = self.pop
        covsum = self.covsum(cnt)
        changed = True
        while changed:
            changed = False
            cand_list = [e for e in sel_edges if not self.is_core(e)]
            cand_list.sort(key=lambda e: -self.euc[e[0], e[1]])
            for e in cand_list:
                if len(sel_edges) <= self.np:
                    break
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

    def prune_core_chords(self, sel_edges, cnt, C, D, verbose=False):
        changed = True
        while changed:
            changed = False
            for path in self.core_paths:
                if not all(e in sel_edges for e in path):
                    continue
                pset = set(path)
                cand0 = [x for x in sel_edges if x not in pset]
                cand = self.bigcomp_edges(cand0)
                if cand is None:
                    continue
                cnt2 = self.counts_from(cand)
                if self.covsum(cnt2) < C * self.tot - 1e-6:
                    continue
                if self.detour(cand) > D + 1e-9:
                    continue
                if not self.core_ok(cand):
                    continue
                sel_edges, cnt = cand, cnt2
                if verbose:
                    print(f"    dropped core path len={sum(self.euc[a,b] for a,b in path):.1f}", flush=True)
                changed = True
                break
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
            cands = [w for w, nb in adj.items() if w >= self.np and len(nb) == 2]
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

    def relocate(self, sel_edges, cnt, C, max_sweeps=3, alpha_grid=10, fine=3, verbose=False):
        target = C * self.tot
        G = nx.Graph()
        G.add_edges_from(sel_edges)
        br = list(nx.bridges(G))
        H = G.copy()
        H.remove_edges_from(br)
        peak_nodes = set(range(self.np))
        movable = set()
        for comp in nx.connected_components(H):
            if not (comp & peak_nodes):
                movable |= comp
        if not movable:
            self.mask_cache = {}
            return sel_edges, cnt, 0.0
        adj = collections.defaultdict(list)
        for a, b in sel_edges:
            adj[a].append(b)
            adj[b].append(a)
        total_gain = 0.0
        for sw in range(max_sweeps):
            gain = 0.0
            for w in sorted(movable):
                nb = adj[w]
                if not nb:
                    continue
                cur = self.pos[w]
                pts = self.pos[nb]
                if len(nb) == 1:
                    tgt = pts[0]
                elif len(nb) == 2:
                    A, B = pts
                    v = B - A
                    L2 = float(v @ v)
                    t = 0.0 if L2 < 1e-12 else min(1.0, max(0.0, float((cur - A) @ v) / L2))
                    tgt = A + t * v
                else:
                    x = pts.mean(axis=0)
                    for _ in range(10):
                        d = np.maximum(np.linalg.norm(pts - x, axis=1), 1e-6)
                        wn = 1.0 / d
                        xn = (pts * wn[:, None]).sum(axis=0) / wn.sum()
                        if np.linalg.norm(xn - x) < 1e-4:
                            x = xn
                            break
                        x = xn
                    tgt = x
                vec = tgt - cur
                dist = float(np.linalg.norm(vec))
                if dist < 1e-4:
                    continue
                old_masks = [self.edge_mask_pos(cur, self.pos[u]) for u in nb]
                old_len = sum(float(np.hypot(*(cur - self.pos[u]))) for u in nb)
                base_cnt = cnt.copy()
                for m in old_masks:
                    base_cnt -= m

                def eval_alpha(al):
                    pos = cur + al * vec
                    ms = [self.edge_mask_pos(pos, self.pos[u]) for u in nb]
                    c2 = base_cnt.copy()
                    for m in ms:
                        c2 += m
                    ok = float(self.pop[c2 > 0].sum()) >= target - 1e-6
                    return ok, ms

                alphas = [i / alpha_grid for i in range(alpha_grid, 0, -1)]
                best_alpha = 0.0
                best_masks = None
                prev_alpha = 1.0
                hi_bracket = 1.0
                for al in alphas:
                    ok, ms = eval_alpha(al)
                    if ok:
                        best_alpha = al
                        best_masks = ms
                        hi_bracket = prev_alpha
                        break
                    prev_alpha = al
                if best_alpha == 0.0:
                    continue
                if best_alpha < 1.0:
                    lo, hi = best_alpha, min(1.0, hi_bracket)
                    for _ in range(fine):
                        mid = 0.5 * (lo + hi)
                        ok, ms = eval_alpha(mid)
                        if ok:
                            lo, best_alpha, best_masks = mid, mid, ms
                        else:
                            hi = mid
                pos = cur + best_alpha * vec
                new_len = sum(float(np.hypot(*(pos - self.pos[u]))) for u in nb)
                if new_len < old_len - 1e-6:
                    for m in old_masks:
                        cnt -= m
                    for m in best_masks:
                        cnt += m
                    self.pos[w] = pos
                    d = np.hypot(self.pos[:, 0] - pos[0], self.pos[:, 1] - pos[1])
                    self.euc[w, :] = d
                    self.euc[:, w] = d
                    for u, m in zip(nb, best_masks):
                        k = (w, u) if w < u else (u, w)
                        self.mask_cache[k] = m
                    gain += old_len - new_len
            total_gain += gain
            if verbose:
                print(f"    relocate sweep {sw}: gain {gain:.2f}", flush=True)
            if gain < 0.05:
                break
        self.mask_cache = {}
        return sel_edges, cnt, total_gain

    def solve(self, lns_iters=40, lns_seeds=(12345,), do_relocate=True,
              relocate_sweeps=3, spatial_frac=0.5, lns_temp=True, final_polish=True):
        C, D = self.C, self.D
        t = time.time()
        sel = list(self.chain)
        cnt = self.counts_from(sel)
        self.grow(sel, cnt, C)
        sel, cnt = self.prune(sel, cnt, C, D)
        if self.verbose:
            print(f"  initial len={self.length(sel):.1f} e={len(sel)} t={time.time()-t:.1f}s", flush=True)
        best = list(sel)
        best_len = self.length(best)
        n_restarts = len(lns_seeds)
        iters_per = max(1, lns_iters // n_restarts)
        global_best, global_len = list(best), best_len
        for si, seed in enumerate(lns_seeds):
            rng = random.Random(seed)
            if si == 0:
                cur, cur_len = list(best), best_len
            else:
                cur = list(self.chain)
                c2 = self.counts_from(cur)
                self.grow(cur, c2, C)
                cur, c2 = self.prune(cur, c2, C, D)
                cur_len = self.length(cur)
            for it in range(iters_per):
                cov_edges = [e for e in cur if not self.is_core(e)]
                if not cov_edges:
                    break
                frac = 0.18 + 0.22 * rng.random()
                nrem = max(1, int(frac * len(cov_edges)))
                if rng.random() < spatial_frac and len(cov_edges) > 3:
                    seed_e = rng.choice(cov_edges)
                    mp = 0.5 * (self.pos[seed_e[0]] + self.pos[seed_e[1]])
                    mids = np.array([0.5 * (self.pos[a] + self.pos[b]) for a, b in cov_edges])
                    dsq = ((mids - mp) ** 2).sum(axis=1)
                    idx = np.argsort(dsq, kind="stable")[:nrem]
                    removed = set(cov_edges[int(i)] for i in idx)
                else:
                    rng.shuffle(cov_edges)
                    removed = set(cov_edges[:nrem])
                trial = [e for e in cur if e not in removed]
                trial = self.bigcomp_edges(trial)
                if trial is None:
                    continue
                cnt_t = self.counts_from(trial)
                temp = 0.0
                if lns_temp and (it % 3 == 2):
                    temp = 0.03 + 0.08 * rng.random()
                self.grow(trial, cnt_t, C, rng=rng if temp > 0 else None, temp=temp)
                trial, cnt_t = self.prune(trial, cnt_t, C, D)
                if not self.connected(trial) or not self.core_ok(trial):
                    continue
                tlen = self.length(trial)
                if tlen < cur_len - 1e-6:
                    cur, cur_len = trial, tlen
                    if tlen < global_len - 1e-6:
                        global_best, global_len = list(cur), tlen
            if self.verbose:
                print(f"  lns seed {seed}: {global_len:.1f} e={len(global_best)} t={time.time()-self.t0:.1f}s", flush=True)
        best = global_best
        cnt = self.counts_from(best)
        if final_polish:
            best, cnt = self.prune(best, cnt, C, D)
            best, cnt = self.prune_core_chords(best, cnt, C, D, verbose=self.verbose)
            if do_relocate:
                best, cnt, g = self.relocate(best, cnt, C, max_sweeps=relocate_sweeps, verbose=self.verbose)
                if g > 0:
                    best, cnt = self.prune(best, cnt, C, D)
                    best, cnt = self.prune_core_chords(best, cnt, C, D, verbose=self.verbose)
        best, cnt = self.merge(best, cnt, C)
        best, cnt = self.prune(best, cnt, C, D)
        if do_relocate:
            best, cnt, g = self.relocate(best, cnt, C, max_sweeps=relocate_sweeps, verbose=self.verbose)
            if g > 0:
                best, cnt = self.merge(best, cnt, C)
                best, cnt = self.prune(best, cnt, C, D)
                best, cnt, g2 = self.relocate(best, cnt, C, max_sweeps=relocate_sweeps, verbose=self.verbose)
        best_len = self.length(best)
        self.best = best
        self.best_len = best_len
        if self.verbose:
            print(f"  final len={best_len:.2f} e={len(best)} t={time.time()-self.t0:.1f}s", flush=True)
        return best, best_len

    def to_network(self):
        edges = self.best
        used = sorted({v for e in edges for v in e})
        mp = {v: i for i, v in enumerate(used)}
        nodes = [[float(self.pos[v][0]), float(self.pos[v][1])] for v in used]
        links = [[int(mp[a]), int(mp[b])] for a, b in edges]
        return {"nodes": nodes, "links": links, "peaks": [int(mp[i]) for i in range(self.np)]}


# ============================================================================
# Post-optimization (prune / merge / reparent / relocate / local shift)
# ============================================================================
class PostOpt:
    def __init__(self, city, net, C=C_DEFAULT, D=D_DEFAULT, eps=EPS):
        self.P = np.array(city["peaks"], float)
        X = np.array(city["people"], float)
        self.X = X
        self.pop = X[:, 2].astype(float)
        self.tot = float(self.pop.sum())
        self.nc = len(X)
        self.grid = Grid(X)
        self.C = C
        self.D = D
        self.eps = eps
        self.pos = np.array(net["nodes"], float)
        self.links = [(int(a), int(b)) for a, b in net["links"]]
        self.peaks = net["peaks"]
        self.peak_nodes = set(self.peaks)
        self.n = len(self.pos)
        self.euc = np.linalg.norm(self.pos[:, None, :] - self.pos[None, :, :], axis=2)
        self.masks = {}
        self.cnt = np.zeros(self.nc, np.int32)
        for a, b in self.links:
            m = self.edge_mask_pos(a, b)
            self.masks[(min(a, b), max(a, b))] = m
            self.cnt += m
        self.adj = collections.defaultdict(list)
        for a, b in self.links:
            self.adj[a].append(b)
            self.adj[b].append(a)
        self.target = C * self.tot
        self._pec = cdist(self.P, self.P)
        self._iu = np.triu_indices(len(self.peaks), 1)

    def edge_mask_pos(self, a, b):
        cs = self.grid.seg_cells(self.pos[a], self.pos[b], self.eps)
        m = np.zeros(self.nc, bool)
        m[cs] = True
        return m

    def covsum(self, cnt):
        return float(self.pop[cnt > 0].sum())

    def length(self):
        return float(sum(self.euc[a, b] for a, b in self.links))

    def peak_blocks(self):
        G = nx.Graph()
        G.add_edges_from(self.links)
        br = list(nx.bridges(G))
        H = G.copy()
        H.remove_edges_from(br)
        risky = set()
        for comp in nx.connected_components(H):
            if comp & self.peak_nodes:
                risky |= comp
        return risky

    def detour(self):
        I = []
        J = []
        W = []
        for a, b in self.links:
            w = float(self.euc[a, b])
            I += [a, b]
            J += [b, a]
            W += [w, w]
        G = csr_matrix((np.array(W, float), (np.array(I, int), np.array(J, int))), shape=(self.n, self.n))
        ids = np.array(self.peaks, int)
        Dm = dijkstra(G, directed=False, indices=ids)
        M = Dm[:, ids]
        if not np.all(np.isfinite(M)):
            return 99.0
        return float(np.mean(M[self._iu] / self._pec[self._iu]))

    def relocate(self, sweeps=6, alpha_grid=20, fine=4, verbose=False, move_risky=True, detour_margin=1e-6):
        risky = self.peak_blocks()
        movable = [w for w in range(self.n) if w not in self.peak_nodes]
        if not move_risky:
            movable = [w for w in movable if w not in risky]
        total_gain = 0.0
        cur_det = self.detour() if risky else 0.0
        for sw in range(sweeps):
            gain = 0.0
            for w in sorted(movable):
                nb = self.adj[w]
                if not nb:
                    continue
                cur = self.pos[w].copy()
                pts = self.pos[nb]
                if len(nb) == 1:
                    tgt = pts[0].copy()
                elif len(nb) == 2:
                    A, B = pts
                    v = B - A
                    L2 = float(v @ v)
                    t = 0.0 if L2 < 1e-12 else min(1.0, max(0.0, float((cur - A) @ v) / L2))
                    tgt = A + t * v
                else:
                    x = pts.mean(axis=0)
                    for _ in range(12):
                        d = np.maximum(np.linalg.norm(pts - x, axis=1), 1e-6)
                        wn = 1.0 / d
                        xn = (pts * wn[:, None]).sum(axis=0) / wn.sum()
                        if np.linalg.norm(xn - x) < 1e-5:
                            x = xn
                            break
                        x = xn
                    tgt = x
                vec = tgt - cur
                if float(np.linalg.norm(vec)) < 1e-5:
                    continue
                old_masks = [self.masks[(min(w, u), max(w, u))] for u in nb]
                old_len = sum(float(self.euc[w, u]) for u in nb)
                base_cnt = self.cnt.copy()
                for m in old_masks:
                    base_cnt -= m
                is_risky = w in risky

                def eval_alpha(al):
                    pos = cur + al * vec
                    ms = []
                    for u in nb:
                        cs = self.grid.seg_cells(pos, self.pos[u], self.eps)
                        m = np.zeros(self.nc, bool)
                        m[cs] = True
                        ms.append(m)
                    c2 = base_cnt.copy()
                    for m in ms:
                        c2 += m
                    ok = float(self.pop[c2 > 0].sum()) >= self.target - 1e-6
                    return ok, ms, pos

                alphas = [i / alpha_grid for i in range(alpha_grid, 0, -1)]
                found = None
                for al in alphas:
                    ok, ms, pos = eval_alpha(al)
                    if ok:
                        found = (al, ms, pos)
                        break
                if found is None:
                    continue
                al, ms, pos = found
                if al < 1.0:
                    hi = min(1.0, al + 1.0 / alpha_grid)
                    lo = al
                    for _ in range(fine):
                        mid = 0.5 * (lo + hi)
                        ok2, ms2, pos2 = eval_alpha(mid)
                        if ok2:
                            lo, ms, pos, al = mid, ms2, pos2, mid
                        else:
                            hi = mid
                accepted = False
                old_det = cur_det
                if is_risky:
                    old_pos = self.pos[w].copy()
                    old_euc_row = self.euc[w].copy()
                    self.pos[w] = pos
                    dd = np.hypot(self.pos[:, 0] - pos[0], self.pos[:, 1] - pos[1])
                    self.euc[w, :] = dd
                    self.euc[:, w] = dd
                    nd = self.detour()
                    if nd <= self.D + detour_margin:
                        cur_det = nd
                        accepted = True
                    else:
                        self.pos[w] = old_pos
                        self.euc[w, :] = old_euc_row
                        self.euc[:, w] = old_euc_row
                        lo, hi = 0.0, al
                        best_ok = None
                        for _ in range(fine + 2):
                            mid = 0.5 * (lo + hi)
                            ok2, ms2, pos2 = eval_alpha(mid)
                            if not ok2:
                                hi = mid
                                continue
                            self.pos[w] = pos2
                            dd = np.hypot(self.pos[:, 0] - pos2[0], self.pos[:, 1] - pos2[1])
                            self.euc[w, :] = dd
                            self.euc[:, w] = dd
                            nd = self.detour()
                            if nd <= self.D + detour_margin:
                                lo = mid
                                best_ok = (mid, ms2, pos2, nd)
                            else:
                                hi = mid
                            self.pos[w] = old_pos
                            self.euc[w, :] = old_euc_row
                            self.euc[:, w] = old_euc_row
                        if best_ok is not None:
                            al, ms, pos, nd = best_ok
                            self.pos[w] = pos
                            dd = np.hypot(self.pos[:, 0] - pos[0], self.pos[:, 1] - pos[1])
                            self.euc[w, :] = dd
                            self.euc[:, w] = dd
                            cur_det = nd
                            accepted = True
                else:
                    accepted = True
                if not accepted:
                    continue
                new_len = sum(float(np.hypot(*(pos - self.pos[u]))) for u in nb)
                if not is_risky:
                    self.pos[w] = pos
                    dd = np.hypot(self.pos[:, 0] - pos[0], self.pos[:, 1] - pos[1])
                    self.euc[w, :] = dd
                    self.euc[:, w] = dd
                if new_len < old_len - 1e-6:
                    for u, m in zip(nb, ms):
                        key = (min(w, u), max(w, u))
                        self.masks[key] = m
                    self.cnt = base_cnt.copy()
                    for m in ms:
                        self.cnt += m
                    gain += old_len - new_len
                else:
                    if is_risky:
                        self.pos[w] = cur
                        dd = np.hypot(self.pos[:, 0] - cur[0], self.pos[:, 1] - cur[1])
                        self.euc[w, :] = dd
                        self.euc[:, w] = dd
                        cur_det = old_det
            total_gain += gain
            if verbose:
                print(f"  relocate sweep {sw}: gain {gain:.3f} len={self.length():.2f} det={cur_det:.5f}", flush=True)
            if gain < 0.02:
                break
        return total_gain

    def local_shift(self, rounds=2, n_angles=12, radii=(0.2, 0.45, 0.8, 1.3, 2.0),
                    move_risky=False, verbose=False):
        risky = self.peak_blocks()
        nodes = [w for w in range(self.n) if w not in self.peak_nodes and (move_risky or w not in risky)]
        total_gain = 0.0
        ang = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
        dirs = np.column_stack([np.cos(ang), np.sin(ang)])
        for rd in range(rounds):
            gain = 0.0
            for w in nodes:
                nb = self.adj[w]
                if not nb:
                    continue
                cur = self.pos[w].copy()
                old_len = sum(float(self.euc[w, u]) for u in nb)
                old_masks = [self.masks[(min(w, u), max(w, u))] for u in nb]
                base_cnt = self.cnt.copy()
                for m in old_masks:
                    base_cnt -= m
                if len(nb) == 1:
                    tgt = self.pos[nb[0]].copy()
                elif len(nb) == 2:
                    A, B = self.pos[nb]
                    v = B - A
                    L2 = float(v @ v)
                    t = 0.0 if L2 < 1e-12 else min(1.0, max(0.0, float((cur - A) @ v) / L2))
                    tgt = A + t * v
                else:
                    pts = self.pos[nb]
                    x = pts.mean(axis=0)
                    for _ in range(10):
                        d = np.maximum(np.linalg.norm(pts - x, axis=1), 1e-6)
                        wn = 1.0 / d
                        xn = (pts * wn[:, None]).sum(axis=0) / wn.sum()
                        if np.linalg.norm(xn - x) < 1e-5:
                            x = xn
                            break
                        x = xn
                    tgt = x
                cands = []
                for r in radii:
                    for d in dirs:
                        cands.append(cur + r * d)
                for r in (0.15, 0.35, 0.7, 1.2):
                    for d in dirs[::2]:
                        cands.append(tgt + r * d)
                scored = []
                for p in cands:
                    l = sum(float(np.hypot(*(p - self.pos[u]))) for u in nb)
                    if l < old_len - 0.03:
                        scored.append((l, p))
                scored.sort(key=lambda x: x[0])
                for l, p in scored[:25]:
                    ms = []
                    for u in nb:
                        cs = self.grid.seg_cells(p, self.pos[u], self.eps)
                        m = np.zeros(self.nc, bool)
                        m[cs] = True
                        ms.append(m)
                    c2 = base_cnt.copy()
                    for m in ms:
                        c2 += m
                    if float(self.pop[c2 > 0].sum()) < self.target - 1e-6:
                        continue
                    self.pos[w] = p
                    dd = np.hypot(self.pos[:, 0] - p[0], self.pos[:, 1] - p[1])
                    self.euc[w, :] = dd
                    self.euc[:, w] = dd
                    for u, m in zip(nb, ms):
                        self.masks[(min(w, u), max(w, u))] = m
                    self.cnt = base_cnt.copy()
                    for m in ms:
                        self.cnt += m
                    gain += old_len - l
                    break
            total_gain += gain
            if verbose:
                print(f"  local_shift round {rd}: gain {gain:.3f} len={self.length():.2f}", flush=True)
            if gain < 0.03:
                break
        return total_gain

    def _connected(self, links):
        adj = collections.defaultdict(list)
        for a, b in links:
            adj[a].append(b)
            adj[b].append(a)
        if 0 not in adj:
            return False
        seen = {0}
        st = [0]
        while st:
            x = st.pop()
            for y in adj.get(x, ()):
                if y not in seen:
                    seen.add(y)
                    st.append(y)
        return len(seen) == len(adj)

    def _core_ok(self, links):
        G = nx.Graph()
        G.add_edges_from(links)
        if 0 not in G:
            return False
        comp = nx.node_connected_component(G, 0)
        if not all(p in comp for p in self.peak_nodes):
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
        held = {}
        for p in self.peak_nodes:
            held[part[p]] = held.get(part[p], 0) + 1
        npk = len(self.peak_nodes)
        for u, v in T.edges:
            seen = {u}
            st = [u]
            while st:
                x = st.pop()
                for y in T[x]:
                    if y != v and y not in seen:
                        seen.add(y)
                        st.append(y)
            a = sum(held.get(x, 0) for x in seen)
            if 0 < a < npk:
                return False
        return True

    def _detour_links(self, links):
        I, J, W = [], [], []
        for a, b in links:
            w = float(self.euc[a, b])
            I += [a, b]
            J += [b, a]
            W += [w, w]
        if not I:
            return 99.0
        G = csr_matrix((np.array(W, float), (np.array(I, int), np.array(J, int))), shape=(self.n, self.n))
        ids = np.array(self.peaks, int)
        Dm = dijkstra(G, directed=False, indices=ids)
        M = Dm[:, ids]
        if not np.all(np.isfinite(M)):
            return 99.0
        return float(np.mean(M[self._iu] / self._pec[self._iu]))

    def prune(self, verbose=False):
        changed = True
        removed = 0
        while changed:
            changed = False
            for a, b in sorted(self.links, key=lambda e: -self.euc[e[0], e[1]]):
                key = (min(a, b), max(a, b))
                if key not in self.masks:
                    continue
                m = self.masks[key]
                single = (self.cnt == 1) & m
                newcov = self.covsum(self.cnt) - float(self.pop[single].sum())
                if newcov < self.target - 1e-6:
                    continue
                cand = [x for x in self.links if (min(x), max(x)) != key]
                if not self._connected(cand):
                    continue
                if not self._core_ok(cand):
                    continue
                if self._detour_links(cand) > self.D + 1e-6:
                    continue
                self.cnt -= m
                self.links = cand
                self.masks.pop(key, None)
                self.adj[a].remove(b)
                self.adj[b].remove(a)
                removed += 1
                changed = True
                if verbose:
                    print(f"    prune {key} len={self.euc[a,b]:.2f}", flush=True)
        return removed

    def merge(self, verbose=False):
        changed = True
        total = 0
        while changed:
            changed = False
            for w in range(self.n):
                if w in self.peak_nodes:
                    continue
                nb = self.adj[w]
                if len(nb) != 2:
                    continue
                u, v = nb
                if u == v:
                    continue
                key_uv = (min(u, v), max(u, v))
                if key_uv in self.masks:
                    continue
                old = self.euc[u, w] + self.euc[w, v]
                new = self.euc[u, v]
                if new > old + 1e-9:
                    continue
                m1 = self.masks[(min(u, w), max(u, w))]
                m2 = self.masks[(min(v, w), max(v, w))]
                m3 = self.edge_mask_pos(u, v)
                c2 = self.cnt - m1 - m2 + m3
                if float(self.pop[c2 > 0].sum()) < self.target - 1e-6:
                    continue
                self.cnt = c2
                self.links = [x for x in self.links if (min(x), max(x)) not in
                              {(min(u, w), max(u, w)), (min(v, w), max(v, w))}]
                self.links.append((u, v))
                self.masks.pop((min(u, w), max(u, w)), None)
                self.masks.pop((min(v, w), max(v, w)), None)
                self.masks[key_uv] = m3
                self.adj[u].remove(w)
                self.adj[w].remove(u)
                self.adj[v].remove(w)
                self.adj[w].remove(v)
                self.adj[u].append(v)
                self.adj[v].append(u)
                total += 1
                changed = True
                if verbose:
                    print(f"    merge {w} ({u},{v}) {old:.2f}->{new:.2f}", flush=True)
                break
        return total

    def _add_node(self, p):
        idx = self.n
        self.pos = np.vstack([self.pos, np.array([p], float)])
        self.euc = np.pad(self.euc, ((0, 1), (0, 1)))
        dd = np.hypot(self.pos[:, 0] - p[0], self.pos[:, 1] - p[1])
        self.euc[idx, :] = dd
        self.euc[:, idx] = dd
        self.euc[idx, idx] = 0.0
        self.adj[idx] = []
        self.n += 1
        return idx

    def _del_edge(self, a, b):
        key = (min(a, b), max(a, b))
        m = self.masks.pop(key)
        self.cnt -= m
        self.links = [e for e in self.links if (min(e[0], e[1]), max(e[0], e[1])) != key]
        self.adj[a].remove(b)
        self.adj[b].remove(a)
        return m

    def _add_edge(self, a, b, mask=None):
        key = (min(a, b), max(a, b))
        if key in self.masks:
            return None
        if mask is None:
            mask = self.edge_mask_pos(a, b)
        self.masks[key] = mask
        self.cnt = self.cnt + mask
        self.links.append((a, b))
        self.adj[a].append(b)
        self.adj[b].append(a)
        return mask

    def reparent(self, verbose=False, max_rounds=200, max_test=25):
        total_saved = 0.0
        for rd in range(max_rounds):
            G = nx.Graph()
            G.add_edges_from(self.links)
            br = list(nx.bridges(G))
            best_move = None
            peak0 = self.peaks[0]
            for a, b in br:
                key = (min(a, b), max(a, b))
                old_len = float(self.euc[a, b])
                G2 = G.copy()
                G2.remove_edge(a, b)
                comps = list(nx.connected_components(G2))
                if len(comps) != 2:
                    continue
                if peak0 in comps[0]:
                    main, side = comps[0], comps[1]
                else:
                    main, side = comps[1], comps[0]
                if any(p in side for p in self.peaks):
                    continue
                bs = b if b in side else a
                main_edges = [(x, y) for x, y in self.links if x in main and y in main]
                cands = []
                for c in main:
                    d = float(np.hypot(*(self.pos[bs] - self.pos[c])))
                    if d < old_len - 1e-7:
                        cands.append((d, 0, c, None))
                pb = self.pos[bs]
                for x, y in main_edges:
                    px, py = self.pos[x], self.pos[y]
                    v = py - px
                    L2 = float(v @ v)
                    if L2 < 1e-12:
                        continue
                    t = min(1.0, max(0.0, float((pb - px) @ v) / L2))
                    q = px + t * v
                    d = float(np.hypot(*(pb - q)))
                    if 1e-6 < d < old_len - 1e-7:
                        cands.append((d, 1, (x, y), q))
                if not cands:
                    continue
                cands.sort(key=lambda z: z[0])
                m_old = self.masks[key]
                base_cnt = self.cnt - m_old
                for d, typ, obj, q in cands[:max_test]:
                    if typ == 0:
                        m_new = self.edge_mask_pos(bs, obj)
                    else:
                        cs = self.grid.seg_cells(self.pos[bs], q, self.eps)
                        m_new = np.zeros(self.nc, bool)
                        m_new[cs] = True
                    if float(self.pop[(base_cnt + m_new) > 0].sum()) >= self.target - 1e-6:
                        saving = old_len - d
                        if best_move is None or saving > best_move[0] + 1e-9:
                            best_move = (saving, (a, b), bs, d, typ, obj, q)
                        break
            if best_move is None or best_move[0] < 1e-5:
                break
            saving, (a, b), bs, d, typ, obj, q = best_move
            if typ == 0:
                self._del_edge(a, b)
                self._add_edge(bs, obj)
            else:
                x, y = obj
                self._del_edge(x, y)
                w = self._add_node(q)
                self._add_edge(x, w)
                self._add_edge(w, y)
                self._del_edge(a, b)
                self._add_edge(bs, w)
            total_saved += saving
            if verbose:
                print(f"    reparent bridge {(a,b)} side {bs} -> type {typ} saving {saving:.3f} "
                      f"len={self.length():.2f}", flush=True)
        return total_saved

    def optimize(self, rounds=3, verbose=False, do_shift=True):
        for r in range(rounds):
            nrem = self.prune(verbose=verbose)
            nmer = self.merge(verbose=verbose)
            g = self.relocate(sweeps=4, alpha_grid=20, fine=4, verbose=verbose, move_risky=True)
            g2 = 0.0
            if do_shift:
                g2 = self.local_shift(rounds=2, move_risky=False, verbose=False)
            if verbose:
                print(f"  opt round {r}: removed={nrem} merged={nmer} reloc={g:.2f} shift={g2:.2f} "
                      f"len={self.length():.2f} det={self.detour():.5f} cov={self.covsum(self.cnt)/self.tot:.5f}",
                      flush=True)
            if nrem == 0 and nmer == 0 and g + g2 < 0.03:
                break
        return self.length()

    def to_net(self):
        used = sorted({v for e in self.links for v in e})
        mp = {v: i for i, v in enumerate(used)}
        return {"nodes": [[float(self.pos[v][0]), float(self.pos[v][1])] for v in used],
                "links": [[int(mp[a]), int(mp[b])] for a, b in self.links],
                "peaks": [int(mp[p]) for p in self.peaks]}


# ============================================================================
# Driver
# ============================================================================
def solve_city(city, D=D_DEFAULT, C=C_DEFAULT, lns_iters=100, core_kw=None,
               post_rounds=2, verbose=False):
    t0 = time.time()
    P = np.array(city["peaks"], float)
    kw = dict(seeds=(0, 2, 3), iters=70, kmax=8)
    if core_kw:
        kw.update(core_kw)
    core, coreL = build_core(P, D, **kw)
    if verbose:
        print(f"core e={len(core)} L={coreL:.2f} t={time.time()-t0:.1f}s", flush=True)
    s = Solver(city, core, D=D, C=C, n_cells=1600, radius=6.0, spacing=1.0, verbose=verbose)
    s.solve(lns_iters=lns_iters, lns_seeds=(12345,), do_relocate=True, relocate_sweeps=3,
            spatial_frac=0.5, lns_temp=True, final_polish=True)
    net = s.to_network()
    post = PostOpt(city, net, C=C, D=D)
    for r in range(post_rounds):
        L0 = post.length()
        post.reparent(verbose=False)
        L1 = post.length()
        post.optimize(rounds=2, verbose=verbose, do_shift=True)
        if (L0 - post.length()) < 0.03:
            break
    return post.to_net()


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python best_entry.py city.json network.json")
    with open(sys.argv[1]) as f:
        city = json.load(f)
    net = solve_city({"people": city["people"], "peaks": city["peaks"]})
    with open(sys.argv[2], "w") as f:
        json.dump(net, f)


if __name__ == "__main__":
    main()
