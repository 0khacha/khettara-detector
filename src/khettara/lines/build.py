"""Link detected shafts into khettara lines.

A khettara is a chain of shafts at fairly regular spacing along a smooth path.
Linking is greedy, shortest links first: each shaft gets at most two neighbours,
a link is refused if it would bend the chain more than `max_turn_deg` at either
end or close a loop. Chains are then bridged across short gaps (missed or erased
shafts) when the gap continues both chain ends' directions. Optionally (row_dev_max_deg) every link and
bridge must follow the local row direction, estimated from the shafts around it, so that short fragments
in neighbouring parallel rows are not joined across. Chains with fewer than
`min_shafts` shafts are dropped (isolated circles are usually not khettaras).

Flow direction (downslope) is not decided here; it needs the DEM (TODO).
All lengths are in the units of the input coordinates (pixels for raw scans).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString


@dataclass(frozen=True)
class LineParams:
    min_spacing: float = 4.0
    max_spacing: float = 22.0
    max_turn_deg: float = 30.0    # max bend at a shaft between its two links
    gap_max: float = 45.0         # longest bridge between chain ends (~4-5 missing shafts at ~10 px)
    gap_turn_deg: float = 20.0    # bridge must continue both ends' directions within this angle
    min_shafts: int = 4
    end_k: int = 1                # end direction from the last end_k links (1 = last link only)
    gap_lateral_max: float = float("inf")  # other end must lie within this distance of the line's extension
    row_dev_max_deg: float = float("inf")  # every link (and bridge) within this angle of the local row direction
    row_radius: float = 60.0               # neighbourhood for the local row direction


class _DSU:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.p[ra] = rb
        return True


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _straight_enough(pts: np.ndarray, adj: list[list[int]], i: int, j: int, cos_max: float) -> bool:
    """Adding link i-j keeps the bend at i within the limit (i has at most one other link)."""
    for k in adj[i]:
        if np.dot(_unit(pts[k] - pts[i]), _unit(pts[j] - pts[i])) > cos_max:
            return False
    return True


def _paths(adj: list[list[int]]) -> list[list[int]]:
    """Walk a max-degree-2 acyclic graph into ordered paths (isolated nodes included)."""
    seen = np.zeros(len(adj), bool)
    out = []
    for s in range(len(adj)):
        if seen[s] or len(adj[s]) > 1:
            continue
        path, prev, cur = [s], -1, s
        seen[s] = True
        while True:
            nxt = [k for k in adj[cur] if k != prev]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            path.append(cur)
            seen[cur] = True
        out.append(path)
    return out


def _end_direction(pts: np.ndarray, adj: list[list[int]], end: int, k: int) -> np.ndarray:
    """Unit vector pointing out of the chain at `end`, from the chord over up to k links back."""
    prev, cur = -1, end
    for _ in range(k):
        nxt = [j for j in adj[cur] if j != prev]
        if not nxt:
            break
        prev, cur = cur, nxt[0]
    return _unit(pts[end] - pts[cur])


def row_directions(pts: np.ndarray, max_spacing: float, radius: float) -> tuple[cKDTree, np.ndarray]:
    """Per shaft, the sum of doubled-angle unit vectors (cos 2a, sin 2a) of its links to all shafts within
    max_spacing. Summed again over a neighbourhood, these give the local row direction: along a row there are
    several neighbours on each side, so the row wins even where a shaft has a closer partner beside it
    (paired mounds on CORONA)."""
    tree = cKDTree(pts)
    v = np.zeros((len(pts), 2))
    pairs = np.array(sorted(tree.query_pairs(max_spacing)), int).reshape(-1, 2)
    if len(pairs):
        w = pts[pairs[:, 1]] - pts[pairs[:, 0]]
        a = np.arctan2(w[:, 1], w[:, 0])
        c = np.column_stack([np.cos(2 * a), np.sin(2 * a)])
        np.add.at(v, pairs[:, 0], c)
        np.add.at(v, pairs[:, 1], c)
    return tree, v


def _row_ok(pts: np.ndarray, i: int, j: int, tree: cKDTree, v: np.ndarray, p: LineParams) -> bool:
    """Link i-j lies within row_dev_max_deg of the local row direction around its midpoint, which is
    estimated without i and j themselves (no direction, e.g. isolated shafts: allowed)."""
    if not np.isfinite(p.row_dev_max_deg):
        return True
    nb = [k for k in tree.query_ball_point((pts[i] + pts[j]) / 2, p.row_radius) if k != i and k != j]
    s = v[nb].sum(0) if nb else np.zeros(2)
    if np.hypot(*s) < 1e-9:
        return True
    row = np.arctan2(s[1], s[0]) / 2
    e = pts[j] - pts[i]
    dev = abs((np.arctan2(e[1], e[0]) - row + np.pi / 2) % np.pi - np.pi / 2)
    return np.degrees(dev) <= p.row_dev_max_deg


def link_shafts(pts: np.ndarray, p: LineParams = LineParams()) -> list[np.ndarray]:
    """Shaft points (n, 2) -> list of ordered index arrays, one per khettara chain."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    n = len(pts)
    if n < 2:
        return []
    rtree, rv = row_directions(pts, p.max_spacing, p.row_radius)
    cos_turn = np.cos(np.deg2rad(180.0 - p.max_turn_deg))  # neighbours' directions must be ~opposite
    adj: list[list[int]] = [[] for _ in range(n)]
    dsu = _DSU(n)

    pairs = np.array(sorted(cKDTree(pts).query_pairs(p.max_spacing)), int).reshape(-1, 2)
    d = np.linalg.norm(pts[pairs[:, 0]] - pts[pairs[:, 1]], axis=1)
    keep = d >= p.min_spacing
    pairs, d = pairs[keep], d[keep]
    for (i, j) in pairs[np.argsort(d, kind="stable")]:
        if len(adj[i]) >= 2 or len(adj[j]) >= 2 or dsu.find(i) == dsu.find(j):
            continue
        if (_straight_enough(pts, adj, i, j, cos_turn) and _straight_enough(pts, adj, j, i, cos_turn)
                and _row_ok(pts, i, j, rtree, rv, p)):
            adj[i].append(j)
            adj[j].append(i)
            dsu.union(i, j)

    # Bridge gaps between chain ends that continue each other.
    ends = [i for i in range(n) if len(adj[i]) == 1]
    if ends and p.gap_max > p.max_spacing:
        cos_gap = np.cos(np.deg2rad(p.gap_turn_deg))
        out_dir = {i: _end_direction(pts, adj, i, p.end_k) for i in ends}  # pointing out of the chain
        tree = cKDTree(pts[ends])
        cands = []
        for a, b in tree.query_pairs(p.gap_max):
            i, j = ends[a], ends[b]
            v = pts[j] - pts[i]
            dist = np.linalg.norm(v)
            if dist < p.min_spacing:
                continue
            v = v / dist
            lat_i = abs(out_dir[i][0] * v[1] - out_dir[i][1] * v[0]) * dist
            lat_j = abs(out_dir[j][0] * v[1] - out_dir[j][1] * v[0]) * dist
            if (np.dot(out_dir[i], v) >= cos_gap and np.dot(out_dir[j], -v) >= cos_gap
                    and max(lat_i, lat_j) <= p.gap_lateral_max and _row_ok(pts, i, j, rtree, rv, p)):
                cands.append((dist, i, j))
        for _, i, j in sorted(cands):
            if len(adj[i]) == 1 and len(adj[j]) == 1 and dsu.union(i, j):
                adj[i].append(j)
                adj[j].append(i)

    return [np.array(path) for path in _paths(adj) if len(path) >= p.min_shafts]


def chains_to_lines(pts: np.ndarray, chains: list[np.ndarray]) -> list[LineString]:
    """Ordered chains -> LineStrings through the shaft points (same coordinate order as pts)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    return [LineString(pts[c]) for c in chains if len(c) >= 2]
