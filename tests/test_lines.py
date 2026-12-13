import numpy as np
from shapely.geometry import LineString

from khettara.eval.metrics import line_metrics
from khettara.lines.build import LineParams, chains_to_lines, link_shafts


def _line(start, direction, n, spacing):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    return np.asarray(start, float) + np.outer(np.arange(n) * spacing, d)


def test_two_parallel_lines_stay_separate_and_ordered():
    a = _line((50, 10), (0.05, 1), 20, 9.5)
    b = _line((80, 10), (0.05, 1), 20, 9.5)   # 30 px apart: closer than nothing in-line, but beyond max_spacing
    chains = link_shafts(np.vstack([a, b]), LineParams(max_spacing=22))
    assert sorted(len(c) for c in chains) == [20, 20]
    for c in chains:
        assert (np.all(np.diff(c) == 1) or np.all(np.diff(c) == -1))  # walk follows the line order


def test_close_parallel_lines_not_zigzagged():
    # 15 px apart: cross links are shorter than max_spacing but bend 90 degrees, so refused
    a = _line((50, 10), (0, 1), 15, 10.0)
    b = _line((65, 10), (0, 1), 15, 10.0)
    chains = link_shafts(np.vstack([a, b]), LineParams(max_spacing=22, max_turn_deg=30))
    assert sorted(len(c) for c in chains) == [15, 15]


def test_gap_bridged_only_when_aligned():
    a = _line((50, 10), (0, 1), 10, 10.0)
    gap_cont = _line((50, 10 + 9 * 10 + 40), (0, 1), 10, 10.0)   # 40 px gap, same direction
    off = _line((90, 10 + 9 * 10 + 30), (1, 1), 10, 10.0)          # oblique, nearby end
    p = LineParams(max_spacing=15, gap_max=45, gap_turn_deg=20)
    chains = link_shafts(np.vstack([a, gap_cont, off]), p)
    assert sorted(len(c) for c in chains) == [10, 20]


def test_isolated_and_short_chains_dropped():
    rng = np.random.default_rng(0)
    noise = rng.uniform(0, 1000, (30, 2))  # sparse scatter: links rarely form, never 4 in a row
    line = _line((500, 100), (0, 1), 12, 10.0)
    chains = link_shafts(np.vstack([line, noise]), LineParams(min_shafts=4))
    assert len(chains) == 1 and set(chains[0]) == set(range(12))


def test_chains_to_lines_geometry():
    pts = _line((0, 0), (0, 1), 5, 10.0)
    (ln,) = chains_to_lines(pts, link_shafts(pts, LineParams(min_shafts=3)))
    assert abs(ln.length - 40.0) < 1e-9


def test_line_metrics():
    ref = [LineString([(0, 0), (100, 0)]), LineString([(0, 50), (100, 50)]), LineString([(0, 100), (100, 100)])]
    pred = [LineString([(0, 1), (100, 1)]),        # full match of ref 0
            LineString([(0, 51), (40, 51)]),       # 40% of ref 1: not recovered
            LineString([(0, 300), (50, 300)])]     # false line
    m = line_metrics(pred, ref, tol=3)
    assert m["n_recovered"] == 1 and abs(m["frac_recovered"] - 1 / 3) < 1e-9
    assert abs(m["length_recall"] - 143 / 300) < 1e-2   # round buffer caps reach tol past the end
    assert abs(m["length_precision"] - 140 / 190) < 1e-6
    assert line_metrics([], ref, 3)["length_recall"] == 0.0


# ---------------------------------------------------------------- flow direction

from khettara.lines.flow import FlowParams, orient_line  # noqa: E402


def _plane(slope_x=-0.01, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return lambda xy: 1000 + slope_x * xy[:, 0] + noise * rng.standard_normal(len(xy))


def test_orient_line_flips_uphill_line():
    up = LineString([(1000, 0), (0, 0)])            # terrain falls towards +x, line drawn towards -x (uphill)
    f = orient_line(up, _plane(-0.01))
    assert f.status == "downslope" and f.reversed
    assert f.line.coords[0] == (0.0, 0.0)           # head is the high end
    assert abs(f.drop_m - 10) < 1e-6 and abs(f.slope_permil - 10) < 1e-6
    assert f.z_head > f.z_mouth


def test_orient_line_keeps_downhill_and_handles_noise():
    down = LineString([(0, 0), (500, 0), (2000, 10)])
    f = orient_line(down, _plane(-0.01, noise=1.5))
    assert f.status == "downslope" and not f.reversed


def test_orient_line_flat_and_no_dem():
    ln = LineString([(0, 0), (300, 0)])
    assert orient_line(ln, _plane(-0.005)).status == "flat"         # 1.5 m drop < 3 m
    assert orient_line(ln, lambda xy: np.full(len(xy), np.nan)).status == "no_dem"
    assert orient_line(ln, _plane(-0.005), FlowParams(min_drop_m=1.0)).status == "downslope"


def test_line_topology_fragments_and_merges():
    from khettara.eval.metrics import line_topology

    ref = [LineString([(0, 0), (100, 0)]), LineString([(110, 0), (200, 0)]),   # one khettara drawn in 2 pieces
           LineString([(0, 30), (200, 30)])]                                       # a parallel khettara
    pred = [LineString([(0, 1), (200, 1)]),                 # covers both pieces end to end: not a merge
            LineString([(0, 31), (90, 31)]), LineString([(100, 31), (200, 31)]),   # 2 fragments of ref 2
            LineString([(0, 0.5), (60, 0.5), (120, 29.5), (200, 29.5)])]          # jumps across: a merge
    t = line_topology(pred, ref, tol=3, min_overlap=30, merge_lateral=15)
    assert t["n_covered"] == 3
    assert t["n_merging_pred"] == 1
    # ref 2 is covered by its 2 fragments and by the jumping line
    assert t["fragments_sum"] == 2 + 1 + 3


def test_row_direction_constraint_stops_links_across_parallel_rows():
    from khettara.lines.build import LineParams, link_shafts

    # two long parallel rows (y = 0 and y = 25, spacing 10) and two 2-shaft fragments, one in each row's gap
    # zone, offset so that a bridge between them runs diagonally across the rows
    row = np.arange(0, 400, 10.0)
    a = np.column_stack([row, np.zeros_like(row)])
    b = np.column_stack([row, np.full_like(row, 25.0)])
    frag = np.array([[500.0, 0.0], [509.0, 1.0], [540.0, 25.0], [549.0, 26.0]])
    pts = np.vstack([a, b, frag])
    loose = LineParams(max_spacing=30, max_turn_deg=45, gap_max=100, gap_turn_deg=45, min_shafts=3, end_k=1)
    strict = LineParams(**{**loose.__dict__, "row_dev_max_deg": 30.0})
    crosses = lambda chains: any(np.ptp(pts[c][:, 1]) > 10 for c in chains)
    assert crosses(link_shafts(pts, loose))          # unconstrained: the fragments are bridged across rows
    chains = link_shafts(pts, strict)
    assert not crosses(chains)
    assert sum(len(c) == len(row) for c in chains) == 2   # both rows still one chain each


def test_row_direction_follows_the_row_where_mounds_come_in_pairs():
    from khettara.lines.build import row_directions

    x = np.arange(0, 200, 10.0)
    pts = np.vstack([np.column_stack([x, np.zeros_like(x)]), np.column_stack([x, np.full_like(x, 8.0)])])  # pairs 8 apart
    _, v = row_directions(pts, 30.0, 60.0)
    s = v.sum(0)
    assert abs(np.degrees(np.arctan2(s[1], s[0]) / 2)) < 10     # along x, not across the pairs
