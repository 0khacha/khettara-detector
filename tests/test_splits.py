import numpy as np

from khettara.data import splits


def test_strip_bands_respect_buffers():
    bands = splits.strip_bands((0, 35053), 4000, 300, 1500)
    assert bands[0][0] == 1500 and bands[-1][1] <= 35053 - 1500
    for (a0, a1), (b0, b1) in zip(bands, bands[1:]):
        assert b0 - a1 == 300 and a1 - a0 == 4000


def test_blocks_round_robin_and_unique():
    blocks = splits.make_blocks([(0, 35053)] * 4, 4000, 300, 1500, 5)
    assert len({b.block_id for b in blocks}) == len(blocks)
    folds = [b.fold for b in blocks]
    assert folds[:6] == [0, 1, 2, 3, 4, 0]
    # neighbouring bands are always in different folds
    for a, b in zip(blocks, blocks[1:]):
        assert a.fold != b.fold


def test_frame_xy_roundtrip():
    x, y = splits.to_frame_xy(2, [10.5, 30000.0], [5.0, 10000.0])
    k, c, r = splits.from_frame_xy(x, y)
    assert k.tolist() == [2, 2] and np.allclose(c, [10.5, 30000]) and np.allclose(r, [5, 10000])


def test_frame_pixel_crs_is_explicit():
    crs = splits.frame_pixel_crs("DSX")
    assert crs.is_engineering and "DSX" in crs.name


def test_candidate_windows_inside_block_and_disjoint():
    b = splits.Block("s0b01500", 0, 1500, 5500, 0)
    rng = np.random.default_rng(0)
    c = splits.candidate_windows(b, 10583, 1500, 5, rng)
    assert len(c) == 5
    for col, row in c:
        assert 1500 <= col and col + 1500 <= 5500 and 0 <= row and row + 1500 <= 10583
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            assert abs(c[i][0] - c[j][0]) >= 1500 or abs(c[i][1] - c[j][1]) >= 1500


def test_candidate_windows_valid_filter():
    b = splits.Block("s0b0", 0, 0, 4000, 0)
    rng = np.random.default_rng(0)
    assert splits.candidate_windows(b, 10000, 1500, 3, rng, valid_frac_fn=lambda c, r, s: 0.0) == []


def test_select_windows():
    rng = np.random.default_rng(0)
    cands = [(i, 0) for i in range(10)]
    scores = list(range(10))
    sel = splits.select_windows(cands, scores, 2, 2, rng)
    assert [s[0] for s in sel[:2]] == [9, 8]
    assert all(s[2] == "random" and s[0] < 8 for s in sel[2:]) and len(sel) == 4


def test_ground_extent_skips_margin_and_horizon():
    # margin, horizon image, gap, then ground
    prof = np.r_[np.zeros(40), np.ones(60), np.zeros(90), np.ones(680), np.zeros(5)]
    assert splits.ground_extent(prof, scale=40) == (190 * 40, 870 * 40)


def test_zone_windows_tile_zone_inside_blocks():
    blocks = [splits.Block("s1b14400", 1, 14400, 18400, 3), splits.Block("s1b18700", 1, 18700, 22700, 4),
              splits.Block("s0b0", 0, 0, 40000, 0)]
    z = splits.Zone("z1", 1, 17400, 1100, 22700, 3500)
    wins = splits.zone_windows(z, blocks, 1500)
    for b, c0, r0, c1, r1 in wins:
        assert b.col0 <= c0 < c1 <= b.col1 and z.row0 <= r0 < r1 <= z.row1
        assert c1 - c0 <= 1500 and r1 - r0 <= 1500 and b.strip_idx == 1
    area = sum((c1 - c0) * (r1 - r0) for _, c0, r0, c1, r1 in wins)
    assert area == (1000 + 4000) * 2400  # zone minus the 300 px buffer between blocks
    assert {b.fold for b, *_ in wins} == {3, 4}


def test_overlaps_any():
    z = [splits.Zone("z", 1, 100, 100, 200, 200)]
    assert splits.overlaps_any(1, 150, 150, 300, 300, z)
    assert not splits.overlaps_any(1, 200, 100, 300, 200, z)  # touching edge only
    assert not splits.overlaps_any(0, 150, 150, 300, 300, z)


def test_scoring_units_cut_by_regions_and_drop_buffers():
    import pandas as pd

    win = pd.DataFrame([
        dict(window_id="z", strip_idx=1, col0=0, row0=0, width=1000, height=100, fold=9, mode="from_scratch",
             status="done", selection="zone"),
        dict(window_id="r", strip_idx=0, col0=0, row0=0, width=50, height=50, fold=2, mode="from_scratch",
             status="done", selection="random"),
        dict(window_id="lost", strip_idx=1, col0=450, row0=0, width=50, height=50, fold=9, mode="from_scratch",
             status="done", selection="zone"),
    ])
    regions = [splits.FoldRegion("A", 1, 0, 0, 400, 100, 4), splits.FoldRegion("B", 1, 500, 0, 2000, 100, 0)]
    u = splits.scoring_units(win, regions, splits.frame_pixel_crs("T")).set_index("unit_id")
    assert set(u.index) == {"z_A", "z_B", "r"}           # "lost" sits in the buffer: dropped
    assert (u.loc["z_A", ["col0", "width", "fold"]].tolist() == [0, 400, 4])
    assert (u.loc["z_B", ["col0", "width", "fold"]].tolist() == [500, 500, 0])
    assert u.loc["r", "fold"] == 2                        # random window keeps its fold
    x0, y0, x1, y1 = u.loc["z_B"].geometry.bounds
    assert (x0, x1, y0, y1) == (40_500, 41_000, -100, 0)
