import numpy as np
import pytest

torch = pytest.importorskip("torch")

from khettara.eval.metrics import shaft_prf  # noqa: E402
from khettara.models.heatmap import (UNetSmall, extract_peaks, focal_loss, gaussian_heatmap,  # noqa: E402
                                     predict_heatmap)


def _line(n=12, spacing=9.5, start=(20.3, 15.7), direction=(0.3, 1.0)):
    d = np.asarray(direction) / np.linalg.norm(direction)
    return np.asarray(start) + np.outer(np.arange(n) * spacing, d)


def test_gaussian_heatmap_peaks_at_shafts():
    pts = _line()
    h = gaussian_heatmap((120, 140), pts, sigma=1.5)
    assert h.max() == 1.0
    ii, jj = np.nonzero(h == 1.0)
    assert len(ii) == len(pts)
    assert set(zip(ii, jj)) == {(int(r), int(c)) for r, c in pts}
    # points outside the array are ignored, not wrapped
    assert gaussian_heatmap((10, 10), np.array([[-3.0, 5.0], [5.0, 30.0]]), 1.5).max() == 0.0


def test_extract_peaks_recovers_subpixel_points():
    pts = _line()
    yy, xx = np.mgrid[:120, :140] + 0.5
    heat = np.zeros((120, 140))
    for r, c in pts:  # continuous Gaussians, so the true centre is sub-pixel
        heat = np.maximum(heat, np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * 1.5**2)))
    p = extract_peaks(heat, threshold=0.5, min_dist=2)
    assert len(p) == len(pts)
    m = shaft_prf(p[:, :2], pts, tol=0.35)  # sub-pixel accuracy
    assert m.tp == len(pts)


def test_extract_peaks_threshold_and_nms():
    heat = np.zeros((20, 20))
    heat[5, 5], heat[5, 6], heat[15, 15] = 0.9, 0.8, 0.3
    p = extract_peaks(heat, threshold=0.5, min_dist=2)
    assert len(p) == 1 and p[0, 2] == 0.9


@pytest.mark.parametrize("shape", [(300, 420), (100, 90), (256, 256)])
def test_predict_heatmap_stitches_exactly(shape):
    rng = np.random.default_rng(0)
    img = rng.random(shape).astype(np.float32)
    calls = []

    def fn(a):
        calls.append(a.shape)
        return a * 2  # pointwise, so stitching errors would show up as mismatches

    out = predict_heatmap(fn, img, tile=128, margin=16)
    assert out.shape == img.shape
    np.testing.assert_allclose(out, img * 2)
    assert all(s == (128, 128) for s in calls)


def test_unet_shape_and_learns_toy_task():
    torch.manual_seed(0)
    pts = _line(n=6, spacing=9.0, start=(10.2, 8.4))
    img = gaussian_heatmap((64, 64), pts, 1.2)  # input = blobs; task = find them
    tgt = gaussian_heatmap((64, 64), pts, 1.5)
    x = torch.from_numpy(img)[None, None]
    y = torch.from_numpy(tgt)[None, None]
    model = UNetSmall(base=8, depth=2)
    assert model(x).shape == x.shape
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = focal_loss(model(x), y).item()
    for _ in range(150):
        loss = focal_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 * first
    model.eval()
    with torch.no_grad():
        heat = torch.sigmoid(model(x))[0, 0].numpy()
    p = extract_peaks(heat, 0.3, 2)
    assert shaft_prf(p[:, :2], pts, tol=1.5).tp == len(pts)


def test_focal_loss_mask_ignores_unannotated_pixels():
    torch.manual_seed(0)
    logits = torch.randn(1, 1, 16, 16)
    tgt = torch.zeros(1, 1, 16, 16)
    tgt[0, 0, 4, 4] = 1.0
    mask = torch.zeros_like(tgt)
    mask[..., :8, :8] = 1.0
    l_masked = focal_loss(logits, tgt, mask=mask)
    logits2 = logits.clone()
    logits2[..., 8:, :] = 20.0              # confident false positives outside the mask must not matter
    assert torch.isclose(focal_loss(logits2, tgt, mask=mask), l_masked)
    assert torch.isclose(focal_loss(logits, tgt), focal_loss(logits, tgt, mask=torch.ones_like(tgt)))
