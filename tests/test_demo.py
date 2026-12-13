"""The quick demo: shipped model + sample tile give shafts and lines."""

from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from khettara.detect import detect, load_model
from khettara.lines.build import LineParams

ROOT = Path(__file__).resolve().parent.parent


def test_shipped_model_detects_shafts_on_the_sample_tile():
    img = np.asarray(Image.open(ROOT / "sample" / "corona_jorf_1970_sample.png"))[:384, :384]
    assert img.dtype == np.uint8 and (ROOT / "sample" / "corona_jorf_1970_sample.png").stat().st_size < 5e6
    model, hc = load_model(ROOT / "models" / "unet_corona_jorf_1970.pt")
    lp = LineParams(**yaml.safe_load((ROOT / "configs" / "lines_round1.yaml").read_text(encoding="utf-8"))["params"])
    det = detect(img, model, hc, lp)
    assert len(det.shafts) > 20 and len(det.chains) > 0
    assert det.shafts[:, :2].min() >= 0 and det.shafts[:, :2].max() < 384
