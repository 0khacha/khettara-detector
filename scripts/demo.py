"""Quick demo: detect khettara shafts and link them into lines on the sample CORONA tile shipped in the repo.

  python scripts/demo.py                                   # sample tile -> outputs/demo.png
  python scripts/demo.py --image my_scan_crop.png --out outputs/mine.png

Input: a panchromatic CORONA KH-4B scan crop at the native scan resolution (~1.8-2.1 m per pixel), 8 or 16 bit.
The sample tile (sample/corona_jorf_1970_sample.png) is a 1024 x 1024 crop of the held-out test band at Jorf
(frame DS1110-2221DF004, strip c), which the model never saw in training. Imagery: USGS EROS, declassified imagery
(public domain). Runs on CPU in well under a minute.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from khettara.detect import detect, load_model  # noqa: E402
from khettara.lines.build import LineParams  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(ROOT / "sample/corona_jorf_1970_sample.png"))
    ap.add_argument("--model", default=str(ROOT / "models/unet_corona_jorf_1970.pt"))
    ap.add_argument("--lines-config", default=str(ROOT / "configs/lines_round1.yaml"))
    ap.add_argument("--out", default="outputs/demo.png")
    a = ap.parse_args()
    im = Image.open(a.image)
    img = np.asarray(im if im.mode in ("L", "I;16", "I") else im.convert("L"))
    model, hc = load_model(a.model)
    lp = LineParams(**yaml.safe_load(Path(a.lines_config).read_text(encoding="utf-8"))["params"])
    det = detect(img, model, hc, lp)

    v = img.astype(float)
    lo, hi = np.percentile(v, [1, 99.5])
    out = Image.fromarray((np.clip((v - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(out)
    for ch in det.chains:
        d.line([(c, r) for r, c in det.shafts[ch, :2]], fill=(255, 140, 0), width=3)
    for r, c, _ in det.shafts:
        d.ellipse([c - 4, r - 4, c + 4, r + 4], outline=(0, 220, 255), width=2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.save(a.out)
    print(f"{len(det.shafts)} shafts detected (threshold {hc['infer']['threshold']}), {len(det.chains)} lines linked -> {a.out}")


if __name__ == "__main__":
    main()
