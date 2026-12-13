"""Merge a global and a local GCP file of the same scan into one `.points` file.

  python scripts/merge_gcps.py --local data/raw/hexagon/gcps/D3C1216-100126A021_c_local.points \
      --global data/raw/hexagon/gcps/D3C1216-100126A021_c.points \
      --out data/raw/hexagon/gcps/D3C1216-100126A021_c_merged.points --min-dist-px 300

Every enabled local GCP is kept; an enabled global GCP is kept only if it lies more than
`--min-dist-px` scan pixels from every local GCP. Disabled points are dropped. Lines are copied
unchanged (local first, then global), so the output keeps the panoramic residual of each point.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _rows(path: Path) -> tuple[str, str, list[tuple[str, float, float]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    crs, header = lines[0], lines[1]
    out = []
    for ln in lines[2:]:
        if not ln.strip():
            continue
        p = ln.split(",")
        if p[4].strip() in ("0", "false"):
            continue
        out.append((ln, float(p[2]), -float(p[3])))
    return crs, header, out


def merge(local: Path, glob: Path, min_dist_px: float) -> str:
    crs_l, header, loc = _rows(local)
    crs_g, _, glo = _rows(glob)
    if crs_l != crs_g:
        raise SystemExit("the two files have different CRS headers")
    L = np.array([[c, r] for _, c, r in loc])
    kept = [ln for ln, c, r in glo if np.hypot(L[:, 0] - c, L[:, 1] - r).min() > min_dist_px]
    return "\n".join([crs_l, header] + [ln for ln, _, _ in loc] + kept) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", required=True)
    ap.add_argument("--global", dest="glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-dist-px", type=float, default=300.0)
    a = ap.parse_args()
    text = merge(Path(a.local), Path(a.glob), a.min_dist_px)
    Path(a.out).write_text(text, encoding="utf-8")
    print(f"-> {a.out}: {len(text.splitlines()) - 2} GCPs")


if __name__ == "__main__":
    main()
