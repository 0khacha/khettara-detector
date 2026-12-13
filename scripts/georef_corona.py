"""Georeference CORONA scans listed in a config, after comparing GCP error per method.

  python scripts/georef_corona.py --config configs/georef_corona.yaml
  python scripts/georef_corona.py --config configs/georef_corona.yaml --compare-only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from khettara.data import georef


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--compare-only", action="store_true", help="print GCP errors, don't warp")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dst_crs = cfg["dst_crs"]
    if not cfg.get("frames"):
        raise SystemExit("no frames in config")

    for fr in cfg["frames"]:
        gcps, crs = georef.read_qgis_points(fr["gcps"])
        src_crs = crs or fr.get("gcp_crs")
        if src_crs is None:
            raise SystemExit(f"{fr['gcps']}: no #CRS header and no gcp_crs in config")
        gcps = georef.reproject_gcps(gcps, src_crs, dst_crs)
        print(f"{Path(fr['raw']).name}: {len(gcps)} GCPs")
        for m in cfg.get("compare_methods", []):
            try:
                e = georef.gcp_errors(gcps, m)
                print(f"  {m:6s} fit={e['fit_rmse']:8.2f} m  LOO={e['loo_rmse']:8.2f} m  LOOmax={e['loo_max']:8.2f} m")
            except ValueError as err:
                print(f"  {m:6s} skipped: {err}")
        if args.compare_only:
            continue
        rep = georef.georeference(fr["raw"], gcps, fr["out"], dst_crs, cfg["resolution"],
                                  fr.get("method", "tps"), cfg.get("resampling", "bilinear"))
        print(f"  -> {rep['output']} ({rep['method']}, LOO={rep.get('loo_rmse', 'n/a')} m)")


if __name__ == "__main__":
    main()
