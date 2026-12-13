"""HEXAGON transfer experiment: Jorf CORONA U-Net -> lower Todgha HEXAGON (plan: configs/splits_hexagon.yaml).

  python scripts/run_hexagon_transfer.py --config configs/heatmap_hexagon.yaml --confirm-test
  python scripts/run_hexagon_transfer.py --config configs/heatmap_hexagon.yaml --finetune-only 0,1,2,3   # no scoring

For every outer fold k in 0-3 (the drawn test fold gives the primary result, all four give the rotation):
  * inner selection on the 3 other folds only: for each inner fold j, fine-tune on the remaining 2 folds and
    predict j; the threshold maximising pooled F1 at eval.select_tol_m over these out-of-fold predictions is kept;
  * fine-tune on the 3 folds, predict fold k at that threshold.
Fine-tuned models are cached by initial model and training-fold set (out_dir/init_<sha256 of init_model>/ft_<folds>.pt;
6 two-fold + 4 three-fold models per initial model).
References scored on the same windows, with no tuning on the scored fold: the Jorf model without adaptation
(Jorf threshold) and the classical baseline (grid-searched on the 3 other folds).
Window polygons are masked: unannotated pixels outside a polygon are ignored in the loss and in scoring.
Every run appends [TEST] lines to docs/experiments.md (the rotation scores the test fold as well).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import torch
import yaml
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.windows import from_bounds

from khettara.eval.metrics import block_bootstrap_prf, mean_ci, shaft_prf
from khettara.models.blob import BlobParams, ChainParams, chain_filter, detect_blobs, normalise
from khettara.models.heatmap import (UNetSmall, extract_peaks, focal_loss, gaussian_heatmap, predict_heatmap,
                                     torch_predictor)


@dataclass
class Win:
    window_id: str
    fold: int
    role: str
    selection: str
    img: np.ndarray        # normalised, 0 outside the polygon
    mask: np.ndarray       # bool, inside polygon and valid
    ref: np.ndarray        # (n, 2) [row, col]
    target: np.ndarray
    transform: object      # pixel -> map
    area_km2: float


def make_win(window_id: str, fold: int, role: str, selection: str, geom, raster: str, ref_xy: np.ndarray,
             cfg: dict) -> Win:
    """Read one window polygon from a georeferenced raster at cfg['res_m']; ref_xy: (n, 2) map x, y."""
    res, cz = float(cfg["res_m"]), cfg["data"]["clip_z"]
    x0, y0, x1, y1 = geom.bounds
    W, H = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
    tr = from_origin(x0, y1, res, res)
    with rasterio.open(raster) as r:
        a = r.read(1, window=from_bounds(x0, y1 - H * res, x0 + W * res, y1, r.transform), out_shape=(H, W),
                   boundless=True, fill_value=0, resampling=Resampling.average).astype(np.float32)
    m = ~geometry_mask([geom], (H, W), tr) & (a > 0)
    a[~m] = 0
    z = (np.clip(normalise(a, 0), -cz, cz) / cz).astype(np.float32)
    z[~m] = 0
    ref_xy = np.asarray(ref_xy, float).reshape(-1, 2)
    ref = np.column_stack([(y1 - ref_xy[:, 1]) / res, (ref_xy[:, 0] - x0) / res])
    return Win(window_id, int(fold), role, selection, z, m, ref,
               gaussian_heatmap(z.shape, ref, cfg["target"]["sigma_px"]), tr, float(geom.area / 1e6))


def load(cfg: dict) -> list[Win]:
    scfg = yaml.safe_load(Path(cfg["splits_config"]).read_text(encoding="utf-8"))
    rasters = {Path(p).stem: p for p in scfg["rasters"]}
    win = gpd.read_file(cfg["annotations"], layer="windows")
    sh = gpd.read_file(cfg["annotations"], layer="shafts")
    out = []
    for w in win.sort_values("window_id").itertuples():
        p = sh[sh.within(w.geometry)]
        out.append(make_win(w.window_id, w.fold, w.role, w.selection, w.geometry, rasters[w.source_image],
                            np.column_stack([p.geometry.x.to_numpy(), p.geometry.y.to_numpy()]), cfg))
    return out


def pad(w: Win, c: int) -> Win:
    ph, pw = max(c - w.img.shape[0], 0), max(c - w.img.shape[1], 0)
    if not (ph or pw):
        return w
    pd_ = ((0, ph), (0, pw))
    return Win(w.window_id, w.fold, w.role, w.selection, np.pad(w.img, pd_), np.pad(w.mask, pd_), w.ref,
               np.pad(w.target, pd_), w.transform, w.area_km2)


def batch(wins: list[Win], pos: list[tuple[int, int]], tc: dict, rng: np.random.Generator):
    c, n = tc["crop"], tc["batch"]
    areas = np.array([w.mask.sum() for w in wins], float)
    xs, ys, ms = (np.empty((n, 1, c, c), np.float32) for _ in range(3))
    for b in range(n):
        if pos and rng.random() < tc["pos_frac"]:
            wi, pi = pos[rng.integers(len(pos))]
            w = wins[wi]
            r0 = int(np.clip(w.ref[pi][0] - rng.integers(8, c - 8), 0, w.img.shape[0] - c))
            c0 = int(np.clip(w.ref[pi][1] - rng.integers(8, c - 8), 0, w.img.shape[1] - c))
        else:
            w = wins[rng.choice(len(wins), p=areas / areas.sum())]
            for _ in range(20):  # crops that are mostly inside the polygon
                r0, c0 = rng.integers(0, w.img.shape[0] - c + 1), rng.integers(0, w.img.shape[1] - c + 1)
                if w.mask[r0:r0 + c, c0:c0 + c].mean() > 0.5:
                    break
        x, y, m = (a[r0:r0 + c, c0:c0 + c] for a in (w.img, w.target, w.mask))
        if tc["aug_flip_rot"]:
            k = rng.integers(4)
            x, y, m = np.rot90(x, k), np.rot90(y, k), np.rot90(m, k)
            if rng.random() < 0.5:
                x, y, m = x[:, ::-1], y[:, ::-1], m[:, ::-1]
        g = tc["aug_gain"]
        xs[b, 0] = x * (1 + rng.uniform(-g, g)) + rng.uniform(-g, g) * 0.2
        ys[b, 0], ms[b, 0] = y, m
    return torch.from_numpy(xs), torch.from_numpy(ys), torch.from_numpy(ms)


def finetune(wins: list[Win], cfg: dict, folds: tuple[int, ...], cache: Path) -> UNetSmall:
    hc = torch.load(cfg["init_model"], map_location="cpu", weights_only=False)
    model = UNetSmall(**hc["config"]["model"])
    f = cache / f"ft_{'-'.join(map(str, folds))}.pt"
    if f.exists():
        model.load_state_dict(torch.load(f, map_location="cpu"))
        return model
    model.load_state_dict(hc["state_dict"])
    tc = cfg["train"]
    seed = cfg["seed"] + sum(10 ** i * (k + 1) for i, k in enumerate(folds))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tw = [pad(w, tc["crop"]) for w in wins if w.fold in folds]
    pos = [(i, j) for i, w in enumerate(tw) for j in range(len(w.ref))]
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=tc["steps"], pct_start=0.1)
    model.train()
    t0 = time.time()
    for step in range(1, tc["steps"] + 1):
        x, y, m = batch(tw, pos, tc, rng)
        loss = focal_loss(model(x), y, mask=m)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 200 == 0:
            print(f"  [ft {folds}] step {step} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save(model.state_dict(), f)
    return model


def predict(model: UNetSmall, w: Win, cfg: dict) -> np.ndarray:
    ic = cfg["infer"]
    p = extract_peaks(predict_heatmap(torch_predictor(model), w.img, ic["tile"], ic["margin"]),
                      min(ic["thresholds"]), ic["nms_px"])
    ii, jj = np.clip(p[:, 0].astype(int), 0, w.mask.shape[0] - 1), np.clip(p[:, 1].astype(int), 0, w.mask.shape[1] - 1)
    return p[w.mask[ii, jj]]


_BLOBS: dict[tuple[str, float], np.ndarray] = {}


def baseline_predict(w: Win, bt: float, cp: ChainParams, bc: dict, clip_z: float) -> np.ndarray:
    key = (w.window_id, bt)
    if key not in _BLOBS:   # LoG depends only on the threshold; cache it across chain settings
        bp = BlobParams(min_sigma=bc["min_sigma"], max_sigma=bc["max_sigma"], num_sigma=bc["num_sigma"], threshold=bt,
                        bright=bc["bright"])
        b = detect_blobs(w.img * clip_z, bp)   # back to z units (img is z / clip_z)
        if len(b):
            ii = np.clip(b[:, 0].astype(int), 0, w.mask.shape[0] - 1)
            jj = np.clip(b[:, 1].astype(int), 0, w.mask.shape[1] - 1)
            b = b[w.mask[ii, jj]]
        _BLOBS[key] = b.reshape(-1, 3)
    b = _BLOBS[key]
    if not len(b):
        return np.zeros((0, 2))
    keep = chain_filter(b[:, :2], cp) if len(b) else np.zeros(0, bool)
    return b[keep, :2] + 0.5


def pooled_f1(preds: dict[str, np.ndarray], wins: list[Win], th: float | None, tol_px: float) -> float:
    tp = fp = fn = 0
    for w in wins:
        p = preds[w.window_id]
        p = p[p[:, 2] >= th, :2] if th is not None else p
        m = shaft_prf(p, w.ref, tol_px)
        tp, fp, fn = tp + m.tp, fp + m.fp, fn + m.fn
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def to_map(w: Win, rc: np.ndarray) -> np.ndarray:
    xs, ys = w.transform * (rc[:, 1], rc[:, 0])
    return np.column_stack([xs, ys])


def score(wins: list[Win], preds: dict[str, np.ndarray], cfg: dict) -> dict:
    """Per-tolerance P/R/F1 with block-bootstrap CI (map metres), plus FP per km2 on random windows."""
    res, ev = float(cfg["res_m"]), cfg["eval"]
    P = np.vstack([to_map(w, preds[w.window_id]) for w in wins if len(preds[w.window_id])] or [np.zeros((0, 2))])
    R = np.vstack([to_map(w, w.ref) for w in wins if len(w.ref)] or [np.zeros((0, 2))])
    out = {"n_ref": len(R), "n_pred": len(P)}
    bs = ev["bootstrap"]
    for t in ev["tolerances_m"]:
        out[f"{t:g}m"] = block_bootstrap_prf(P, R, t, bs["tile_m"], bs["n_resamples"], cfg["seed"], bs["level"])
    rnd = [w for w in wins if w.selection == "random"]
    out["fp_per_km2_random"] = (sum(len(preds[w.window_id]) for w in rnd) / sum(w.area_km2 for w in rnd)) if rnd else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--out-dir", help="override out_dir")
    ap.add_argument("--init-model", help="override init_model")
    ap.add_argument("--finetune-only", help="comma-separated folds: fine-tune on them, cache the model, score nothing")
    args = ap.parse_args()
    if not args.confirm_test and not args.finetune_only:
        raise SystemExit("this run scores the test fold (rotation included): pass --confirm-test")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    if args.init_model:
        cfg["init_model"] = args.init_model
    scfg = yaml.safe_load(Path(cfg["splits_config"]).read_text(encoding="utf-8"))
    out = Path(cfg["out_dir"])
    init_sha = hashlib.sha256(Path(cfg["init_model"]).read_bytes()).hexdigest()
    cache = out / f"init_{init_sha[:12]}"   # fine-tuned models depend on the initial model as well as the folds
    cache.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    wins = load(cfg)
    if args.finetune_only:
        folds = tuple(int(k) for k in args.finetune_only.split(","))
        finetune(wins, cfg, folds, cache)
        print(f"-> {cache / ('ft_' + '-'.join(map(str, folds)) + '.pt')}")
        return
    test_fold = int(next(w.fold for w in wins if w.role == "test"))
    folds = sorted({w.fold for w in wins})
    tol_sel = cfg["eval"]["select_tol_m"] / cfg["res_m"]
    ths = cfg["infer"]["thresholds"]
    print(f"{len(wins)} windows; shafts per fold { {f: sum(len(w.ref) for w in wins if w.fold == f) for f in folds} }; "
          f"test fold {test_fold}", flush=True)

    jorf = torch.load(cfg["init_model"], map_location="cpu", weights_only=False)
    m0 = UNetSmall(**jorf["config"]["model"])
    m0.load_state_dict(jorf["state_dict"])
    bc = cfg["baseline"]
    grid = list(itertools.product(bc["thresholds"], bc["chain"]["max_spacing"], bc["chain"]["max_turn_deg"],
                                  bc["chain"]["min_chain"]))
    results = {}
    for k in folds:
        others = tuple(f for f in folds if f != k)
        # inner selection of the threshold (adaptation folds only)
        oof = {}
        for j in others:
            mdl = finetune(wins, cfg, tuple(f for f in others if f != j), cache)
            for w in wins:
                if w.fold == j:
                    oof[w.window_id] = predict(mdl, w, cfg)
        inner = [w for w in wins if w.fold in others]
        f1s = {th: pooled_f1(oof, inner, th, tol_sel) for th in ths}
        th_k = max(f1s, key=f1s.get)
        model = finetune(wins, cfg, others, cache)
        scored = [w for w in wins if w.fold == k]
        pa = {w.window_id: (lambda p: p[p[:, 2] >= th_k, :2])(predict(model, w, cfg)) for w in scored}
        pz = {w.window_id: (lambda p: p[p[:, 2] >= cfg["jorf_threshold"], :2])(predict(m0, w, cfg)) for w in scored}
        # baseline grid on the 3 other folds, applied to k
        def bl(ws, g):
            cp = ChainParams(min_spacing=bc["chain"]["min_spacing"], max_spacing=g[1], max_turn_deg=g[2], min_chain=g[3],
                             max_gap_ratio=bc["chain"]["max_gap_ratio"])
            return {w.window_id: baseline_predict(w, g[0], cp, bc, cfg["data"]["clip_z"]) for w in ws}
        bsel = max(grid, key=lambda g: pooled_f1(bl(inner, g), inner, None, tol_sel))
        pb = bl(scored, bsel)
        results[k] = {"threshold": th_k, "inner_f1": f1s, "baseline_params": bsel,
                      "adapted": score(scored, pa, cfg), "zero_shot": score(scored, pz, cfg), "baseline": score(scored, pb, cfg)}
        r = results[k]
        print(f"fold {k}{' (TEST)' if k == test_fold else ''}: th {th_k}; F1@5m adapted {r['adapted']['5m']['f1']:.3f} "
              f"zero-shot {r['zero_shot']['5m']['f1']:.3f} baseline {r['baseline']['5m']['f1']:.3f}", flush=True)

    rot = {}
    for name in ("adapted", "zero_shot", "baseline"):
        v = [results[k][name]["5m"]["f1"] for k in folds]
        rot[name] = {"per_fold_f1_5m": v, "mean_ci": mean_ci(v)}
    git = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    summary = {"date": str(date.today()), "git": git, "init_model": cfg["init_model"], "init_model_sha256": init_sha,
               "test_fold": test_fold, "folds": results, "rotation": rot}
    (out / "results.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    t = results[test_fold]
    fmt = lambda d: f"P/R/F1 {d['precision']:.3f}/{d['recall']:.3f}/{d['f1']:.3f} (F1 95% CI {d['f1_ci'][0]:.2f}-{d['f1_ci'][1]:.2f})"
    line = (f"\n- **[TEST]** {summary['date']}, git {git}, `scripts/run_hexagon_transfer.py`: HEXAGON test fold {test_fold} "
            f"@5m adapted {fmt(t['adapted']['5m'])}; zero-shot {fmt(t['zero_shot']['5m'])}; baseline {fmt(t['baseline']['5m'])}. "
            f"Rotation mean F1@5m adapted {rot['adapted']['mean_ci'][0]:.3f}, zero-shot {rot['zero_shot']['mean_ci'][0]:.3f}, "
            f"baseline {rot['baseline']['mean_ci'][0]:.3f} (folds {folds}; all folds scored).\n")
    log = Path("docs/experiments.md")
    s = log.read_text(encoding="utf-8")
    log.write_text(s.rstrip("\n") + "\n" + line, encoding="utf-8")
    print(json.dumps({k: {n: results[k][n]["5m"] for n in ("adapted", "zero_shot", "baseline")} for k in folds},
                     indent=1, default=float))
    print(json.dumps(rot, indent=1, default=float))


if __name__ == "__main__":
    main()
