"""Train / cross-validate the heatmap shaft detector on the development folds.

  python scripts/train_heatmap.py --config configs/heatmap.yaml --cv      # leave-one-fold-out over dev folds
  python scripts/train_heatmap.py --config configs/heatmap.yaml --final   # train on all dev folds, save weights

Development windows: status 'done', fold != test fold. The test fold is never read.
Training uses windows whose mode is in data.train_modes; scoring only windows in data.eval_modes
(pre-annotated windows started from baseline output, so they are not scored).
CV: for each dev fold k, train on the other dev folds and predict fold k. The detection threshold
is chosen once on the pooled out-of-fold predictions (F1 at 5 m) and reported per fold.
Outputs go to out_dir: cv_metrics.csv (all thresholds), cv_folds.csv (chosen threshold, per fold),
cv_predictions.csv (out-of-fold peaks), model_final.pt.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import yaml
from rasterio.windows import Window

from khettara.data.annotations import window_points
from khettara.data.splits import load_scoring_units
from khettara.eval.metrics import DEFAULT_TOLERANCES_M, mean_ci, shaft_prf
from khettara.models.blob import normalise
from khettara.models.heatmap import (UNetSmall, extract_peaks, focal_loss, gaussian_heatmap, predict_heatmap,
                                     torch_predictor)


@dataclass
class Win:
    window_id: str
    fold: int
    mode: str
    img: np.ndarray      # normalised float32 (h, w)
    ref: np.ndarray      # (n, 2) [row, col] window-relative
    target: np.ndarray   # Gaussian heatmap (h, w)


def load_windows(cfg: dict) -> list[Win]:
    scfg = yaml.safe_load(Path(cfg["splits_config"]).read_text(encoding="utf-8"))
    gpkg = Path("data/annotations") / f"{scfg['frame_id']}.gpkg"
    win, sh = load_scoring_units(scfg, gpkg)
    test_fold = scfg["blocks"]["test_fold"]
    dev = win[(win["status"] == "done") & (win["fold"] != test_fold)].sort_values("unit_id")
    modes = set(cfg["data"]["train_modes"]) | set(cfg["data"]["eval_modes"])
    dev = dev[dev["mode"].isin(modes)]
    out = []
    srcs = {k: rasterio.open(p) for k, p in enumerate(scfg["strips"])}
    try:
        for r in dev.itertuples():
            a = srcs[r.strip_idx].read(1, window=Window(r.col0, r.row0, r.width, r.height))
            z = np.clip(normalise(a, cfg["nodata"]), -cfg["data"]["clip_z"], cfg["data"]["clip_z"]) / cfg["data"]["clip_z"]
            ref = window_points(r, sh)
            out.append(Win(r.unit_id, int(r.fold), r.mode, z.astype(np.float32), ref,
                           gaussian_heatmap(z.shape, ref, cfg["target"]["sigma_px"])))
    finally:
        for s in srcs.values():
            s.close()
    return out


def sample_batch(wins: list[Win], pos: list[tuple[int, int]], tc: dict, rng: np.random.Generator):
    c, n = tc["crop"], tc["batch"]
    areas = np.array([w.img.size for w in wins], float)
    xs, ys = np.empty((n, 1, c, c), np.float32), np.empty((n, 1, c, c), np.float32)
    for b in range(n):
        if pos and rng.random() < tc["pos_frac"]:
            wi, pi = pos[rng.integers(len(pos))]
            w = wins[wi]
            pr, pc = w.ref[pi]
            r0 = int(np.clip(pr - rng.integers(8, c - 8), 0, w.img.shape[0] - c))
            c0 = int(np.clip(pc - rng.integers(8, c - 8), 0, w.img.shape[1] - c))
        else:
            w = wins[rng.choice(len(wins), p=areas / areas.sum())]
            r0, c0 = rng.integers(0, w.img.shape[0] - c + 1), rng.integers(0, w.img.shape[1] - c + 1)
        x, y = w.img[r0:r0 + c, c0:c0 + c], w.target[r0:r0 + c, c0:c0 + c]
        if tc["aug_flip_rot"]:
            k = rng.integers(4)
            x, y = np.rot90(x, k), np.rot90(y, k)
            if rng.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
        g = tc["aug_gain"]
        x = x * (1 + rng.uniform(-g, g)) + rng.uniform(-g, g) * 0.2
        xs[b, 0], ys[b, 0] = x, y
    return torch.from_numpy(xs), torch.from_numpy(ys)


def pad_to(w: Win, size: int) -> Win:
    """Reflect-pad image and target together so both sides are >= size (training only)."""
    ph, pw = max(size - w.img.shape[0], 0), max(size - w.img.shape[1], 0)
    if not (ph or pw):
        return w
    pad = ((0, ph), (0, pw))
    return Win(w.window_id, w.fold, w.mode, np.pad(w.img, pad, mode="reflect"), w.ref,
               np.pad(w.target, pad, mode="reflect"))


def train(wins: list[Win], cfg: dict, seed: int, tag: str) -> UNetSmall:
    wins = [pad_to(w, cfg["train"]["crop"]) for w in wins]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tc = cfg["train"]
    model = UNetSmall(**cfg["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=tc["steps"], pct_start=0.1)
    pos = [(i, j) for i, w in enumerate(wins) for j in range(len(w.ref))]
    print(f"[{tag}] train windows {len(wins)}, shafts {len(pos)}", flush=True)
    model.train()
    t0, run = time.time(), 0.0
    for step in range(1, tc["steps"] + 1):
        x, y = sample_batch(wins, pos, tc, rng)
        loss = focal_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run += loss.item()
        if step % 250 == 0:
            print(f"[{tag}] step {step}/{tc['steps']} loss {run / 250:.3f} ({time.time() - t0:.0f}s)", flush=True)
            run = 0.0
    return model


def predict(model: UNetSmall, w: Win, cfg: dict) -> np.ndarray:
    ic = cfg["infer"]
    heat = predict_heatmap(torch_predictor(model), w.img, ic["tile"], ic["margin"])
    return extract_peaks(heat, min(ic["thresholds"]), ic["nms_px"])


def score(preds: dict[str, np.ndarray], wins: list[Win], th: float, px_m: float) -> pd.DataFrame:
    """One row per (fold, tolerance): tp, fp, fn, P, R, F1, fp per Mpx on windows without shafts."""
    rows = []
    for fold in sorted({w.fold for w in wins}):
        fw = [w for w in wins if w.fold == fold]
        for t in DEFAULT_TOLERANCES_M:
            tp = fp = fn = 0
            fp_e, px_e = 0, 0
            for w in fw:
                p = preds[w.window_id]
                p = p[p[:, 2] >= th, :2]
                m = shaft_prf(p, w.ref, t / px_m)
                tp, fp, fn = tp + m.tp, fp + m.fp, fn + m.fn
                if len(w.ref) == 0:
                    fp_e, px_e = fp_e + len(p), px_e + w.img.size
            P = tp / (tp + fp) if tp + fp else 0.0
            R = tp / (tp + fn) if tp + fn else float("nan")
            F = 2 * P * R / (P + R) if tp else (0.0 if tp + fn else float("nan"))
            rows.append({"threshold": th, "fold": fold, "tol_m": t, "n_ref": tp + fn, "tp": tp, "fp": fp, "fn": fn,
                         "precision": P, "recall": R, "f1": F,
                         "fp_per_Mpx_empty": fp_e / (px_e / 1e6) if px_e else float("nan")})
    return pd.DataFrame(rows)


def pooled(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["threshold", "tol_m"])[["tp", "fp", "fn"]].sum().reset_index()
    g["precision"] = g.tp / (g.tp + g.fp).where(g.tp + g.fp > 0)
    g["recall"] = g.tp / (g.tp + g.fn).where(g.tp + g.fn > 0)
    g["f1"] = (2 * g.precision * g.recall / (g.precision + g.recall)).fillna(0.0)
    return g


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cv", action="store_true")
    mode.add_argument("--final", action="store_true")
    ap.add_argument("--steps", type=int, help="override train.steps (quick smoke runs)")
    ap.add_argument("--folds", type=int, nargs="+", help="CV only these dev folds (default: all)")
    ap.add_argument("--out-dir", help="override out_dir")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.steps:
        cfg["train"]["steps"] = args.steps
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    wins = load_windows(cfg)
    tr_modes, ev_modes = set(cfg["data"]["train_modes"]), set(cfg["data"]["eval_modes"])
    print(f"dev windows: {len(wins)}; shafts per fold:",
          {f: sum(len(w.ref) for w in wins if w.fold == f) for f in sorted({w.fold for w in wins})})

    if args.final:
        model = train([w for w in wins if w.mode in tr_modes], cfg, cfg["seed"], "final")
        torch.save({"state_dict": model.state_dict(), "config": cfg, "git": git_hash()}, out / "model_final.pt")
        print(f"-> {out / 'model_final.pt'}")
        return

    preds: dict[str, np.ndarray] = {}
    cfg_key = json.dumps(cfg, sort_keys=True)
    cv_folds = sorted(set(args.folds) if args.folds else {w.fold for w in wins})
    for k in cv_folds:
        cache = out / f"cv_fold{k}_preds.npz"  # resume: reuse a finished fold if config and units are unchanged
        key = cfg_key + "|" + ",".join(sorted(w.window_id for w in wins if w.fold == k))
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            if str(z["cfg"]) == key:
                preds.update({wid: z[wid] for wid in z.files if wid != "cfg"})
                print(f"[fold {k}] reused {cache}")
                continue
        model = train([w for w in wins if w.fold != k and w.mode in tr_modes], cfg, cfg["seed"] + k, f"fold {k}")
        fold_preds = {w.window_id: predict(model, w, cfg) for w in wins if w.fold == k and w.mode in ev_modes}
        np.savez(cache, cfg=np.array(key), **fold_preds)
        preds.update(fold_preds)
    ev = [w for w in wins if w.mode in ev_modes and w.fold in cv_folds]
    px_m = float(cfg["pixel_size_m"])
    metrics_all = pd.concat([score(preds, ev, th, px_m) for th in cfg["infer"]["thresholds"]], ignore_index=True)
    metrics_all.to_csv(out / "cv_metrics.csv", index=False)
    pool = pooled(metrics_all)
    p5 = pool[pool.tol_m == 5.0].set_index("threshold")
    best = float(p5["f1"].idxmax())
    folds = metrics_all[metrics_all.threshold == best]
    folds.to_csv(out / "cv_folds.csv", index=False)
    pd.concat([pd.DataFrame({"window_id": wid, "row": p[:, 0], "col": p[:, 1], "score": p[:, 2]})
               for wid, p in preds.items()]).to_csv(out / "cv_predictions.csv", index=False)

    pd.set_option("display.width", 200)
    print("\npooled out-of-fold, all thresholds (5 m):")
    print(p5[["tp", "fp", "fn", "precision", "recall", "f1"]].round(3).to_string())
    print(f"\nchosen threshold {best} (pooled F1@5m); per fold:")
    print(folds.drop(columns="threshold").round(3).to_string(index=False))
    summ = {"git": git_hash(), "threshold": best}
    for t in DEFAULT_TOLERANCES_M:
        pr = pool[(pool.threshold == best) & (pool.tol_m == t)].iloc[0]
        f1s = folds[(folds.tol_m == t) & (folds.n_ref > 0)]["f1"].to_numpy()
        summ[f"{t:g}m"] = {"pooled_P": pr.precision, "pooled_R": pr.recall, "pooled_F1": pr.f1,
                           "fold_F1_mean_ci": mean_ci(f1s) if len(f1s) else None, "folds_with_shafts": len(f1s)}
    empty = [w for w in ev if len(w.ref) == 0]
    if empty:
        fp_e = sum(int((preds[w.window_id][:, 2] >= best).sum()) for w in empty)
        summ["fp_per_Mpx_empty"] = fp_e / (sum(w.img.size for w in empty) / 1e6)
    (out / "cv_summary.json").write_text(json.dumps(summ, indent=2, default=float), encoding="utf-8")
    print(json.dumps(summ, indent=2, default=float))


if __name__ == "__main__":
    main()
