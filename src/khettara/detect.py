"""Shaft detection and line linking on one panchromatic image, as used for the test band (scripts/evaluate_test_lines.py)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from khettara.lines.build import LineParams, link_shafts
from khettara.models.blob import normalise
from khettara.models.heatmap import UNetSmall, extract_peaks, predict_heatmap, torch_predictor


@dataclass
class Detection:
    shafts: np.ndarray          # (n, 3) [row, col, score], image pixels
    chains: list[np.ndarray]    # indices into shafts, one array per linked line


def load_model(path: str | Path) -> tuple[UNetSmall, dict]:
    """U-Net checkpoint {'state_dict', 'config'} -> (model in eval mode, config)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = UNetSmall(**ck["config"]["model"])
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck["config"]


def detect(img: np.ndarray, model: UNetSmall, hc: dict, lp: LineParams, nodata: float | None = 0) -> Detection:
    """Robust z-score over the image (as per window in training), heatmap, peaks at hc infer.threshold, linking."""
    cz, ic = hc["data"]["clip_z"], hc["infer"]
    z = (np.clip(normalise(img, nodata), -cz, cz) / cz).astype(np.float32)
    pk = extract_peaks(predict_heatmap(torch_predictor(model), z, ic["tile"], ic["margin"]), float(ic["threshold"]),
                       ic["nms_px"])
    return Detection(pk, link_shafts(pk[:, :2], lp) if len(pk) else [])
