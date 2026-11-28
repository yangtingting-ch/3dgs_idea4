"""Standard LERF-Mask & Interactive 3D Segmentation Metrics + Click Simulator."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image


def compute_iou(gt: np.ndarray, pred: np.ndarray) -> float:
    """Binary IoU matching LERF-Mask / Click-Gaussian protocol."""
    a = gt.astype(bool)
    b = pred.astype(bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(a, b).sum() / union)


def _mask_to_boundary(mask: np.ndarray, dilation_ratio: float = 0.02) -> np.ndarray:
    """Cheng et al. Boundary IoU band extraction (`dilation_ratio=0.02`)."""
    h, w = mask.shape
    img_diag = np.sqrt(h ** 2 + w ** 2)
    dilation = max(1, int(round(dilation_ratio * img_diag)))
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(padded, kernel, iterations=dilation)[1:-1, 1:-1]
    return (mask.astype(np.uint8) - eroded) > 0


def compute_boundary_iou(gt: np.ndarray, pred: np.ndarray, dilation_ratio: float = 0.02) -> float:
    gt_b = _mask_to_boundary(gt.astype(bool), dilation_ratio)
    dt_b = _mask_to_boundary(pred.astype(bool), dilation_ratio)
    union = np.logical_or(gt_b, dt_b).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(gt_b, dt_b).sum() / union)


def compute_pixel_acc(gt: np.ndarray, pred: np.ndarray) -> float:
    a = gt.astype(bool)
    b = pred.astype(bool)
    return float((a == b).mean())


def max_edt_point(binary_region: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Return `(x, y, max_dist)` of maximum interior Euclidean distance transform."""
    m = binary_region.astype(np.uint8)
    if m.sum() == 0:
        return None
    padded = np.pad(m, ((1, 1), (1, 1)), mode="constant", constant_values=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    max_val = float(dist.max())
    if max_val <= 0.0:
        ys, xs = np.nonzero(m)
        return float(xs[0]), float(ys[0]), 0.5
    iy, ix = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return float(ix), float(iy), max_val


def sample_first_click(gt_masks: Dict[int, np.ndarray]) -> Tuple[int, float, float, int]:
    """Select first positive click on the earliest annotated view where GT is non-empty."""
    for v_idx in sorted(gt_masks.keys()):
        pt = max_edt_point(gt_masks[v_idx])
        if pt is not None and gt_masks[v_idx].sum() >= 10:
            return v_idx, pt[0], pt[1], 1
    # Fallback if tiny mask
    for v_idx in sorted(gt_masks.keys()):
        pt = max_edt_point(gt_masks[v_idx])
        if pt is not None:
            return v_idx, pt[0], pt[1], 1
    raise ValueError("All GT masks are empty for this object.")


def sample_corrective_click(
    gt_masks: Dict[int, np.ndarray],
    pred_masks: Dict[int, np.ndarray],
    existing_clicks: Sequence[Tuple[int, float, float, int]],
    candidate_views: Optional[Sequence[int]] = None,
) -> Optional[Tuple[int, float, float, int]]:
    """Standard interactive segmentation corrective click (largest FN or FP interior region)."""
    views = sorted(gt_masks.keys()) if candidate_views is None else list(candidate_views)
    best_score = -1.0
    best_click: Optional[Tuple[int, float, float, int]] = None

    for v_idx in views:
        gt = gt_masks[v_idx].astype(bool)
        pr = pred_masks[v_idx].astype(bool)
        fn = np.logical_and(gt, ~pr)
        fp = np.logical_and(~gt, pr)

        # Suppress immediate 3px neighborhood around existing clicks on this view
        for cv, cx, cy, _ in existing_clicks:
            if cv == v_idx:
                ix, iy = int(round(cx)), int(round(cy))
                y0, y1 = max(0, iy - 2), min(gt.shape[0], iy + 3)
                x0, x1 = max(0, ix - 2), min(gt.shape[1], ix + 3)
                fn[y0:y1, x0:x1] = False
                fp[y0:y1, x0:x1] = False

        fn_pt = max_edt_point(fn)
        if fn_pt is not None and fn_pt[2] > best_score:
            best_score = fn_pt[2]
            best_click = (v_idx, fn_pt[0], fn_pt[1], 1)

        fp_pt = max_edt_point(fp)
        if fp_pt is not None and fp_pt[2] > best_score:
            best_score = fp_pt[2]
            best_click = (v_idx, fp_pt[0], fp_pt[1], 0)

    return best_click


def load_lerf_scene_gt(scene_data_dir: Path) -> Tuple[List[int], Dict[str, Dict[int, np.ndarray]]]:
    """Load LERF-Mask `test_mask/<test_view_idx>/<class>.png`.

    Returns
    -------
    annotated_test_indices : List[int]
        Sorted integer indices into `test_views` (e.g. `[0, 1, 2]` for ramen).
    class_gt_masks : Dict[str, Dict[int, np.ndarray]]
        Mapping `class_name -> {local_slot_idx: binary_mask_bool}`.
    """
    tm_root = scene_data_dir / "test_mask"
    test_view_ids = sorted(int(p.name) for p in tm_root.iterdir() if p.is_dir() and p.name.isdigit())
    slot_map = {tv_id: slot for slot, tv_id in enumerate(test_view_ids)}

    class_gt: Dict[str, Dict[int, np.ndarray]] = {}
    for tv_id in test_view_ids:
        slot = slot_map[tv_id]
        vdir = tm_root / str(tv_id)
        for p in sorted(vdir.iterdir()):
            if p.suffix.lower() != ".png":
                continue
            cls_name = p.stem
            arr = np.array(Image.open(p).convert("L")) > 128
            class_gt.setdefault(cls_name, {})[slot] = arr

    return test_view_ids, class_gt
