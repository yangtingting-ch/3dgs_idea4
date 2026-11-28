#!/usr/bin/env python3
"""Generate publication-grade visualizations for Cross-Boundary Sub-Gaussian Splitting.

Produces side-by-side panels (saved under `/data/ytt/idea4/outputs/vis/`):
1. Input RGB + Click(s)
2. Ground-Truth Mask
3. Standard Single-Gaussian Field (no splitting) + Boundary IoU
4. Ours w/ Sub-Gaussian Splitting + Boundary IoU + Split Gaussian Overlay (cyan/magenta)
5. Zoomed-in Boundary Crop Comparison (highlighting razor-sharp sub-Gaussian edges)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.env_setup import setup_runtime_paths
setup_runtime_paths()

from core.evaluator import (
    compute_boundary_iou,
    compute_iou,
    load_lerf_scene_gt,
    sample_corrective_click,
    sample_first_click,
)
from core.geo_memory_sam2 import GeoMemorySAM2Engine
from core.gs_mask_field import fit_and_carve_3dgs_mask_field
from core.scene_cache import build_static_3dgs_cache, get_lerf_split_views


def _overlay_mask(rgb_u8: np.ndarray, mask: np.ndarray, color=(30, 220, 120), alpha: float = 0.48) -> np.ndarray:
    out = rgb_u8.astype(np.float32).copy()
    m = mask.astype(bool)
    c = np.array(color, dtype=np.float32)
    out[m] = out[m] * (1.0 - alpha) + c * alpha
    # Crisp contour
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out_u8 = out.clip(0, 255).astype(np.uint8)
    cv2.drawContours(out_u8, contours, -1, color, 2)
    return out_u8


def _overlay_split_points(
    img_u8: np.ndarray,
    split_means: torch.Tensor,
    K: torch.Tensor,
    w2c: torch.Tensor,
) -> np.ndarray:
    out = img_u8.copy()
    if split_means.numel() == 0:
        return out
    H, W = out.shape[:2]
    ones = torch.ones((split_means.shape[0], 1), device=split_means.device, dtype=torch.float32)
    pts_h = torch.cat([split_means, ones], dim=-1)
    cam = (pts_h @ w2c.T)[:, :3]
    z = cam[:, 2]
    valid = z > 1e-3
    proj = cam @ K.T
    u = (proj[:, 0] / z.clamp(min=1e-4))[valid].cpu().numpy()
    v = (proj[:, 1] / z.clamp(min=1e-4))[valid].cpu().numpy()
    in_b = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v = u[in_b].astype(np.int32), v[in_b].astype(np.int32)
    # Subsample up to 4000 points for clean visualization
    if len(u) > 4000:
        step = max(1, len(u) // 4000)
        u, v = u[::step], v[::step]
    for px, py in zip(u, v):
        cv2.circle(out, (int(px), int(py)), 1, (255, 60, 220), -1)
    return out


def _crop_bbox(gt: np.ndarray, pad: int = 40) -> Tuple[int, int, int, int]:
    ys, xs = np.nonzero(gt)
    if len(ys) == 0:
        return 0, 0, gt.shape[1], gt.shape[0]
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(gt.shape[0], int(ys.max()) + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(gt.shape[1], int(xs.max()) + pad)
    return x0, y0, x1, y1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/data/datasets/3dgs_dataset/lerf_mask/data/lerf_mask"))
    parser.add_argument("--ckpt-root", type=Path, default=Path("/data/datasets/3dgs_dataset/lerf_mask/checkpoint/lerf_mask"))
    parser.add_argument("--sam2-ckpt", type=str, default="/data/ytt/idea4/checkpoints/sam2_hiera_large.pt")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "vis")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    engine = GeoMemorySAM2Engine(ckpt_path=args.sam2_ckpt, device="cuda")

    targets = [
        ("figurines", "green apple"),
        ("figurines", "rubber duck with red hat"),
        ("ramen", "chopsticks"),
        ("ramen", "yellow bowl"),
        ("teatime", "sheep"),
    ]

    for sc, cls_name in targets:
        d_dir = args.data_root / sc
        p_path = args.ckpt_root / sc / "point_cloud" / "iteration_30000" / "point_cloud.ply"
        _, test_v = get_lerf_split_views(d_dir)
        tv_ids, class_gt = load_lerf_scene_gt(d_dir)
        cache = build_static_3dgs_cache(sc, [test_v[i] for i in tv_ids], p_path, device="cuda")
        engine.bind_scene(cache)

        gts = class_gt[cls_name]
        round_preds_orb, clicks, _ = engine.run_interactive_session(
            gt_masks=gts,
            max_clicks=3,
            mode="ours_orbit",
            sample_first_fn=sample_first_click,
            sample_next_fn=sample_corrective_click,
        )

        # Convert orbit predictions to tensor probs for 3DGS field comparison (w/o vs w/ sub-Gaussian split)
        view_ids = sorted(gts.keys())
        probs_in = {
            v: torch.from_numpy(round_preds_orb[3][v].astype(np.float32)).to(engine.device)
            for v in view_ids
        }
        no_split_probs = fit_and_carve_3dgs_mask_field(
            cache, probs_in, clicks, view_ids, num_iters=10, enable_subgaussian_split=False
        )
        split_probs, stats = fit_and_carve_3dgs_mask_field(
            cache, probs_in, clicks, view_ids, num_iters=10, enable_subgaussian_split=True, split_iters=5, return_split_stats=True
        )

        # Pick an unclicked view if available for strongest cross-view showcase
        clicked_set = {c[0] for c in clicks}
        vis_v = next((v for v in view_ids if v not in clicked_set), view_ids[-1])
        rgb = cache.images_uint8[vis_v]
        gt_m = gts[vis_v]
        pred_no_split = (no_split_probs[vis_v].detach().cpu().numpy() > 0.5)
        pred_split = (split_probs[vis_v].detach().cpu().numpy() > 0.5)

        iou_ns = compute_iou(gt_m, pred_no_split) * 100.0
        biou_ns = compute_boundary_iou(gt_m, pred_no_split) * 100.0
        iou_sp = compute_iou(gt_m, pred_split) * 100.0
        biou_sp = compute_boundary_iou(gt_m, pred_split) * 100.0

        p_rgb = rgb.copy()
        for cv_i, cx, cy, clbl in clicks:
            if cv_i == vis_v:
                col = (0, 255, 0) if clbl == 1 else (255, 40, 40)
                cv2.circle(p_rgb, (int(cx), int(cy)), 8, col, -1)
                cv2.circle(p_rgb, (int(cx), int(cy)), 9, (255, 255, 255), 2)

        p_gt = _overlay_mask(rgb, gt_m, color=(40, 200, 255))
        p_ns = _overlay_mask(rgb, pred_no_split, color=(255, 165, 40))
        p_sp = _overlay_mask(rgb, pred_split, color=(40, 230, 120))
        p_pts = _overlay_split_points(p_sp, stats["split_means"], cache.Ks[vis_v], cache.w2cs[vis_v])

        x0, y0, x1, y1 = _crop_bbox(gt_m, pad=36)
        H, W = rgb.shape[:2]
        zoom_ns = cv2.resize(p_ns[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_NEAREST)
        zoom_sp = cv2.resize(p_pts[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_NEAREST)

        def label_tile(img, text):
            out = img.copy()
            cv2.rectangle(out, (0, 0), (W, 38), (15, 15, 15), -1)
            cv2.putText(out, text, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2, cv2.LINE_AA)
            return out

        row1 = np.concatenate([
            label_tile(p_rgb, f"{sc} / {cls_name} (view {vis_v})"),
            label_tile(p_gt, "Ground Truth Mask"),
            label_tile(p_ns, f"No Split | IoU={iou_ns:.1f} BIoU={biou_ns:.1f}"),
        ], axis=1)
        row2 = np.concatenate([
            label_tile(p_pts, f"Sub-GS Split ({stats['split_gaussians']} split) | IoU={iou_sp:.1f} BIoU={biou_sp:.1f}"),
            label_tile(zoom_ns, "Zoom: Single-Gaussian Boundary"),
            label_tile(zoom_sp, "Zoom: Carved Sub-Gaussians (magenta)"),
        ], axis=1)
        panel = np.concatenate([row1, row2], axis=0)

        safe_name = f"{sc}_{cls_name.replace(' ', '_')}_v{vis_v}.png"
        out_path = args.out_dir / safe_name
        cv2.imwrite(str(out_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        print(f"Saved {out_path} | active={stats['active_gaussians']} split={stats['split_gaussians']} | BIoU {biou_ns:.2f} -> {biou_sp:.2f}")


if __name__ == "__main__":
    main()
