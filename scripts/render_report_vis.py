#!/usr/bin/env python3
"""Render side-by-side 3D segmentation comparison figures for advisor report."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import cv2
import gsplat
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.env_setup import setup_runtime_paths
setup_runtime_paths()

from core.evaluator import compute_iou, load_lerf_scene_gt, max_edt_point, sample_corrective_click
from core.geo_memory_sam2 import GeoMemorySAM2Engine
from core.gs_mask_field import fit_and_carve_3dgs_mask_field
from core.scene_cache import SceneCache, build_static_3dgs_cache, get_lerf_split_views
from scripts.run_baselines_protocol3d import _slice_cache, run_2d_frontend


def _overlay(img_u8: np.ndarray, mask: np.ndarray, color=(30, 220, 90), alpha=0.55) -> np.ndarray:
    out = img_u8.copy().astype(np.float32)
    m = mask.astype(bool)
    c = np.array(color, dtype=np.float32)
    out[m] = out[m] * (1.0 - alpha) + c * alpha
    # Draw crisp contour
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    res = np.clip(out, 0, 255).astype(np.uint8)
    cv2.drawContours(res, cnts, -1, color, 2)
    return res


def _add_banner(img_u8: np.ndarray, text: str) -> np.ndarray:
    h, w = img_u8.shape[:2]
    bar = np.full((34, w, 3), 24, dtype=np.uint8)
    pil = Image.fromarray(bar)
    draw = ImageDraw.Draw(pil)
    draw.text((8, 8), text, fill=(245, 245, 245))
    return np.vstack([np.array(pil), img_u8])


def main() -> None:
    data_root = Path("/data/datasets/3dgs_dataset/lerf_mask/data/lerf_mask")
    ckpt_root = Path("/data/datasets/3dgs_dataset/lerf_mask/checkpoint/lerf_mask")
    out_dir = ROOT / "outputs" / "report_vis"
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("figurines", "rubber duck with red hat"),
        ("figurines", "green apple"),
        ("ramen", "chopsticks"),
        ("teatime", "sheep"),
    ]

    engine = GeoMemorySAM2Engine(device="cuda")

    for sc, cls_name in targets:
        scene_data_dir = data_root / sc
        ply_path = ckpt_root / sc / "point_cloud" / "iteration_30000" / "point_cloud.ply"
        train_views, all_test_views = get_lerf_split_views(scene_data_dir)
        annotated_tv_ids, class_gt = load_lerf_scene_gt(scene_data_dir)
        if cls_name not in class_gt:
            print(f"[SKIP] {sc}/{cls_name} not found in {list(class_gt.keys())}")
            continue
        gt_masks = class_gt[cls_name]
        ann_test_views = [all_test_views[i] for i in annotated_tv_ids]
        lift_idx = np.linspace(0, len(train_views) - 1, min(24, len(train_views))).round().astype(int)
        combined_views = ann_test_views + [train_views[i] for i in lift_idx]
        train_slot_ids = list(range(len(ann_test_views), len(combined_views)))
        full_cache = build_static_3dgs_cache(sc, combined_views, ply_path, device="cuda")

        src_slot = next((v for v in sorted(gt_masks.keys()) if gt_masks[v].sum() >= 10), 0)
        unseen_slots = [v for v in sorted(gt_masks.keys()) if v != src_slot]
        eval_slot = unseen_slots[len(unseen_slots) // 2]

        sub_cache = _slice_cache(full_cache, [src_slot] + train_slot_ids, f"{sc}_vis")
        engine.bind_scene(sub_cache)

        pt0 = max_edt_point(gt_masks[src_slot])
        ex_w2cs = full_cache.w2cs[[eval_slot]]
        ex_Ks = full_cache.Ks[[eval_slot]]

        # Run 3 clicks for sam2_seq and geomem_prompt
        preds_3d = {}
        for mode_name, fe_type in [("SAM2-seq (3D)", "sam2_seq"), ("Ours GeoMem (3D)", "geomem_prompt")]:
            clicks = [(0, pt0[0], pt0[1], 1)]
            prev_lowres = {}
            for r in (1, 2, 3):
                probs = run_2d_frontend(engine, engine.real_cache, engine.vision_real, clicks, prev_lowres, r, fe_type)
                if r < 3:
                    src_pred = {0: (probs[0].detach().cpu().numpy() > 0.5)}
                    nxt = sample_corrective_click({0: gt_masks[src_slot]}, src_pred, clicks, candidate_views=[0])
                    if nxt is not None:
                        clicks.append(nxt)
            p_3d = fit_and_carve_3dgs_mask_field(
                cache=engine.real_cache, probs_per_view=probs, clicks=clicks,
                eval_view_ids=[0], num_iters=14, enable_subgaussian_split=False,
                extra_eval_cameras=(ex_w2cs, ex_Ks),
            )
            preds_3d[mode_name] = p_3d["_extra"][0].detach().cpu().numpy() > 0.5

        src_img = full_cache.images_uint8[src_slot].copy()
        cv2.circle(src_img, (int(pt0[0]), int(pt0[1])), 9, (255, 255, 0), -1)
        cv2.circle(src_img, (int(pt0[0]), int(pt0[1])), 10, (0, 0, 0), 2)

        tgt_img = full_cache.images_uint8[eval_slot].copy()
        gt_m = gt_masks[eval_slot]
        seq_m = preds_3d["SAM2-seq (3D)"]
        our_m = preds_3d["Ours GeoMem (3D)"]

        iou_seq = compute_iou(gt_m, seq_m) * 100.0
        iou_our = compute_iou(gt_m, our_m) * 100.0

        # 3D Extracted object on white background
        ext_img = tgt_img.copy()
        ext_img[~our_m] = 250

        panels = [
            _add_banner(src_img, f"Src View + Click ({sc})"),
            _add_banner(_overlay(tgt_img, gt_m, (40, 210, 90)), f"Unseen View GT ({cls_name})"),
            _add_banner(_overlay(tgt_img, seq_m, (235, 70, 70)), f"SAM2-seq 3D ({iou_seq:.1f}% IoU)"),
            _add_banner(_overlay(tgt_img, our_m, (40, 150, 255)), f"Ours GeoMem 3D ({iou_our:.1f}% IoU)"),
            _add_banner(ext_img, "Ours 3DGS Extracted"),
        ]
        strip = np.hstack(panels)
        # Resize to crisp presentation width (~1800px)
        scale = 1800.0 / strip.shape[1]
        strip = cv2.resize(strip, (1800, int(round(strip.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        safe_cls = cls_name.replace(" ", "_")
        out_p = out_dir / f"{sc}_{safe_cls}_p3d.png"
        Image.fromarray(strip).save(out_p)
        print(f"Saved {out_p} | seq={iou_seq:.1f}% vs ours={iou_our:.1f}%")

        del full_cache, sub_cache, p_3d
        engine.real_cache = None
        engine.orbit_cache = None
        engine.vision_real.clear()
        engine.vision_orbit.clear()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
