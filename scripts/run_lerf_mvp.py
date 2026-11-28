#!/usr/bin/env python3
"""Protocol-2D Benchmark & Direction-A Ablation on LERF-Mask (`figurines`, `ramen`, `teatime`).

Note: In Protocol-2D, SAM2 runs directly on the evaluated test views (fair comparison with
2D-view / video-based interactive methods). For strict unseen novel-view 3DGS evaluation
(Protocol-3D), use `run_lerf_novel_view.py`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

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
from core.scene_cache import build_static_3dgs_cache, get_lerf_split_views


MODES = ["sam2_seq", "sam2_pcd", "geomem_mst", "geomem_warp", "geomem_prompt", "geomem_3dgs"]


def evaluate_scene_ablation(
    engine: GeoMemorySAM2Engine,
    scene_name: str,
    data_root: Path,
    ckpt_root: Path,
    max_clicks: int = 3,
    modes: List[str] = MODES,
) -> Dict[str, dict]:
    scene_data_dir = data_root / scene_name
    ply_path = ckpt_root / scene_name / "point_cloud" / "iteration_30000" / "point_cloud.ply"

    _, all_test_views = get_lerf_split_views(scene_data_dir)
    annotated_tv_ids, class_gt = load_lerf_scene_gt(scene_data_dir)
    selected_views = [all_test_views[i] for i in annotated_tv_ids]

    t_cache0 = time.perf_counter()
    cache = build_static_3dgs_cache(
        scene_name=scene_name,
        views=selected_views,
        ply_path=ply_path,
        device=str(engine.device),
    )
    engine.bind_scene(cache)
    torch.cuda.synchronize()
    cache_sec = time.perf_counter() - t_cache0
    print(f"[{scene_name}] Views={len(selected_views)} | Classes={len(class_gt)} | One-off cache={cache_sec:.2f}s")

    scene_results: Dict[str, dict] = {}
    for mode in modes:
        per_round_ious: Dict[int, List[float]] = {r: [] for r in range(1, max_clicks + 1)}
        per_round_bious: Dict[int, List[float]] = {r: [] for r in range(1, max_clicks + 1)}
        per_round_xious: Dict[int, List[float]] = {r: [] for r in range(1, max_clicks + 1)}
        all_latencies: List[float] = []

        for cls_name, gt_masks in sorted(class_gt.items()):
            round_preds, clicks_used, lats = engine.run_interactive_session(
                gt_masks=gt_masks,
                max_clicks=max_clicks,
                mode=mode,
                sample_first_fn=sample_first_click,
                sample_next_fn=sample_corrective_click,
            )
            all_latencies.extend(lats)

            for r in range(1, max_clicks + 1):
                pred_masks = round_preds[r]
                cls_ious = [compute_iou(gt_masks[v_i], pred_masks[v_i]) for v_i in sorted(gt_masks.keys())]
                cls_bious = [compute_boundary_iou(gt_masks[v_i], pred_masks[v_i]) for v_i in sorted(gt_masks.keys())]
                per_round_ious[r].append(float(np.mean(cls_ious)))
                per_round_bious[r].append(float(np.mean(cls_bious)))

                clicked_so_far = {c[0] for c in clicks_used[:r]}
                unclicked_ious = [
                    compute_iou(gt_masks[v_i], pred_masks[v_i])
                    for v_i in sorted(gt_masks.keys())
                    if v_i not in clicked_so_far
                ]
                if len(unclicked_ious) > 0:
                    per_round_xious[r].append(float(np.mean(unclicked_ious)))

        summary = {
            "cache_time_s": round(cache_sec, 3),
            "latency_ms_per_click": round(float(np.mean(all_latencies)), 2),
        }
        for r in range(1, max_clicks + 1):
            summary[f"mIoU@{r}"] = round(float(np.mean(per_round_ious[r])) * 100.0, 2)
            summary[f"BIoU@{r}"] = round(float(np.mean(per_round_bious[r])) * 100.0, 2)
            summary[f"xIoU@{r}"] = (
                round(float(np.mean(per_round_xious[r])) * 100.0, 2)
                if len(per_round_xious[r]) > 0 else summary[f"mIoU@{r}"]
            )
        scene_results[mode] = summary
        print(
            f"  {mode:<16s} | mIoU@1={summary['mIoU@1']:5.2f}  @2={summary['mIoU@2']:5.2f}  @3={summary['mIoU@3']:5.2f} "
            f"| BIoU@1={summary['BIoU@1']:5.2f}  @3={summary['BIoU@3']:5.2f} "
            f"| xIoU@1={summary['xIoU@1']:5.2f} | {summary['latency_ms_per_click']:6.1f} ms/click"
        )

    return scene_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/data/datasets/3dgs_dataset/lerf_mask/data/lerf_mask"))
    parser.add_argument("--ckpt-root", type=Path, default=Path("/data/datasets/3dgs_dataset/lerf_mask/checkpoint/lerf_mask"))
    parser.add_argument("--sam2-ckpt", type=str, default="/data/ytt/idea4/checkpoints/sam2_hiera_large.pt")
    parser.add_argument("--scenes", nargs="+", default=["figurines", "ramen", "teatime"])
    parser.add_argument("--modes", nargs="+", default=MODES)
    parser.add_argument("--max-clicks", type=int, default=3)
    parser.add_argument("--out-json", type=Path, default=ROOT / "outputs" / "lerf_protocol2d_geomem.json")
    args = parser.parse_args()

    engine = GeoMemorySAM2Engine(ckpt_path=args.sam2_ckpt, device="cuda")

    all_res: Dict[str, Dict[str, dict]] = {}
    for sc in args.scenes:
        print("=" * 96)
        all_res[sc] = evaluate_scene_ablation(
            engine=engine,
            scene_name=sc,
            data_root=args.data_root,
            ckpt_root=args.ckpt_root,
            max_clicks=args.max_clicks,
            modes=args.modes,
        )

    print("\n" + "=" * 96)
    print("PROTOCOL-2D OVERALL LERF-MASK AVERAGE:", ", ".join(args.scenes))
    print("-" * 96)
    overall: Dict[str, dict] = {}
    for mode in args.modes:
        avg = {}
        for k in ["mIoU@1", "mIoU@2", "mIoU@3", "BIoU@1", "BIoU@2", "BIoU@3", "xIoU@1", "latency_ms_per_click"]:
            avg[k] = round(float(np.mean([all_res[sc][mode][k] for sc in args.scenes])), 2)
        overall[mode] = avg
        print(
            f"  {mode:<16s} | mIoU@1={avg['mIoU@1']:5.2f}  @2={avg['mIoU@2']:5.2f}  @3={avg['mIoU@3']:5.2f} "
            f"| BIoU@1={avg['BIoU@1']:5.2f}  @3={avg['BIoU@3']:5.2f} "
            f"| xIoU@1={avg['xIoU@1']:5.2f} | {avg['latency_ms_per_click']:6.1f} ms/click"
        )
    print("=" * 96)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"protocol": "Protocol-2D", "per_scene": all_res, "overall": overall}, f, indent=2)
    print(f"Saved results to {args.out_json}")


if __name__ == "__main__":
    main()
