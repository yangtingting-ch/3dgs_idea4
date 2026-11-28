#!/usr/bin/env python3
"""Pose-Free Sparse-View Benchmark on SPIn-NeRF (10 scenes) over Frozen AnySplat."""
from __future__ import annotations

import argparse
import json
import sys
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
    sample_corrective_click,
    sample_first_click,
)
from core.feedforward_frontend import AnySplatFrontend
from core.geo_memory_sam2 import GeoMemorySAM2Engine
from core.spinnerf_loader import load_spinnerf_sparse_views

MODES = ["sam2_seq", "sam2_pcd", "ours_orbit", "ours_full"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spinnerf-root", type=Path, default=Path("/data/datasets/3dgs_dataset/spinnerf/spinnerf_dataset"))
    parser.add_argument("--num-views", type=int, default=8)
    parser.add_argument("--max-clicks", type=int, default=5)
    parser.add_argument("--modes", nargs="+", default=MODES)
    parser.add_argument("--out-json", type=Path, default=ROOT / "outputs" / "spinnerf_posefree_benchmark.json")
    args = parser.parse_args()

    scenes = sorted([d.name for d in args.spinnerf_root.iterdir() if d.is_dir() and (d / "splits").is_dir()])
    print(f"Discovered {len(scenes)} SPIn-NeRF scenes: {scenes}")

    frontend = AnySplatFrontend(device="cuda")
    engine = GeoMemorySAM2Engine(device="cuda")

    agg: Dict[str, dict] = {
        m: {"noc85": [], "noc90": [], "miou": {1: [], 3: [], 5: []}, "biou": {1: [], 3: [], 5: []}, "xiou": {1: [], 3: [], 5: []}, "lat": []}
        for m in args.modes
    }

    for sc in scenes:
        views, gts, imgs_u8 = load_spinnerf_sparse_views(args.spinnerf_root / sc, num_views=args.num_views, resize_hw=(448, 448))
        engine.model.cpu()
        engine.real_cache = None
        engine.orbit_cache = None
        engine.vision_real.clear()
        engine.vision_orbit.clear()
        torch.cuda.empty_cache()

        cache = frontend.build_posefree_cache(scene_name=f"spinnerf_{sc}", views=views, images_uint8=imgs_u8)
        engine.model.to(engine.device)
        engine.bind_scene(cache)
        print(f"  [{sc} | {args.num_views} views] geo_conf={engine.geo_confidence:.3f}")

        vis_views = [v for v in sorted(gts.keys()) if gts[v].sum() > 0]
        for mode in args.modes:
            round_preds, clicks_used, lats = engine.run_interactive_session(
                gt_masks=gts, max_clicks=args.max_clicks, mode=mode,
                sample_first_fn=sample_first_click, sample_next_fn=sample_corrective_click,
            )
            agg[mode]["lat"].extend(lats)
            noc85, noc90 = args.max_clicks, args.max_clicks
            f85, f90 = False, False
            for r in range(1, args.max_clicks + 1):
                pm = round_preds[r]
                mean_iou = float(np.mean([compute_iou(gts[v], pm[v]) for v in vis_views]))
                mean_biou = float(np.mean([compute_boundary_iou(gts[v], pm[v]) for v in vis_views]))
                if not f85 and mean_iou >= 0.85:
                    noc85, f85 = r, True
                if not f90 and mean_iou >= 0.90:
                    noc90, f90 = r, True
                if r in (1, 3, 5):
                    agg[mode]["miou"][r].append(mean_iou)
                    agg[mode]["biou"][r].append(mean_biou)
                    clicked = {c[0] for c in clicks_used[:r]}
                    unclicked = [compute_iou(gts[v], pm[v]) for v in vis_views if v not in clicked]
                    agg[mode]["xiou"][r].append(float(np.mean(unclicked)) if unclicked else mean_iou)
            agg[mode]["noc85"].append(noc85)
            agg[mode]["noc90"].append(noc90)

    out = {}
    print(f"\n--- SPIn-NeRF Pose-Free Summary ({args.num_views} views, {len(scenes)} scenes) ---")
    for mode in args.modes:
        d = agg[mode]
        res = {
            "NoC@85": round(float(np.mean(d["noc85"])), 2),
            "NoC@90": round(float(np.mean(d["noc90"])), 2),
            "mIoU@1": round(float(np.mean(d["miou"][1])) * 100.0, 2),
            "mIoU@3": round(float(np.mean(d["miou"][3])) * 100.0, 2),
            "mIoU@5": round(float(np.mean(d["miou"][5])) * 100.0, 2),
            "BIoU@1": round(float(np.mean(d["biou"][1])) * 100.0, 2),
            "BIoU@3": round(float(np.mean(d["biou"][3])) * 100.0, 2),
            "xIoU@1": round(float(np.mean(d["xiou"][1])) * 100.0, 2),
            "xIoU@5": round(float(np.mean(d["xiou"][5])) * 100.0, 2),
            "latency_ms": round(float(np.mean(d["lat"])), 1),
        }
        out[mode] = res
        print(
            f"  {mode:<12s} | NoC@85={res['NoC@85']:4.2f} @90={res['NoC@90']:4.2f} "
            f"| mIoU@1={res['mIoU@1']:5.2f} @3={res['mIoU@3']:5.2f} @5={res['mIoU@5']:5.2f} "
            f"| BIoU@1={res['BIoU@1']:5.2f} @3={res['BIoU@3']:5.2f} | xIoU@1={res['xIoU@1']:5.2f} | {res['latency_ms']:5.1f} ms"
        )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved results to {args.out_json}")


if __name__ == "__main__":
    main()
