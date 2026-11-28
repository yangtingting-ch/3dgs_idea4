#!/usr/bin/env python3
"""Pose-Free Sparse-View Benchmark on ScanNet (2, 4, 8, 16 views) over Frozen AnySplat.

Evaluates:
- `sam2_seq`  : Naive SAM2 video propagation
- `sam2_pcd`  : SAM2 + 3D Pseudo Click Diffusion (using AnySplat predicted depth/pose)
- `ours_orbit`: + 3D Depth-Silhouette Granularity + 3DGS Virtual Orbit Bridge
- `ours_full` : + Analytical Warm-Started Volumetric `gsplat` Field & Sub-Gaussian Splitting

Metrics (matching InterSplat Table 1 & Table 2):
- `NoC@85`, `NoC@90` (capped at `max_clicks=10`)
- `mIoU@1`, `mIoU@5`, `mIoU@10`
- `xIoU@1`, `xIoU@5`, `xIoU@10` (strictly unclicked views)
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
    compute_iou,
    sample_corrective_click,
    sample_first_click,
)
from core.feedforward_frontend import AnySplatFrontend
from core.geo_memory_sam2 import GeoMemorySAM2Engine
from core.scannet_loader import load_scannet_sparse_views


MODES = ["sam2_seq", "sam2_pcd", "geomem_mst", "geomem_warp", "geomem_prompt", "geomem_3dgs"]


def evaluate_view_count(
    frontend: AnySplatFrontend,
    engine: GeoMemorySAM2Engine,
    scene_dirs: List[Path],
    num_views: int,
    max_clicks: int = 10,
    max_instances_per_scene: int = 6,
    modes: List[str] = MODES,
) -> Dict[str, dict]:
    agg: Dict[str, dict] = {
        m: {
            "noc85": [],
            "noc90": [],
            "miou": {1: [], 5: [], 10: []},
            "xiou": {1: [], 5: [], 10: []},
            "lat_ms": [],
        }
        for m in modes
    }

    for sdir in scene_dirs:
        views, inst_gt, imgs_u8 = load_scannet_sparse_views(
            sdir, num_views=num_views, resize_hw=(448, 448)
        )
        if len(inst_gt) == 0:
            continue

        # Sort instances by average pixel area (pick prominent diverse instances)
        ranked_iids = sorted(
            inst_gt.keys(),
            key=lambda iid: sum(int(m.sum()) for m in inst_gt[iid].values()),
            reverse=True,
        )[:max_instances_per_scene]

        t0 = time.perf_counter()
        engine.model.cpu()
        engine.real_cache = None
        engine.orbit_cache = None
        engine.vision_real.clear()
        engine.vision_orbit.clear()
        torch.cuda.empty_cache()

        cache = frontend.build_posefree_cache(
            scene_name=f"{sdir.name}_v{num_views}",
            views=views,
            images_uint8=imgs_u8,
        )
        engine.model.to(engine.device)
        engine.bind_scene(cache)
        torch.cuda.synchronize()
        ff_sec = time.perf_counter() - t0
        print(f"  [{sdir.name} | {num_views} views] Instances={len(ranked_iids)} | AnySplat+SAM2 cache={ff_sec:.2f}s")

        for iid in ranked_iids:
            gts = inst_gt[iid]
            for mode in modes:
                round_preds, clicks_used, lats = engine.run_interactive_session(
                    gt_masks=gts,
                    max_clicks=max_clicks,
                    mode=mode,
                    sample_first_fn=sample_first_click,
                    sample_next_fn=sample_corrective_click,
                )
                agg[mode]["lat_ms"].extend(lats)

                noc85 = max_clicks
                noc90 = max_clicks
                found85, found90 = False, False
                vis_views = [v for v in sorted(gts.keys()) if gts[v].sum() > 0]
                if len(vis_views) == 0:
                    vis_views = sorted(gts.keys())
                for r in range(1, max_clicks + 1):
                    pm = round_preds[r]
                    mean_r = float(np.mean([compute_iou(gts[v], pm[v]) for v in vis_views]))
                    if not found85 and mean_r >= 0.85:
                        noc85 = r
                        found85 = True
                    if not found90 and mean_r >= 0.90:
                        noc90 = r
                        found90 = True

                    if r in (1, 5, 10):
                        agg[mode]["miou"][r].append(mean_r)
                        clicked_so_far = {c[0] for c in clicks_used[:r]}
                        unclicked = [
                            compute_iou(gts[v], pm[v])
                            for v in vis_views
                            if v not in clicked_so_far
                        ]
                        agg[mode]["xiou"][r].append(float(np.mean(unclicked)) if unclicked else mean_r)

                agg[mode]["noc85"].append(noc85)
                agg[mode]["noc90"].append(noc90)

    out: Dict[str, dict] = {}
    print(f"\n--- ScanNet Pose-Free Summary ({num_views} views) ---")
    for mode in modes:
        d = agg[mode]
        res = {
            "NoC@85": round(float(np.mean(d["noc85"])), 2),
            "NoC@90": round(float(np.mean(d["noc90"])), 2),
            "mIoU@1": round(float(np.mean(d["miou"][1])) * 100.0, 2),
            "mIoU@5": round(float(np.mean(d["miou"][5])) * 100.0, 2),
            "mIoU@10": round(float(np.mean(d["miou"][10])) * 100.0, 2),
            "xIoU@1": round(float(np.mean(d["xiou"][1])) * 100.0, 2),
            "xIoU@5": round(float(np.mean(d["xiou"][5])) * 100.0, 2),
            "xIoU@10": round(float(np.mean(d["xiou"][10])) * 100.0, 2),
            "latency_ms": round(float(np.mean(d["lat_ms"])), 1),
        }
        out[mode] = res
        print(
            f"  {mode:<12s} | NoC@85={res['NoC@85']:4.2f} @90={res['NoC@90']:4.2f} "
            f"| mIoU@1={res['mIoU@1']:5.2f} @5={res['mIoU@5']:5.2f} @10={res['mIoU@10']:5.2f} "
            f"| xIoU@1={res['xIoU@1']:5.2f} @5={res['xIoU@5']:5.2f} @10={res['xIoU@10']:5.2f} "
            f"| {res['latency_ms']:5.1f} ms"
        )
    return out


def discover_scannet_scenes(scannet_root: Path) -> List[str]:
    scenes = []
    for d in sorted(scannet_root.iterdir()):
        if not d.is_dir():
            continue
        zip_p = d / f"{d.name}_2d-instance-filt.zip"
        if zip_p.is_file() and (d / "color").is_dir() and (d / "pose").is_dir():
            scenes.append(d.name)
    return scenes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scannet-root", type=Path, default=Path("/data/datasets/3dgs_dataset/scannet/scans"))
    parser.add_argument("--scenes", nargs="+", default=None)
    parser.add_argument("--view-counts", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--max-clicks", type=int, default=10)
    parser.add_argument("--max-instances", type=int, default=4)
    parser.add_argument("--modes", nargs="+", default=MODES)
    parser.add_argument("--out-json", type=Path, default=ROOT / "outputs" / "scannet_geomem_4_8_16.json")
    args = parser.parse_args()

    scene_names = args.scenes if args.scenes else discover_scannet_scenes(args.scannet_root)
    print(f"Discovered {len(scene_names)} ScanNet scenes: {scene_names}")

    frontend = AnySplatFrontend(device="cuda")
    engine = GeoMemorySAM2Engine(device="cuda")
    scene_dirs = [args.scannet_root / s for s in scene_names]

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    all_results: Dict[str, dict] = {}
    for nv in args.view_counts:
        free_gb = torch.cuda.mem_get_info(0)[0] / 1e9
        if nv >= 16 and free_gb < 11.5:
            print(f"\n[SKIP {nv}_views] Free VRAM {free_gb:.2f} GB < 11.5 GB needed for 16-view AnySplat voxelization.")
            continue
        print("=" * 100)
        print(f"RUNNING POSE-FREE ANYSPLAT + GEOMEM-3DGS BENCHMARK: {nv} VIEWS ({len(scene_dirs)} SCENES)")
        all_results[f"{nv}_views"] = evaluate_view_count(
            frontend=frontend,
            engine=engine,
            scene_dirs=scene_dirs,
            num_views=nv,
            max_clicks=args.max_clicks,
            max_instances_per_scene=args.max_instances,
            modes=args.modes,
        )
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved checkpoint results to {args.out_json}")


if __name__ == "__main__":
    main()
