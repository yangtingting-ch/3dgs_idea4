# GeoMem-3DGS (`/data/ytt/idea4`)

**Training-Free 3D-Grounded Interactive Segmentation for Static & Sparse-View 3D Gaussian Splatting**

## Core Modules (`/data/ytt/idea4/core`)
- `env_setup.py`: Automatic runtime path setup for `/data/ytt/sam2` and sibling environments (`idea2` Python 3.10 + `gsplat 1.5.2` + `PyTorch 2.5`).
- `scene_cache.py`: Unified COLMAP + binary 3DGS `.ply` loader and `gsplat` expected-depth/alpha/RGB caching.
- `covisibility.py`: 3D back-projection covisibility graph, Prim MST view routing, and 3D occlusion-checked pseudo-click diffusion (PCD).
- `virtual_orbit.py`: Click-free 3DGS Virtual Orbit Bridge synthesis around the 3D scene pivot (bridges wide 90°–180° baselines and self-occlusions without needing training views).
- `gs_mask_field.py`: Analytical 3D warm-started volumetric `gsplat` foreground field optimization + uncertainty-guided cross-boundary sub-Gaussian splitting.
- `geo_memory_sam2.py`: Unified `GeoMemorySAM2Engine` combining stateful multi-round refinement, 3D depth-silhouette granularity disambiguation, Virtual Orbit Bridge, and volumetric `gsplat` mask field carving.
- `evaluator.py`: Standard LERF-Mask / Click-Gaussian / InterSplat evaluation protocol (`mIoU`, `Boundary IoU`, `xIoU`, latency, and EDT interactive click simulator).

## Quick Start
```bash
CUDA_VISIBLE_DEVICES=2 /data/ytt/miniconda3/envs/idea2/bin/python /data/ytt/idea4/scripts/run_lerf_mvp.py
```
