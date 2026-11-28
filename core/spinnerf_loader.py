"""SPIn-NeRF Dataset Loader for Sparse-View Pose-Free Interactive 3D Segmentation."""
from __future__ import annotations

import gzip
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from .scene_cache import CameraView


def load_spinnerf_sparse_views(
    scene_dir: Path,
    num_views: int = 8,
    resize_hw: Optional[Tuple[int, int]] = (448, 448),
) -> Tuple[List[CameraView], Dict[int, np.ndarray], List[np.ndarray]]:
    """Sample `num_views` across `train.txt` + `valid.txt` of a SPIn-NeRF scene."""
    scene_name = scene_dir.name
    sc_root = scene_dir / "scenes" / "scene_0"
    all_lines = []
    for sp in ("train.txt", "valid.txt"):
        sp_path = scene_dir / "splits" / sp
        if sp_path.is_file():
            all_lines.extend([ln.strip() for ln in sp_path.read_text().splitlines() if ln.strip()])

    # Deduplicate while keeping order, then sort by frame_id
    frame_ids = sorted({ln.split(",")[1] for ln in all_lines})
    if len(frame_ids) < num_views:
        raise ValueError(f"SPIn-NeRF {scene_name} has only {len(frame_ids)} frames (< {num_views}).")

    indices = np.linspace(0, len(frame_ids) - 1, num_views).round().astype(int)
    chosen_ids = [frame_ids[i] for i in indices]

    views: List[CameraView] = []
    gt_masks: Dict[int, np.ndarray] = {}
    images_uint8: List[np.ndarray] = []

    for v_idx, fid in enumerate(chosen_ids):
        rgb_path = sc_root / "rgb" / f"{fid}.png"
        inst_path = sc_root / "instances" / f"{fid}.ptz"
        cam_path = sc_root / "camera" / f"{fid}.ptz"

        rgb = np.array(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
        raw_h, raw_w = rgb.shape[:2]

        with gzip.open(inst_path, "rb") as f:
            inst_t = torch.load(f, map_location="cpu", weights_only=False)
        mask = (inst_t.numpy() > 0)

        with gzip.open(cam_path, "rb") as f:
            cam = torch.load(f, map_location="cpu", weights_only=False)
        fx, fy, cx, cy = [float(x) for x in cam["intrinsics"].tolist()]
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = cam["rotation"].numpy().astype(np.float32)
        w2c[:3, 3] = cam["translation"].numpy().astype(np.float32)

        if resize_hw is not None:
            th, tw = resize_hw
            rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
            K[0, :] *= tw / float(raw_w)
            K[1, :] *= th / float(raw_h)
            W, H = tw, th
        else:
            W, H = raw_w, raw_h

        views.append(CameraView(
            view_id=v_idx,
            name=f"{scene_name}_{fid}",
            image_path=rgb_path,
            width=W,
            height=H,
            K=K,
            w2c=w2c,
        ))
        gt_masks[v_idx] = mask
        images_uint8.append(rgb)

    return views, gt_masks, images_uint8
