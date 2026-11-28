"""ScanNet Dataset Loader & Instance Mask Extractor for 2/4/8/16-View Interactive 3D Benchmark."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from .scene_cache import CameraView


def _load_pose_txt(path: Path) -> Optional[np.ndarray]:
    mat = np.loadtxt(path, dtype=np.float32)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        return None
    return mat


def load_scannet_sparse_views(
    scene_dir: Path,
    num_views: int = 8,
    resize_hw: Optional[Tuple[int, int]] = (448, 448),
) -> Tuple[List[CameraView], Dict[int, Dict[int, np.ndarray]], List[np.ndarray]]:
    """Sample `num_views` uniformly from a ScanNet scene and extract 2D instance GT masks.

    Returns
    -------
    views : List[CameraView]
        Sampled views with GT `K` and `w2c` (note: pose-free frontends ignore `K/w2c`!).
    instance_gt : Dict[int, Dict[int, np.ndarray]]
        `instance_id -> {local_view_idx: bool_mask}` for instances visible in >= 2 views.
    images_uint8 : List[np.ndarray]
        RGB images `[H, W, 3]` resized to `resize_hw` (matching InterSplat 448x448 if set).
    """
    scene_name = scene_dir.name
    color_dir = scene_dir / "color"
    pose_dir = scene_dir / "pose"
    intr_path = scene_dir / "intrinsic" / "intrinsic_color.txt"
    zip_path = scene_dir / f"{scene_name}_2d-instance-filt.zip"

    K_full = np.loadtxt(intr_path, dtype=np.float32)[:3, :3]

    # Sort frames numerically (0.jpg, 10.jpg, 20.jpg, ...)
    color_files = sorted(color_dir.glob("*.jpg"), key=lambda p: int(p.stem))
    valid_entries = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        zip_names = set(zf.namelist())
        for cf in color_files:
            fid = cf.stem
            pf = pose_dir / f"{fid}.txt"
            z_entry = f"instance-filt/{fid}.png"
            if not pf.is_file() or z_entry not in zip_names:
                continue
            c2w = _load_pose_txt(pf)
            if c2w is None:
                continue
            valid_entries.append((fid, cf, c2w, z_entry))

    if len(valid_entries) < num_views:
        raise ValueError(f"{scene_name} only has {len(valid_entries)} valid frames (< {num_views}).")

    # Uniformly sample `num_views` frames across the sequence (or dense sub-window)
    # Using a stride that spans a coherent multi-view overlap window (~40-60% of sequence)
    max_span = min(len(valid_entries), max(num_views * 6, 48))
    indices = np.linspace(0, max_span - 1, num_views).round().astype(int)
    chosen = [valid_entries[i] for i in indices]

    views: List[CameraView] = []
    images_uint8: List[np.ndarray] = []
    inst_maps: List[np.ndarray] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for v_idx, (fid, cf, c2w, z_entry) in enumerate(chosen):
            rgb = np.array(Image.open(cf).convert("RGB"), dtype=np.uint8)
            raw_h, raw_w = rgb.shape[:2]

            inst_bytes = zf.read(z_entry)
            inst_img = np.array(Image.open(io.BytesIO(inst_bytes)))

            # Align instance mask resolution to color image if different
            if inst_img.shape[:2] != (raw_h, raw_w):
                inst_img = cv2.resize(inst_img, (raw_w, raw_h), interpolation=cv2.INTER_NEAREST)

            if resize_hw is not None:
                th, tw = resize_hw
                rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
                inst_img = cv2.resize(inst_img, (tw, th), interpolation=cv2.INTER_NEAREST)
                sx, sy = tw / float(raw_w), th / float(raw_h)
                K = K_full.copy()
                K[0, :] *= sx
                K[1, :] *= sy
                W, H = tw, th
            else:
                K = K_full.copy()
                W, H = raw_w, raw_h

            w2c = np.linalg.inv(c2w).astype(np.float32)
            views.append(CameraView(
                view_id=v_idx,
                name=f"{scene_name}_{fid}",
                image_path=cf,
                width=W,
                height=H,
                K=K.astype(np.float32),
                w2c=w2c,
            ))
            images_uint8.append(rgb)
            inst_maps.append(inst_img)

    # Collect instance IDs present in >= 2 views with >= 200 pixels
    all_ids = set()
    for im in inst_maps:
        vals, counts = np.unique(im, return_counts=True)
        for val, cnt in zip(vals, counts):
            if int(val) > 0 and int(cnt) >= 200:
                all_ids.add(int(val))

    instance_gt: Dict[int, Dict[int, np.ndarray]] = {}
    for iid in sorted(all_ids):
        masks_v = {}
        vis_count = 0
        for v_idx, im in enumerate(inst_maps):
            m = (im == iid)
            masks_v[v_idx] = m
            if int(m.sum()) >= 100:
                vis_count += 1
        if vis_count >= 2:
            instance_gt[iid] = masks_v

    return views, instance_gt, images_uint8
