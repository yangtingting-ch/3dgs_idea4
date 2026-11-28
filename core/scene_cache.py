"""Unified 3DGS Scene & Geometry Cache using gsplat (pure PyTorch, zero custom CUDA)."""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
import gsplat


@dataclass
class CameraView:
    view_id: int
    name: str
    image_path: Path
    width: int
    height: int
    K: np.ndarray       # [3, 3] float32
    w2c: np.ndarray     # [4, 4] float32


@dataclass
class SceneCache:
    scene_name: str
    views: List[CameraView]
    images_uint8: List[np.ndarray]   # list of [H, W, 3] uint8 (GT or rendered RGB)
    renders_rgb: torch.Tensor        # [N, H, W, 3] float32 in [0, 1] on device
    depths: torch.Tensor             # [N, H, W] float32 expected surface depth on device
    alphas: torch.Tensor             # [N, H, W] float32 accumulated opacity on device
    Ks: torch.Tensor                 # [N, 3, 3] float32 on device
    w2cs: torch.Tensor               # [N, 4, 4] float32 on device
    c2ws: torch.Tensor               # [N, 4, 4] float32 on device
    gaussians: Optional[Dict[str, torch.Tensor]] = None


def _qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    return np.array([
        [1 - 2 * qvec[2]**2 - 2 * qvec[3]**2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1]**2 - 2 * qvec[3]**2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1]**2 - 2 * qvec[2]**2],
    ], dtype=np.float32)


def read_colmap_cameras_and_images(sparse_dir: Path, images_dir: Path) -> List[CameraView]:
    """Read COLMAP binary cameras.bin and images.bin, sorted by image stem."""
    CAM_MODELS = {
        0: ("SIMPLE_PINHOLE", 3),
        1: ("PINHOLE", 4),
        2: ("SIMPLE_RADIAL", 4),
        3: ("RADIAL", 5),
        4: ("OPENCV", 8),
    }
    cameras = {}
    with open(sparse_dir / "cameras.bin", "rb") as f:
        num_cams = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cams):
            cam_id, model_id, w, h = struct.unpack("<iiQQ", f.read(24))
            model_name, num_params = CAM_MODELS[model_id]
            params = struct.unpack("<" + "d" * num_params, f.read(8 * num_params))
            if model_name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
                fx = fy = params[0]
                cx, cy = params[1], params[2]
            else:
                fx, fy, cx, cy = params[0], params[1], params[2], params[3]
            cameras[cam_id] = (int(w), int(h), float(fx), float(fy), float(cx), float(cy))

    raw_views: List[CameraView] = []
    with open(sparse_dir / "images.bin", "rb") as f:
        num_imgs = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_imgs):
            img_id = struct.unpack("<i", f.read(4))[0]
            qvec = np.array(struct.unpack("<dddd", f.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<ddd", f.read(24)), dtype=np.float64)
            cam_id = struct.unpack("<i", f.read(4))[0]
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                name_bytes.extend(ch)
            img_name = name_bytes.decode("utf-8")
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(24 * num_pts2d, os.SEEK_CUR)

            img_path = images_dir / img_name
            if not img_path.is_file():
                continue
            orig_w, orig_h, fx, fy, cx, cy = cameras[cam_id]
            with Image.open(img_path) as im:
                actual_w, actual_h = im.size
            sx = actual_w / float(orig_w)
            sy = actual_h / float(orig_h)
            K = np.array([
                [fx * sx, 0.0, cx * sx],
                [0.0, fy * sy, cy * sy],
                [0.0, 0.0, 1.0],
            ], dtype=np.float32)
            R = _qvec2rotmat(qvec)
            w2c = np.eye(4, dtype=np.float32)
            w2c[:3, :3] = R
            w2c[:3, 3] = tvec.astype(np.float32)
            stem = Path(img_name).stem
            raw_views.append(CameraView(
                view_id=img_id,
                name=stem,
                image_path=img_path,
                width=actual_w,
                height=actual_h,
                K=K,
                w2c=w2c,
            ))

    raw_views.sort(key=lambda v: v.name)
    for idx, v in enumerate(raw_views):
        v.view_id = idx
    return raw_views


def get_lerf_split_views(scene_data_dir: Path, llffhold: int = 8) -> Tuple[List[CameraView], List[CameraView]]:
    """Reproduce Gaussian-Grouping LERF-Mask train/test camera split (`train_split=True`)."""
    all_views = read_colmap_cameras_and_images(
        scene_data_dir / "sparse" / "0",
        scene_data_dir / "images",
    )
    train_dir = scene_data_dir / "images_train"
    if train_dir.is_dir():
        train_stems = {Path(fn).stem for fn in os.listdir(train_dir)}
        train_views = [v for v in all_views if v.name in train_stems]
        test_views = [v for v in all_views if v.name not in train_stems]
    else:
        train_views = [v for i, v in enumerate(all_views) if i % llffhold != 0]
        test_views = [v for i, v in enumerate(all_views) if i % llffhold == 0]
    return train_views, test_views


def load_3dgs_ply(ply_path: Path, device: str = "cuda") -> Dict[str, torch.Tensor]:
    """Fast vectorized binary little-endian 3DGS PLY reader (reads >1M Gaussians in ~0.3s)."""
    with open(ply_path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            header_lines.append(line)
            if line == "end_header":
                break
        data_offset = f.tell()

    num_verts = 0
    props = []
    type_map = {
        "float": "<f4", "float32": "<f4",
        "double": "<f8", "float64": "<f8",
        "uchar": "<u1", "uint8": "<u1",
        "int": "<i4", "int32": "<i4",
    }
    for line in header_lines:
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "element" and parts[1] == "vertex":
            num_verts = int(parts[2])
        elif len(parts) >= 3 and parts[0] == "property":
            props.append((parts[2], type_map[parts[1]]))

    dtype = np.dtype(props)
    with open(ply_path, "rb") as f:
        f.seek(data_offset)
        arr = np.fromfile(f, dtype=dtype, count=num_verts)

    means = np.stack([arr["x"], arr["y"], arr["z"]], axis=-1).astype(np.float32)
    opacities = 1.0 / (1.0 + np.exp(-arr["opacity"].astype(np.float32)))
    scales = np.exp(np.stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]], axis=-1).astype(np.float32))
    quats = np.stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]], axis=-1).astype(np.float32)
    quats = quats / (np.linalg.norm(quats, axis=-1, keepdims=True) + 1e-8)

    f_dc = np.stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]], axis=-1).astype(np.float32)[:, None, :]
    rest_names = [p[0] for p in props if p[0].startswith("f_rest_")]
    rest_names.sort(key=lambda s: int(s.split("_")[-1]))
    if len(rest_names) > 0:
        f_rest = np.stack([arr[n] for n in rest_names], axis=-1).astype(np.float32)
        num_sh_rest = len(rest_names) // 3
        # Inria 3DGS stores f_rest as [N, 3, num_sh_rest]
        f_rest = f_rest.reshape(num_verts, 3, num_sh_rest).transpose(0, 2, 1)
        sh_coeffs = np.concatenate([f_dc, f_rest], axis=1)
        sh_degree = int(round(np.sqrt(1 + num_sh_rest) - 1))
    else:
        sh_coeffs = f_dc
        sh_degree = 0

    return {
        "means": torch.from_numpy(means).to(device),
        "quats": torch.from_numpy(quats).to(device),
        "scales": torch.from_numpy(scales).to(device),
        "opacities": torch.from_numpy(opacities).to(device),
        "sh_coeffs": torch.from_numpy(sh_coeffs).to(device),
        "sh_degree": sh_degree,
    }


@torch.no_grad()
def build_static_3dgs_cache(
    scene_name: str,
    views: Sequence[CameraView],
    ply_path: Path,
    device: str = "cuda",
    use_gt_images_for_sam: bool = False,
    white_background: bool = False,
) -> SceneCache:
    """Render and cache RGB, Expected Depth, and Alpha for selected views via gsplat."""
    gs = load_3dgs_ply(ply_path, device=device)
    H, W = views[0].height, views[0].width

    Ks = torch.tensor(np.stack([v.K for v in views], axis=0), dtype=torch.float32, device=device)
    w2cs = torch.tensor(np.stack([v.w2c for v in views], axis=0), dtype=torch.float32, device=device)
    c2ws = torch.linalg.inv(w2cs)

    # Render in mini-batches of 2 to keep peak SH temporary VRAM < 0.7 GB
    rgb_list, depth_list, alpha_list = [], [], []
    chunk = 2
    for i in range(0, len(views), chunk):
        renders, alphas, _ = gsplat.rasterization(
            means=gs["means"],
            quats=gs["quats"],
            scales=gs["scales"],
            opacities=gs["opacities"],
            colors=gs["sh_coeffs"],
            viewmats=w2cs[i:i + chunk],
            Ks=Ks[i:i + chunk],
            width=W,
            height=H,
            sh_degree=gs["sh_degree"],
            render_mode="RGB+ED",
            packed=False,
        )
        rgb = renders[..., :3]
        if white_background:
            rgb = rgb + (1.0 - alphas)
        rgb = torch.clamp(rgb, 0.0, 1.0)
        depth = renders[..., 3]  # Expected depth (already divided by alpha in gsplat "RGB+ED")
        rgb_list.append(rgb)
        depth_list.append(depth)
        alpha_list.append(alphas[..., 0])

    renders_rgb = torch.cat(rgb_list, dim=0)
    depths = torch.cat(depth_list, dim=0)
    alphas = torch.cat(alpha_list, dim=0)

    images_uint8: List[np.ndarray] = []
    for i, v in enumerate(views):
        if use_gt_images_for_sam and v.image_path.is_file():
            im = np.array(Image.open(v.image_path).convert("RGB"), dtype=np.uint8)
        else:
            im = (renders_rgb[i].cpu().numpy() * 255.0).round().astype(np.uint8)
        images_uint8.append(im)

    return SceneCache(
        scene_name=scene_name,
        views=list(views),
        images_uint8=images_uint8,
        renders_rgb=renders_rgb,
        depths=depths,
        alphas=alphas,
        Ks=Ks,
        w2cs=w2cs,
        c2ws=c2ws,
        gaussians=gs,
    )
