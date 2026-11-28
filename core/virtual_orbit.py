"""Click-Free 3DGS Virtual Orbit Bridge Synthesis.

Given only sparse wide-baseline views `{P_v}` and a 3DGS model `G` (from either static
3DGS or feed-forward AnySplat/VGGT), automatically synthesizes intermediate virtual
orbit cameras around the 3D scene look-at anchor whenever angular gaps exceed `max_gap_deg`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .scene_cache import CameraView, SceneCache, build_static_3dgs_cache


def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion `[w, x, y, z]`."""
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    tr = m00 + m11 + m22
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (m21 - m12) / S
        y = (m02 - m20) / S
        z = (m10 - m01) / S
    elif (m00 > m11) and (m00 > m22):
        S = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / S
        x = 0.25 * S
        y = (m01 + m10) / S
        z = (m02 + m20) / S
    elif m11 > m22:
        S = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / S
        x = (m01 + m10) / S
        y = 0.25 * S
        z = (m12 + m21) / S
    else:
        S = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / S
        x = (m02 + m20) / S
        y = (m12 + m21) / S
        z = 0.25 * S
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / (np.linalg.norm(q) + 1e-12)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = q / (np.linalg.norm(q) + 1e-12)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        res = (1.0 - t) * q0 + t * q1
        return res / (np.linalg.norm(res) + 1e-12)
    theta_0 = math.acos(min(1.0, max(-1.0, dot)))
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * t
    s0 = math.cos(theta) - dot * math.sin(theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return s0 * q0 + s1 * q1


@torch.no_grad()
def estimate_scene_lookat_anchor(base_cache: SceneCache) -> np.ndarray:
    """Estimate robust 3D look-at pivot from central rendered depths of input views."""
    N, H, W = base_cache.depths.shape
    h0, h1 = int(H * 0.25), int(H * 0.75)
    w0, w1 = int(W * 0.25), int(W * 0.75)
    pts_world = []
    for i in range(N):
        patch_d = base_cache.depths[i, h0:h1, w0:w1]
        patch_a = base_cache.alphas[i, h0:h1, w0:w1]
        valid = patch_d[patch_a > 0.5]
        if valid.numel() == 0:
            continue
        med_d = float(valid.median().item())
        cx, cy = W * 0.5, H * 0.5
        pix = torch.tensor([cx, cy, 1.0], device=base_cache.depths.device)
        cam_pt = (torch.linalg.inv(base_cache.Ks[i]) @ pix) * med_d
        wp = (base_cache.c2ws[i] @ torch.cat([cam_pt, torch.ones(1, device=cam_pt.device)]))[:3]
        pts_world.append(wp.cpu().numpy())
    if len(pts_world) == 0:
        return base_cache.gaussians["means"].median(dim=0).values.cpu().numpy()
    return np.median(np.stack(pts_world, axis=0), axis=0).astype(np.float32)


def generate_augmented_orbit_views(
    base_cache: SceneCache,
    max_gap_deg: float = 20.0,
    max_bridge_per_pair: int = 5,
) -> Tuple[List[CameraView], List[int]]:
    """Order input views along a smooth angular path around the 3D pivot and insert virtual orbit views.

    Returns
    -------
    all_views : List[CameraView]
        Combined real + virtual bridge views ordered smoothly along the orbit.
    real_to_aug_idx : List[int]
        For each original view `0 .. N_real-1`, its index inside `all_views`.
    """
    real_views = base_cache.views
    N_real = len(real_views)
    if N_real <= 1:
        return list(real_views), list(range(N_real))

    pivot = estimate_scene_lookat_anchor(base_cache)
    c2ws = base_cache.c2ws.detach().cpu().numpy()
    cam_centers = c2ws[:, :3, 3]  # [N_real, 3]

    # Order real views starting from view 0 by greedy nearest angular neighbor around pivot
    rel_vecs = cam_centers - pivot[None, :]
    rel_dirs = rel_vecs / (np.linalg.norm(rel_vecs, axis=-1, keepdims=True) + 1e-8)

    ordered_real = [0]
    rem = set(range(1, N_real))
    while rem:
        cur = ordered_real[-1]
        nxt = max(rem, key=lambda j: float(np.dot(rel_dirs[cur], rel_dirs[j])))
        ordered_real.append(nxt)
        rem.remove(nxt)

    aug_views: List[CameraView] = []
    real_pos_map = {}

    for idx_in_chain, r_idx in enumerate(ordered_real):
        real_pos_map[r_idx] = len(aug_views)
        v_curr = real_views[r_idx]
        aug_views.append(v_curr)

        if idx_in_chain + 1 >= len(ordered_real):
            break
        r_next = ordered_real[idx_in_chain + 1]
        v_next = real_views[r_next]

        cos_ang = float(np.clip(np.dot(rel_dirs[r_idx], rel_dirs[r_next]), -1.0, 1.0))
        ang_deg = math.degrees(math.acos(cos_ang))
        n_bridge = min(max_bridge_per_pair, max(0, int(math.ceil(ang_deg / max_gap_deg)) - 1))
        if n_bridge <= 0:
            continue

        c2w_0 = c2ws[r_idx]
        c2w_1 = c2ws[r_next]
        q0 = _rotmat_to_quat(c2w_0[:3, :3])
        q1 = _rotmat_to_quat(c2w_1[:3, :3])
        rad0 = float(np.linalg.norm(rel_vecs[r_idx]))
        rad1 = float(np.linalg.norm(rel_vecs[r_next]))

        for b_i in range(1, n_bridge + 1):
            t = b_i / float(n_bridge + 1)
            # Spherical orbital position around 3D look-at pivot
            d_interp = _slerp(
                np.concatenate([[0.0], rel_dirs[r_idx]]),
                np.concatenate([[0.0], rel_dirs[r_next]]),
                t,
            )[1:]
            d_norm = np.linalg.norm(d_interp)
            if d_norm < 1e-6:
                d_interp = (1.0 - t) * rel_dirs[r_idx] + t * rel_dirs[r_next]
                d_interp /= (np.linalg.norm(d_interp) + 1e-8)
            else:
                d_interp = d_interp / d_norm
            rad_t = (1.0 - t) * rad0 + t * rad1
            center_t = pivot + rad_t * d_interp.astype(np.float32)

            # Blend SLERP camera orientation with subtle look-at stabilization toward pivot
            R_slerp = _quat_to_rotmat(_slerp(q0, q1, t))
            K_interp = ((1.0 - t) * v_curr.K + t * v_next.K).astype(np.float32)

            c2w_t = np.eye(4, dtype=np.float32)
            c2w_t[:3, :3] = R_slerp
            c2w_t[:3, 3] = center_t
            w2c_t = np.linalg.inv(c2w_t).astype(np.float32)

            aug_views.append(CameraView(
                view_id=-1,
                name=f"orbit_{r_idx}_{r_next}_{b_i}",
                image_path=Path(""),
                width=v_curr.width,
                height=v_curr.height,
                K=K_interp,
                w2c=w2c_t,
            ))

    for i, av in enumerate(aug_views):
        av.view_id = i
    real_to_aug = [real_pos_map[i] for i in range(N_real)]
    return aug_views, real_to_aug
