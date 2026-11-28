"""Module 1A: 3D Covisibility Graph Routing & Dense 3D Surface Warping."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .scene_cache import SceneCache


@torch.no_grad()
def downsample_geometry(
    cache: SceneCache,
    feat_hw: Tuple[int, int] = (64, 64),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resize depths, alphas, and intrinsics cleanly to SAM2's feature grid `(fh, fw)`."""
    N, H, W = cache.depths.shape
    fh, fw = feat_hw
    depths_low = F.interpolate(
        cache.depths.unsqueeze(1), size=(fh, fw), mode="bilinear", align_corners=False
    ).squeeze(1)
    alphas_low = F.interpolate(
        cache.alphas.unsqueeze(1), size=(fh, fw), mode="bilinear", align_corners=False
    ).squeeze(1)

    Ks_low = cache.Ks.clone()
    Ks_low[:, 0, :] *= fw / float(W)
    Ks_low[:, 1, :] *= fh / float(H)
    return depths_low, alphas_low, Ks_low


@torch.no_grad()
def compute_3d_warp_batch(
    depths_low: torch.Tensor,   # [N, fh, fw]
    alphas_low: torch.Tensor,   # [N, fh, fw]
    Ks_low: torch.Tensor,       # [N, 3, 3]
    w2cs: torch.Tensor,         # [N, 4, 4]
    c2ws: torch.Tensor,         # [N, 4, 4]
    tgt_idx: int,
    src_indices: Sequence[int],
    tau_occ: float = 0.08,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inverse 3D surface warp from `tgt_idx` to each source view in `src_indices`.

    Returns
    -------
    grids_tgt_to_src : Tensor [M, fh, fw, 2]
        Normalized `[-1, 1]` coordinates in each source view corresponding to
        every `(y, x)` token of target view `tgt_idx`.
    vis_conf : Tensor [M, fh, fw]
        Visibility confidence in `[0, 1]` after frustum, alpha, and relative depth
        occlusion checks.
    """
    device = depths_low.device
    M = len(src_indices)
    _, fh, fw = depths_low.shape

    # Pixel centers `(x + 0.5, y + 0.5)` matching `align_corners=False`
    ys = torch.arange(fh, device=device, dtype=torch.float32) + 0.5
    xs = torch.arange(fw, device=device, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(xx)
    pix_h = torch.stack([xx, yy, ones], dim=-1).reshape(-1, 3)  # [P, 3], P = fh * fw

    d_tgt = depths_low[tgt_idx].reshape(-1)                     # [P]
    a_tgt = alphas_low[tgt_idx].reshape(-1)                     # [P]
    valid_tgt = (d_tgt > 1e-3) & (a_tgt > 0.1)

    K_tgt_inv = torch.linalg.inv(Ks_low[tgt_idx])               # [3, 3]
    cam_pts_tgt = (pix_h @ K_tgt_inv.T) * d_tgt.unsqueeze(-1)   # [P, 3]
    cam_pts_tgt_h = torch.cat([cam_pts_tgt, ones.reshape(-1, 1)], dim=-1)  # [P, 4]
    world_pts_h = cam_pts_tgt_h @ c2ws[tgt_idx].T               # [P, 4]

    src_idx_t = torch.tensor(src_indices, dtype=torch.long, device=device)
    w2c_src = w2cs[src_idx_t]                                   # [M, 4, 4]
    K_src = Ks_low[src_idx_t]                                   # [M, 3, 3]

    # Transform to all M source camera frames: [M, P, 4]
    cam_pts_src = torch.einsum("mpj,mij->mpi", world_pts_h.unsqueeze(0).expand(M, -1, -1), w2c_src)[..., :3]
    z_proj = cam_pts_src[..., 2]                                # [M, P]
    in_front = z_proj > 1e-3

    proj = torch.einsum("mpj,mij->mpi", cam_pts_src, K_src)
    u_src = proj[..., 0] / z_proj.clamp(min=1e-4)               # [M, P] in [0, fw]
    v_src = proj[..., 1] / z_proj.clamp(min=1e-4)               # [M, P] in [0, fh]

    # Normalized [-1, 1] for align_corners=False: norm = 2 * coord / size - 1
    gx = 2.0 * (u_src / float(fw)) - 1.0
    gy = 2.0 * (v_src / float(fh)) - 1.0
    in_bounds = in_front & (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0) & valid_tgt.unsqueeze(0)

    grids = torch.stack([gx, gy], dim=-1).reshape(M, fh, fw, 2)
    grids_clamped = grids.clamp(-2.0, 2.0)

    d_src_sampled = F.grid_sample(
        depths_low[src_idx_t].unsqueeze(1),
        grids_clamped,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).squeeze(1).reshape(M, -1)                                 # [M, P]

    rel_depth_err = torch.abs(z_proj - d_src_sampled) / (d_src_sampled.clamp(min=1e-3))
    occ_score = torch.exp(-0.5 * (rel_depth_err / tau_occ) ** 2)
    occ_pass = rel_depth_err <= (tau_occ * 1.5)

    vis = torch.where(in_bounds & occ_pass, occ_score, torch.zeros_like(occ_score))
    return grids_clamped, vis.reshape(M, fh, fw)


@torch.no_grad()
def build_covisibility_graph(
    cache: SceneCache,
    feat_hw: Tuple[int, int] = (64, 64),
    tau_occ: float = 0.08,
) -> torch.Tensor:
    """Compute symmetric 3D covisibility matrix `W [N, N]` across all views."""
    N = len(cache.views)
    depths_low, alphas_low, Ks_low = downsample_geometry(cache, feat_hw=feat_hw)
    all_ids = list(range(N))

    # Optical axis in world coordinates (+Z column of c2w rotation)
    axes = cache.c2ws[:, :3, 2]                                 # [N, 3]
    axes = F.normalize(axes, dim=-1)
    cos_sim = (axes @ axes.T).clamp(min=0.0)                    # [N, N]

    W = torch.zeros((N, N), dtype=torch.float32, device=cache.depths.device)
    for i in range(N):
        _, vis = compute_3d_warp_batch(
            depths_low, alphas_low, Ks_low, cache.w2cs, cache.c2ws,
            tgt_idx=i, src_indices=all_ids, tau_occ=tau_occ,
        )
        # Mean visible surface overlap fraction from view i to all views
        W[i] = vis.mean(dim=(1, 2)) * (0.5 + 0.5 * cos_sim[i])

    W = 0.5 * (W + W.T)
    W.fill_diagonal_(1.0)
    return W


def compute_mst_routing(
    W: torch.Tensor,
    seed_views: Sequence[int],
    top_k_parents: int = 4,
) -> Tuple[List[int], Dict[int, List[int]]]:
    """Prim-style maximum-covisibility routing from clicked `seed_views`.

    Returns
    -------
    order : List[int]
        View propagation sequence starting with `seed_views`.
    parents_map : Dict[int, List[int]]
        For each target view `v`, up to `top_k_parents` already-segmented views
        with highest 3D covisibility `W[v, u]`.
    """
    W_np = W.detach().cpu().numpy()
    N = W_np.shape[0]
    visited = list(dict.fromkeys(seed_views))
    visited_set = set(visited)
    parents_map: Dict[int, List[int]] = {s: [] for s in visited}

    while len(visited) < N:
        best_next = -1
        best_score = -1.0
        for cand in range(N):
            if cand in visited_set:
                continue
            score = max(float(W_np[cand, u]) for u in visited)
            if score > best_score:
                best_score = score
                best_next = cand
        # Rank already-segmented views by 3D covisibility to `best_next`
        ranked_parents = sorted(visited, key=lambda u: float(W_np[best_next, u]), reverse=True)
        parents_map[best_next] = ranked_parents[:top_k_parents]
        visited.append(best_next)
        visited_set.add(best_next)

    return visited, parents_map


@torch.no_grad()
def project_point_click_3d(
    cache: SceneCache,
    src_view: int,
    xy_pixel: Tuple[float, float],
    target_views: Sequence[int],
    tau_occ: float = 0.08,
) -> Dict[int, Tuple[float, float]]:
    """InterSplat-style Pseudo Click Diffusion (PCD) via 3DGS depth + occlusion check."""
    x, y = xy_pixel
    H, W = cache.depths.shape[1], cache.depths.shape[2]
    ix = int(np.clip(round(x), 0, W - 1))
    iy = int(np.clip(round(y), 0, H - 1))

    d = float(cache.depths[src_view, iy, ix].item())
    if d <= 1e-3:
        return {}

    pix = torch.tensor([x, y, 1.0], dtype=torch.float32, device=cache.depths.device)
    cam_pt = (torch.linalg.inv(cache.Ks[src_view]) @ pix) * d
    world_pt_h = cache.c2ws[src_view] @ torch.cat([cam_pt, torch.ones(1, device=cam_pt.device)])

    projected: Dict[int, Tuple[float, float]] = {}
    for tv in target_views:
        if tv == src_view:
            continue
        cp = (cache.w2cs[tv] @ world_pt_h)[:3]
        z = float(cp[2].item())
        if z <= 1e-3:
            continue
        uv = cache.Ks[tv] @ cp
        u = float(uv[0].item() / z)
        v = float(uv[1].item() / z)
        iu, iv = int(round(u)), int(round(v))
        if 0 <= iu < W and 0 <= iv < H:
            d_tv = float(cache.depths[tv, iv, iu].item())
            if d_tv > 1e-3 and abs(z - d_tv) / d_tv <= tau_occ:
                projected[tv] = (u, v)
    return projected
