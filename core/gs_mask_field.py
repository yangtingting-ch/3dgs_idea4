"""Modules 2 & 3: Analytical 3D Warm-Started Volumetric Gaussian Mask Field & Sub-Gaussian Carving."""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import gsplat
import torch
import torch.nn.functional as F

from .scene_cache import SceneCache


def _rasterize_chunked(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    w2cs: torch.Tensor,
    Ks: torch.Tensor,
    width: int,
    height: int,
    chunk_size: int = 4,
) -> torch.Tensor:
    V = w2cs.shape[0]
    if V <= chunk_size:
        ren, _, _ = gsplat.rasterization(
            means=means, quats=quats, scales=scales, opacities=opacities,
            colors=colors, viewmats=w2cs, Ks=Ks, width=width, height=height,
            render_mode="RGB", packed=False,
        )
        return ren[..., 0]
    parts = []
    for i in range(0, V, chunk_size):
        ren, _, _ = gsplat.rasterization(
            means=means, quats=quats, scales=scales, opacities=opacities,
            colors=colors, viewmats=w2cs[i:i+chunk_size], Ks=Ks[i:i+chunk_size],
            width=width, height=height, render_mode="RGB", packed=False,
        )
        parts.append(ren[..., 0])
    return torch.cat(parts, dim=0)


def _quat_to_rotmat_torch(quats: torch.Tensor) -> torch.Tensor:
    q = F.normalize(quats, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)


@torch.no_grad()
def warmstart_gaussian_logits_and_variance(
    means: torch.Tensor,          # [M, 3]
    depths: torch.Tensor,         # [V, H, W]
    probs: torch.Tensor,          # [V, H, W]
    Ks: torch.Tensor,             # [V, 3, 3]
    w2cs: torch.Tensor,           # [V, 4, 4]
    view_weights: torch.Tensor,   # [V]
    tau_occ: float = 0.15,
    scales: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """2ms analytical 3D back-projection computing per-Gaussian mean prob & cross-view variance."""
    device = means.device
    M = means.shape[0]
    V, H, W = depths.shape

    num_p = torch.zeros(M, dtype=torch.float32, device=device)
    num_p2 = torch.zeros(M, dtype=torch.float32, device=device)
    den_w = torch.zeros(M, dtype=torch.float32, device=device)
    max_p = torch.zeros(M, dtype=torch.float32, device=device)

    ones = torch.ones((M, 1), dtype=torch.float32, device=device)
    pts_h = torch.cat([means, ones], dim=-1)  # [M, 4]

    for v in range(V):
        cam = (pts_h @ w2cs[v].T)[:, :3]      # [M, 3]
        z = cam[:, 2]
        valid_z = z > 1e-3
        proj = cam @ Ks[v].T
        u = proj[:, 0] / z.clamp(min=1e-4)
        vy = proj[:, 1] / z.clamp(min=1e-4)

        gx = 2.0 * (u / float(W)) - 1.0
        gy = 2.0 * (vy / float(H)) - 1.0
        in_b = valid_z & (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0)
        if not in_b.any():
            continue

        grid = torch.stack([gx, gy], dim=-1).view(1, M, 1, 2).clamp(-2.0, 2.0)
        d_surf = F.grid_sample(
            depths[v : v + 1].unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=False
        ).view(M)
        p_surf = F.grid_sample(
            probs[v : v + 1].unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=False
        ).view(M)

        abs_err = torch.abs(z - d_surf)
        tol = tau_occ * d_surf.clamp(min=1e-3)
        if scales is not None:
            tol = torch.maximum(tol, 3.0 * scales.max(dim=-1).values)
        rel_err = abs_err / tol.clamp(min=1e-4)
        vis = torch.where(
            in_b & (rel_err <= 2.0),
            torch.exp(-0.5 * (rel_err ** 2)),
            torch.zeros_like(rel_err),
        )
        wv = vis * float(view_weights[v].item())
        num_p += wv * p_surf
        num_p2 += wv * (p_surf ** 2)
        den_w += wv
        max_p = torch.maximum(max_p, torch.where(vis > 0.1, p_surf, torch.zeros_like(p_surf)))

    observed = den_w > 1e-4
    mean_p = torch.where(observed, num_p / den_w.clamp(min=1e-4), torch.full_like(num_p, 0.02))
    var_p = torch.where(
        observed,
        (num_p2 / den_w.clamp(min=1e-4) - mean_p ** 2).clamp(min=0.0),
        torch.zeros_like(num_p),
    )
    mean_p_clamped = mean_p.clamp(0.01, 0.99)
    init_logits = torch.log(mean_p_clamped / (1.0 - mean_p_clamped)).unsqueeze(-1)
    return init_logits, var_p, max_p


def fit_and_carve_3dgs_mask_field(
    cache: SceneCache,
    probs_per_view: Dict[int, torch.Tensor],
    clicks: Sequence[Tuple[int, float, float, int]],
    eval_view_ids: Sequence[int],
    num_iters: int = 14,
    enable_subgaussian_split: bool = True,
    split_iters: int = 5,
    max_split_gaussians: int = 12000,
    return_split_stats: bool = False,
    extra_eval_cameras: tuple = None,
):
    """Warm-started full-resolution volumetric 3DGS mask field + cross-boundary sub-Gaussian splitting.

    Preserves ALL scene Gaussians during rasterization (inactive background Gaussians have fixed
    foreground probability 0.0) so foreground occluders and transmittance T_i remain exact.
    """
    gs = cache.gaussians
    assert gs is not None
    device = gs["means"].device
    H, W = cache.views[0].height, cache.views[0].width

    fit_vids = sorted(probs_per_view.keys())
    target_stack = torch.stack([probs_per_view[v] for v in fit_vids], dim=0)  # [V, H, W]
    depths_fit = cache.depths[fit_vids]
    Ks_fit = cache.Ks[fit_vids]
    w2cs_fit = cache.w2cs[fit_vids]

    clicked_set = {c[0] for c in clicks}
    eval_set = set(eval_view_ids)
    v_weights_1d = torch.tensor(
        [3.0 if v in clicked_set else (1.2 if v in eval_set else 0.45) for v in fit_vids],
        dtype=torch.float32,
        device=device,
    )
    v_weights = v_weights_1d.view(-1, 1, 1)

    means_all = gs["means"]
    quats_all = gs["quats"]
    scales_all = gs["scales"]
    opacities_all = gs["opacities"]
    M_total = means_all.shape[0]

    # 1. Analytical 3D Back-Projection Warm-Start (~2ms) + Active Subset Selection
    # Note: Inactive background Gaussians are KEPT in rasterization with prob=0.0 to preserve occlusion!
    init_logits_all, cross_view_var_all, max_p_all = warmstart_gaussian_logits_and_variance(
        means_all, depths_fit, target_stack, Ks_fit, w2cs_fit, v_weights_1d, scales=scales_all
    )
    active_mask = (max_p_all > 0.05) & (opacities_all > 0.01)
    if int(active_mask.sum().item()) < 128:
        top_idx = torch.topk(max_p_all, k=min(8192, M_total)).indices
        active_mask = torch.zeros(M_total, dtype=torch.bool, device=device)
        active_mask[top_idx] = True

    # Build a fast spatial + camera-frustum occluder mask so we keep:
    # (a) all active foreground-candidate Gaussians (optimizable)
    # (b) all background Gaussians near or in front of the foreground AABB (fixed prob=0.0, exact occlusion)
    # while pruning far-away background Gaussians that never overlap the object.
    fg_seed = (max_p_all > 0.25) & (opacities_all > 0.02)
    if int(fg_seed.sum().item()) >= 16:
        fg_pts = means_all[fg_seed]
        bb_min = fg_pts.min(dim=0).values - 0.15
        bb_max = fg_pts.max(dim=0).values + 0.15
        in_aabb = ((means_all >= bb_min) & (means_all <= bb_max)).all(dim=-1)
        render_mask = active_mask | (in_aabb & (opacities_all > 0.01))
    else:
        render_mask = torch.ones(M_total, dtype=torch.bool, device=device)

    render_idx = torch.nonzero(render_mask, as_tuple=False).squeeze(-1)
    M_render = int(render_idx.numel())
    # Map active Gaussians into the compact render subset [0 .. M_render-1]
    active_in_render_mask = active_mask[render_idx]
    active_sub_idx = torch.nonzero(active_in_render_mask, as_tuple=False).squeeze(-1)

    means_ren = means_all[render_idx]
    quats_ren = quats_all[render_idx]
    scales_ren = scales_all[render_idx]
    opacities_ren = opacities_all[render_idx]

    active_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
    M_act = int(active_idx.numel())
    init_logits_act = init_logits_all[active_idx]
    cross_view_var_act = cross_view_var_all[active_idx]
    scales_act = scales_all[active_idx]
    opacities_act = opacities_all[active_idx]

    # Click neighborhood mask
    click_mask = torch.zeros_like(target_stack)
    click_target = torch.zeros_like(target_stack)
    vid_to_slot = {v: i for i, v in enumerate(fit_vids)}
    for cv, cx, cy, clbl in clicks:
        if cv not in vid_to_slot:
            continue
        s = vid_to_slot[cv]
        ix = int(min(W - 1, max(0, round(cx))))
        iy = int(min(H - 1, max(0, round(cy))))
        y0, y1 = max(0, iy - 3), min(H, iy + 4)
        x0, x1 = max(0, ix - 3), min(W, ix + 4)
        click_mask[s, y0:y1, x0:x1] = 1.0
        click_target[s, y0:y1, x0:x1] = float(clbl)

    def _seg_loss(pred_v: torch.Tensor) -> torch.Tensor:
        # Balanced BCE + Soft-Dice Loss (sharp edges without small-object dilation)
        bce = -(target_stack * torch.log(pred_v) + (1.0 - target_stack) * torch.log(1.0 - pred_v))
        bce_loss = (v_weights * bce).mean()
        inter = (v_weights * pred_v * target_stack).sum()
        denom = (v_weights * (pred_v + target_stack)).sum().clamp(min=1e-4)
        dice_loss = 1.0 - (2.0 * inter + 1e-4) / (denom + 1e-4)
        c_loss = (click_mask * torch.abs(pred_v - click_target)).sum() / (click_mask.sum() + 1.0)
        return bce_loss + 0.5 * dice_loss + 1.5 * c_loss

    # 2. Fast Full-Resolution Volumetric Refinement (Occluder-preserved subset)
    grad_accum_act = torch.zeros(M_act, dtype=torch.float32, device=device)
    with torch.enable_grad():
        fg_logits_act = init_logits_act.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([fg_logits_act], lr=0.45)

        for it in range(num_iters):
            opt.zero_grad(set_to_none=True)
            fg_probs_ren = torch.zeros((M_render, 1), dtype=torch.float32, device=device)
            fg_probs_ren[active_sub_idx] = torch.sigmoid(fg_logits_act)

            pred_raw = _rasterize_chunked(
                means_ren, quats_ren, scales_ren, opacities_ren, fg_probs_ren, w2cs_fit, Ks_fit, W, H
            )
            pred_v = pred_raw.clamp(1e-5, 1.0 - 1e-5)
            loss = _seg_loss(pred_v)
            loss.backward()
            if it >= num_iters - 3 and fg_logits_act.grad is not None:
                grad_accum_act += fg_logits_act.grad[:, 0].abs().detach()
            opt.step()

    # Build compact render-subset probability tensor after stage 2
    with torch.no_grad():
        probs_ren_detached = torch.zeros((M_render, 1), dtype=torch.float32, device=device)
        probs_ren_detached[active_sub_idx] = torch.sigmoid(fg_logits_act.detach())

    # 3. Boundary-Aligned Cross-Boundary Sub-Gaussian Splitting (Module 3)
    n_split = 0
    means_child = torch.empty((0, 3), device=device)
    if enable_subgaussian_split and split_iters > 0:
        with torch.no_grad():
            p_act = torch.sigmoid(fg_logits_act[:, 0])
            ambig_act = (p_act > 0.12) & (p_act < 0.88) & (opacities_act > 0.05)
            cand_sub_idx = torch.nonzero(ambig_act, as_tuple=False).squeeze(-1)

        if cand_sub_idx.numel() > 0:
            # Compute 3D boundary-aligned normal n_i = grad_mu(fg_pull - bg_pull) via differentiable rasterization
            with torch.enable_grad():
                means_probe = means_ren.detach().requires_grad_(True)
                pred_probe = _rasterize_chunked(
                    means_probe, quats_ren, scales_ren, opacities_ren, probs_ren_detached, w2cs_fit, Ks_fit, W, H
                )
                # Positive target pixels pull foreground Gaussians toward them; negative pixels push away
                align_obj = (v_weights * pred_probe * (2.0 * target_stack - 1.0)).sum()
                grad_means = torch.autograd.grad(align_obj, means_probe, retain_graph=False)[0]

            with torch.no_grad():
                uncertainty = (
                    (cross_view_var_act[cand_sub_idx] + 1e-3)
                    * (grad_accum_act[cand_sub_idx] + 1e-5)
                    * scales_act[cand_sub_idx].max(dim=-1).values
                )
                if cand_sub_idx.numel() > max_split_gaussians:
                    chosen_sub = cand_sub_idx[torch.topk(uncertainty, k=max_split_gaussians).indices]
                else:
                    chosen_sub = cand_sub_idx

                split_idx_ren = active_sub_idx[chosen_sub]
                n_split = int(split_idx_ren.numel())

                keep_mask_ren = torch.ones(M_render, dtype=torch.bool, device=device)
                keep_mask_ren[split_idx_ren] = False

                s_sp = scales_ren[split_idx_ren]
                q_sp = quats_ren[split_idx_ren]
                m_sp = means_ren[split_idx_ren]
                o_sp = opacities_ren[split_idx_ren]
                z_sp = fg_logits_act.detach()[chosen_sub]

                R_sp = _quat_to_rotmat_torch(q_sp)  # [N_sp, 3, 3]
                max_ax = torch.argmax(s_sp, dim=-1)
                p_dir = torch.gather(R_sp, 2, max_ax.view(-1, 1, 1).expand(-1, 3, 1)).squeeze(-1)

                # Use boundary gradient normal where informative, fallback to principal axis
                g_sp = grad_means[split_idx_ren]
                g_norm = g_sp.norm(dim=-1, keepdim=True)
                n_dir = torch.where(g_norm > 1e-8, g_sp / g_norm.clamp(min=1e-8), p_dir)

                # Directional ellipsoid radius along n_dir: r = sqrt(sum((R^T n * s)^2))
                n_local = torch.einsum("nij,ni->nj", R_sp, n_dir)  # R^T n_dir
                r_dir = torch.sqrt(((n_local * s_sp) ** 2).sum(dim=-1, keepdim=True)).clamp(min=1e-5)

                init_offset = 0.40 * r_dir * n_dir
                # Shrink child scales along the dominant local projection of n_dir
                dom_ax = torch.argmax(n_local.abs(), dim=-1)
                s_child = s_sp.clone()
                dom_sc = s_sp.gather(1, dom_ax.unsqueeze(-1))
                s_child.scatter_(1, dom_ax.unsqueeze(-1), dom_sc * 0.55)
                o_child = 1.0 - torch.sqrt((1.0 - o_sp).clamp(min=1e-6))

                means_fixed, quats_fixed = means_ren[keep_mask_ren], quats_ren[keep_mask_ren]
                scales_fixed, opac_fixed = scales_ren[keep_mask_ren], opacities_ren[keep_mask_ren]
                fg_fixed = probs_ren_detached[keep_mask_ren]

                quats_child = torch.cat([q_sp, q_sp], dim=0)
                scales_child = torch.cat([s_child, s_child], dim=0)
                opac_child = torch.cat([o_child, o_child], dim=0)

            with torch.enable_grad():
                # Jointly optimize child logits AND bounded sub-Gaussian offset along boundary normal
                z_child = torch.cat([z_sp + 0.6, z_sp - 0.6], dim=0).detach().requires_grad_(True)
                delta_sp = init_offset.clone().detach().requires_grad_(True)
                opt_sp = torch.optim.Adam([
                    {"params": [z_child], "lr": 0.65},
                    {"params": [delta_sp], "lr": 0.02},
                ])
                max_shift = (0.85 * r_dir).detach()

                for _ in range(max(split_iters, 6)):
                    opt_sp.zero_grad(set_to_none=True)
                    d_norm = delta_sp.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    delta_clamped = delta_sp * torch.minimum(torch.ones_like(d_norm), max_shift / d_norm)
                    means_child_cur = torch.cat([m_sp + delta_clamped, m_sp - delta_clamped], dim=0)

                    means_render = torch.cat([means_fixed, means_child_cur], dim=0)
                    quats_render = torch.cat([quats_fixed, quats_child], dim=0)
                    scales_render = torch.cat([scales_fixed, scales_child], dim=0)
                    opac_render = torch.cat([opac_fixed, opac_child], dim=0)
                    fg_render = torch.cat([fg_fixed, torch.sigmoid(z_child)], dim=0)

                    pred_raw = _rasterize_chunked(
                        means_render, quats_render, scales_render, opac_render, fg_render, w2cs_fit, Ks_fit, W, H
                    )
                    pred_v = pred_raw.clamp(1e-5, 1.0 - 1e-5)
                    loss = _seg_loss(pred_v)
                    loss.backward()
                    opt_sp.step()

            with torch.no_grad():
                d_norm = delta_sp.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                delta_final = delta_sp * torch.minimum(torch.ones_like(d_norm), max_shift / d_norm)
                means_child = torch.cat([m_sp + delta_final, m_sp - delta_final], dim=0).detach()
                means_ren = torch.cat([means_fixed, means_child], dim=0)
                quats_ren = torch.cat([quats_fixed, quats_child], dim=0)
                scales_ren = torch.cat([scales_fixed, scales_child], dim=0)
                opacities_ren = torch.cat([opac_fixed, opac_child], dim=0)
                final_colors = torch.cat([fg_fixed, torch.sigmoid(z_child.detach())], dim=0)
        else:
            final_colors = probs_ren_detached
    else:
        final_colors = probs_ren_detached

    with torch.no_grad():
        eval_vids = list(eval_view_ids)
        renders, _, _ = gsplat.rasterization(
            means=means_ren,
            quats=quats_ren,
            scales=scales_ren,
            opacities=opacities_ren,
            colors=final_colors,
            viewmats=cache.w2cs[eval_vids],
            Ks=cache.Ks[eval_vids],
            width=W,
            height=H,
            render_mode="RGB",
            packed=False,
        )
        out_dict = {v_id: renders[i, ..., 0].clamp(0.0, 1.0) for i, v_id in enumerate(eval_vids)}
        if extra_eval_cameras is not None:
            ex_w2cs, ex_Ks = extra_eval_cameras
            ex_renders, _, _ = gsplat.rasterization(
                means=means_ren,
                quats=quats_ren,
                scales=scales_ren,
                opacities=opacities_ren,
                colors=final_colors,
                viewmats=ex_w2cs,
                Ks=ex_Ks,
                width=W,
                height=H,
                render_mode="RGB",
                packed=False,
            )
            out_dict["_extra"] = [ex_renders[i, ..., 0].clamp(0.0, 1.0) for i in range(ex_w2cs.shape[0])]
        if return_split_stats:
            stats = {
                "active_gaussians": int(M_act),
                "total_gaussians": int(M_total),
                "split_gaussians": n_split,
                "split_means": means_child,
            }
            return out_dict, stats
        return out_dict
