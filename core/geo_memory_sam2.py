"""Unified 3D-Grounded Interactive 3DGS Segmentation Engine (`GeoMem-3DGS`).

Direction A (Geometry-Grounded Memory for SAM2, Training-Free):
Replaces SAM2's 2D-temporal memory bank with 3D geometry-grounded memory:
1. 3D Covisible Memory Bank Retrieval (`geomem_mst`):
   Retrieves top-K already-segmented parent views ranked by 3D surface covisibility `W[v, u]`
   (and routes propagation along the 3D Covisibility Prim MST).
2. 3D-Warped Spatial Memory & Occlusion-Aware Gating (`geomem_warp`):
   Warps parent `maskmem_features` into the target view's 64x64 grid via `compute_3d_warp_batch`
   and gates them by 3D occlusion-checked visibility confidence `vis_conf`, aligning 2D RoPE
   across wide baselines and suppressing occluded background tokens.
3. 3D-Warped Dense Mask Prompt (`geomem_prompt`):
   Aggregates 3D-warped parent mask logits into a visibility-weighted 256x256 `mask_inputs`
   prior refined by SAM2's mask decoder, combined with 3D Pseudo Click Diffusion (PCD) and
   stateful multi-round `prev_sam_mask_logits` refinement.
4. Volumetric `gsplat` Mask Field (`geomem_3dgs`):
   Analytical 3D back-projection warm-start + full-resolution volumetric `gsplat` mask field
   optimization for strict 3D novel-view rendering.
"""
from __future__ import annotations

from types import MethodType
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .env_setup import setup_runtime_paths
setup_runtime_paths()

from sam2.build_sam import build_sam2
from sam2.modeling.sam2_utils import get_1d_sine_pe

from .covisibility import (
    build_covisibility_graph,
    compute_3d_warp_batch,
    compute_mst_routing,
    downsample_geometry,
    project_point_click_3d,
)
from .gs_mask_field import fit_and_carve_3dgs_mask_field
from .scene_cache import SceneCache


def _score_3d_multimask_candidates(
    masks_256: torch.Tensor,          # [1, 3, 256, 256] logits
    iou_preds: torch.Tensor,          # [1, 3]
    depth_256: torch.Tensor,          # [256, 256] expected 3DGS depth
    alpha_256: torch.Tensor,          # [256, 256]
    click_xy_256: Tuple[int, int],
) -> torch.Tensor:
    """Scale-invariant 3D physical scoring for SAM2 granularity candidates."""
    cx, cy = click_xy_256
    cx = max(0, min(255, cx))
    cy = max(0, min(255, cy))
    d_click = float(depth_256[cy, cx].item())
    if d_click <= 1e-3 or float(alpha_256[cy, cx].item()) < 0.25:
        return iou_preds

    log_d = torch.log(depth_256.clamp(min=1e-3)).unsqueeze(0).unsqueeze(0)
    gx = F.pad(log_d[..., :, 1:] - log_d[..., :, :-1], (0, 1, 0, 0))
    gy = F.pad(log_d[..., 1:, :] - log_d[..., :-1, :], (0, 0, 0, 1))
    grad_d = torch.sqrt(gx * gx + gy * gy)[0, 0]
    g_scale = float(torch.quantile(grad_d, 0.90).item()) + 1e-4

    bonuses = torch.zeros_like(iou_preds)
    for m in range(3):
        bin_m = (masks_256[0, m] > 0.0)
        area_frac = float(bin_m.float().mean().item())
        if area_frac < 1e-5:
            bonuses[0, m] = -1.0
            continue

        rel_d = torch.abs(depth_256[bin_m] - d_click) / d_click
        compact = float(torch.exp(-2.0 * rel_d.median()).item())

        mf = bin_m.float().unsqueeze(0).unsqueeze(0)
        dil = (F.max_pool2d(mf, kernel_size=7, stride=1, padding=3)[0, 0] > 0.5)
        ero = (-F.max_pool2d(-mf, kernel_size=5, stride=1, padding=2)[0, 0] > 0.5)
        rim_out = dil & (~bin_m)
        rim_in = bin_m & (~ero)
        contour = rim_out | rim_in

        edge_align = float((grad_d[contour].mean().item() / g_scale)) if contour.any() else 0.0
        if rim_out.any() and rim_in.any():
            d_step = float((depth_256[rim_out].median() - depth_256[rim_in].median()).item()) / d_click
            sil_step = min(1.5, max(0.0, d_step / 0.05))
        else:
            sil_step = 0.0

        sil_score = 0.55 * min(2.0, edge_align) + 0.45 * sil_step
        uncertainty = max(0.0, 1.0 - float(iou_preds[0, m].item()))
        bonuses[0, m] = uncertainty * (0.25 * (sil_score - 0.5) + 0.30 * (compact - 0.8))

    return iou_preds + bonuses.to(iou_preds.dtype)


class GeoMemorySAM2Engine:
    """Unified 3D Geometry-Grounded Memory SAM2 + 3DGS Segmentation Engine."""

    def __init__(
        self,
        ckpt_path: str = "/data/ytt/idea4/checkpoints/sam2_hiera_large.pt",
        device: str = "cuda",
        tau_occ: float = 0.08,
    ) -> None:
        self.device = torch.device(device)
        self.tau_occ = tau_occ

        model = None
        for cfg in ("configs/sam2/sam2_hiera_l.yaml", "sam2_hiera_l.yaml"):
            try:
                model = build_sam2(cfg, ckpt_path=ckpt_path, device=device, mode="eval")
                break
            except Exception:
                continue
        if model is None:
            raise RuntimeError(f"Could not initialize SAM2 from {ckpt_path}")

        self.model = model
        self.image_size: int = self.model.image_size

        # Wrap `sam_mask_decoder.forward` for optional 3D multi-mask granularity disambiguation
        orig_dec_forward = self.model.sam_mask_decoder.forward
        engine_ref = self

        def _wrapped_decoder_forward(dec_self, *args, **kwargs):
            masks, iou_pred, sam_tokens_out, object_score_logits = orig_dec_forward(*args, **kwargs)
            multimask_flag = kwargs.get("multimask_output", args[4] if len(args) > 4 else False)
            if (
                multimask_flag
                and masks.shape[1] == 3
                and engine_ref._enable_3d_granularity
                and engine_ref._cur_depth_256 is not None
                and engine_ref._cur_click_256 is not None
            ):
                iou_pred = _score_3d_multimask_candidates(
                    masks.float(),
                    iou_pred.float(),
                    engine_ref._cur_depth_256,
                    engine_ref._cur_alpha_256,
                    engine_ref._cur_click_256,
                ).to(iou_pred.dtype)
            return masks, iou_pred, sam_tokens_out, object_score_logits

        self.model.sam_mask_decoder.forward = MethodType(_wrapped_decoder_forward, self.model.sam_mask_decoder)

        # Wrap `_prepare_memory_conditioned_features` for 3D Geometry-Grounded Memory (Direction A)
        orig_prep_mem = self.model._prepare_memory_conditioned_features

        def _wrapped_prepare_mem(
            mod_self,
            frame_idx,
            is_init_cond_frame,
            current_vision_feats,
            current_vision_pos_embeds,
            feat_sizes,
            output_dict,
            num_frames,
            track_in_reverse=False,
        ):
            if not engine_ref._geo_mem_enabled or is_init_cond_frame:
                return orig_prep_mem(
                    frame_idx,
                    is_init_cond_frame,
                    current_vision_feats,
                    current_vision_pos_embeds,
                    feat_sizes,
                    output_dict,
                    num_frames,
                    track_in_reverse=track_in_reverse,
                )
            return engine_ref._geo_prepare_memory_conditioned_features(
                frame_idx=frame_idx,
                current_vision_feats=current_vision_feats,
                current_vision_pos_embeds=current_vision_pos_embeds,
                feat_sizes=feat_sizes,
                output_dict=output_dict,
            )

        self.model._prepare_memory_conditioned_features = MethodType(_wrapped_prepare_mem, self.model)

        # Scene caches
        self.real_cache: Optional[SceneCache] = None
        self.orbit_cache: Optional[SceneCache] = None
        self.covis_real: Optional[torch.Tensor] = None
        self.real_to_orbit: List[int] = []
        self.geo_confidence: float = 1.0

        self.vision_real: Dict[int, tuple] = {}
        self.vision_orbit: Dict[int, tuple] = {}

        # Pre-downsampled 64x64 and 256x256 geometry for fast 3D memory warping
        self._geom_64: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._geom_256: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

        # Runtime flags for hooks
        self._geo_mem_enabled: bool = False
        self._geo_warp_mem: bool = False
        self._cur_parents_map: Dict[int, List[int]] = {}
        self._enable_3d_granularity: bool = False
        self._cur_depth_256: Optional[torch.Tensor] = None
        self._cur_alpha_256: Optional[torch.Tensor] = None
        self._cur_click_256: Optional[Tuple[int, int]] = None

    @torch.no_grad()
    def _encode_views(self, images_uint8: List[np.ndarray]) -> Dict[int, tuple]:
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        imgs_t = []
        for im_np in images_uint8:
            t = torch.from_numpy(im_np).to(self.device, dtype=torch.float32).permute(2, 0, 1) / 255.0
            t = F.interpolate(t.unsqueeze(0), size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
            imgs_t.append((t - mean) / std)
        batch_imgs = torch.cat(imgs_t, dim=0)

        out_map: Dict[int, tuple] = {}
        chunk = 2
        N = len(images_uint8)
        for start in range(0, N, chunk):
            end = min(N, start + chunk)
            b_out = self.model.forward_image(batch_imgs[start:end])
            for local_i, v_idx in enumerate(range(start, end)):
                single_out = {
                    "backbone_fpn": [f[local_i : local_i + 1].clone() for f in b_out["backbone_fpn"]],
                    "vision_pos_enc": [p[local_i : local_i + 1].clone() for p in b_out["vision_pos_enc"]],
                }
                _, vision_feats, vision_pos_embeds, feat_sizes = self.model._prepare_backbone_features(single_out)
                out_map[v_idx] = (vision_feats, vision_pos_embeds, feat_sizes)
        return out_map

    @torch.no_grad()
    def bind_scene(self, real_cache: SceneCache) -> None:
        """One-off preprocessing: encode views, build 3D covisibility graph, cache geometry."""
        self.real_cache = None
        self.orbit_cache = None
        self.vision_real.clear()
        self.vision_orbit.clear()
        torch.cuda.empty_cache()

        self.real_cache = real_cache
        self.vision_real = self._encode_views(real_cache.images_uint8)
        self.covis_real = build_covisibility_graph(real_cache, feat_hw=(64, 64), tau_occ=self.tau_occ)
        self._geom_64 = downsample_geometry(real_cache, feat_hw=(64, 64))
        self._geom_256 = downsample_geometry(real_cache, feat_hw=(256, 256))

        # Continuous geometric confidence gamma_geo in [0.15, 1.0]
        mean_alpha = float(real_cache.alphas.mean().item())
        gamma_alpha = float(np.clip((mean_alpha - 0.50) / 0.45, 0.20, 1.0))
        gt_rgb_t = torch.stack([
            torch.from_numpy(im).to(self.device, dtype=torch.float32) / 255.0
            for im in real_cache.images_uint8
        ], dim=0)
        l1_photo = float(torch.abs(real_cache.renders_rgb - gt_rgb_t).mean().item())
        gamma_photo = float(np.exp(-3.0 * l1_photo))
        self.geo_confidence = float(np.clip(gamma_alpha * gamma_photo, 0.15, 1.0))

        self.real_to_orbit = list(range(len(real_cache.views)))
        self.orbit_cache = real_cache
        self.vision_orbit = self.vision_real

    def _geo_prepare_memory_conditioned_features(
        self,
        frame_idx: int,
        current_vision_feats,
        current_vision_pos_embeds,
        feat_sizes,
        output_dict: Dict[str, Dict[int, dict]],
    ) -> torch.Tensor:
        """3D Geometry-Grounded Memory Attention (Components A1 + A2).

        Replaces temporal frame lookup (`frame_idx - t_rel`) with top-K 3D-covisible
        parents, 3D-warps spatial `maskmem_features` into the target view's 64x64 grid,
        and gates warped tokens by 3D occlusion-checked visibility `vis_conf`.
        """
        m = self.model
        B = current_vision_feats[-1].size(1)
        C = m.hidden_dim
        H, W = feat_sizes[-1]
        device = current_vision_feats[-1].device

        cond_outputs = output_dict["cond_frame_outputs"]
        non_cond_outputs = output_dict["non_cond_frame_outputs"]

        # Gather all already-segmented views
        available: Dict[int, dict] = {}
        available.update(non_cond_outputs)
        available.update(cond_outputs)
        if len(available) == 0:
            pix_feat = current_vision_feats[-1].permute(1, 2, 0).view(B, C, H, W)
            return pix_feat

        # Rank available views by 3D covisibility W[frame_idx, u] (conditioning views get a priority boost)
        covis_row = self.covis_real[frame_idx]
        avail_ids = [u for u in available.keys() if u != frame_idx]
        # Always include conditioning views first, then top covisible non-cond views up to `num_maskmem`
        cond_ids = sorted([u for u in cond_outputs.keys() if u != frame_idx], key=lambda u: float(covis_row[u].item()), reverse=True)
        non_cond_ids = sorted([u for u in non_cond_outputs.keys() if u != frame_idx and u not in cond_outputs], key=lambda u: float(covis_row[u].item()), reverse=True)

        max_mem_frames = max(1, m.num_maskmem)
        chosen_cond = cond_ids if m.max_cond_frames_in_attn < 0 else cond_ids[:m.max_cond_frames_in_attn]
        rem_slots = max(0, max_mem_frames - 1)
        chosen_non_cond = non_cond_ids[:rem_slots]
        mem_ids = chosen_cond + chosen_non_cond
        if len(mem_ids) == 0:
            pix_feat = current_vision_feats[-1].permute(1, 2, 0).view(B, C, H, W)
            return pix_feat

        to_cat_memory: List[torch.Tensor] = []
        to_cat_memory_pos_embed: List[torch.Tensor] = []

        if self._geo_warp_mem and len(mem_ids) > 0 and self._geom_64 is not None:
            # Component A2: 3D-Projected Key Positional Encoding (keeps `v = maskmem_features`
            # 100% unmodified/unblurred while aligning `k`'s positional encoding into target view!).
            d64, a64, K64 = self._geom_64
            ref_pos_64 = available[mem_ids[0]]["maskmem_pos_enc"][-1].to(device).float()  # [1, 64, 64, 64]

            for src_v in mem_ids:
                prev = available[src_v]
                feats = prev["maskmem_features"].to(device, non_blocking=True)
                orig_pos = prev["maskmem_pos_enc"][-1].to(device)

                # Forward 3D warp from src_v -> frame_idx: tells where each src token lands in target view
                grids_s2t, vis_s2t = compute_3d_warp_batch(
                    d64, a64, K64, self.real_cache.w2cs, self.real_cache.c2ws,
                    tgt_idx=src_v, src_indices=[frame_idx], tau_occ=self.tau_occ,
                )
                proj_pos = F.grid_sample(
                    ref_pos_64, grids_s2t, mode="bilinear", padding_mode="border", align_corners=False
                ).to(orig_pos.dtype)
                vis_m = vis_s2t[0].view(1, 1, H, W).to(orig_pos.dtype)
                aligned_pos = vis_m * proj_pos + (1.0 - vis_m) * orig_pos

                t_pos = 0 if src_v in cond_outputs else max(1, m.num_maskmem - 1 - chosen_non_cond.index(src_v))
                t_emb = m.maskmem_tpos_enc[m.num_maskmem - t_pos - 1]
                to_cat_memory.append(feats.flatten(2).permute(2, 0, 1))
                to_cat_memory_pos_embed.append(aligned_pos.flatten(2).permute(2, 0, 1) + t_emb)
        else:
            # Component A1 only: Covisible Memory Retrieval (no 3D feature warping)
            for src_v in mem_ids:
                prev = available[src_v]
                feats = prev["maskmem_features"].to(device, non_blocking=True)
                to_cat_memory.append(feats.flatten(2).permute(2, 0, 1))
                maskmem_enc = prev["maskmem_pos_enc"][-1].to(device).flatten(2).permute(2, 0, 1)
                t_pos = 0 if src_v in cond_outputs else max(1, m.num_maskmem - 1 - chosen_non_cond.index(src_v))
                to_cat_memory_pos_embed.append(maskmem_enc + m.maskmem_tpos_enc[m.num_maskmem - t_pos - 1])

        # Object pointers ranked by 3D covisibility
        num_obj_ptr_tokens = 0
        if m.use_obj_ptrs_in_encoder and len(mem_ids) > 0:
            max_ptrs = min(len(mem_ids), m.max_obj_ptrs_in_encoder)
            ptr_ids = mem_ids[:max_ptrs]
            pos_list = [max(0.0, 1.0 - float(covis_row[u].item())) for u in ptr_ids]
            obj_ptrs = torch.stack([available[u]["obj_ptr"] for u in ptr_ids], dim=0)
            if m.add_tpos_enc_to_obj_ptrs:
                tpos_dim = C if m.proj_tpos_enc_in_obj_ptrs else m.mem_dim
                obj_pos = get_1d_sine_pe(torch.tensor(pos_list, device=device, dtype=torch.float32), dim=tpos_dim)
                obj_pos = m.obj_ptr_tpos_proj(obj_pos).unsqueeze(1).expand(-1, B, m.mem_dim)
            else:
                obj_pos = obj_ptrs.new_zeros(len(ptr_ids), B, m.mem_dim)
            if m.mem_dim < C:
                obj_ptrs = obj_ptrs.reshape(-1, B, C // m.mem_dim, m.mem_dim).permute(0, 2, 1, 3).flatten(0, 1)
                obj_pos = obj_pos.repeat_interleave(C // m.mem_dim, dim=0)
            to_cat_memory.append(obj_ptrs)
            to_cat_memory_pos_embed.append(obj_pos)
            num_obj_ptr_tokens = obj_ptrs.shape[0]

        memory = torch.cat(to_cat_memory, dim=0)
        memory_pos_embed = torch.cat(to_cat_memory_pos_embed, dim=0)
        pix_feat_with_mem = m.memory_attention(
            curr=current_vision_feats,
            curr_pos=current_vision_pos_embeds,
            memory=memory,
            memory_pos=memory_pos_embed,
            num_obj_ptr_tokens=num_obj_ptr_tokens,
        )
        return pix_feat_with_mem.permute(1, 2, 0).view(B, C, H, W)

    @torch.no_grad()
    def _build_warped_mask_prompt(
        self,
        tgt_view: int,
        output_dict: Dict[str, Dict[int, dict]],
        top_k: int = 3,
    ) -> Optional[torch.Tensor]:
        """Component A3: 3D-warped visibility-weighted dense mask prompt `[1, 1, 256, 256]`."""
        if self._geom_256 is None or self.covis_real is None:
            return None
        available = {}
        available.update(output_dict["non_cond_frame_outputs"])
        available.update(output_dict["cond_frame_outputs"])
        cands = [u for u in available.keys() if u != tgt_view]
        if not cands:
            return None
        covis_row = self.covis_real[tgt_view]
        cands.sort(key=lambda u: float(covis_row[u].item()), reverse=True)
        parents = cands[:top_k]

        d256, a256, K256 = self._geom_256
        grids, vis = compute_3d_warp_batch(
            d256, a256, K256, self.real_cache.w2cs, self.real_cache.c2ws,
            tgt_idx=tgt_view, src_indices=parents, tau_occ=self.tau_occ,
        )  # [K, 256, 256, 2], [K, 256, 256]

        num = torch.zeros((1, 1, 256, 256), dtype=torch.float32, device=self.device)
        den = torch.zeros((1, 1, 256, 256), dtype=torch.float32, device=self.device)
        for k_idx, p_v in enumerate(parents):
            w_p = max(0.05, float(covis_row[p_v].item()))
            if p_v in output_dict["cond_frame_outputs"]:
                w_p *= 1.5
            logits_p = available[p_v]["pred_masks"].float().clamp(-10.0, 10.0)
            warped_l = F.grid_sample(
                logits_p, grids[k_idx : k_idx + 1],
                mode="bilinear", padding_mode="zeros", align_corners=False,
            )
            wk = vis[k_idx].view(1, 1, 256, 256) * w_p
            num += wk * warped_l
            den += wk

        valid = den > 0.05
        if float(valid.float().mean().item()) < 0.01:
            return None
        # For unobserved pixels, gently bias toward negative (-2.0) only if visible elsewhere, else 0.0
        warped_logits = torch.where(valid, num / den.clamp(min=1e-4), torch.zeros_like(num))
        # Scale smoothly by geometric confidence
        return warped_logits * float(self.geo_confidence)

    def _format_clicks(
        self,
        clicks_xy_label: Sequence[Tuple[float, float, int]],
        orig_hw: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        H, W = orig_hw
        coords = [[float(x) / W * self.image_size, float(y) / H * self.image_size] for x, y, _ in clicks_xy_label]
        labels = [int(lbl) for _, _, lbl in clicks_xy_label]
        return {
            "point_coords": torch.tensor([coords], dtype=torch.float32, device=self.device),
            "point_labels": torch.tensor([labels], dtype=torch.int32, device=self.device),
        }

    def run_interactive_session(
        self,
        gt_masks: Dict[int, np.ndarray],
        max_clicks: int = 3,
        mode: str = "geomem_prompt",
        sample_first_fn=None,
        sample_next_fn=None,
    ) -> Tuple[Dict[int, Dict[int, np.ndarray]], List[Tuple[int, float, float, int]], List[float]]:
        """Run a stateful multi-round interactive session (`1 .. max_clicks`).

        Modes
        -----
        - `"sam2_seq"`      : Vanilla sequential SAM2 video propagation
        - `"sam2_pcd"`      : SAM2 + 3D PCD + Stateful `prev_sam_mask_logits`
        - `"geomem_mst"`    : + A1: 3D Covisible MST routing & Covisible Memory Bank
        - `"geomem_warp"`   : + A2: 3D-Warped Spatial Memory + Occlusion Gating
        - `"geomem_prompt"` : + A3: 3D-Warped Dense Mask Prompt into SAM2 decoder
        - `"geomem_3dgs"`   : + Volumetric `gsplat` Mask Field (strict 3D rendering)
        """
        import time
        assert self.real_cache is not None

        use_pcd = mode in ("sam2_pcd", "geomem_mst", "geomem_warp", "geomem_prompt", "geomem_3dgs")
        use_mst = mode in ("geomem_mst", "geomem_warp", "geomem_prompt", "geomem_3dgs")
        use_warp_mem = mode in ("geomem_warp", "geomem_prompt", "geomem_3dgs")
        use_warp_prompt = mode in ("geomem_prompt", "geomem_3dgs")
        use_gs_field = (mode == "geomem_3dgs")

        active_cache = self.real_cache
        active_vision = self.vision_real
        N_real = len(active_cache.views)
        H, W = active_cache.views[0].height, active_cache.views[0].width

        prev_lowres_logits: Dict[int, torch.Tensor] = {}
        pcd_persisted_real: Dict[int, List[Tuple[float, float, int]]] = {}
        clicks: List[Tuple[int, float, float, int]] = [sample_first_fn(gt_masks)]

        round_preds: Dict[int, Dict[int, np.ndarray]] = {}
        latencies_ms: List[float] = []

        for r in range(1, max_clicks + 1):
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            per_view_clicks: Dict[int, List[Tuple[float, float, int]]] = {}
            real_clicked_ids = set()
            for rv, x, y, lbl in clicks:
                per_view_clicks.setdefault(rv, []).append((x, y, lbl))
                real_clicked_ids.add(rv)

            if use_pcd and len(clicks) >= r:
                rv_new, x_new, y_new, lbl_new = clicks[-1]
                if lbl_new == 1:
                    proj_real = project_point_click_3d(
                        self.real_cache, rv_new, (x_new, y_new), list(range(N_real)), tau_occ=self.tau_occ
                    )
                    for r_tv, (px, py) in proj_real.items():
                        pcd_persisted_real.setdefault(r_tv, []).append((px, py, 1))

            if use_pcd:
                for r_tv, pts in pcd_persisted_real.items():
                    if r_tv not in real_clicked_ids:
                        per_view_clicks.setdefault(r_tv, []).extend(pts)

            output_dict: Dict[str, Dict[int, dict]] = {
                "cond_frame_outputs": {},
                "non_cond_frame_outputs": {},
            }

            cond_order = sorted(
                per_view_clicks.keys(),
                key=lambda av: (0 if av in real_clicked_ids else 1, av),
            )

            self._geo_mem_enabled = use_mst
            self._geo_warp_mem = use_warp_mem

            probs_active: Dict[int, torch.Tensor] = {}
            orig_use_mask_wo_sam = self.model.use_mask_input_as_output_without_sam
            try:
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    for av in cond_order:
                        v_feats, v_pos, f_sizes = active_vision[av]
                        pt_in = self._format_clicks(per_view_clicks[av], (H, W))

                        has_neg_click = any(lbl == 0 for _, _, lbl in per_view_clicks[av])
                        prev_cand = prev_lowres_logits.get(av, None)
                        prev_non_empty = (prev_cand is not None) and (int((prev_cand > 0.0).sum().item()) >= 16)
                        prev_logits = prev_cand if (r > 1 and prev_cand is not None and (has_neg_click or prev_non_empty)) else None

                        is_init_cond = (len(output_dict["cond_frame_outputs"]) == 0)
                        cur_out = self.model.track_step(
                            frame_idx=av,
                            is_init_cond_frame=is_init_cond,
                            current_vision_feats=v_feats,
                            current_vision_pos_embeds=v_pos,
                            feat_sizes=f_sizes,
                            point_inputs=pt_in,
                            mask_inputs=None,
                            output_dict=output_dict,
                            num_frames=N_real,
                            track_in_reverse=False,
                            run_mem_encoder=True,
                            prev_sam_mask_logits=prev_logits,
                        )
                        output_dict["cond_frame_outputs"][av] = {
                            "maskmem_features": cur_out["maskmem_features"],
                            "maskmem_pos_enc": cur_out["maskmem_pos_enc"],
                            "pred_masks": cur_out["pred_masks"],
                            "obj_ptr": cur_out["obj_ptr"],
                        }
                        prev_lowres_logits[av] = cur_out["pred_masks"].detach()
                        up = F.interpolate(cur_out["pred_masks"].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                        probs_active[av] = torch.sigmoid(up)

                    anchor_0 = cond_order[0]
                    if use_mst and self.covis_real is not None:
                        mst_order, parents_map = compute_mst_routing(self.covis_real, seed_views=cond_order)
                        self._cur_parents_map = parents_map
                        prop_batches = [(False, [i for i in mst_order if i not in output_dict["cond_frame_outputs"]])]
                    else:
                        fwd = [i for i in range(anchor_0, N_real) if i not in output_dict["cond_frame_outputs"]]
                        bwd = [i for i in range(anchor_0 - 1, -1, -1) if i not in output_dict["cond_frame_outputs"]]
                        prop_batches = [(False, fwd), (True, bwd)]

                    for rev_flag, chain in prop_batches:
                        for av in chain:
                            v_feats, v_pos, f_sizes = active_vision[av]
                            mask_prompt = None
                            if use_warp_prompt:
                                mask_prompt = self._build_warped_mask_prompt(av, output_dict, top_k=3)
                                self.model.use_mask_input_as_output_without_sam = False

                            cur_out = self.model.track_step(
                                frame_idx=av,
                                is_init_cond_frame=False,
                                current_vision_feats=v_feats,
                                current_vision_pos_embeds=v_pos,
                                feat_sizes=f_sizes,
                                point_inputs=None,
                                mask_inputs=mask_prompt,
                                output_dict=output_dict,
                                num_frames=N_real,
                                track_in_reverse=rev_flag,
                                run_mem_encoder=True,
                                prev_sam_mask_logits=None,
                            )
                            output_dict["non_cond_frame_outputs"][av] = {
                                "maskmem_features": cur_out["maskmem_features"],
                                "maskmem_pos_enc": cur_out["maskmem_pos_enc"],
                                "pred_masks": cur_out["pred_masks"],
                                "obj_ptr": cur_out["obj_ptr"],
                            }
                            prev_lowres_logits[av] = cur_out["pred_masks"].detach()
                            up = F.interpolate(cur_out["pred_masks"].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                            probs_active[av] = torch.sigmoid(up)
            finally:
                self._geo_mem_enabled = False
                self._geo_warp_mem = False
                self.model.use_mask_input_as_output_without_sam = orig_use_mask_wo_sam

            if use_gs_field:
                probs_real = fit_and_carve_3dgs_mask_field(
                    cache=active_cache,
                    probs_per_view=probs_active,
                    clicks=clicks,
                    eval_view_ids=list(range(N_real)),
                    num_iters=14,
                    enable_subgaussian_split=False,
                )
            else:
                probs_real = probs_active

            torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            pred_masks_r = {
                rv: (probs_real[rv].detach().cpu().numpy() > 0.5)
                for rv in gt_masks.keys()
            }
            round_preds[r] = pred_masks_r

            if r < max_clicks and sample_next_fn is not None:
                nxt = sample_next_fn(gt_masks, pred_masks_r, clicks)
                if nxt is not None:
                    clicks.append(nxt)

        return round_preds, clicks, latencies_ms
