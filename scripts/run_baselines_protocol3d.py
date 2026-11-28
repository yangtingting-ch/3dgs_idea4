#!/usr/bin/env python3
"""External 3DGS Segmentation Baselines under Strict Protocol-3D on LERF-Mask.

Evaluates under identical unseen novel-view Protocol-3D (`1 src_view` + `24 lift_views`,
pure `gsplat` rendering onto held-out `test_views`):
1. `flashsplat_seq`    : FlashSplat closed-form 3DGS solver (ECCV'24-style) over `sam2_seq`
2. `flashsplat_geomem` : FlashSplat closed-form 3DGS solver over `geomem_prompt`
3. `voting3d_seq`      : 3D Back-Projection Majority Voting (Gaussian-Grouping/SAGD-style) over `sam2_seq`
4. `voting3d_geomem`   : 3D Back-Projection Majority Voting over `geomem_prompt`
5. `geomem_field`      : Our `geomem_prompt` + Warm-Started Volumetric `gsplat` Mask Field
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import gsplat
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.env_setup import setup_runtime_paths
setup_runtime_paths()

from core.covisibility import compute_mst_routing, project_point_click_3d
from core.evaluator import compute_boundary_iou, compute_iou, load_lerf_scene_gt, max_edt_point, sample_corrective_click
from core.geo_memory_sam2 import GeoMemorySAM2Engine
from core.gs_mask_field import fit_and_carve_3dgs_mask_field, warmstart_gaussian_logits_and_variance
from core.scene_cache import SceneCache, build_static_3dgs_cache, get_lerf_split_views


def _slice_cache(full_cache: SceneCache, indices: List[int], name: str) -> SceneCache:
    return SceneCache(
        scene_name=name,
        views=[full_cache.views[i] for i in indices],
        images_uint8=[full_cache.images_uint8[i] for i in indices],
        renders_rgb=full_cache.renders_rgb[indices],
        depths=full_cache.depths[indices],
        alphas=full_cache.alphas[indices],
        Ks=full_cache.Ks[indices],
        w2cs=full_cache.w2cs[indices],
        c2ws=full_cache.c2ws[indices],
        gaussians=full_cache.gaussians,
    )


def solve_flashsplat_closedform(
    cache: SceneCache,
    probs_per_view: Dict[int, torch.Tensor],
    ex_w2cs: torch.Tensor,
    ex_Ks: torch.Tensor,
    gamma: float = 1.0,
) -> List[torch.Tensor]:
    """FlashSplat closed-form LP solution via single-pass differentiable ray-contribution."""
    gs = cache.gaussians
    device = gs["means"].device
    H, W = cache.views[0].height, cache.views[0].width
    vids = sorted(probs_per_view.keys())
    targets = torch.stack([(probs_per_view[v] > 0.5).float() for v in vids], dim=0)  # [V, H, W]
    signed_w = (1.0 + gamma) * targets - gamma

    grad_c = torch.zeros((gs["means"].shape[0], 1), dtype=torch.float32, device=device)
    c_probe = torch.zeros((gs["means"].shape[0], 1), dtype=torch.float32, device=device, requires_grad=True)
    with torch.enable_grad():
        for i, vid in enumerate(vids):
            ren, _, _ = gsplat.rasterization(
                means=gs["means"], quats=gs["quats"], scales=gs["scales"], opacities=gs["opacities"],
                colors=c_probe, viewmats=cache.w2cs[vid : vid + 1], Ks=cache.Ks[vid : vid + 1],
                width=W, height=H, render_mode="RGB", packed=False,
            )
            obj_v = (ren[0, ..., 0] * signed_w[i]).sum()
            grad_c += torch.autograd.grad(obj_v, c_probe, retain_graph=False)[0].detach()

    fg_bin = (grad_c > 0.0).float()
    with torch.no_grad():
        ex_ren, _, _ = gsplat.rasterization(
            means=gs["means"], quats=gs["quats"], scales=gs["scales"], opacities=gs["opacities"],
            colors=fg_bin, viewmats=ex_w2cs, Ks=ex_Ks,
            width=W, height=H, render_mode="RGB", packed=False,
        )
        return [ex_ren[i, ..., 0].clamp(0.0, 1.0) for i in range(ex_w2cs.shape[0])]


@torch.no_grad()
def solve_3d_voting(
    cache: SceneCache,
    probs_per_view: Dict[int, torch.Tensor],
    ex_w2cs: torch.Tensor,
    ex_Ks: torch.Tensor,
) -> List[torch.Tensor]:
    """Analytical 3D back-projection majority voting (Gaussian-Grouping/SAGD-style)."""
    gs = cache.gaussians
    device = gs["means"].device
    H, W = cache.views[0].height, cache.views[0].width
    vids = sorted(probs_per_view.keys())
    target_stack = torch.stack([(probs_per_view[v] > 0.5).float() for v in vids], dim=0)
    vw = torch.ones(len(vids), dtype=torch.float32, device=device)
    init_logits, _, _ = warmstart_gaussian_logits_and_variance(
        gs["means"], cache.depths[vids], target_stack, cache.Ks[vids], cache.w2cs[vids], vw, scales=gs["scales"]
    )
    fg_bin = (init_logits > 0.0).float()
    ex_ren, _, _ = gsplat.rasterization(
        means=gs["means"], quats=gs["quats"], scales=gs["scales"], opacities=gs["opacities"],
        colors=fg_bin, viewmats=ex_w2cs, Ks=ex_Ks,
        width=W, height=H, render_mode="RGB", packed=False,
    )
    return [ex_ren[i, ..., 0].clamp(0.0, 1.0) for i in range(ex_w2cs.shape[0])]


def run_2d_frontend(
    engine: GeoMemorySAM2Engine,
    active_cache: SceneCache,
    active_vision: Dict[int, tuple],
    clicks: List[tuple],
    prev_lowres_logits: Dict[int, torch.Tensor],
    r: int,
    frontend_type: str,
) -> Dict[int, torch.Tensor]:
    N_real = len(active_cache.views)
    H, W = active_cache.views[0].height, active_cache.views[0].width
    use_geomem = (frontend_type == "geomem_prompt")

    per_view_clicks: Dict[int, List[tuple]] = {}
    for rv, x, y, lbl in clicks:
        per_view_clicks.setdefault(rv, []).append((x, y, lbl))
    if use_geomem and r == 1:
        proj_real = project_point_click_3d(active_cache, 0, (clicks[0][1], clicks[0][2]), list(range(1, N_real)), tau_occ=engine.tau_occ)
        for r_tv, (px, py) in proj_real.items():
            per_view_clicks.setdefault(r_tv, []).append((px, py, 1))

    output_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
    cond_order = sorted(per_view_clicks.keys(), key=lambda av: (0 if av == 0 else 1, av))
    probs_active: Dict[int, torch.Tensor] = {}

    engine._geo_mem_enabled = use_geomem
    engine._geo_warp_mem = use_geomem
    orig_flag = engine.model.use_mask_input_as_output_without_sam
    try:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for av in cond_order:
                v_feats, v_pos, f_sizes = active_vision[av]
                pt_in = engine._format_clicks(per_view_clicks[av], (H, W))
                has_neg = any(lbl == 0 for _, _, lbl in per_view_clicks[av])
                prev_cand = prev_lowres_logits.get(av, None)
                prev_l = prev_cand if (r > 1 and prev_cand is not None and (has_neg or int((prev_cand > 0.0).sum().item()) >= 16)) else None
                cur_out = engine.model.track_step(
                    frame_idx=av, is_init_cond_frame=(len(output_dict["cond_frame_outputs"]) == 0),
                    current_vision_feats=v_feats, current_vision_pos_embeds=v_pos, feat_sizes=f_sizes,
                    point_inputs=pt_in, mask_inputs=None, output_dict=output_dict,
                    num_frames=N_real, track_in_reverse=False, run_mem_encoder=True, prev_sam_mask_logits=prev_l,
                )
                output_dict["cond_frame_outputs"][av] = {
                    "maskmem_features": cur_out["maskmem_features"], "maskmem_pos_enc": cur_out["maskmem_pos_enc"],
                    "pred_masks": cur_out["pred_masks"], "obj_ptr": cur_out["obj_ptr"],
                }
                prev_lowres_logits[av] = cur_out["pred_masks"].detach()
                probs_active[av] = torch.sigmoid(F.interpolate(cur_out["pred_masks"].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0])

            anchor_0 = cond_order[0]
            if use_geomem and engine.covis_real is not None:
                mst_order, _ = compute_mst_routing(engine.covis_real, seed_views=cond_order)
                prop_batches = [(False, [i for i in mst_order if i not in output_dict["cond_frame_outputs"]])]
            else:
                fwd = [i for i in range(anchor_0, N_real) if i not in output_dict["cond_frame_outputs"]]
                bwd = [i for i in range(anchor_0 - 1, -1, -1) if i not in output_dict["cond_frame_outputs"]]
                prop_batches = [(False, fwd), (True, bwd)]

            for rev_flag, chain in prop_batches:
                for av in chain:
                    v_feats, v_pos, f_sizes = active_vision[av]
                    mask_prompt = None
                    if use_geomem:
                        mask_prompt = engine._build_warped_mask_prompt(av, output_dict, top_k=3)
                        engine.model.use_mask_input_as_output_without_sam = False
                    cur_out = engine.model.track_step(
                        frame_idx=av, is_init_cond_frame=False,
                        current_vision_feats=v_feats, current_vision_pos_embeds=v_pos, feat_sizes=f_sizes,
                        point_inputs=None, mask_inputs=mask_prompt, output_dict=output_dict,
                        num_frames=N_real, track_in_reverse=rev_flag, run_mem_encoder=True, prev_sam_mask_logits=None,
                    )
                    output_dict["non_cond_frame_outputs"][av] = {
                        "maskmem_features": cur_out["maskmem_features"], "maskmem_pos_enc": cur_out["maskmem_pos_enc"],
                        "pred_masks": cur_out["pred_masks"], "obj_ptr": cur_out["obj_ptr"],
                    }
                    prev_lowres_logits[av] = cur_out["pred_masks"].detach()
                    probs_active[av] = torch.sigmoid(F.interpolate(cur_out["pred_masks"].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0])
    finally:
        engine._geo_mem_enabled = False
        engine._geo_warp_mem = False
        engine.model.use_mask_input_as_output_without_sam = orig_flag

    return probs_active


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/data/datasets/3dgs_dataset/lerf_mask/data/lerf_mask"))
    parser.add_argument("--ckpt-root", type=Path, default=Path("/data/datasets/3dgs_dataset/lerf_mask/checkpoint/lerf_mask"))
    parser.add_argument("--scenes", nargs="+", default=["figurines", "ramen", "teatime"])
    parser.add_argument("--n-lift-views", type=int, default=24)
    parser.add_argument("--out-json", type=Path, default=ROOT / "outputs" / "lerf_baselines_protocol3d.json")
    args = parser.parse_args()

    METHODS = ["flashsplat_seq", "voting3d_seq", "flashsplat_geomem", "voting3d_geomem", "geomem_field"]
    engine = GeoMemorySAM2Engine(device="cuda")
    all_res = {}

    for sc in args.scenes:
        scene_data_dir = args.data_root / sc
        ply_path = args.ckpt_root / sc / "point_cloud" / "iteration_30000" / "point_cloud.ply"
        train_views, all_test_views = get_lerf_split_views(scene_data_dir)
        annotated_tv_ids, class_gt = load_lerf_scene_gt(scene_data_dir)
        ann_test_views = [all_test_views[i] for i in annotated_tv_ids]
        lift_idx = np.linspace(0, len(train_views) - 1, min(args.n_lift_views, len(train_views))).round().astype(int)
        combined_views = ann_test_views + [train_views[i] for i in lift_idx]
        train_slot_ids = list(range(len(ann_test_views), len(combined_views)))
        full_cache = build_static_3dgs_cache(sc, combined_views, ply_path, device="cuda")

        agg = {m: {r: {"iou": [], "biou": []} for r in (1, 2, 3)} for m in METHODS}
        bound_for_src = {}

        for cls_name, gt_masks in sorted(class_gt.items()):
            src_slot = next((v for v in sorted(gt_masks.keys()) if gt_masks[v].sum() >= 10), 0)
            unseen_slots = [v for v in sorted(gt_masks.keys()) if v != src_slot]
            if not unseen_slots:
                continue
            if src_slot not in bound_for_src:
                bound_for_src.clear()
                torch.cuda.empty_cache()
                sub_cache = _slice_cache(full_cache, [src_slot] + train_slot_ids, f"{sc}_src{src_slot}")
                engine.bind_scene(sub_cache)
                bound_for_src[src_slot] = (engine.real_cache, engine.vision_real, engine.covis_real, engine.geo_confidence, engine._geom_64, engine._geom_256)
            else:
                engine.real_cache, engine.vision_real, engine.covis_real, engine.geo_confidence, engine._geom_64, engine._geom_256 = bound_for_src[src_slot]

            pt0 = max_edt_point(gt_masks[src_slot])
            ex_w2cs, ex_Ks = full_cache.w2cs[unseen_slots], full_cache.Ks[unseen_slots]

            for fe_type in ("sam2_seq", "geomem_prompt"):
                clicks = [(0, pt0[0], pt0[1], 1)]
                prev_lowres: Dict[int, torch.Tensor] = {}
                for r in (1, 2, 3):
                    probs_active = run_2d_frontend(engine, engine.real_cache, engine.vision_real, clicks, prev_lowres, r, fe_type)
                    if fe_type == "sam2_seq":
                        pairs = [
                            ("flashsplat_seq", solve_flashsplat_closedform(engine.real_cache, probs_active, ex_w2cs, ex_Ks)),
                            ("voting3d_seq", solve_3d_voting(engine.real_cache, probs_active, ex_w2cs, ex_Ks)),
                        ]
                    else:
                        p_fs = solve_flashsplat_closedform(engine.real_cache, probs_active, ex_w2cs, ex_Ks)
                        p_vt = solve_3d_voting(engine.real_cache, probs_active, ex_w2cs, ex_Ks)
                        p_fld = fit_and_carve_3dgs_mask_field(
                            cache=engine.real_cache, probs_per_view=probs_active, clicks=clicks,
                            eval_view_ids=[0], num_iters=14, enable_subgaussian_split=False,
                            extra_eval_cameras=(ex_w2cs, ex_Ks),
                        )["_extra"]
                        pairs = [("flashsplat_geomem", p_fs), ("voting3d_geomem", p_vt), ("geomem_field", p_fld)]

                    for m_name, preds in pairs:
                        ious = [compute_iou(gt_masks[u], (preds[ui].detach().cpu().numpy() > 0.5)) for ui, u in enumerate(unseen_slots)]
                        bious = [compute_boundary_iou(gt_masks[u], (preds[ui].detach().cpu().numpy() > 0.5)) for ui, u in enumerate(unseen_slots)]
                        agg[m_name][r]["iou"].append(float(np.mean(ious)))
                        agg[m_name][r]["biou"].append(float(np.mean(bious)))

                    if r < 3:
                        src_pred = {0: (probs_active[0].detach().cpu().numpy() > 0.5)}
                        nxt = sample_corrective_click({0: gt_masks[src_slot]}, src_pred, clicks, candidate_views=[0])
                        if nxt is not None:
                            clicks.append(nxt)

        all_res[sc] = {}
        print(f"\n[{sc}] External Baselines Protocol-3D:")
        for m in METHODS:
            s = {f"mIoU@{r}": round(float(np.mean(agg[m][r]["iou"])) * 100.0, 2) for r in (1, 2, 3)}
            s.update({f"BIoU@{r}": round(float(np.mean(agg[m][r]["biou"])) * 100.0, 2) for r in (1, 2, 3)})
            all_res[sc][m] = s
            print(f"  {m:<18s} | mIoU@1={s['mIoU@1']:5.2f} @2={s['mIoU@2']:5.2f} @3={s['mIoU@3']:5.2f} | BIoU@3={s['BIoU@3']:5.2f}")

    overall = {}
    print("\n" + "=" * 84)
    print("EXTERNAL BASELINES PROTOCOL-3D OVERALL AVERAGE:")
    for m in METHODS:
        overall[m] = {k: round(float(np.mean([all_res[sc][m][k] for sc in args.scenes])), 2) for k in ["mIoU@1", "mIoU@2", "mIoU@3", "BIoU@3"]}
        s = overall[m]
        print(f"  {m:<18s} | mIoU@1={s['mIoU@1']:5.2f} @2={s['mIoU@2']:5.2f} @3={s['mIoU@3']:5.2f} | BIoU@3={s['BIoU@3']:5.2f}")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"per_scene": all_res, "overall": overall}, indent=2), encoding="utf-8")
    print(f"Saved to {args.out_json}")


if __name__ == "__main__":
    main()
