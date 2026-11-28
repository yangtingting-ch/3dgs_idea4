#!/usr/bin/env python3
"""Protocol-3D Benchmark & Direction-A Ablation on LERF-Mask (Zero Test-Set Leakage).

Protocol-3D:
- User clicks (1/2/3 rounds) are placed ONLY on a single source view `src_view`.
- `GeoMemorySAM2Engine` is bound to a `sub_cache` containing ONLY `[src_view] + N_lift unlabeled train_views`
  (unseen held-out `test_views` are completely absent from `sub_cache`, SAM2, and fitting!).
- Evaluates progressive Direction-A modes (`sam2_seq`, `sam2_pcd`, `geomem_mst`, `geomem_warp`, `geomem_prompt`),
  each lifted into a 3DGS mask field and evaluated purely via `gsplat.rasterization` onto unseen `test_views`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.env_setup import setup_runtime_paths
setup_runtime_paths()

from core.covisibility import compute_mst_routing, project_point_click_3d
from core.evaluator import (
    compute_boundary_iou,
    compute_iou,
    load_lerf_scene_gt,
    max_edt_point,
    sample_corrective_click,
)
from core.geo_memory_sam2 import GeoMemorySAM2Engine
from core.gs_mask_field import fit_and_carve_3dgs_mask_field
from core.scene_cache import SceneCache, build_static_3dgs_cache, get_lerf_split_views


MODES = ["sam2_seq", "sam2_pcd", "geomem_mst", "geomem_warp", "geomem_prompt"]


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


def evaluate_scene_novel_view(
    engine: GeoMemorySAM2Engine,
    scene_name: str,
    data_root: Path,
    ckpt_root: Path,
    n_lift_views: int = 24,
    max_clicks: int = 3,
    modes: List[str] = MODES,
) -> Dict[str, dict]:
    scene_data_dir = data_root / scene_name
    ply_path = ckpt_root / scene_name / "point_cloud" / "iteration_30000" / "point_cloud.ply"

    train_views, all_test_views = get_lerf_split_views(scene_data_dir)
    annotated_tv_ids, class_gt = load_lerf_scene_gt(scene_data_dir)
    ann_test_views = [all_test_views[i] for i in annotated_tv_ids]

    lift_idx = np.linspace(0, len(train_views) - 1, min(n_lift_views, len(train_views))).round().astype(int)
    lift_views = [train_views[i] for i in lift_idx]

    combined_views = ann_test_views + lift_views
    n_ann = len(ann_test_views)
    train_slot_ids = list(range(n_ann, len(combined_views)))

    full_cache = build_static_3dgs_cache(
        scene_name=scene_name,
        views=combined_views,
        ply_path=ply_path,
        device=str(engine.device),
    )

    agg = {m: {r: {"iou": [], "biou": []} for r in range(1, max_clicks + 1)} for m in modes}
    bound_for_src = {}

    for cls_name, gt_masks in sorted(class_gt.items()):
        src_slot = next((v for v in sorted(gt_masks.keys()) if gt_masks[v].sum() >= 10), 0)
        unseen_slots = [v for v in sorted(gt_masks.keys()) if v != src_slot]
        if len(unseen_slots) == 0:
            continue

        if src_slot not in bound_for_src:
            bound_for_src.clear()
            torch.cuda.empty_cache()
            sub_indices = [src_slot] + train_slot_ids
            sub_cache = _slice_cache(full_cache, sub_indices, f"{scene_name}_src{src_slot}")
            engine.bind_scene(sub_cache)
            bound_for_src[src_slot] = (
                engine.real_cache, engine.orbit_cache, engine.real_to_orbit,
                engine.vision_real, engine.vision_orbit, engine.covis_real,
                engine.geo_confidence, engine._geom_64, engine._geom_256,
            )
        else:
            (
                engine.real_cache, engine.orbit_cache, engine.real_to_orbit,
                engine.vision_real, engine.vision_orbit, engine.covis_real,
                engine.geo_confidence, engine._geom_64, engine._geom_256,
            ) = bound_for_src[src_slot]

        active_cache = engine.real_cache
        active_vision = engine.vision_real
        N_real = len(active_cache.views)
        H, W = active_cache.views[0].height, active_cache.views[0].width

        pt0 = max_edt_point(gt_masks[src_slot])
        ex_w2cs = full_cache.w2cs[unseen_slots]
        ex_Ks = full_cache.Ks[unseen_slots]

        for mode in modes:
            use_pcd = mode in ("sam2_pcd", "geomem_mst", "geomem_warp", "geomem_prompt")
            use_mst = mode in ("geomem_mst", "geomem_warp", "geomem_prompt")
            use_warp_mem = mode in ("geomem_warp", "geomem_prompt")
            use_warp_prompt = (mode == "geomem_prompt")

            clicks = [(0, pt0[0], pt0[1], 1)]
            prev_lowres_logits: Dict[int, torch.Tensor] = {}

            for r in range(1, max_clicks + 1):
                per_view_clicks: Dict[int, List[tuple]] = {}
                for rv, x, y, lbl in clicks:
                    per_view_clicks.setdefault(rv, []).append((x, y, lbl))

                if use_pcd and r == 1:
                    proj_real = project_point_click_3d(
                        active_cache, 0, (pt0[0], pt0[1]), list(range(1, N_real)), tau_occ=engine.tau_occ
                    )
                    for r_tv, (px, py) in proj_real.items():
                        per_view_clicks.setdefault(r_tv, []).append((px, py, 1))

                output_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
                cond_order = sorted(per_view_clicks.keys(), key=lambda av: (0 if av == 0 else 1, av))
                probs_active: Dict[int, torch.Tensor] = {}

                engine._geo_mem_enabled = use_mst
                engine._geo_warp_mem = use_warp_mem
                orig_use_mask_wo_sam = engine.model.use_mask_input_as_output_without_sam
                try:
                    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        for av in cond_order:
                            v_feats, v_pos, f_sizes = active_vision[av]
                            pt_in = engine._format_clicks(per_view_clicks[av], (H, W))
                            has_neg = any(lbl == 0 for _, _, lbl in per_view_clicks[av])
                            prev_cand = prev_lowres_logits.get(av, None)
                            prev_non_empty = (prev_cand is not None) and (int((prev_cand > 0.0).sum().item()) >= 16)
                            prev_logits = prev_cand if (r > 1 and prev_cand is not None and (has_neg or prev_non_empty)) else None

                            cur_out = engine.model.track_step(
                                frame_idx=av,
                                is_init_cond_frame=(len(output_dict["cond_frame_outputs"]) == 0),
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
                        if use_mst and engine.covis_real is not None:
                            mst_order, parents_map = compute_mst_routing(engine.covis_real, seed_views=cond_order)
                            engine._cur_parents_map = parents_map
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
                                    mask_prompt = engine._build_warped_mask_prompt(av, output_dict, top_k=3)
                                    engine.model.use_mask_input_as_output_without_sam = False

                                cur_out = engine.model.track_step(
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
                    engine._geo_mem_enabled = False
                    engine._geo_warp_mem = False
                    engine.model.use_mask_input_as_output_without_sam = orig_use_mask_wo_sam

                p_3d = fit_and_carve_3dgs_mask_field(
                    cache=active_cache,
                    probs_per_view=probs_active,
                    clicks=clicks,
                    eval_view_ids=[0],
                    num_iters=14,
                    enable_subgaussian_split=False,
                    extra_eval_cameras=(ex_w2cs, ex_Ks),
                )

                ious = [compute_iou(gt_masks[u], (p_3d["_extra"][ui].detach().cpu().numpy() > 0.5)) for ui, u in enumerate(unseen_slots)]
                bious = [compute_boundary_iou(gt_masks[u], (p_3d["_extra"][ui].detach().cpu().numpy() > 0.5)) for ui, u in enumerate(unseen_slots)]
                agg[mode][r]["iou"].append(float(np.mean(ious)))
                agg[mode][r]["biou"].append(float(np.mean(bious)))

                if r < max_clicks:
                    src_pred = {0: (p_3d[0].detach().cpu().numpy() > 0.5)}
                    nxt = sample_corrective_click({0: gt_masks[src_slot]}, src_pred, clicks, candidate_views=[0])
                    if nxt is not None:
                        clicks.append(nxt)

    out = {}
    print(f"\n[{scene_name}] Protocol-3D Unseen Novel-View Pure-3DGS (LiftViews={n_lift_views}, Classes={len(class_gt)})")
    for mode in modes:
        s = {}
        for r in range(1, max_clicks + 1):
            s[f"unseen_mIoU@{r}"] = round(float(np.mean(agg[mode][r]["iou"])) * 100.0, 2)
            s[f"unseen_BIoU@{r}"] = round(float(np.mean(agg[mode][r]["biou"])) * 100.0, 2)
        out[mode] = s
        print(
            f"  {mode:<16s} | Unseen mIoU@1={s['unseen_mIoU@1']:5.2f}  @2={s['unseen_mIoU@2']:5.2f}  @3={s['unseen_mIoU@3']:5.2f} "
            f"| Unseen BIoU@1={s['unseen_BIoU@1']:5.2f}  @3={s['unseen_BIoU@3']:5.2f}"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/data/datasets/3dgs_dataset/lerf_mask/data/lerf_mask"))
    parser.add_argument("--ckpt-root", type=Path, default=Path("/data/datasets/3dgs_dataset/lerf_mask/checkpoint/lerf_mask"))
    parser.add_argument("--sam2-ckpt", type=str, default="/data/ytt/idea4/checkpoints/sam2_hiera_large.pt")
    parser.add_argument("--scenes", nargs="+", default=["figurines", "ramen", "teatime"])
    parser.add_argument("--modes", nargs="+", default=MODES)
    parser.add_argument("--n-lift-views", type=int, default=24)
    parser.add_argument("--out-json", type=Path, default=ROOT / "outputs" / "lerf_protocol3d_geomem.json")
    args = parser.parse_args()

    engine = GeoMemorySAM2Engine(ckpt_path=args.sam2_ckpt, device="cuda")
    all_res = {}
    for sc in args.scenes:
        all_res[sc] = evaluate_scene_novel_view(
            engine, sc, args.data_root, args.ckpt_root, n_lift_views=args.n_lift_views, modes=args.modes
        )

    overall = {}
    print("\n" + "=" * 88)
    print("PROTOCOL-3D OVERALL UNSEEN NOVEL-VIEW PURE-3DGS AVERAGE:")
    for mode in args.modes:
        overall[mode] = {
            k: round(float(np.mean([all_res[sc][mode][k] for sc in args.scenes])), 2)
            for k in ["unseen_mIoU@1", "unseen_mIoU@2", "unseen_mIoU@3", "unseen_BIoU@1", "unseen_BIoU@3"]
        }
        s = overall[mode]
        print(
            f"  {mode:<16s} | Unseen mIoU@1={s['unseen_mIoU@1']:5.2f}  @2={s['unseen_mIoU@2']:5.2f}  @3={s['unseen_mIoU@3']:5.2f} "
            f"| Unseen BIoU@1={s['unseen_BIoU@1']:5.2f}  @3={s['unseen_BIoU@3']:5.2f}"
        )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"protocol": "Protocol-3D", "per_scene": all_res, "overall": overall}, indent=2), encoding="utf-8")
    print(f"Saved to {args.out_json}")


if __name__ == "__main__":
    main()
