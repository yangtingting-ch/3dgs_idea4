#!/usr/bin/env python3
"""360° Wide-Baseline Evaluation on Mip-NeRF360 (`garden`, `kitchen`, `bonsai`).

Trains static 3DGS on `images_4` training split (`i % 8 != 0`) using `gsplat`
(cached to `checkpoints/mipnerf360/<scene>/point_cloud.ply`), then evaluates
Protocol-3D interactive segmentation on held-out `test_views` (`i % 8 == 0`)
against independent per-view SAM2-Image pseudo-GT on prominent foreground objects.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import gsplat
from gsplat.strategy import DefaultStrategy
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.env_setup import setup_runtime_paths
setup_runtime_paths()

from sam2.sam2_image_predictor import SAM2ImagePredictor

from core.covisibility import compute_mst_routing, project_point_click_3d
from core.evaluator import compute_boundary_iou, compute_iou, max_edt_point, sample_corrective_click
from core.geo_memory_sam2 import GeoMemorySAM2Engine
from core.gs_mask_field import fit_and_carve_3dgs_mask_field
from core.scene_cache import CameraView, SceneCache, build_static_3dgs_cache, read_colmap_cameras_and_images
from scripts.prepare_nvos_3dgs import _save_3dgs_ply


def _read_colmap_points3d_ply(ply_path: Path):
    with open(ply_path, "rb") as f:
        header = []
        while True:
            ln = f.readline().decode("ascii", errors="ignore").strip()
            header.append(ln)
            if ln == "end_header":
                break
        offset = f.tell()
    num_v, props = 0, []
    tmap = {"float": "<f4", "double": "<f8", "uchar": "<u1", "int": "<i4"}
    for ln in header:
        ps = ln.split()
        if len(ps) >= 3 and ps[0] == "element" and ps[1] == "vertex":
            num_v = int(ps[2])
        elif len(ps) >= 3 and ps[0] == "property":
            props.append((ps[2], tmap[ps[1]]))
    with open(ply_path, "rb") as f:
        f.seek(offset)
        arr = np.fromfile(f, dtype=np.dtype(props), count=num_v)
    return np.stack([arr["x"], arr["y"], arr["z"]], axis=-1).astype(np.float32), np.stack([arr["red"], arr["green"], arr["blue"]], axis=-1).astype(np.float32) / 255.0


MODES = ["sam2_seq", "sam2_pcd", "geomem_mst", "geomem_warp", "geomem_prompt"]


def ensure_360_static_3dgs(scene_dir: Path, out_ply: Path, num_iters: int = 2500) -> Tuple[List[CameraView], List[CameraView]]:
    all_views = read_colmap_cameras_and_images(scene_dir / "sparse" / "0", scene_dir / "images_4")
    train_views = [v for i, v in enumerate(all_views) if i % 8 != 0]
    test_views = [v for i, v in enumerate(all_views) if i % 8 == 0]
    for i, v in enumerate(train_views):
        v.view_id = i
    for i, v in enumerate(test_views):
        v.view_id = i

    if out_ply.is_file():
        return train_views, test_views

    print(f"[{scene_dir.name}] Training static 3DGS ({len(train_views)} train views, {num_iters} iters)...")
    device = "cuda"
    H, W = train_views[0].height, train_views[0].width
    pts_path = scene_dir / "sparse" / "0" / "points3D.ply"
    if pts_path.is_file():
        xyz, rgb = _read_colmap_points3d_ply(pts_path)
    else:
        # Read points3D.bin
        import struct
        xyz_l, rgb_l = [], []
        with open(scene_dir / "sparse" / "0" / "points3D.bin", "rb") as f:
            n_pts = struct.unpack("<Q", f.read(8))[0]
            for _ in range(n_pts):
                _pid = struct.unpack("<Q", f.read(8))[0]
                xyz_l.append(struct.unpack("<ddd", f.read(24)))
                rgb_l.append(struct.unpack("<BBB", f.read(3)))
                _err = struct.unpack("<d", f.read(8))[0]
                track_len = struct.unpack("<Q", f.read(8))[0]
                f.seek(8 * track_len, 1)
        xyz = np.array(xyz_l, dtype=np.float32)
        rgb = np.array(rgb_l, dtype=np.float32) / 255.0

    if len(xyz) > 120000:
        idx = np.random.choice(len(xyz), 120000, replace=False)
        xyz, rgb = xyz[idx], rgb[idx]

    means_init = torch.from_numpy(xyz).to(device)
    d2 = torch.cdist(means_init[:min(2000, len(xyz))], means_init[:min(2000, len(xyz))])
    d2.fill_diagonal_(1e9)
    med_d = float(d2.min(dim=-1).values.median().item())
    scales_init = torch.full((len(xyz), 3), np.log(max(med_d * 0.5, 1e-3)), dtype=torch.float32, device=device)
    quats_init = torch.zeros((len(xyz), 4), dtype=torch.float32, device=device); quats_init[:, 0] = 1.0
    opac_init = torch.full((len(xyz),), -1.0, dtype=torch.float32, device=device)
    sh0_init = ((torch.from_numpy(rgb).to(device) - 0.5) / 0.28209479177387814).unsqueeze(1)

    train_Ks = torch.tensor(np.stack([v.K for v in train_views]), dtype=torch.float32, device=device)
    train_w2cs = torch.tensor(np.stack([v.w2c for v in train_views]), dtype=torch.float32, device=device)
    train_imgs = [torch.from_numpy(np.array(Image.open(v.image_path).convert("RGB"), dtype=np.float32) / 255.0).to(device) for v in train_views]

    cam_centers = torch.linalg.inv(train_w2cs)[:, :3, 3]
    scene_scale = max(1.0, float((cam_centers - cam_centers.mean(dim=0)).norm(dim=-1).max().item() * 1.1))

    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(means_init),
        "scales": torch.nn.Parameter(scales_init),
        "quats": torch.nn.Parameter(quats_init),
        "opacities": torch.nn.Parameter(opac_init),
        "sh0": torch.nn.Parameter(sh0_init),
    })
    optimizers = {
        "means": torch.optim.Adam([params["means"]], lr=1.6e-4 * scene_scale),
        "scales": torch.optim.Adam([params["scales"]], lr=5e-3),
        "quats": torch.optim.Adam([params["quats"]], lr=1e-3),
        "opacities": torch.optim.Adam([params["opacities"]], lr=5e-2),
        "sh0": torch.optim.Adam([params["sh0"]], lr=2.5e-3),
    }
    strategy = DefaultStrategy(refine_start_iter=300, refine_stop_iter=1500, reset_every=5000, refine_every=100, verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    for step in range(num_iters):
        vi = int(np.random.randint(0, len(train_imgs)))
        for o in optimizers.values():
            o.zero_grad(set_to_none=True)
        ren, _, info = gsplat.rasterization(
            means=params["means"], quats=F.normalize(params["quats"], dim=-1),
            scales=torch.exp(params["scales"]), opacities=torch.sigmoid(params["opacities"]),
            colors=params["sh0"], viewmats=train_w2cs[vi : vi + 1], Ks=train_Ks[vi : vi + 1],
            width=W, height=H, sh_degree=0, render_mode="RGB", packed=False,
        )
        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss = F.l1_loss(ren[0].clamp(0.0, 1.0), train_imgs[vi])
        loss.backward()
        for o in optimizers.values():
            o.step()
        strategy.step_post_backward(params, optimizers, state, step, info)

    with torch.no_grad():
        psnrs = []
        for i in range(0, len(train_imgs), max(1, len(train_imgs) // 10)):
            ren, _, _ = gsplat.rasterization(
                means=params["means"], quats=F.normalize(params["quats"], dim=-1),
                scales=torch.exp(params["scales"]), opacities=torch.sigmoid(params["opacities"]),
                colors=params["sh0"], viewmats=train_w2cs[i : i + 1], Ks=train_Ks[i : i + 1],
                width=W, height=H, sh_degree=0, render_mode="RGB", packed=False,
            )
            mse = F.mse_loss(ren[0].clamp(0.0, 1.0), train_imgs[i]).item()
            psnrs.append(-10.0 * np.log10(max(mse, 1e-8)))
    print(f"  [{scene_dir.name}] N_gs={params['means'].shape[0]} | TrainPSNR={np.mean(psnrs):.2f} dB")
    _save_3dgs_ply(out_ply, params)
    return train_views, test_views


def build_pseudo_gt_objects(
    engine: GeoMemorySAM2Engine,
    train_cache: SceneCache,
    test_cache: SceneCache,
    n_objects: int = 2,
) -> List[Tuple[Tuple[float, float], Dict[int, np.ndarray], np.ndarray]]:
    """Use central 3D-projected points on view 0 + independent SAM2ImagePredictor on test views as pseudo-GT."""
    H, W = train_cache.views[0].height, train_cache.views[0].width
    predictor = SAM2ImagePredictor(engine.model)

    # Candidate anchor clicks near center of view 0
    cand_pts = [(W * 0.50, H * 0.52), (W * 0.38, H * 0.48), (W * 0.62, H * 0.48)]
    objs = []
    for cx, cy in cand_pts:
        if len(objs) >= n_objects:
            break
        # Project 3D point from view 0 to test views
        d0 = float(train_cache.depths[0, int(cy), int(cx)].item())
        if d0 <= 1e-3:
            continue
        pix = torch.tensor([cx, cy, 1.0], dtype=torch.float32, device=train_cache.depths.device)
        cam_pt = (torch.linalg.inv(train_cache.Ks[0]) @ pix) * d0
        world_pt_h = train_cache.c2ws[0] @ torch.cat([cam_pt, torch.ones(1, device=cam_pt.device)])

        predictor.set_image(train_cache.images_uint8[0])
        m0, sc0, _ = predictor.predict(point_coords=np.array([[cx, cy]]), point_labels=np.array([1]), multimask_output=True)
        src_mask = m0[int(np.argmax(sc0))] > 0.5
        if src_mask.mean() < 0.01 or src_mask.mean() > 0.45:
            continue

        test_gt = {}
        for tv in range(len(test_cache.views)):
            cp = (test_cache.w2cs[tv] @ world_pt_h)[:3]
            z = float(cp[2].item())
            if z <= 1e-3:
                continue
            uv = test_cache.Ks[tv] @ cp
            u, v = float(uv[0].item() / z), float(uv[1].item() / z)
            iu, iv = int(round(u)), int(round(v))
            if 0 <= iu < W and 0 <= iv < H:
                d_tv = float(test_cache.depths[tv, iv, iu].item())
                if d_tv > 1e-3 and abs(z - d_tv) / d_tv <= 0.10:
                    predictor.set_image(test_cache.images_uint8[tv])
                    mt, sct, _ = predictor.predict(point_coords=np.array([[u, v]]), point_labels=np.array([1]), multimask_output=True)
                    test_gt[tv] = mt[int(np.argmax(sct))] > 0.5
        if len(test_gt) >= 3:
            objs.append(((cx, cy), test_gt, src_mask))
    return objs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/data/datasets/3dgs_dataset/mipnerf360"))
    parser.add_argument("--ckpt-root", type=Path, default=ROOT / "checkpoints" / "mipnerf360")
    parser.add_argument("--scenes", nargs="+", default=["garden", "kitchen", "bonsai"])
    parser.add_argument("--n-lift-views", type=int, default=24)
    parser.add_argument("--max-clicks", type=int, default=3)
    parser.add_argument("--out-json", type=Path, default=ROOT / "outputs" / "mipnerf360_protocol3d.json")
    args = parser.parse_args()

    engine = GeoMemorySAM2Engine(device="cuda")
    all_res = {}

    for sc in args.scenes:
        sc_dir = args.data_root / sc
        ply_path = args.ckpt_root / sc / "point_cloud.ply"
        train_views_all, test_views_all = ensure_360_static_3dgs(sc_dir, ply_path)

        pick_tr = np.linspace(0, len(train_views_all) - 1, min(args.n_lift_views, len(train_views_all))).round().astype(int)
        sub_train_views = [train_views_all[i] for i in pick_tr]
        for i, v in enumerate(sub_train_views):
            v.view_id = i
        pick_te = np.linspace(0, len(test_views_all) - 1, min(8, len(test_views_all))).round().astype(int)
        sub_test_views = [test_views_all[i] for i in pick_te]
        for i, v in enumerate(sub_test_views):
            v.view_id = i

        train_cache = build_static_3dgs_cache(sc, sub_train_views, ply_path, device="cuda", use_gt_images_for_sam=True)
        test_cache = build_static_3dgs_cache(sc + "_test", sub_test_views, ply_path, device="cuda", use_gt_images_for_sam=True)

        objs = build_pseudo_gt_objects(engine, train_cache, test_cache, n_objects=2)
        print(f"\n[{sc} 360°] LiftViews={len(sub_train_views)} | HeldOutTest={len(sub_test_views)} | Objects={len(objs)}")
        if len(objs) == 0:
            continue

        engine.bind_scene(train_cache)
        N_real = len(train_cache.views)
        H, W = train_cache.views[0].height, train_cache.views[0].width
        agg = {m: {r: {"iou": [], "biou": []} for r in range(1, args.max_clicks + 1)} for m in MODES}

        for (cx, cy), test_gt, src_mask in objs:
            unseen_ids = sorted(test_gt.keys())
            ex_w2cs = test_cache.w2cs[unseen_ids]
            ex_Ks = test_cache.Ks[unseen_ids]

            for mode in MODES:
                use_pcd = mode in ("sam2_pcd", "geomem_mst", "geomem_warp", "geomem_prompt")
                use_mst = mode in ("geomem_mst", "geomem_warp", "geomem_prompt")
                use_warp_mem = mode in ("geomem_warp", "geomem_prompt")
                use_warp_prompt = (mode == "geomem_prompt")

                clicks = [(0, cx, cy, 1)]
                prev_lowres: Dict[int, torch.Tensor] = {}

                for r in range(1, args.max_clicks + 1):
                    per_view_clicks: Dict[int, List[tuple]] = {}
                    for rv, x, y, lbl in clicks:
                        per_view_clicks.setdefault(rv, []).append((x, y, lbl))
                    if use_pcd and r == 1:
                        proj = project_point_click_3d(train_cache, 0, (cx, cy), list(range(1, N_real)), tau_occ=engine.tau_occ)
                        for r_tv, (px, py) in proj.items():
                            per_view_clicks.setdefault(r_tv, []).append((px, py, 1))

                    output_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
                    cond_order = sorted(per_view_clicks.keys(), key=lambda av: (0 if av == 0 else 1, av))
                    probs_active: Dict[int, torch.Tensor] = {}

                    engine._geo_mem_enabled = use_mst
                    engine._geo_warp_mem = use_warp_mem
                    orig_flag = engine.model.use_mask_input_as_output_without_sam
                    try:
                        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            for av in cond_order:
                                v_feats, v_pos, f_sizes = engine.vision_real[av]
                                pt_in = engine._format_clicks(per_view_clicks[av], (H, W))
                                has_neg = any(lbl == 0 for _, _, lbl in per_view_clicks[av])
                                prev_cand = prev_lowres.get(av, None)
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
                                prev_lowres[av] = cur_out["pred_masks"].detach()
                                probs_active[av] = torch.sigmoid(F.interpolate(cur_out["pred_masks"].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0])

                            anchor_0 = cond_order[0]
                            if use_mst:
                                mst_order, _ = compute_mst_routing(engine.covis_real, seed_views=cond_order)
                                prop_batches = [(False, [i for i in mst_order if i not in output_dict["cond_frame_outputs"]])]
                            else:
                                fwd = [i for i in range(anchor_0, N_real) if i not in output_dict["cond_frame_outputs"]]
                                bwd = [i for i in range(anchor_0 - 1, -1, -1) if i not in output_dict["cond_frame_outputs"]]
                                prop_batches = [(False, fwd), (True, bwd)]

                            for rev_flag, chain in prop_batches:
                                for av in chain:
                                    v_feats, v_pos, f_sizes = engine.vision_real[av]
                                    mask_prompt = None
                                    if use_warp_prompt:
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
                                    prev_lowres[av] = cur_out["pred_masks"].detach()
                                    probs_active[av] = torch.sigmoid(F.interpolate(cur_out["pred_masks"].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0])
                    finally:
                        engine._geo_mem_enabled = False
                        engine._geo_warp_mem = False
                        engine.model.use_mask_input_as_output_without_sam = orig_flag

                    p_3d = fit_and_carve_3dgs_mask_field(
                        cache=train_cache, probs_per_view=probs_active, clicks=clicks,
                        eval_view_ids=[0], num_iters=14, enable_subgaussian_split=False,
                        extra_eval_cameras=(ex_w2cs, ex_Ks),
                    )
                    ious = [compute_iou(test_gt[u], (p_3d["_extra"][ui].detach().cpu().numpy() > 0.5)) for ui, u in enumerate(unseen_ids)]
                    bious = [compute_boundary_iou(test_gt[u], (p_3d["_extra"][ui].detach().cpu().numpy() > 0.5)) for ui, u in enumerate(unseen_ids)]
                    agg[mode][r]["iou"].append(float(np.mean(ious)))
                    agg[mode][r]["biou"].append(float(np.mean(bious)))

                    if r < args.max_clicks:
                        src_pred = {0: (p_3d[0].detach().cpu().numpy() > 0.5)}
                        nxt = sample_corrective_click({0: src_mask}, src_pred, clicks, candidate_views=[0])
                        if nxt is not None:
                            clicks.append(nxt)

        all_res[sc] = {}
        for mode in MODES:
            s = {f"mIoU@{r}": round(float(np.mean(agg[mode][r]["iou"])) * 100.0, 2) for r in range(1, args.max_clicks + 1)}
            s.update({f"BIoU@{r}": round(float(np.mean(agg[mode][r]["biou"])) * 100.0, 2) for r in range(1, args.max_clicks + 1)})
            all_res[sc][mode] = s
            print(f"  {mode:<16s} | mIoU@1={s['mIoU@1']:5.2f} @2={s['mIoU@2']:5.2f} @3={s['mIoU@3']:5.2f} | BIoU@3={s['BIoU@3']:5.2f}")

    overall = {}
    valid_scenes = list(all_res.keys())
    print("\n" + "=" * 84)
    print("MIP-NERF360 360° PROTOCOL-3D OVERALL AVERAGE:")
    for mode in MODES:
        overall[mode] = {k: round(float(np.mean([all_res[sc][mode][k] for sc in valid_scenes])), 2) for k in ["mIoU@1", "mIoU@2", "mIoU@3", "BIoU@3"]}
        s = overall[mode]
        print(f"  {mode:<16s} | mIoU@1={s['mIoU@1']:5.2f} @2={s['mIoU@2']:5.2f} @3={s['mIoU@3']:5.2f} | BIoU@3={s['BIoU@3']:5.2f}")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"per_scene": all_res, "overall": overall}, indent=2), encoding="utf-8")
    print(f"Saved to {args.out_json}")


if __name__ == "__main__":
    main()
