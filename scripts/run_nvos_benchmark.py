#!/usr/bin/env python3
"""Standard NVOS Benchmark Evaluation (100% Static 3DGS, Zero Test-View Leakage, Protocol-3D).

Evaluates all 8 NVOS targets using official `nvos/llff` scribbles (pos + neg)
placed ONLY on the reference view, propagated across training views (excluding the GT test view),
lifted into a 3DGS mask field, and evaluated purely via `gsplat` rendering on the held-out NVOS GT test view.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import gsplat
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.env_setup import setup_runtime_paths
setup_runtime_paths()

from core.covisibility import build_covisibility_graph, compute_mst_routing, downsample_geometry, project_point_click_3d
from core.evaluator import compute_boundary_iou, compute_iou, compute_pixel_acc
from core.geo_memory_sam2 import GeoMemorySAM2Engine
from core.gs_mask_field import fit_and_carve_3dgs_mask_field
from core.scene_cache import CameraView, SceneCache, _qvec2rotmat, load_3dgs_ply


TARGETS = [
    ("flower", "flower"),
    ("fortress", "fortress"),
    ("horns", "horns_center"),
    ("horns", "horns_left"),
    ("orchids", "orchids"),
    ("fern", "fern"),
    ("leaves", "leaves"),
    ("trex", "trex"),
]

MODES = ["sam2_seq", "sam2_pcd", "geomem_mst", "geomem_warp", "geomem_prompt"]


def _sample_scribble_points(mask_path: Path, label: int, max_pts: int = 24) -> List[Tuple[float, float, int]]:
    if not mask_path.is_file():
        return []
    arr = np.array(Image.open(mask_path).convert("L")) > 128
    ys, xs = np.nonzero(arr)
    if len(xs) == 0:
        return []
    idx = np.linspace(0, len(xs) - 1, min(max_pts, len(xs))).round().astype(int)
    return [(float(xs[i]), float(ys[i]), label) for i in idx]


def _collect_all_scene_images(sc_dir: Path, ref_dir: Path, mask_dir: Path) -> List[Path]:
    stem_to_path = {}
    for d in (sc_dir / "images", ref_dir, mask_dir):
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png") and "_mask" not in p.stem.lower():
                    stem_to_path.setdefault(p.stem.lower(), p)
    return [stem_to_path[k] for k in sorted(stem_to_path.keys())]


def _load_all_colmap_views_with_fallback(
    sc_dir: Path,
    ref_dir: Path,
    mask_dir: Path,
    target_hw: Tuple[int, int] = (756, 1008),
) -> List[CameraView]:
    sparse_dir = sc_dir / "sparse" / "0"
    CAM_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5), 4: ("OPENCV", 8)}
    cameras = {}
    with open(sparse_dir / "cameras.bin", "rb") as f:
        num_cams = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cams):
            cam_id, model_id, w, h = struct.unpack("<iiQQ", f.read(24))
            mname, nparams = CAM_MODELS[model_id]
            params = struct.unpack("<" + "d" * nparams, f.read(8 * nparams))
            if mname in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
                fx = fy = params[0]; cx, cy = params[1], params[2]
            else:
                fx, fy, cx, cy = params[0], params[1], params[2], params[3]
            cameras[cam_id] = (int(w), int(h), float(fx), float(fy), float(cx), float(cy))

    stem_to_path = {p.stem.lower(): p for p in _collect_all_scene_images(sc_dir, ref_dir, mask_dir)}
    th, tw = target_hw
    views: List[CameraView] = []
    with open(sparse_dir / "images.bin", "rb") as f:
        num_imgs = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_imgs):
            img_id = struct.unpack("<i", f.read(4))[0]
            qvec = np.array(struct.unpack("<dddd", f.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<ddd", f.read(24)), dtype=np.float64)
            cam_id = struct.unpack("<i", f.read(4))[0]
            nb = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"\x00": break
                nb.extend(ch)
            img_name = nb.decode("utf-8")
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(24 * num_pts2d, os.SEEK_CUR)

            stem = Path(img_name).stem
            img_path = stem_to_path.get(stem.lower(), None)
            if img_path is None:
                continue
            orig_w, orig_h, fx, fy, cx, cy = cameras[cam_id]
            sx, sy = tw / float(orig_w), th / float(orig_h)
            K = np.array([[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]], dtype=np.float32)
            w2c = np.eye(4, dtype=np.float32)
            w2c[:3, :3] = _qvec2rotmat(qvec)
            w2c[:3, 3] = tvec.astype(np.float32)
            views.append(CameraView(view_id=img_id, name=stem, image_path=img_path, width=tw, height=th, K=K, w2c=w2c))

    views.sort(key=lambda v: v.name)
    for i, v in enumerate(views):
        v.view_id = i
    return views


@torch.no_grad()
def _build_static_resized_cache(
    scene_name: str,
    views: List[CameraView],
    ply_path: Path,
    device: str = "cuda",
) -> SceneCache:
    gs = load_3dgs_ply(ply_path, device=device)
    H, W = views[0].height, views[0].width
    Ks = torch.tensor(np.stack([v.K for v in views], axis=0), dtype=torch.float32, device=device)
    w2cs = torch.tensor(np.stack([v.w2c for v in views], axis=0), dtype=torch.float32, device=device)
    c2ws = torch.linalg.inv(w2cs)

    rgb_l, dep_l, alp_l = [], [], []
    for i in range(len(views)):
        ren, alp, _ = gsplat.rasterization(
            means=gs["means"], quats=gs["quats"], scales=gs["scales"], opacities=gs["opacities"],
            colors=gs["sh_coeffs"], viewmats=w2cs[i:i+1], Ks=Ks[i:i+1],
            width=W, height=H, sh_degree=gs["sh_degree"], render_mode="RGB+ED", packed=False,
        )
        rgb_l.append(ren[..., :3].clamp(0.0, 1.0))
        dep_l.append(ren[..., 3])
        alp_l.append(alp[..., 0])

    renders_rgb = torch.cat(rgb_l, dim=0)
    depths = torch.cat(dep_l, dim=0)
    alphas = torch.cat(alp_l, dim=0)
    imgs_u8 = [
        np.array(Image.open(v.image_path).convert("RGB").resize((W, H), Image.BILINEAR), dtype=np.uint8)
        for v in views
    ]
    return SceneCache(
        scene_name=scene_name, views=views, images_uint8=imgs_u8,
        renders_rgb=renders_rgb, depths=depths, alphas=alphas,
        Ks=Ks, w2cs=w2cs, c2ws=c2ws, gaussians=gs,
    )


def _run_nvos_target(
    engine: GeoMemorySAM2Engine,
    cache: SceneCache,
    ref_slot: int,
    ref_clicks_2d: List[Tuple[float, float, int]],
    pos_mask_p: Path,
    neg_mask_p: Path,
    test_w2c: torch.Tensor,
    test_K: torch.Tensor,
    gt_resized: np.ndarray,
    mode: str,
) -> Dict[str, float]:
    H, W = cache.views[0].height, cache.views[0].width
    use_pcd = mode in ("sam2_pcd", "geomem_mst", "geomem_warp", "geomem_prompt")
    use_mst = mode in ("geomem_mst", "geomem_warp", "geomem_prompt")
    use_warp_mem = mode in ("geomem_warp", "geomem_prompt")
    use_warp_prompt = (mode == "geomem_prompt")

    per_view_clicks: Dict[int, List[Tuple[float, float, int]]] = {ref_slot: list(ref_clicks_2d)}
    clicks_3d = [(ref_slot, px, py, lbl) for px, py, lbl in ref_clicks_2d]
    if use_pcd:
        for px, py, lbl in ref_clicks_2d:
            if lbl == 1:
                proj = project_point_click_3d(cache, ref_slot, (px, py), list(range(len(cache.views))), tau_occ=engine.tau_occ)
                for tv, (ux, uy) in proj.items():
                    if tv != ref_slot:
                        per_view_clicks.setdefault(tv, []).append((ux, uy, 1))

    if use_mst and engine.covis_real is not None:
        mst_order, _ = compute_mst_routing(engine.covis_real, seed_views=[ref_slot])
        cond_views = [ref_slot] + [v for v in mst_order if v != ref_slot and v in per_view_clicks]
        prop_batches = [(False, [v for v in mst_order if v not in cond_views])]
    else:
        cond_views = [ref_slot] + [v for v in sorted(per_view_clicks.keys()) if v != ref_slot]
        fwd = [v for v in range(ref_slot, len(cache.views)) if v not in cond_views]
        bwd = [v for v in range(ref_slot - 1, -1, -1) if v not in cond_views]
        prop_batches = [(False, fwd), (True, bwd)]

    engine._geo_mem_enabled = use_mst
    engine._geo_warp_mem = use_warp_mem
    orig_use_mask_wo_sam = engine.model.use_mask_input_as_output_without_sam

    probs_train: Dict[int, torch.Tensor] = {}
    try:
        output_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for cv in cond_views:
                v_feats, v_pos, f_sizes = engine.vision_real[cv]
                pt_in = engine._format_clicks(per_view_clicks[cv], (H, W))
                cur_out = engine.model.track_step(
                    frame_idx=cv, is_init_cond_frame=(len(output_dict["cond_frame_outputs"]) == 0),
                    current_vision_feats=v_feats, current_vision_pos_embeds=v_pos, feat_sizes=f_sizes,
                    point_inputs=pt_in, mask_inputs=None, output_dict=output_dict,
                    num_frames=len(cache.views), track_in_reverse=False, run_mem_encoder=True, prev_sam_mask_logits=None,
                )
                output_dict["cond_frame_outputs"][cv] = {
                    "maskmem_features": cur_out["maskmem_features"], "maskmem_pos_enc": cur_out["maskmem_pos_enc"],
                    "pred_masks": cur_out["pred_masks"], "obj_ptr": cur_out["obj_ptr"],
                }
                up = F.interpolate(cur_out["pred_masks"].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                probs_train[cv] = torch.sigmoid(up)

            for rev_flag, chain in prop_batches:
                for tv in chain:
                    v_feats, v_pos, f_sizes = engine.vision_real[tv]
                    mask_prompt = None
                    if use_warp_prompt:
                        mask_prompt = engine._build_warped_mask_prompt(tv, output_dict, top_k=3)
                        engine.model.use_mask_input_as_output_without_sam = False
                    cur_out = engine.model.track_step(
                        frame_idx=tv, is_init_cond_frame=False,
                        current_vision_feats=v_feats, current_vision_pos_embeds=v_pos, feat_sizes=f_sizes,
                        point_inputs=None, mask_inputs=mask_prompt, output_dict=output_dict,
                        num_frames=len(cache.views), track_in_reverse=rev_flag, run_mem_encoder=True, prev_sam_mask_logits=None,
                    )
                    output_dict["non_cond_frame_outputs"][tv] = {
                        "maskmem_features": cur_out["maskmem_features"], "maskmem_pos_enc": cur_out["maskmem_pos_enc"],
                        "pred_masks": cur_out["pred_masks"], "obj_ptr": cur_out["obj_ptr"],
                    }
                    up = F.interpolate(cur_out["pred_masks"].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                    probs_train[tv] = torch.sigmoid(up)

        # Round-2 refinement on reference view using misclassified official scribble pixels
        ref_prob_r1 = probs_train[ref_slot].detach().cpu().numpy() > 0.5
        pos_arr = cv2.resize((np.array(Image.open(pos_mask_p).convert("L")) > 128).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        neg_arr = cv2.resize((np.array(Image.open(neg_mask_p).convert("L")) > 128).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        fn_ys, fn_xs = np.nonzero(pos_arr & (~ref_prob_r1))
        fp_ys, fp_xs = np.nonzero(neg_arr & ref_prob_r1)
        extra_ref = []
        if len(fn_xs) > 0:
            idx_fn = np.linspace(0, len(fn_xs) - 1, min(8, len(fn_xs))).round().astype(int)
            extra_ref.extend([(float(fn_xs[i]), float(fn_ys[i]), 1) for i in idx_fn])
        if len(fp_xs) > 0:
            idx_fp = np.linspace(0, len(fp_xs) - 1, min(8, len(fp_xs))).round().astype(int)
            extra_ref.extend([(float(fp_xs[i]), float(fp_ys[i]), 0) for i in idx_fp])

        if len(extra_ref) > 0:
            per_view_clicks[ref_slot].extend(extra_ref)
            clicks_3d.extend([(ref_slot, px, py, lbl) for px, py, lbl in extra_ref])
            output_dict_r2 = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for cv in cond_views:
                    v_feats, v_pos, f_sizes = engine.vision_real[cv]
                    pt_in = engine._format_clicks(per_view_clicks[cv], (H, W))
                    prev_l = None
                    if cv == ref_slot:
                        p_cl = probs_train[cv].clamp(1e-4, 1.0 - 1e-4)
                        prev_l = F.interpolate(torch.log(p_cl / (1.0 - p_cl)).unsqueeze(0).unsqueeze(0), size=(256, 256), mode="bilinear", align_corners=False)
                    cur_out = engine.model.track_step(
                        frame_idx=cv, is_init_cond_frame=(len(output_dict_r2["cond_frame_outputs"]) == 0),
                        current_vision_feats=v_feats, current_vision_pos_embeds=v_pos, feat_sizes=f_sizes,
                        point_inputs=pt_in, mask_inputs=None, output_dict=output_dict_r2,
                        num_frames=len(cache.views), track_in_reverse=False, run_mem_encoder=True, prev_sam_mask_logits=prev_l,
                    )
                    output_dict_r2["cond_frame_outputs"][cv] = {
                        "maskmem_features": cur_out["maskmem_features"], "maskmem_pos_enc": cur_out["maskmem_pos_enc"],
                        "pred_masks": cur_out["pred_masks"], "obj_ptr": cur_out["obj_ptr"],
                    }
                    up = F.interpolate(cur_out["pred_masks"].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                    probs_train[cv] = torch.sigmoid(up)

                for rev_flag, chain in prop_batches:
                    for tv in chain:
                        v_feats, v_pos, f_sizes = engine.vision_real[tv]
                        mask_prompt = None
                        if use_warp_prompt:
                            mask_prompt = engine._build_warped_mask_prompt(tv, output_dict_r2, top_k=3)
                            engine.model.use_mask_input_as_output_without_sam = False
                        cur_out = engine.model.track_step(
                            frame_idx=tv, is_init_cond_frame=False,
                            current_vision_feats=v_feats, current_vision_pos_embeds=v_pos, feat_sizes=f_sizes,
                            point_inputs=None, mask_inputs=mask_prompt, output_dict=output_dict_r2,
                            num_frames=len(cache.views), track_in_reverse=rev_flag, run_mem_encoder=True, prev_sam_mask_logits=None,
                        )
                        output_dict_r2["non_cond_frame_outputs"][tv] = {
                            "maskmem_features": cur_out["maskmem_features"], "maskmem_pos_enc": cur_out["maskmem_pos_enc"],
                            "pred_masks": cur_out["pred_masks"], "obj_ptr": cur_out["obj_ptr"],
                        }
                        up = F.interpolate(cur_out["pred_masks"].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                        probs_train[tv] = torch.sigmoid(up)
    finally:
        engine._geo_mem_enabled = False
        engine._geo_warp_mem = False
        engine.model.use_mask_input_as_output_without_sam = orig_use_mask_wo_sam

    res_dict = fit_and_carve_3dgs_mask_field(
        cache=cache, probs_per_view=probs_train, clicks=clicks_3d,
        eval_view_ids=[ref_slot], num_iters=14, enable_subgaussian_split=False,
        extra_eval_cameras=(test_w2c, test_K),
    )
    pred_test = (res_dict["_extra"][0].detach().cpu().numpy() > 0.5)
    return {
        "mIoU": round(compute_iou(gt_resized, pred_test) * 100.0, 2),
        "BIoU": round(compute_boundary_iou(gt_resized, pred_test) * 100.0, 2),
        "Acc": round(compute_pixel_acc(gt_resized, pred_test) * 100.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nvos-3dgs-root", type=Path, default=Path("/data/datasets/3dgs_dataset/nvos_3dgs/nvos"))
    parser.add_argument("--nvos-ann-root", type=Path, default=Path("/data/datasets/3dgs_dataset/nvos/llff"))
    parser.add_argument("--static-ckpt-root", type=Path, default=ROOT / "checkpoints" / "nvos_static")
    parser.add_argument("--sam2-ckpt", type=str, default="/data/ytt/idea4/checkpoints/sam2_hiera_large.pt")
    parser.add_argument("--modes", nargs="+", default=MODES)
    parser.add_argument("--out-json", type=Path, default=ROOT / "outputs" / "nvos_static_protocol3d.json")
    args = parser.parse_args()

    engine = GeoMemorySAM2Engine(ckpt_path=args.sam2_ckpt, device="cuda")
    per_target: Dict[str, Dict[str, dict]] = {}

    for sc_name, tgt_name in TARGETS:
        sc_dir = args.nvos_3dgs_root / sc_name
        ref_dir = args.nvos_ann_root / "reference_image" / tgt_name
        mask_dir = args.nvos_ann_root / "masks" / tgt_name
        scrib_dir = args.nvos_ann_root / "scribbles" / tgt_name

        ref_img_file = next(p for p in sorted(ref_dir.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        mask_file = next(mask_dir.glob("*_mask.png"))
        ref_stem = ref_img_file.stem.lower()
        test_stem = mask_file.stem.replace("_mask", "").lower()

        ply_candidates = list((sc_dir / "model").rglob("point_cloud.ply")) if (sc_dir / "model").exists() else []
        has_colmap_bin = (sc_dir / "sparse" / "0" / "images.bin").is_file() and (sc_dir / "sparse" / "0" / "cameras.bin").is_file()

        H, W = 756, 1008
        if len(ply_candidates) > 0 and has_colmap_bin:
            all_views = _load_all_colmap_views_with_fallback(sc_dir, ref_dir, mask_dir, target_hw=(H, W))
            train_views = [v for v in all_views if v.name.lower() != test_stem]
            test_views = [v for v in all_views if v.name.lower() == test_stem]
            for idx, v in enumerate(train_views):
                v.view_id = idx
            cache = _build_static_resized_cache(tgt_name, train_views, ply_candidates[0], device="cuda")
            test_w2c = torch.tensor(test_views[0].w2c, dtype=torch.float32, device="cuda").unsqueeze(0)
            test_K = torch.tensor(test_views[0].K, dtype=torch.float32, device="cuda").unsqueeze(0)
            src_tag = "colmap_3dgs"
        else:
            ckpt_dir = args.static_ckpt_root / sc_name
            ply_p = ckpt_dir / "point_cloud.ply"
            poses = np.load(ckpt_dir / "poses.npz")
            stem_to_path = {p.stem.lower(): p for p in _collect_all_scene_images(sc_dir, ref_dir, mask_dir)}
            train_names = [str(n) for n in poses["train_names"]]
            train_Ks = poses["train_Ks"]
            train_w2cs = poses["train_w2cs"]
            train_views = [
                CameraView(
                    view_id=i, name=nm, image_path=stem_to_path[nm.lower()],
                    width=W, height=H, K=train_Ks[i].astype(np.float32), w2c=train_w2cs[i].astype(np.float32),
                )
                for i, nm in enumerate(train_names)
            ]
            cache = _build_static_resized_cache(tgt_name, train_views, ply_p, device="cuda")
            test_w2c = torch.tensor(poses["test_w2c"], dtype=torch.float32, device="cuda").unsqueeze(0)
            test_K = torch.tensor(poses["test_K"], dtype=torch.float32, device="cuda").unsqueeze(0)
            src_tag = "static_3dgs_reg"

        engine.bind_scene(cache)
        ref_slot = next(i for i, v in enumerate(cache.views) if v.name.lower() == ref_stem)
        pos_mask_p = next(scrib_dir.glob("pos_*.png"))
        neg_mask_p = next(scrib_dir.glob("neg_*.png"))
        pos_pts = _sample_scribble_points(pos_mask_p, 1, max_pts=24)
        neg_pts = _sample_scribble_points(neg_mask_p, 0, max_pts=24)
        sx, sy = W / 1008.0, H / 756.0
        ref_clicks_2d = [(px * sx, py * sy, lbl) for px, py, lbl in (pos_pts + neg_pts)]

        gt_raw = np.array(Image.open(mask_file).convert("L")) > 128
        gt_resized = cv2.resize(gt_raw.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0

        print(f"\n[{tgt_name} | {src_tag} | TrainViews={len(cache.views)}]")
        per_target[tgt_name] = {}
        for mode in args.modes:
            res = _run_nvos_target(
                engine, cache, ref_slot, ref_clicks_2d, pos_mask_p, neg_mask_p,
                test_w2c, test_K, gt_resized, mode=mode,
            )
            res["source"] = src_tag
            per_target[tgt_name][mode] = res
            print(f"  {mode:<16s} | mIoU={res['mIoU']:5.2f} | BIoU={res['BIoU']:5.2f} | Acc={res['Acc']:5.2f}")

    summary = {}
    print("\n" + "=" * 78)
    print("NVOS 8-TARGET STATIC 3DGS PROTOCOL-3D SUMMARY:")
    for mode in args.modes:
        summary[mode] = {
            k: round(float(np.mean([per_target[t][mode][k] for _, t in TARGETS])), 2)
            for k in ("mIoU", "BIoU", "Acc")
        }
        s = summary[mode]
        print(f"  {mode:<16s} | mIoU={s['mIoU']:5.2f} | BIoU={s['BIoU']:5.2f} | Acc={s['Acc']:5.2f}")
    print("=" * 78)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"protocol": "Protocol-3D-NVOS", "per_target": per_target, "summary": summary}, indent=2), encoding="utf-8")
    print(f"Saved to {args.out_json}")


if __name__ == "__main__":
    main()
