#!/usr/bin/env python3
"""Prepare static 3DGS checkpoints (`point_cloud.ply` + `poses.npz`) for NVOS scenes."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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

from core.feedforward_frontend import AnySplatFrontend
from core.scene_cache import CameraView


def _so3_exp(w: torch.Tensor) -> torch.Tensor:
    theta2 = (w * w).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)
    K = torch.zeros((*w.shape[:-1], 3, 3), device=w.device, dtype=w.dtype)
    K[..., 0, 1], K[..., 0, 2] = -w[..., 2], w[..., 1]
    K[..., 1, 0], K[..., 1, 2] = w[..., 2], -w[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -w[..., 1], w[..., 0]
    I = torch.eye(3, device=w.device, dtype=w.dtype)
    s = torch.sin(theta).unsqueeze(-1) / theta.unsqueeze(-1)
    c = (1.0 - torch.cos(theta)).unsqueeze(-1) / (theta2.unsqueeze(-1) + 1e-12)
    return I + s * K + c * (K @ K)


def _apply_se3_delta(w2c: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    dR = _so3_exp(delta[:3])
    dt = delta[3:]
    out = torch.eye(4, device=w2c.device, dtype=w2c.dtype)
    out[:3, :3] = dR @ w2c[:3, :3]
    out[:3, 3] = dR @ w2c[:3, 3] + dt
    return out


def _save_3dgs_ply(path: Path, params: Dict[str, torch.Tensor]) -> None:
    means = params["means"].detach().cpu().numpy().astype(np.float32)
    sh = params["sh0"].detach().cpu().numpy().astype(np.float32)
    opac = params["opacities"].detach().cpu().numpy().astype(np.float32)[:, None]
    scales = params["scales"].detach().cpu().numpy().astype(np.float32)
    quats = F.normalize(params["quats"].detach(), dim=-1).cpu().numpy().astype(np.float32)
    normals = np.zeros_like(means, dtype=np.float32)
    N = means.shape[0]
    f_dc = sh[:, 0, :]

    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {N}",
        "property float x", "property float y", "property float z",
        "property float nx", "property float ny", "property float nz",
        "property float f_dc_0", "property float f_dc_1", "property float f_dc_2",
        "property float opacity",
        "property float scale_0", "property float scale_1", "property float scale_2",
        "property float rot_0", "property float rot_1", "property float rot_2", "property float rot_3",
        "end_header\n",
    ]
    arr = np.concatenate([means, normals, f_dc, opac, scales, quats], axis=1).astype("<f4")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write("\n".join(header).encode("ascii"))
        arr.tofile(f)


def _load_img_tensor(path: Path, hw: Tuple[int, int], device: str) -> torch.Tensor:
    H, W = hw
    im = np.array(Image.open(path).convert("RGB").resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
    return torch.from_numpy(im).to(device)


@torch.enable_grad()
def _register_pose(
    init_w2c: torch.Tensor,
    K: torch.Tensor,
    gt_img: torch.Tensor,
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    steps: int = 200,
) -> Tuple[torch.Tensor, float]:
    H, W = gt_img.shape[:2]
    delta = torch.zeros(6, device=gt_img.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.004)
    best_loss = 1e9
    best_w2c = init_w2c.detach().clone()
    for _ in range(steps):
        opt.zero_grad()
        w2c_cur = _apply_se3_delta(init_w2c, delta)
        ren, _, _ = gsplat.rasterization(
            means=means, quats=quats, scales=scales, opacities=opacities,
            colors=colors, viewmats=w2c_cur.unsqueeze(0), Ks=K.unsqueeze(0),
            width=W, height=H, sh_degree=0, render_mode="RGB", packed=False,
        )
        loss = F.l1_loss(ren[0].clamp(0.0, 1.0), gt_img)
        if float(loss.item()) < best_loss:
            best_loss = float(loss.item())
            best_w2c = w2c_cur.detach().clone()
        loss.backward()
        opt.step()
    return best_w2c, best_loss


def prepare_scene(
    scene_name: str,
    nvos_3dgs_root: Path,
    nvos_ann_root: Path,
    out_root: Path,
    frontend: AnySplatFrontend,
    target_hw: Tuple[int, int] = (756, 1008),
    num_iters: int = 800,
) -> None:
    from scripts.run_nvos_benchmark import _collect_all_scene_images

    device = "cuda"
    H, W = target_hw
    sc_dir = nvos_3dgs_root / scene_name
    tgt_name = "horns_center" if scene_name == "horns" else scene_name
    ref_dir = nvos_ann_root / "reference_image" / tgt_name
    mask_dir = nvos_ann_root / "masks" / tgt_name

    ref_img_file = next(p for p in sorted(ref_dir.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    mask_file = next(mask_dir.glob("*_mask.png"))
    ref_stem = ref_img_file.stem.lower()
    test_stem = mask_file.stem.replace("_mask", "").lower()

    out_dir = out_root / scene_name
    if (out_dir / "point_cloud.ply").is_file() and (out_dir / "poses.npz").is_file():
        print(f"[SKIP {scene_name}] Already exists at {out_dir}")
        return

    t0 = time.perf_counter()
    all_paths = _collect_all_scene_images(sc_dir, ref_dir, mask_dir)
    test_path = next(p for p in all_paths if p.stem.lower() == test_stem)
    train_paths = [p for p in all_paths if p.stem.lower() != test_stem]
    ref_idx = next(i for i, p in enumerate(train_paths) if p.stem.lower() == ref_stem)

    if len(train_paths) > 10:
        picks = sorted(set(np.linspace(0, len(train_paths) - 1, 10).round().astype(int).tolist() + [ref_idx]))[:10]
    else:
        picks = list(range(len(train_paths)))

    as_paths = [train_paths[i] for i in picks]
    dummy_views = [
        CameraView(view_id=i, name=p.stem, image_path=p, width=448, height=448,
                   K=np.eye(3, dtype=np.float32), w2c=np.eye(4, dtype=np.float32))
        for i, p in enumerate(as_paths)
    ]
    imgs_448 = [np.array(Image.open(p).convert("RGB").resize((448, 448), Image.BILINEAR), dtype=np.uint8) for p in as_paths]
    as_cache = frontend.build_posefree_cache(scene_name, dummy_views, imgs_448)

    gs = as_cache.gaussians
    keep = gs["opacities"] > 0.03
    means_init = gs["means"][keep].clone()
    scales_init = torch.log(gs["scales"][keep].clamp(min=1e-5))
    quats_init = gs["quats"][keep].clone()
    op_cl = gs["opacities"][keep].clamp(1e-4, 1.0 - 1e-4)
    opac_init = torch.log(op_cl / (1.0 - op_cl))
    sh0_init = gs["sh_coeffs"][keep, :1, :].clone()

    train_Ks = as_cache.Ks.clone()
    train_Ks[:, 0, :] *= W / 448.0
    train_Ks[:, 1, :] *= H / 448.0
    train_w2cs = as_cache.w2cs.clone()
    test_K = train_Ks.mean(dim=0)

    train_imgs = [_load_img_tensor(p, (H, W), device) for p in as_paths]
    test_img = _load_img_tensor(test_path, (H, W), device)
    train_names = [p.stem for p in as_paths]
    test_name = test_path.stem

    params = {
        "means": torch.nn.Parameter(means_init),
        "scales": torch.nn.Parameter(scales_init),
        "quats": torch.nn.Parameter(quats_init),
        "opacities": torch.nn.Parameter(opac_init),
        "sh0": torch.nn.Parameter(sh0_init),
    }
    opt = torch.optim.Adam([
        {"params": [params["means"]], "lr": 1.6e-4},
        {"params": [params["scales"]], "lr": 5e-3},
        {"params": [params["quats"]], "lr": 1e-3},
        {"params": [params["opacities"]], "lr": 2.5e-2},
        {"params": [params["sh0"]], "lr": 2.5e-3},
    ])

    N_tr = len(train_imgs)
    for step in range(num_iters):
        vi = step % N_tr
        opt.zero_grad(set_to_none=True)
        ren, _, _ = gsplat.rasterization(
            means=params["means"],
            quats=F.normalize(params["quats"], dim=-1),
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=params["sh0"],
            viewmats=train_w2cs[vi : vi + 1],
            Ks=train_Ks[vi : vi + 1],
            width=W, height=H, sh_degree=0, render_mode="RGB", packed=False,
        )
        loss = F.l1_loss(ren[0].clamp(0.0, 1.0), train_imgs[vi])
        loss.backward()
        opt.step()

    with torch.no_grad():
        psnrs = []
        for i in range(N_tr):
            ren, _, _ = gsplat.rasterization(
                means=params["means"], quats=F.normalize(params["quats"], dim=-1),
                scales=torch.exp(params["scales"]), opacities=torch.sigmoid(params["opacities"]),
                colors=params["sh0"], viewmats=train_w2cs[i : i + 1], Ks=train_Ks[i : i + 1],
                width=W, height=H, sh_degree=0, render_mode="RGB", packed=False,
            )
            mse = F.mse_loss(ren[0].clamp(0.0, 1.0), train_imgs[i]).item()
            psnrs.append(-10.0 * np.log10(max(mse, 1e-8)))

    # Register held-out test view pose against frozen 3DGS
    ref_slot_in_picks = next(i for i, p in enumerate(as_paths) if p.stem.lower() == ref_stem)
    cand_ids = sorted(set([ref_slot_in_picks, N_tr // 2, N_tr // 3, (2 * N_tr) // 3]))
    best_l1 = 1e9
    test_w2c = train_w2cs[ref_slot_in_picks].clone()
    m_det = params["means"].detach()
    q_det = F.normalize(params["quats"].detach(), dim=-1)
    s_det = torch.exp(params["scales"].detach())
    o_det = torch.sigmoid(params["opacities"].detach())
    c_det = params["sh0"].detach()
    for ci in cand_ids:
        w_cand, l1_c = _register_pose(
            train_w2cs[ci], test_K, test_img,
            m_det, q_det, s_det, o_det, c_det, steps=200,
        )
        if l1_c < best_l1:
            best_l1 = l1_c
            test_w2c = w_cand

    with torch.no_grad():
        ren_t, _, _ = gsplat.rasterization(
            means=m_det, quats=q_det, scales=s_det, opacities=o_det, colors=c_det,
            viewmats=test_w2c.unsqueeze(0), Ks=test_K.unsqueeze(0),
            width=W, height=H, sh_degree=0, render_mode="RGB", packed=False,
        )
        test_mse = F.mse_loss(ren_t[0].clamp(0.0, 1.0), test_img).item()
        test_psnr = -10.0 * np.log10(max(test_mse, 1e-8))

    _save_3dgs_ply(out_dir / "point_cloud.ply", params)
    np.savez(
        out_dir / "poses.npz",
        train_names=np.array(train_names),
        train_Ks=train_Ks.detach().cpu().numpy(),
        train_w2cs=train_w2cs.detach().cpu().numpy(),
        test_name=np.array([test_name]),
        test_K=test_K.detach().cpu().numpy(),
        test_w2c=test_w2c.detach().cpu().numpy(),
        hw=np.array([H, W]),
    )
    dt = time.perf_counter() - t0
    print(f"[DONE {scene_name}] N_gs={params['means'].shape[0]} | TrainPSNR={np.mean(psnrs):.2f} dB | TestPSNR={test_psnr:.2f} dB | {dt:.1f}s -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", default=["leaves", "fern", "fortress", "horns", "trex"])
    parser.add_argument("--nvos-3dgs-root", type=Path, default=Path("/data/datasets/3dgs_dataset/nvos_3dgs/nvos"))
    parser.add_argument("--nvos-ann-root", type=Path, default=Path("/data/datasets/3dgs_dataset/nvos/llff"))
    parser.add_argument("--out-root", type=Path, default=ROOT / "checkpoints" / "nvos_static")
    parser.add_argument("--num-iters", type=int, default=800)
    args = parser.parse_args()

    frontend = AnySplatFrontend(device="cuda")
    for sc in args.scenes:
        prepare_scene(sc, args.nvos_3dgs_root, args.nvos_ann_root, args.out_root, frontend, num_iters=args.num_iters)


if __name__ == "__main__":
    main()
