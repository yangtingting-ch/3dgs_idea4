"""Frozen AnySplat Pose-Free Sparse-View Frontend -> Unified `SceneCache`."""
from __future__ import annotations

from typing import List, Sequence

import gsplat
import numpy as np
import torch
import torch.nn.functional as F

from .env_setup import setup_runtime_paths
setup_runtime_paths()

from src.model.model.anysplat import AnySplat
from .scene_cache import CameraView, SceneCache


class AnySplatFrontend:
    """Wraps frozen AnySplat to reconstruct 3DGS + camera poses from unposed sparse images."""

    def __init__(
        self,
        ckpt_dir: str = "/data/ytt/idea4/checkpoints/anysplat",
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device)
        # Keep AnySplat on CPU when idle so it never competes with SAM2/gsplat for VRAM
        self.model = AnySplat.from_pretrained(ckpt_dir).eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def build_posefree_cache(
        self,
        scene_name: str,
        views: Sequence[CameraView],
        images_uint8: List[np.ndarray],
        use_gt_images_for_sam: bool = True,
    ) -> SceneCache:
        """Run AnySplat on unposed `images_uint8` (`448x448`) and return a unified `SceneCache`."""
        N = len(images_uint8)
        H, W = images_uint8[0].shape[:2]

        imgs_t = torch.stack([
            torch.from_numpy(im).to(self.device, dtype=torch.float32).permute(2, 0, 1) / 255.0
            for im in images_uint8
        ], dim=0).unsqueeze(0)  # [1, N, 3, H, W] in [0, 1]

        self.model.to(self.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            gaussians, pred_pose = self.model.inference(imgs_t)
        self.model.cpu()
        del imgs_t
        torch.cuda.empty_cache()

        means = gaussians.means[0].float()
        scales = gaussians.scales[0].float().clamp(min=1e-6)
        quats = F.normalize(gaussians.rotations[0].float(), dim=-1)
        opacities = gaussians.opacities[0].float().reshape(-1).clamp(0.0, 1.0)
        sh_coeffs = gaussians.harmonics[0].float().permute(0, 2, 1).contiguous()  # [M, K_sh, 3]
        sh_degree = int(round(np.sqrt(sh_coeffs.shape[1]) - 1))

        Ks = pred_pose["intrinsic"][0].float().clone()  # [N, 3, 3] normalized [0, 1]
        Ks[:, 0, :] *= float(W)
        Ks[:, 1, :] *= float(H)

        # AnySplat `extrinsic` is c2w in OpenCV convention
        c2ws = pred_pose["extrinsic"][0].float()        # [N, 4, 4]
        w2cs = torch.linalg.inv(c2ws)

        rgb_list, depth_list, alpha_list = [], [], []
        chunk = 4
        for i in range(0, N, chunk):
            renders, alphas, _ = gsplat.rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=sh_coeffs,
                viewmats=w2cs[i : i + chunk],
                Ks=Ks[i : i + chunk],
                width=W,
                height=H,
                sh_degree=sh_degree,
                render_mode="RGB+ED",
                packed=False,
            )
            rgb_list.append(torch.clamp(renders[..., :3], 0.0, 1.0))
            depth_list.append(renders[..., 3])
            alpha_list.append(alphas[..., 0])

        renders_rgb = torch.cat(rgb_list, dim=0)
        depths = torch.cat(depth_list, dim=0)
        alphas = torch.cat(alpha_list, dim=0)

        # Update CameraView poses with AnySplat's predicted poses (no GT poses used!)
        Ks_np = Ks.cpu().numpy()
        w2cs_np = w2cs.cpu().numpy()
        pred_views = [
            CameraView(
                view_id=v.view_id,
                name=v.name,
                image_path=v.image_path,
                width=W,
                height=H,
                K=Ks_np[i],
                w2c=w2cs_np[i],
            )
            for i, v in enumerate(views)
        ]

        sam_imgs = (
            list(images_uint8)
            if use_gt_images_for_sam
            else [(renders_rgb[i].cpu().numpy() * 255.0).round().astype(np.uint8) for i in range(N)]
        )

        return SceneCache(
            scene_name=scene_name,
            views=pred_views,
            images_uint8=sam_imgs,
            renders_rgb=renders_rgb,
            depths=depths,
            alphas=alphas,
            Ks=Ks,
            w2cs=w2cs,
            c2ws=c2ws,
            gaussians={
                "means": means,
                "quats": quats,
                "scales": scales,
                "opacities": opacities,
                "sh_coeffs": sh_coeffs,
                "sh_degree": sh_degree,
            },
        )
