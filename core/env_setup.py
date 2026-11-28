"""Environment path bootstrap so `idea2` Python finds SAM2 and Hydra cleanly."""
import glob
import os
import sys


def setup_runtime_paths() -> None:
    pydeps = "/data/ytt/idea4/third_party/pydeps"
    if os.path.isdir(pydeps) and pydeps not in sys.path:
        sys.path.insert(0, pydeps)

    anysplat_repo = "/data/ytt/idea4/third_party/AnySplat"
    if os.path.isdir(anysplat_repo) and anysplat_repo not in sys.path:
        sys.path.insert(0, anysplat_repo)

    sam2_repo = "/data/ytt/sam2"
    if os.path.isdir(sam2_repo) and sam2_repo not in sys.path:
        sys.path.insert(0, sam2_repo)

    for sibling_env in ("scenesplat", "ig3d"):
        for sp in glob.glob(f"/data/ytt/miniconda3/envs/{sibling_env}/lib/python*/site-packages"):
            if sp not in sys.path:
                sys.path.append(sp)
