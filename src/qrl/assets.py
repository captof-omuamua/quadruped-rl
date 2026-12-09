"""Locate repo paths and the Menagerie Go1 model."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("QRL_ROOT", Path(__file__).resolve().parents[2]))
SCENE = ROOT / "third_party" / "mujoco_menagerie" / "unitree_go1" / "scene.xml"
RESULTS = ROOT / "results"
CKPTS = ROOT / "checkpoints"
MEDIA = ROOT / "docs" / "media"

PALETTE = {
    "ink": "#0B1634",
    "navy": "#1E3C6E",
    "slate": "#8294A8",
    "sand": "#EBAE7F",
    "ember": "#E76C28",
    "paper": "#F6F3EE",
    "line": "#E1D8C7",
}


def scene_path() -> Path:
    if not SCENE.exists():
        raise FileNotFoundError(
            f"{SCENE} not found. Run `bash scripts/fetch_assets.sh` "
            "(or scripts/fetch_assets.ps1) to sparse-clone MuJoCo Menagerie."
        )
    return SCENE
