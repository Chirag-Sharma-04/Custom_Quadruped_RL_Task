"""Draw every Doggo sub-terrain at a few difficulty levels, as shaded height maps.

    ./isaaclab.sh -p $DOGGO/doggo/scripts/terrain_preview.py

Each tile is built by calling its terrain function directly, then sampled top-down with
rays every 4 cm. Nothing is simulated; this is only to check the geometry by eye.
"""

import argparse
import copy
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", default=os.path.join(REPO, "out", "terrain_preview.png"))
parser.add_argument("--levels", default="0.0,0.5,1.0")
parser.add_argument("--res", type=float, default=0.04)
parser.add_argument("--seed", type=int, default=3)
args = parser.parse_args()
app = AppLauncher(headless=True).app

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from matplotlib.colors import LightSource  # noqa: E402

sys.path.insert(0, REPO)  # so "import doggo" works
from doggo.terrains import DOGGO_ROUGH_TERRAINS_CFG  # noqa: E402


def height_map(meshes, size, res):
    mesh = trimesh.util.concatenate(meshes)
    xs = np.arange(res / 2, size[0], res)
    ys = np.arange(res / 2, size[1], res)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    origins = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 50.0)], 1)
    dirs = np.tile([0.0, 0.0, -1.0], (gx.size, 1))
    z = np.full(gx.size, np.nan)
    locs, idx, _ = mesh.ray.intersects_location(origins, dirs, multiple_hits=False)
    z[idx] = locs[:, 2]
    return z.reshape(gx.shape)


def main():
    gen = DOGGO_ROUGH_TERRAINS_CFG
    levels = [float(v) for v in args.levels.split(",")]
    names = list(gen.sub_terrains)
    fig, axes = plt.subplots(len(levels), len(names), figsize=(2.3 * len(names), 2.5 * len(levels)))
    ls = LightSource(azdeg=315, altdeg=40)
    np.random.seed(args.seed)
    for r, d in enumerate(levels):
        for c, name in enumerate(names):
            cfg = copy.deepcopy(gen.sub_terrains[name])
            cfg.size = gen.size
            for attr in ("horizontal_scale", "vertical_scale", "slope_threshold"):
                if hasattr(cfg, attr):
                    setattr(cfg, attr, getattr(gen, attr))
            meshes, origin = cfg.function(d, cfg)
            if not isinstance(meshes, (list, tuple)):
                meshes = [meshes]
            z = height_map(meshes, gen.size, args.res)
            ax = axes[r, c]
            ax.imshow(ls.shade(np.nan_to_num(z).T, cmap=plt.cm.terrain, vert_exag=4, blend_mode="soft"),
                      origin="lower", extent=(0, gen.size[0], 0, gen.size[1]))
            ax.plot(origin[0], origin[1], "r+", ms=10, mew=2)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"{name}  d={d:.1f}\nz {np.nanmin(z):+.2f}..{np.nanmax(z):+.2f} m", fontsize=8)
    fig.suptitle("Doggo sub-terrains (8 m tiles, red + = spawn point)", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
    app.close()
