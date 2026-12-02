"""Draw Doggo's lower legs with their collision shapes on top, to check they line up.

grey   the visible leg mesh
orange the foot's collision shape (toe)
blue   the lower leg's collision shape (shin)

    cd ~/IsaacLab && ./isaaclab.sh -p $DOGGO/assets/show_leg_colliders.py

Saves out/leg_colliders.png in the repo. Reads doggo_v2_feet.usd (made by prepare_usd.py).
"""

import os

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
USD = os.path.join(HERE, "doggo_v2_feet.usd")
OUT = os.path.join(HERE, "..", "out", "leg_colliders.png")

stage = Usd.Stage.Open(USD)
xforms = UsdGeom.XformCache()


def meshes_under(path, include_inactive=False):
    """World-space (points, triangles) for every mesh under a prim."""
    out = []
    pred = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate if include_inactive else Usd.PrimDefaultPredicate)
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path), pred):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        m = np.array(xforms.GetLocalToWorldTransform(prim)).T
        pts = pts @ m[:3, :3].T + m[:3, 3]
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        tris, k = [], 0
        for c in counts:  # fan-triangulate any polygons
            tris += [[idx[k], idx[k + j], idx[k + j + 1]] for j in range(1, c - 1)]
            k += c
        out.append((pts, np.array(tris)))
    return out


def draw(ax, items, colour, alpha):
    for pts, tris in items:
        poly = Poly3DCollection(pts[tris], facecolor=colour, edgecolor="none", alpha=alpha)
        ax.add_collection3d(poly)


legs = ["fl", "fr", "hl", "hr"]
views = [("side", 0, 0), ("front", 0, 90), ("angled", 20, 35)]
fig = plt.figure(figsize=(4 * len(views), 4 * len(legs)))
for r, leg in enumerate(legs):
    visual = meshes_under(f"/doggo/{leg}_lleg/visuals")
    shin = meshes_under(f"/doggo/{leg}_lleg/shin_collision")
    toe = meshes_under(f"/doggo/{leg}_foot/toe_collision")
    # the shin is given to PhysX as the real mesh and split into convex pieces at load time,
    # so we draw that mesh (the pieces follow it closely); the toe is a single hull
    toe = [(trimesh.convex.convex_hull(p).vertices, trimesh.convex.convex_hull(p).faces) for p, _ in toe]
    allpts = np.vstack([p for p, _ in visual])
    lo, hi = allpts.min(0), allpts.max(0)
    centre, half = (lo + hi) / 2, (hi - lo).max() / 2 + 0.01
    for c, (name, elev, azim) in enumerate(views):
        ax = fig.add_subplot(len(legs), len(views), r * len(views) + c + 1, projection="3d")
        draw(ax, visual, "0.55", 0.35)
        draw(ax, shin, "tab:blue", 0.35)
        draw(ax, toe, "tab:orange", 0.6)
        ax.set_xlim(centre[0] - half, centre[0] + half)
        ax.set_ylim(centre[1] - half, centre[1] + half)
        ax.set_zlim(centre[2] - half, centre[2] + half)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_title(f"{leg.upper()} lower leg, {name}", fontsize=10)
fig.suptitle("grey = visible leg   orange = foot (toe) collision   blue = shin collision", fontsize=12)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=90)
print(f"saved {OUT}", flush=True)
app.close()
