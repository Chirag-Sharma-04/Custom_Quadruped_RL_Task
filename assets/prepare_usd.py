"""Make doggo_v2_feet.usd from doggo_v2.usd: foot collision that matches the visible toe.

The problem with the original file
    Each foot has a 2 cm collision sphere, but the lower-leg ("lleg") collision shape covers
    the toe too and reaches a little further down and forward. Standing, the shin's shape
    touches the ground before the sphere does, so the robot stands on its *shins* as far as
    the physics is concerned: the foot contact sensors read 0 N, and every gait reward that
    reads them (air time, trot timing, foot slip) is blind.

    A first fix made the sphere 3 cm. That moved the contact to the feet, but the sphere then
    stuck out ~1.2 cm below the visible toe, so the robot looked like it was hovering.

What this script does instead
    It splits the lower-leg mesh in two:
      toe   every mesh point within 8 cm of the foot centre -> the FOOT's collision shape,
            one convex shape wrapped around the rounded tip
      shin  the rest of the mesh (with 5 mm overlap) -> the lower leg's collision shape,
            split by PhysX into several convex pieces that follow the leg's curve
    (Cutting at a fixed distance from the foot works whatever angle the leg is at. A first
    try that cut straight across the leg left the heel of the toe pad in the shin shape,
    and one leg still stood on its shin.)
    Both are made from the real mesh, so the collision matches what you see:
    the toe touches the ground exactly where the visible toe does, and contact goes to the
    foot body. The 2 cm spheres and the old whole-leg shapes are switched off (not deleted).

    cd ~/IsaacLab && ./isaaclab.sh -p $DOGGO/assets/prepare_usd.py

The original doggo_v2.usd is never changed.
"""

import os

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics, Vt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "doggo_v2.usd")
DST = os.path.join(HERE, "doggo_v2_feet.usd")
TOE_RADIUS = 0.08   # m from the foot centre. Standing, the leg touches the ground 4.5-5 cm from
                    # the foot centre (the tip is angled), so 5 cm was not enough; 8 cm covers it
OVERLAP = 0.005     # m; the shin shape reaches this far into the toe so there's no gap

stage = Usd.Stage.Open(SRC)
xforms = UsdGeom.XformCache()


def world_matrix(prim):
    """4x4 world transform in normal column-vector form (USD stores the transpose)."""
    return np.array(xforms.GetLocalToWorldTransform(prim)).T


def to_frame(points_world, frame_prim):
    """Express world points in the local frame of `frame_prim`."""
    inv = np.linalg.inv(world_matrix(frame_prim))
    return points_world @ inv[:3, :3].T + inv[:3, 3]


def mesh_world(root_path):
    """All meshes under a prim (looking inside instanced meshes too), merged, in world frame.
    Returns (points, triangles)."""
    all_pts, all_tris, offset = [], [], 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        m = world_matrix(prim)
        all_pts.append(pts @ m[:3, :3].T + m[:3, 3])
        counts = mesh.GetFaceVertexCountsAttr().Get()
        idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        k = 0
        for c in counts:  # split any polygon into triangles
            all_tris += [[offset + idx[k], offset + idx[k + j], offset + idx[k + j + 1]] for j in range(1, c - 1)]
            k += c
        offset += len(pts)
    return np.vstack(all_pts), np.array(all_tris)


def add_collider(parent_path, name, points, triangles, approximation, like_path):
    """Add an invisible collision mesh under a body, copying the collision settings
    (contact/rest offset) from an existing collider.

    approximation: "convexHull" = one convex shape wrapped around the points;
                   "convexDecomposition" = several convex pieces that follow the shape.
    """
    mesh = UsdGeom.Mesh.Define(stage, f"{parent_path}/{name}")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([3] * len(triangles))
    mesh.CreateFaceVertexIndicesAttr(triangles.flatten().tolist())
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)  # never rendered
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
    physx = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    like = stage.GetPrimAtPath(like_path)
    for attr in ("physxCollision:contactOffset", "physxCollision:restOffset"):
        if like.GetAttribute(attr) and like.GetAttribute(attr).Get() is not None:
            prim.CreateAttribute(attr, like.GetAttribute(attr).GetTypeName()).Set(like.GetAttribute(attr).Get())


for leg in ("fl", "fr", "hl", "hr"):
    shin_body = stage.GetPrimAtPath(f"/doggo/{leg}_lleg")
    foot_body = stage.GetPrimAtPath(f"/doggo/{leg}_foot")
    old_shin = f"/doggo/{leg}_lleg/collisions"
    old_foot = f"/doggo/{leg}_foot/collisions"

    # the leg mesh, in world frame
    pts, tris = mesh_world(old_shin)
    # split by distance from the foot centre
    foot_centre = world_matrix(foot_body)[:3, 3]
    dist = np.linalg.norm(pts - foot_centre, axis=1)

    # toe: one convex shape around the tip (it's a small rounded loop, a hull fits it well)
    toe = trimesh.convex.convex_hull(pts[dist < TOE_RADIUS])
    # shin: the real triangles of the rest of the leg. The leg is a curved open frame, and one
    # convex shape around it would fill the inside of the curve (1-2 cm too fat on one side),
    # so PhysX splits it into several convex pieces that follow the curve.
    keep = (dist[tris] > TOE_RADIUS - OVERLAP).all(axis=1)
    used = np.unique(tris[keep])
    remap = -np.ones(len(pts), dtype=int)
    remap[used] = np.arange(len(used))
    shin_pts, shin_tris = pts[used], remap[tris[keep]]

    # switch off the old shapes (kept in the file, just inactive)
    stage.GetPrimAtPath(old_shin).SetActive(False)
    stage.GetPrimAtPath(old_foot).SetActive(False)

    # new shapes, each stored in the frame of the body it belongs to
    add_collider(f"/doggo/{leg}_lleg", "shin_collision", to_frame(shin_pts, shin_body), shin_tris,
                 "convexDecomposition", old_shin)
    add_collider(f"/doggo/{leg}_foot", "toe_collision", to_frame(toe.vertices, foot_body), toe.faces,
                 "convexHull", old_foot)
    print(f"{leg}: toe hull {len(toe.vertices)} verts, size {np.ptp(toe.vertices, axis=0).round(3)} m; "
          f"shin {len(shin_pts)} verts / {len(shin_tris)} triangles", flush=True)

stage.GetRootLayer().Export(DST)
print(f"wrote {DST}", flush=True)
app.close()
