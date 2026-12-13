"""Build assets/terrain_scene.xml: Doggo (from the existing mujoco_playback robot, same visual
materials) standing in the training-style terrain course.

What changes versus mujoco_playback/assets/scene.xml:
  * Collision shapes follow the *training* USD (doggo_v2_feet.usd), made by prepare_usd.py:
      - toe:  hull of the lower-leg mesh points within 8 cm of the foot centre -> foot body
      - shin: the rest of the lower-leg mesh, split into several convex slabs -> lower leg
    (the playback scene still has the old whole-leg hull + 2 cm sphere, where the robot stands
    on its shins). Only collision geoms change; the visible meshes are untouched.
  * the infinite plane is replaced by a pale studio floor plus the terrain tiles.
Appearance (lights, textures, materials) lives here and never touches physics or the policy.
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import terrain

HERE = Path(__file__).resolve().parent
GENERATED = HERE / "generated"          # made by build_robot.py / make_textures.py; git-ignored
PLAYBACK = GENERATED                   # robot model + meshes live here
OUT = GENERATED / "terrain_scene.xml"
LEGS = {"fl": "FL", "fr": "FR", "hl": "BL", "hr": "BR"}
TOE_RADIUS, OVERLAP, N_SHIN = 0.08, 0.005, 6  # as in prepare_usd.py; N_SHIN slabs approximates PhysX's convex decomposition
ROBOT_GROUP = 3  # collision geoms: hidden; visual meshes stay in group 1


def read_obj_vertices(path):
    return np.array([[float(x) for x in line.split()[1:4]] for line in open(path) if line.startswith("v ")])


def fmt(a):
    return " ".join(f"{v:.6g}" for v in np.asarray(a).ravel())


def patch_leg_collisions(root, friction):
    asset = root.find("asset")
    for leg, mesh in LEGS.items():
        lleg = next(b for b in root.iter("body") if b.get("name") == f"{leg}_lleg")
        foot = next(b for b in lleg.findall("body") if b.get("name") == f"{leg}_foot")
        foot_pos = np.array([float(x) for x in foot.get("pos").split()])
        verts = read_obj_vertices(PLAYBACK / "meshes" / f"{mesh}_lower.obj")  # lleg frame, metres
        dist = np.linalg.norm(verts - foot_pos, axis=1)
        toe, shin = verts[dist < TOE_RADIUS] - foot_pos, verts[dist > TOE_RADIUS - OVERLAP]

        # drop the old collision shapes: whole-leg hull (group 3, contype 2) and the 2 cm sphere
        for g in list(lleg.findall("geom")):
            if g.get("contype") == "2":
                lleg.remove(g)
        for g in list(foot.findall("geom")):
            foot.remove(g)

        common = dict(contype="2", conaffinity="1", friction=f"{friction} 0.005 0.0001", group=str(ROBOT_GROUP),
                      rgba="0.2 0.2 0.2 0")
        ET.SubElement(asset, "mesh", name=f"toe_{leg}", vertex=fmt(toe))
        ET.SubElement(foot, "geom", name=f"toe_{leg}", type="mesh", mesh=f"toe_{leg}", **common)

        # shin: slabs along the leg's long axis (principal axis of the points)
        centred = shin - shin.mean(0)
        axis = np.linalg.svd(centred, full_matrices=False)[2][0]
        t = centred @ axis
        edges = np.linspace(t.min(), t.max(), N_SHIN + 1)
        slack = 0.15 * (edges[1] - edges[0])
        for i in range(N_SHIN):
            part = shin[(t >= edges[i] - slack) & (t <= edges[i + 1] + slack)]
            if len(part) < 4:
                continue
            ET.SubElement(asset, "mesh", name=f"shin_{leg}_{i}", vertex=fmt(part))
            ET.SubElement(lleg, "geom", name=f"shin_{leg}_{i}", type="mesh", mesh=f"shin_{leg}_{i}", **common)


MATERIALS = {  # name: (texture, texrepeat per tile-metre, specular, shininess, rgba tint)
    "floor": ("floor", 0.333, 0.08, 0.06, "1 1 1 1"),
    "rough": ("asphalt", 0.5, 0.05, 0.05, "1 1 1 1"),
    "waves": ("sand", 0.5, 0.04, 0.05, "1 1 1 1"),
    "slope": ("earth", 0.5, 0.04, 0.05, "1 1 1 1"),
    "stairs": ("concrete", 1.0, 0.1, 0.1, "1 1 1 1"),
    "blocks": ("concrete", 1.0, 0.1, 0.1, "1 1 1 1"),
    "gravel": ("gravel", 0.6, 0.03, 0.03, "1 1 1 1"),
    "wood": ("wood", 1.5, 0.1, 0.1, "1 1 1 1"),
    "steel": (None, 0, 0.8, 0.55, "0.46 0.48 0.51 1"),
    "paint": (None, 0, 0.05, 0.05, "0.93 0.74 0.12 1"),
    "post": (None, 0, 0.3, 0.3, "0.30 0.31 0.33 1"),
}
REFLECT = {}  # no mirror reflections: MuJoCo redraws the whole scene mirrored in them, which leaves ghost copies


def add_decor(asset, world):
    """Visual-only extras: yellow safety lines around every tile and a sign post naming it.
    contype/conaffinity 0 and group 1, so they never collide and the height scan can't see them."""
    vis = dict(contype="0", conaffinity="0", group="1")
    for r, row in enumerate(terrain.LAYOUT):
        for c, name in enumerate(row):
            ox, oy = terrain.tile_origin(r, c)
            T, d, wd = terrain.TILE, 0.30, 0.06
            cx, cy = ox + T / 2, oy + T / 2
            for (px, py, hx, hy) in ((cx, oy - d, T / 2 + d + wd, wd), (cx, oy + T + d, T / 2 + d + wd, wd),
                                     (ox - d, cy, wd, T / 2 + d + wd), (ox + T + d, cy, wd, T / 2 + d + wd)):
                ET.SubElement(world, "geom", type="box", pos=f"{px} {py} 0.0008", size=f"{hx} {hy} 0.0006",
                              material="paint", **vis)
            # sign post in the gap east of the tile, off the walking line (the tile centre line)
            sx, sy = ox + T + 0.9, oy + 1.0
            for suffix in ("", "_m"):
                ET.SubElement(asset, "texture", name=f"tex_sign_{name}{suffix}", type="2d", file=f"sign_{name}{suffix}.png")
                ET.SubElement(asset, "material", name=f"sign_{name}{suffix}", texture=f"tex_sign_{name}{suffix}",
                              specular="0.1", shininess="0.1")
            for dy in (-0.45, 0.45):
                ET.SubElement(world, "geom", type="cylinder", pos=f"{sx} {sy + dy} 0.5", size="0.022 0.5",
                              material="post", **vis)
            # two thin boards back to back so the text reads correctly from either side
            ET.SubElement(world, "geom", type="box", pos=f"{sx - 0.014} {sy} 0.82", size="0.012 0.62 0.2",
                          material=f"sign_{name}_m", **vis)  # seen from the west, where the robot starts
            ET.SubElement(world, "geom", type="box", pos=f"{sx + 0.014} {sy} 0.82", size="0.012 0.62 0.2",
                          material=f"sign_{name}", **vis)

def ensure_generated():
    """Create the robot model and the textures on first use."""
    if not (GENERATED / "scene.xml").exists():
        import build_robot
        build_robot.build()
    if not (GENERATED / "textures" / "floor.png").exists():
        import make_textures
        make_textures.main()


def build(friction=0.65, difficulty=1.0, seed=0, out=OUT):
    ensure_generated()
    root = ET.parse(PLAYBACK / "scene.xml").getroot()
    root.set("model", "doggo_terrain")
    compiler = root.find("compiler")
    compiler.set("meshdir", str(PLAYBACK / "meshes"))
    compiler.set("texturedir", str(GENERATED / "textures"))
    asset, world = root.find("asset"), root.find("worldbody")

    # --- remove the studio floor and its checker texture; robot materials are kept as they are
    for g in list(world.findall("geom")):
        if g.get("name") == "ground":
            world.remove(g)
    for tag, name in (("texture", "checker"), ("material", "floor")):
        for e in list(asset.findall(tag)):
            if e.get("name") == name:
                asset.remove(e)
    # robot collision geoms: same friction as terrain, so the contact value is exactly `friction`
    for g in root.iter("geom"):
        if g.get("contype") == "2" and g.get("friction"):
            g.set("friction", f"{friction} 0.005 0.0001")
    patch_leg_collisions(root, friction)

    # --- textures + materials
    tex_files = {m[0] for m in MATERIALS.values() if m[0]}
    for t in sorted(tex_files):
        ET.SubElement(asset, "texture", name=f"tex_{t}", type="2d", file=f"{t}.png")
    for name, (tex, rep, spec, shine, rgba) in MATERIALS.items():
        attrs = dict(name=name, specular=str(spec), shininess=str(shine), reflectance=str(REFLECT.get(name, 0)), rgba=rgba)
        if tex:
            attrs.update(texture=f"tex_{tex}", texuniform="true", texrepeat=f"{rep} {rep}")
        ET.SubElement(asset, "material", **attrs)

    # --- terrain
    tb, tiles = terrain.build_course(friction, difficulty, seed)
    for a in tb.assets:
        asset.append(a)
    for g in tb.geoms:
        world.append(g)

    add_decor(asset, world)

    # --- appearance: pale studio sky, soft key light with shadows, fills (independent of physics)
    w, h = terrain.course_extent()
    cx, cy = w / 2, h / 2
    for e in list(asset.findall("texture")):
        if e.get("name") == "studio_sky":
            e.set("rgb1", "0.36 0.55 0.82")
            e.set("rgb2", "0.80 0.87 0.95")
    for e in list(world.findall("light")):
        world.remove(e)
    # key light: a spot that follows the robot, so its shadow map is dense and crisp where it matters
    ET.SubElement(world, "light", name="key", pos="-3.5 3.5 8", dir="0.4 -0.4 -1", mode="trackcom",
                  directional="false", cutoff="58", exponent="0.25", attenuation="1 0 0",
                  diffuse="0.40 0.37 0.32", specular="0.30 0.30 0.28", castshadow="true")
    ET.SubElement(world, "light", name="sun", pos="0 0 10", dir="0.4 -0.4 -1", directional="true",
                  diffuse="0.38 0.36 0.32", specular="0.05 0.05 0.05", castshadow="false")
    ET.SubElement(world, "light", name="fill", pos="0 0 10", dir="-0.5 -0.2 -1", directional="true",
                  diffuse="0.20 0.24 0.31", specular="0.04 0.04 0.05", castshadow="false")
    ET.SubElement(world, "light", name="bounce", pos="0 0 10", dir="0.2 0.6 -0.5", directional="true",
                  diffuse="0.09 0.09 0.10", specular="0 0 0", castshadow="false")
    for e in root.findall("visual"):
        root.remove(e)
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", offwidth="1920", offheight="1080", fovy="45", azimuth="140", elevation="-16")
    ET.SubElement(vis, "quality", shadowsize="8192", offsamples="8")
    ET.SubElement(vis, "headlight", ambient="0.22 0.22 0.24", diffuse="0.06 0.06 0.06", specular="0.0 0.0 0.0")
    ET.SubElement(vis, "map", znear="0.02", zfar="150", fogstart="1.6", fogend="5.5", shadowclip="1.6", shadowscale="0.6")
    ET.SubElement(vis, "rgba", haze="0.80 0.86 0.93 1")
    for e in root.findall("statistic"):
        root.remove(e)
    ET.SubElement(root, "statistic", extent=str(max(w, h) * 0.75), center=f"{cx} {cy} 0")

    ET.indent(root)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out, encoding="unicode")
    return out, tiles


if __name__ == "__main__":
    import mujoco
    path, tiles = build()
    m = mujoco.MjModel.from_xml_path(str(path))
    print(f"wrote {path}: {m.ngeom} geoms, {m.nmesh} meshes, {m.nhfield} hfields, nu={m.nu}, mass={m.body_mass.sum():.2f} kg")
    for t in tiles:
        print(t)
