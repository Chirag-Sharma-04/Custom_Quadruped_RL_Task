"""Training-style terrain for MuJoCo: the nine tile types Doggo was trained on.

Every tile is 8 m x 8 m, flat (z = 0) around its edge, built from the same numbers as
doggo/terrains.py in the training repo (hardest row = difficulty 1.0):

    flat         plain ground
    rough        random 1-8 cm bumps on a 10 cm grid
    waves        sine/cosine ripples, up to +-15 cm
    boxes        17 x 17 grid of blocks, +-12 cm, flat 2 m platform in the middle
    slope_up     pyramid hill with stone-sized bumps, 0.55 rise/run (~29 deg)
    slope_down   the same, inverted (a bowl)
    stairs_up    4 steps of 14 cm x 35 cm up to a 3 m platform
    stairs_down  the same, inverted (a pit)
    railway      gravel embankment, sleepers, two steel rails (15 cm), laid at an angle

Smooth/noisy ground is a MuJoCo height field; everything with vertical faces is boxes; the
embankment is a convex mesh. All terrain geoms live in geom group 2, which is the only group
the height-scan rays can hit (the robot never sees itself).
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

TILE = 8.0
GROUP = 2  # terrain geom group (visible, collidable, ray-castable)
VERTICAL = 0.005  # training height-field vertical resolution (m)
RES = 0.1  # training height-field horizontal resolution (m)


def lerp(lo_hi, t):
    return lo_hi[0] + t * (lo_hi[1] - lo_hi[0])


def fmt(a):
    return " ".join(f"{v:.6g}" for v in np.asarray(a).ravel())


def yaw_quat(yaw):
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


class Builder:
    """Collects assets and geoms for the terrain; written into the scene XML by build_scene."""

    def __init__(self, friction):
        self.assets, self.geoms = [], []
        self.friction = friction
        self._n = 0

    def _name(self, prefix):
        self._n += 1
        return f"{prefix}{self._n}"

    def _geom(self, **attrs):
        base = dict(contype="1", conaffinity="2", group=str(GROUP),
                    friction=f"{self.friction} 0.005 0.0001")
        base.update({k: str(v) for k, v in attrs.items()})
        self.geoms.append(ET.Element("geom", base))

    def box(self, centre, half, material, quat=None, collide=True):
        attrs = dict(type="box", pos=fmt(centre), size=fmt(half), material=material)
        if quat is not None:
            attrs["quat"] = fmt(quat)
        if not collide:  # decal: visible, not collidable, invisible to rays
            attrs.update(contype="0", conaffinity="0", group="1")
        self._geom(**attrs)

    def hfield(self, heights_xy, centre_xy, material):
        """heights_xy[i, j]: height at x index i, y index j (training layout), 0.1 m spacing."""
        h = np.asarray(heights_xy, dtype=float)
        nx, ny = h.shape
        # repeat the last row/column so the field spans the full tile edge to edge
        h = np.pad(h, ((0, 1), (0, 1)), mode="edge")
        zmin, zmax = float(h.min()), float(h.max())
        span = max(zmax - zmin, 1e-3)
        name = self._name("hf")
        elev = ((h.T - zmin) / span).ravel()  # MuJoCo: row = y, column = x
        self.assets.append(ET.Element("hfield", name=name, nrow=str(ny + 1), ncol=str(nx + 1),
                                      size=fmt([nx * RES / 2, ny * RES / 2, span, 1.0]),
                                      elevation=fmt(np.round(elev, 5))))
        self._geom(type="hfield", hfield=name, pos=fmt([centre_xy[0], centre_xy[1], zmin]),
                   material=material)


# ---------------------------------------------------------------------------------------
# height-field tiles
# ---------------------------------------------------------------------------------------
BORDER = 0.25  # flat margin around height-field tiles (as in training)
N_FULL = int(TILE / RES)                       # 80 samples across the tile
N_IN = int((TILE - 2 * BORDER) / RES)          # 75 samples for the pattern itself


def _pad(inner):
    """Pattern on the inner 7.5 m, flat zero ground on the 0.25 m margin around it."""
    left = (N_FULL - inner.shape[0]) // 2
    right = N_FULL - inner.shape[0] - left
    return np.pad(inner, ((left, right), (left, right)))


def rough_heights(rng):
    """Random uniform noise, 1..8 cm in 1 cm steps, one value per 10 cm cell."""
    levels = np.arange(0.01, 0.08 + 1e-9, 0.01)
    return _pad(rng.choice(levels, size=(N_IN, N_IN)))


def waves_heights(rng, difficulty):
    amp = lerp((0.02, 0.15), difficulty)
    xs, ys = np.meshgrid(np.arange(N_IN), np.arange(N_IN), indexing="ij")
    div = (N_IN / 4) / (2 * np.pi)  # 4 waves across the pattern
    return _pad(0.5 * amp * (np.cos(ys / div) + np.sin(xs / div)))


def slope_heights(rng, difficulty, inverted, platform=2.0, bump_range=(0.0, 0.04), bump_size=0.2):
    n = N_IN
    slope = lerp((0.0, 0.55), difficulty) * (-1 if inverted else 1)
    peak = slope * (n * RES) / 2
    c = n // 2
    f = (c - np.abs(c - np.arange(n))) / c
    h = peak * f[:, None] * f[None, :]
    half = int(platform / RES / 2)
    top = h[c - half, c - half]
    h = np.clip(h, min(0, top), max(0, top))
    bump = lerp(bump_range, difficulty)
    step = max(1, int(bump_size / RES))
    coarse = rng.uniform(-bump, bump, size=(n // step + 1, n // step + 1))
    h = h + np.kron(coarse, np.ones((step, step)))[:n, :n]
    return _pad(np.rint(h / VERTICAL) * VERTICAL)


# ---------------------------------------------------------------------------------------
# box tiles
# ---------------------------------------------------------------------------------------
def build_stairs(tb, origin, difficulty, inverted, step_width=0.35, platform=3.0, border=1.0):
    """Pyramid of n concentric steps (n risers) around a flat platform; inverted = a pit."""
    ox, oy = origin
    cx, cy = ox + TILE / 2, oy + TILE / 2
    h = lerp((0.03, 0.14), difficulty)
    inner = TILE - 2 * border
    n = int((inner - platform) // (2 * step_width)) + 1  # 5 steps for the 8 m tile
    s = [inner - 2 * k * step_width for k in range(n)]  # square size of each step's outline
    deep = 1.0  # solid below the surface so there is never a gap
    if not inverted:
        for k in range(n):
            top = (k + 1) * h
            tb.box((cx, cy, (top - deep) / 2), (s[k] / 2, s[k] / 2, (top + deep) / 2), "stairs")
    else:
        _ring(tb, (cx, cy), TILE, s[0], 0.0, deep, "stairs")
        for k in range(n - 1):
            _ring(tb, (cx, cy), s[k], s[k + 1], -(k + 1) * h, deep, "stairs")
        top = -n * h
        tb.box((cx, cy, (top - deep) / 2), (s[-1] / 2, s[-1] / 2, abs(top + deep) / 2), "stairs")


def _ring(tb, centre, outer, inner, top, deep, mat):
    """Square ring between the outlines `inner` and `outer`, top surface at z = top."""
    cx, cy = centre
    zc, zh = (top - deep) / 2, abs(top + deep) / 2
    t = (outer - inner) / 2
    mid = (outer + inner) / 4
    tb.box((cx, cy + mid, zc), (outer / 2, t / 2, zh), mat)  # north / south strips: full width
    tb.box((cx, cy - mid, zc), (outer / 2, t / 2, zh), mat)
    tb.box((cx + mid, cy, zc), (t / 2, inner / 2, zh), mat)  # east / west strips fill the gap
    tb.box((cx - mid, cy, zc), (t / 2, inner / 2, zh), mat)


def build_boxes(tb, origin, difficulty, rng, grid_width=0.45, platform=2.0):
    ox, oy = origin
    n = int(TILE / grid_width)  # 17
    w = TILE / n
    h = lerp((0.02, 0.12), difficulty)
    deep = 1.0
    for i in range(n):
        for j in range(n):
            x = ox + (i + 0.5) * w
            y = oy + (j + 0.5) * w
            if abs(x - ox - TILE / 2) < platform / 2 and abs(y - oy - TILE / 2) < platform / 2:
                top = 0.0
            else:
                top = float(rng.choice([-h, 0.0, h]))
            tb.box((x, y, (top - deep) / 2), (w / 2, w / 2, (top + deep) / 2), "blocks")


def embankment(tb, ctr, yaw, length, top_length, top_half, bottom_half, height, material, thick=0.12):
    """Flat-topped embankment with 30-degree sloped sides and ends, built from boxes (so the
    texture maps properly): one top block plus four tilted slabs whose upper faces form the slopes.
    Track frame: u along the track, v across it."""
    ca, sa = math.cos(yaw), math.sin(yaw)
    rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]])
    reach = bottom_half - top_half
    L = math.hypot(reach, height)

    def put(local_c, half, ex, ey):
        ez = np.cross(ex, ey)
        r = rz @ np.stack([ex, ey, ez], 1)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, r.ravel())
        c = rz @ np.asarray(local_c) + np.array([ctr[0], ctr[1], 0.0])
        tb.box(c, half, material, quat=quat)

    # top block (its upper face is the flat top)
    put((0, 0, height - thick / 2), (top_length / 2, top_half, thick / 2), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    for s_ in (-1, 1):
        # side slope: upper face runs from (v = s*top_half, z = height) down to (v = s*bottom_half, z = 0)
        t = np.array([0.0, s_ * reach / L, -height / L])
        n = np.array([0.0, s_ * height / L, reach / L])
        mid = np.array([0.0, s_ * (top_half + bottom_half) / 2, height / 2]) - n * thick / 2
        ex, ey = np.array([1.0, 0, 0]), t
        if np.dot(np.cross(ex, ey), n) < 0:
            ey = -ey
        put(mid, (top_length / 2 + reach / 2, L / 2, thick / 2), ex, ey)
        # end slope, same idea across the other axis
        hb_len = (length - top_length) / 2
        reach_u = hb_len
        Lu = math.hypot(reach_u, height)
        t = np.array([s_ * reach_u / Lu, 0.0, -height / Lu])
        n = np.array([s_ * height / Lu, 0.0, reach_u / Lu])
        mid = np.array([s_ * (top_length / 2 + length / 2) / 2, 0.0, height / 2]) - n * thick / 2
        ey = np.array([0.0, 1.0, 0])
        ex = t
        if np.dot(np.cross(ex, ey), n) < 0:
            ex = -ex
        put(mid, (Lu / 2, top_half + reach / 2, thick / 2), ex, ey)


def build_railway(tb, origin, difficulty, angle_deg=70.0):
    """Gravel embankment + sleepers + two rails, following RailwayTerrainCfg (hardest row:
    rails 15 cm, embankment 12 cm, sleepers 6 cm proud)."""
    ox, oy = origin
    cx, cy = ox + TILE / 2, oy + TILE / 2
    rail_h = lerp((0.05, 0.15), difficulty)
    bed_h = lerp((0.0, 0.12), difficulty)
    sleeper_top = bed_h + lerp((0.02, 0.06), difficulty)
    gauge, rail_w = 1.435, 0.07
    sl_len, sl_w, sl_t, spacing = 2.6, 0.25, 0.15, 0.6
    top_half, slope = 1.7, math.radians(30.0)
    bottom_half = top_half + bed_h / math.tan(slope)
    reach = bed_h / math.tan(slope)
    angle = math.radians(angle_deg)
    ca, sa = math.cos(angle), math.sin(angle)

    # longest track that keeps the whole embankment inside the tile
    half = TILE / 2 - 0.05
    lim_a = (half - bottom_half * abs(sa)) / max(abs(ca), 1e-6)
    lim_b = (half - bottom_half * abs(ca)) / max(abs(sa), 1e-6)
    length = 2 * min(lim_a, lim_b)

    for off in (0.0,):  # one track through the middle of the tile
        ctr = (cx - off * sa, cy + off * ca)
        embankment(tb, ctr, angle, length, length - 2 * reach, top_half, bottom_half, bed_h, "gravel")
        n_sleepers = int((length - 2 * reach - 0.4) / spacing)
        rng = np.random.default_rng(3)
        for k in range(n_sleepers + 1):
            u = -((n_sleepers) * spacing) / 2 + k * spacing + rng.uniform(-0.04, 0.04)
            p = (ctr[0] + u * ca, ctr[1] + u * sa, sleeper_top - sl_t / 2)
            tb.box(p, (sl_w / 2, sl_len / 2, sl_t / 2), "wood", quat=yaw_quat(angle))
        rail_len = length - 2 * reach - 0.2
        for side in (-1, 1):
            v = side * (gauge / 2 + rail_w / 2)
            p = (ctr[0] - v * sa, ctr[1] + v * ca, sleeper_top + rail_h / 2)
            tb.box(p, (rail_len / 2, rail_w / 2, rail_h / 2), "steel", quat=yaw_quat(angle))
    return sleeper_top


# ---------------------------------------------------------------------------------------
# the layout
# ---------------------------------------------------------------------------------------
LAYOUT = [  # row 0 is at the bottom (low y); col 0 on the left
    ["flat", "rough", "waves"],
    ["boxes", "slope_up", "slope_down"],
    ["stairs_up", "stairs_down", "railway"],
]
GAP = 3.0  # flat ground between tiles
SPAWN_INSET = 0.4  # spawn this far in from the tile's west edge (flat on every tile type)


def tile_origin(row, col):
    return col * (TILE + GAP), row * (TILE + GAP)


def build_course(friction=0.65, difficulty=1.0, seed=0):
    """Returns (Builder, tiles) where tiles = [(name, spawn_xy, spawn_yaw)] in layout order.

    Spawn points are on the flat edge of each tile, facing +x, aimed at the tile centre."""
    rng = np.random.default_rng(seed)
    tb = Builder(friction)
    tiles = []
    for r, row in enumerate(LAYOUT):
        for c, name in enumerate(row):
            ox, oy = tile_origin(r, c)
            centre = (ox + TILE / 2, oy + TILE / 2)
            if name == "flat":
                base_slab(tb, (ox, oy))
            elif name == "rough":
                tb.hfield(rough_heights(rng), centre, "rough")
            elif name == "waves":
                tb.hfield(waves_heights(rng, difficulty), centre, "waves")
            elif name == "boxes":
                build_boxes(tb, (ox, oy), difficulty, rng)
            elif name in ("slope_up", "slope_down"):
                tb.hfield(slope_heights(rng, difficulty, name == "slope_down"), centre, "slope")
            elif name in ("stairs_up", "stairs_down"):
                if name == "stairs_up":
                    base_slab(tb, (ox, oy))  # the inverted one builds its own border ring
                build_stairs(tb, (ox, oy), difficulty, name == "stairs_down")
            elif name == "railway":
                base_slab(tb, (ox, oy))
                build_railway(tb, (ox, oy), difficulty)
            tiles.append((name, (ox + SPAWN_INSET, centre[1]), 0.0))
    floor_slabs(tb)
    return tb, tiles


def floor_slabs(tb, margin=200.0, depth=1.0):
    """Ground outside the tiles as slabs (top at z = 0) with a hole for every tile, so tiles
    can dip below zero (bowls, pits, wave troughs) without an infinite plane getting in the way."""
    rows, cols = len(LAYOUT), len(LAYOUT[0])
    xs, ys = [-margin], [-margin]
    tile_x, tile_y = [], []
    for c in range(cols):
        a = tile_origin(0, c)[0]
        xs += [a, a + TILE]
        tile_x.append((a, a + TILE))
    for r in range(rows):
        a = tile_origin(r, 0)[1]
        ys += [a, a + TILE]
        tile_y.append((a, a + TILE))
    xs.append(margin + xs[-1])
    ys.append(margin + ys[-1])
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            if (xs[i], xs[i + 1]) in tile_x and (ys[j], ys[j + 1]) in tile_y:
                continue  # a tile lives here
            tb.box(((xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2, -depth / 2),
                   ((xs[i + 1] - xs[i]) / 2, (ys[j + 1] - ys[j]) / 2, depth / 2), "floor")


def base_slab(tb, origin, depth=1.0):
    """Flat ground under a whole tile (for tiles that are not a height field)."""
    c = (origin[0] + TILE / 2, origin[1] + TILE / 2)
    tb.box((c[0], c[1], -depth / 2), (TILE / 2, TILE / 2, depth / 2), "floor")


def course_extent():
    rows, cols = len(LAYOUT), len(LAYOUT[0])
    return cols * TILE + (cols - 1) * GAP, rows * TILE + (rows - 1) * GAP
