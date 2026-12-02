"""The ground Doggo trains on.

Isaac Lab builds the world out of 8 m x 8 m tiles: 10 rows, each harder than the last, and
20 columns with a mix of terrain types. Two of the types are ours:

  railway  one or two railway tracks crossing the tile at a random angle: a gravel
           embankment, wooden sleepers and two steel rails at standard gauge. Harder rows
           have taller rails and a higher embankment. The robot starts either between the
           rails (to learn walking along the track) or next to it (to learn crossing).
  slopes   Isaac Lab's pyramid-shaped slope with small random bumps on it, so the robot
           learns uneven hills instead of perfectly smooth ramps.

Real track for reference: gauge 1.435 m, rail head ~7 cm wide and ~17 cm tall, sleepers
~2.6 m x 0.25 m about every 0.6 m. All sizes below are in metres.

To look at the tiles without running a simulation: scripts/terrain_preview.py
"""

from dataclasses import MISSING

import numpy as np
import trimesh

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.terrains.height_field.hf_terrains_cfg import HfPyramidSlopedTerrainCfg
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass


def lerp(low_high, t):
    """Pick a value between (easiest, hardest) for difficulty t in 0..1."""
    return low_high[0] + t * (low_high[1] - low_high[0])


def clip_to_tile(mesh, size_x, size_y):
    """Cut a convex mesh so it fits inside the tile (0..size_x, 0..size_y).

    Tracks are laid at an angle and are longer than the tile, so their ends need cutting off.
    trimesh can do this itself, but only with the `shapely` package, which Isaac Sim doesn't
    ship. All our pieces (boxes, the embankment) are convex, so this is easy enough by hand:
    for each tile wall, keep the corners on the inside, add the points where edges cross
    the wall, and wrap a new convex shape around them.
    """
    lo, hi = mesh.bounds
    if hi[0] <= 0 or hi[1] <= 0 or lo[0] >= size_x or lo[1] >= size_y:
        return None  # completely outside
    if lo[0] >= 0 and lo[1] >= 0 and hi[0] <= size_x and hi[1] <= size_y:
        return mesh  # completely inside

    points, edges = mesh.vertices, mesh.edges_unique
    walls = [(0, 0.0, +1), (0, size_x, -1), (1, 0.0, +1), (1, size_y, -1)]  # (axis, position, inside direction)
    for axis, wall, direction in walls:
        depth = direction * (points[:, axis] - wall)  # >= 0 means inside
        inside = depth >= -1e-9
        if inside.all():
            continue
        if not inside.any():
            return None
        a, b = edges[:, 0], edges[:, 1]
        crossing = inside[a] != inside[b]
        t = depth[a[crossing]] / (depth[a[crossing]] - depth[b[crossing]])
        cut = points[a[crossing]] + t[:, None] * (points[b[crossing]] - points[a[crossing]])
        hull = trimesh.convex.convex_hull(np.vstack([points[inside], cut]))
        points, edges = hull.vertices, hull.edges_unique
    result = trimesh.convex.convex_hull(points)
    return result if result.volume > 1e-6 else None


# ---------------------------------------------------------------------------------------
# Railway
# ---------------------------------------------------------------------------------------
def railway_terrain(difficulty, cfg):
    """Build one railway tile. Returns (list of meshes, spawn point)."""
    size_x, size_y = cfg.size
    rail_height = lerp(cfg.rail_height_range, difficulty)        # above the sleepers
    bed_height = lerp(cfg.bed_height_range, difficulty)          # gravel embankment above the ground
    sleeper_top = bed_height + lerp(cfg.sleeper_proud_range, difficulty)

    # Lay the track out along x around (0, 0), then turn it and move it into place.
    angle = np.random.uniform(0.0, np.pi)
    turn = trimesh.transformations.rotation_matrix(angle, (0, 0, 1))
    tile_centre = np.array([size_x / 2, size_y / 2, 0.0])
    sideways = np.array([-np.sin(angle), np.cos(angle), 0.0])
    length = 2.0 * np.hypot(size_x, size_y)  # long enough to cross the tile at any angle

    # Where the tracks go, measured sideways from the tile centre (where the robot spawns).
    start_on_track = np.random.rand() < cfg.on_track_prob
    if start_on_track:
        offsets = [0.0]
    else:
        offsets = [np.random.choice([-1, 1]) * np.random.uniform(*cfg.beside_offset_range)]
    if np.random.rand() < cfg.second_track_prob:
        # second track further out on the same side, so it never ends up under the robot
        side = np.sign(offsets[0]) or np.random.choice([-1, 1])
        offsets.append(offsets[0] + side * cfg.track_spacing)

    meshes = []

    def add(piece, offset):
        piece.apply_transform(turn)
        piece.apply_translation(tile_centre + offset * sideways)
        piece = clip_to_tile(piece, size_x, size_y)
        if piece is not None:
            meshes.append(piece)

    def box(size, centre):
        return trimesh.creation.box(size, trimesh.transformations.translation_matrix(centre))

    rail_y = cfg.gauge / 2 + cfg.rail_width / 2  # gauge is measured between the inner rail edges
    for offset in offsets:
        # gravel embankment: flat top, sloped sides
        if bed_height > 1e-3:
            top = cfg.bed_top_half_width
            bottom = top + bed_height / np.tan(np.radians(cfg.bed_side_slope_deg))
            corners = [(x, y, z) for x in (-length / 2, length / 2)
                       for y, z in ((-bottom, 0), (bottom, 0), (-top, bed_height), (top, bed_height))]
            add(trimesh.convex.convex_hull(np.array(corners)), offset)

        # sleepers, a little unevenly spaced like real ones, mostly buried in the gravel
        x = -length / 2 + np.random.uniform(0, cfg.sleeper_spacing)
        while x < length / 2:
            # only build the ones that can end up inside the tile
            where = turn[:3, :3] @ np.array([x, 0.0, 0.0]) + tile_centre + offset * sideways
            if -2 < where[0] < size_x + 2 and -2 < where[1] < size_y + 2:
                add(box((cfg.sleeper_width, cfg.sleeper_length, cfg.sleeper_thickness),
                        (x, 0.0, sleeper_top - cfg.sleeper_thickness / 2)), offset)
            x += cfg.sleeper_spacing * np.random.uniform(0.9, 1.1)

        # the two rails, sitting on the sleepers
        for y in (-rail_y, rail_y):
            add(box((length, cfg.rail_width, rail_height), (0.0, y, sleeper_top + rail_height / 2)), offset)

    # flat ground under everything, top at z = 0
    meshes.append(box((size_x, size_y, 1.0), (size_x / 2, size_y / 2, -0.5)))

    # Spawn point: the tile centre, at the height of the highest thing a robot could land on.
    # Robots are placed up to 0.5 m from the centre (random reset) and reach ~0.45 m further
    # with their feet, so anything within 1.2 m counts. Using only the sleeper height put feet
    # inside the rails (up to 15 cm higher), and a foot that starts inside a rail can be pushed
    # out the wrong side and fall through. Found with a reset check: 39 of 3072 resets, all here.
    spawn = np.array([size_x / 2, size_y / 2, spawn_height(meshes, tile_centre[:2], radius=1.2)])
    return meshes, spawn


def spawn_height(meshes, centre_xy, radius, step=0.05):
    """Highest terrain point within `radius` of `centre_xy`, by casting rays straight down."""
    xs = np.arange(-radius, radius + 1e-9, step)
    gx, gy = np.meshgrid(xs, xs)
    inside = gx**2 + gy**2 <= radius**2
    starts = np.stack([gx[inside] + centre_xy[0], gy[inside] + centre_xy[1], np.full(inside.sum(), 10.0)], 1)
    down = np.tile([0.0, 0.0, -1.0], (len(starts), 1))
    hits, _, _ = trimesh.util.concatenate(meshes).ray.intersects_location(starts, down, multiple_hits=False)
    return float(hits[:, 2].max()) if len(hits) else 0.0


@configclass
class RailwayTerrainCfg(SubTerrainBaseCfg):
    """Settings for the railway tile. (a, b) pairs go from easiest (a) to hardest (b) row."""

    function = railway_terrain

    rail_height_range: tuple[float, float] = (0.05, 0.15)    # rail above the sleepers
    bed_height_range: tuple[float, float] = (0.0, 0.12)      # embankment above the ground
    sleeper_proud_range: tuple[float, float] = (0.02, 0.06)  # sleepers sticking out of the gravel
    gauge: float = 1.435
    rail_width: float = 0.07
    sleeper_length: float = 2.6
    sleeper_width: float = 0.25
    sleeper_thickness: float = 0.15
    sleeper_spacing: float = 0.6
    bed_top_half_width: float = 1.7
    bed_side_slope_deg: float = 30.0
    on_track_prob: float = 0.35                    # chance the robot starts between the rails
    beside_offset_range: tuple[float, float] = (2.0, 2.6)  # otherwise, this far from the track
    second_track_prob: float = 0.4
    track_spacing: float = 3.8


# ---------------------------------------------------------------------------------------
# Uneven slopes
# ---------------------------------------------------------------------------------------
@height_field_to_mesh
def rough_slope_terrain(difficulty, cfg):
    """Isaac Lab's pyramid slope (same maths, copied) with random bumps added on top.

    Works on a height map: a grid of heights every `horizontal_scale` metres, stored in units
    of `vertical_scale` metres. The decorator turns it into a mesh.
    """
    slope = lerp(cfg.slope_range, difficulty) * (-1 if cfg.inverted else 1)
    nx = int(cfg.size[0] / cfg.horizontal_scale)
    ny = int(cfg.size[1] / cfg.horizontal_scale)
    peak = slope * cfg.size[0] / 2 / cfg.vertical_scale
    cx, cy = nx // 2, ny // 2
    # 1 in the middle, falling to 0 at the edges, in both directions -> a pyramid
    fx = ((cx - np.abs(cx - np.arange(nx))) / cx).reshape(nx, 1)
    fy = ((cy - np.abs(cy - np.arange(ny))) / cy).reshape(1, ny)
    heights = peak * fx * fy
    # flatten the very top into a platform for spawning
    half_platform = int(cfg.platform_width / cfg.horizontal_scale / 2)
    platform = heights[cx - half_platform, cy - half_platform]
    heights = np.clip(heights, min(0, platform), max(0, platform))

    # bumps: random heights on a coarser grid (stone sized, not needle sized), stretched out
    bump = lerp(cfg.bump_range, difficulty) / cfg.vertical_scale
    step = max(1, int(cfg.bump_size / cfg.horizontal_scale))
    coarse = np.random.uniform(-bump, bump, size=(nx // step + 1, ny // step + 1))
    bumps = np.kron(coarse, np.ones((step, step)))[:nx, :ny]
    return np.rint(heights + bumps).astype(np.int16)


@configclass
class RoughSlopeTerrainCfg(HfPyramidSlopedTerrainCfg):
    function = rough_slope_terrain
    bump_range: tuple[float, float] = MISSING  # bump height +- (m), easiest to hardest
    bump_size: float = 0.2                     # bump width (m)


# ---------------------------------------------------------------------------------------
# The full mix
# ---------------------------------------------------------------------------------------
# Isaac's slope_range is rise over run: 0.55 is about 29 degrees on the hardest row.
DOGGO_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,  # difficulty levels
    num_cols=20,  # tiles per level
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        # share of tiles: railway 30%, slopes 24%, bumpy 15%, the rest 31%
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.05),
        "rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(0.01, 0.08), noise_step=0.01, border_width=0.25
        ),
        "slope_up": RoughSlopeTerrainCfg(
            proportion=0.12, slope_range=(0.0, 0.55), bump_range=(0.0, 0.04), platform_width=2.0, border_width=0.25
        ),
        "slope_down": RoughSlopeTerrainCfg(
            proportion=0.12, slope_range=(0.0, 0.55), bump_range=(0.0, 0.04), platform_width=2.0,
            border_width=0.25, inverted=True,
        ),
        "waves": terrain_gen.HfWaveTerrainCfg(proportion=0.08, amplitude_range=(0.02, 0.15), num_waves=4, border_width=0.25),
        # small steps (3-14 cm) teach high foot lifts, which also help with rails
        "stairs_up": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.05, step_height_range=(0.03, 0.14), step_width=0.35, platform_width=3.0, border_width=1.0
        ),
        "stairs_down": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.05, step_height_range=(0.03, 0.14), step_width=0.35, platform_width=3.0, border_width=1.0
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.08, grid_width=0.45, grid_height_range=(0.02, 0.12), platform_width=2.0
        ),
        "railway": RailwayTerrainCfg(proportion=0.30),
    },
)
