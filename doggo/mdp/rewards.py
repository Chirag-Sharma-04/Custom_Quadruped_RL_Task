"""Doggo's own reward terms. Everything else is borrowed from Spot (see mdp/__init__.py)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def feet_lateral_distance_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    threshold: float,
    body_y_offset: float = 0.0,
    max_distance: float | None = None,
) -> torch.Tensor:
    """Keep each foot between `threshold` and `max_distance` metres from the centre line.

    Too close: the "criss-cross" gait, where feet swing across under the body.
    Too far: a splayed, wide stance (the first rough-terrain policy walked with its feet
    31-33 cm out). It looks at where the feet actually are, so it catches both no matter
    which joints cause them. The penalty grows with the square of how far outside the band
    a foot is.

    body_y_offset: how far the real centre line is from the body frame's origin, sideways.
    For Doggo that's 0.099 m.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    feet = robot.data.body_pos_w[:, asset_cfg.body_ids, :]  # (envs, 4, 3), world frame
    rel = feet - robot.data.root_pos_w.unsqueeze(1)
    # rotate into the body frame so "sideways" means sideways for the robot
    n_feet = rel.shape[1]
    quat = robot.data.root_quat_w.unsqueeze(1).expand(-1, n_feet, -1).reshape(-1, 4)
    rel_b = quat_apply_inverse(quat, rel.reshape(-1, 3)).reshape(-1, n_feet, 3)
    sideways = (rel_b[:, :, 1] - body_y_offset).abs()
    too_close = torch.clamp(threshold - sideways, min=0.0)
    penalty = too_close.square().sum(dim=1)
    if max_distance is not None:
        too_wide = torch.clamp(sideways - max_distance, min=0.0)
        penalty = penalty + too_wide.square().sum(dim=1)
    return penalty


# Crouch poses, as joint offsets from the standing pose, for a few body heights. Worked out from
# the URDF leg kinematics: each foot stays at the same spot under the body while it lowers.
# Between the listed heights the offsets are interpolated linearly (the real curve is close to
# linear, within 0.03 rad). Keys are regexes on joint names; joints not listed don't move.
CROUCH_POSES = {
    0.44: {},
    0.35: {"f[lr]_hy": 0.224, "h[lr]_hy": 0.267, "f[lr]_kn": -0.403, "h[lr]_kn": -0.391},
    0.25: {"f[lr]_hy": 0.434, "h[lr]_hy": 0.547, "f[lr]_kn": -0.753, "h[lr]_kn": -0.724},
}
_crouch_tables = {}


def crouch_offset(robot: Articulation, height: torch.Tensor) -> torch.Tensor:
    """Joint offsets from the standing pose for a body height (envs,), as (envs, joints).
    Heights outside the table are clamped to its ends."""
    import re

    key = id(robot)
    if key not in _crouch_tables:
        heights = sorted(CROUCH_POSES)
        table = torch.zeros(len(heights), len(robot.joint_names), device=height.device)
        for i, h in enumerate(heights):
            for pattern, value in CROUCH_POSES[h].items():
                for j, name in enumerate(robot.joint_names):
                    if re.fullmatch(pattern, name):
                        table[i, j] = value
        _crouch_tables[key] = (torch.tensor(heights, device=height.device), table)
    hs, table = _crouch_tables[key]
    h = height.clamp(hs[0], hs[-1])
    i = torch.searchsorted(hs, h, right=True).clamp(1, len(hs) - 1)
    w = ((h - hs[i - 1]) / (hs[i] - hs[i - 1])).unsqueeze(1)
    return table[i - 1] * (1 - w) + table[i] * w


def joint_position_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    height_command: str | None = None,
) -> torch.Tensor:
    """How far the chosen joints are from the standing pose. Stronger when told to stand still.

    Same as Spot's version except that it only looks at the joints in `asset_cfg`. Spot's
    ignores that and always uses all 12 joints, so in the old setup the "hip only" and
    "knee only" penalties were really three copies of the same whole-body penalty.

    height_command: name of a body height command. If given, the target is the crouch pose
    for the commanded height (see CROUCH_POSES) instead of the standing pose.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    target = robot.data.default_joint_pos
    if height_command is not None:
        target = target + crouch_offset(robot, env.command_manager.get_command(height_command)[:, 0])
    error = torch.linalg.norm(robot.data.joint_pos[:, ids] - target[:, ids], dim=1)
    command = torch.linalg.norm(env.command_manager.get_command("base_velocity"), dim=1)
    speed = torch.linalg.norm(robot.data.root_lin_vel_b[:, :2], dim=1)
    moving = (command > 0.0) | (speed > velocity_threshold)
    return torch.where(moving, error, stand_still_scale * error)


def ground_height_under(env: ManagerBasedRLEnv, points: torch.Tensor, sensor_name: str = "height_scanner") -> torch.Tensor:
    """Height of the ground below each point, taken from the closest height-scan ray.

    points: (envs, n, 3) in world coordinates. Returns (envs, n).
    The scan grid is 10 cm, so this is off by at most ~7 cm sideways. Good enough for
    "how high is this foot above the ground".
    """
    hits = env.scene.sensors[sensor_name].data.ray_hits_w  # (envs, rays, 3)
    # a ray that hit nothing comes back as inf; push those far away so they're never picked
    hits = torch.nan_to_num(hits, nan=1e6, posinf=1e6, neginf=-1e6)
    dist = torch.sum((points[:, :, None, :2] - hits[:, None, :, :2]) ** 2, dim=-1)  # (envs, n, rays)
    closest = torch.argmin(dist, dim=-1)
    return torch.gather(hits[..., 2], 1, closest)


def body_height_above_ground(
    env: ManagerBasedRLEnv,
    robot: Articulation,
    sensor_name: str = "height_scanner",
    body_centre: tuple[float, float] = (-0.04, 0.099),
    radius: float = 0.25,
) -> torch.Tensor:
    """Body height above the ground under it, (envs,).

    "Ground" is the average of the height-scan hits within `radius` of the body's real centre
    (the body frame sits off-centre, see body_centre), so a single rail under the body barely
    moves it.
    """
    centre_b = torch.tensor([body_centre[0], body_centre[1], 0.0], device=env.device).expand(env.num_envs, 3)
    centre_w = robot.data.root_pos_w + quat_apply(robot.data.root_quat_w, centre_b)
    hits = env.scene.sensors[sensor_name].data.ray_hits_w  # (envs, rays, 3)
    ok = torch.isfinite(hits).all(dim=-1)
    near = ok & (torch.sum((hits[..., :2] - centre_w[:, None, :2]) ** 2, dim=-1) < radius**2)
    hit_z = torch.where(near, hits[..., 2], torch.zeros_like(hits[..., 2]))
    ground = hit_z.sum(dim=1) / near.sum(dim=1).clamp(min=1)
    return robot.data.root_pos_w[:, 2] - ground


def base_height_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    stand_still_scale: float,
    velocity_threshold: float,
    sensor_name: str = "height_scanner",
    height_command: str | None = None,
) -> torch.Tensor:
    """Squared error between the body height above the ground and the target height.

    Without this, the policy learned to squat to ~22 cm whenever it was told to stand still
    (half its normal height): squatting is steadier, and nothing asked it to stand tall.
    `stand_still_scale` makes it stronger when told to stand.

    height_command: name of a body height command. If given, its value is the target and
    `target_height` is ignored.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    target = target_height
    if height_command is not None:
        target = env.command_manager.get_command(height_command)[:, 0]
    error = torch.square(body_height_above_ground(env, robot, sensor_name) - target)

    command = torch.linalg.norm(env.command_manager.get_command("base_velocity"), dim=1)
    speed = torch.linalg.norm(robot.data.root_lin_vel_b[:, :2], dim=1)
    moving = (command > 0.0) | (speed > velocity_threshold)
    return torch.where(moving, error, stand_still_scale * error)


def base_height_tracking_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    height_command: str,
    std: float,
    sensor_name: str = "height_scanner",
) -> torch.Tensor:
    """exp(-(error / std)^2) for the body height above the ground vs the commanded height:
    1 on target, 0.37 at `std` off. Pairs with base_height_penalty, which handles big errors."""
    robot: Articulation = env.scene[asset_cfg.name]
    target = env.command_manager.get_command(height_command)[:, 0]
    error = body_height_above_ground(env, robot, sensor_name) - target
    return torch.exp(-torch.square(error / std))


def foot_clearance_terrain_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_name: str,
    target_height: float,
    std: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Reward swinging feet for being about `target_height` above the ground below them.

    Spot's version uses the foot's height above z = 0, which is wrong anywhere the ground
    isn't at z = 0 (slopes, stairs, the railway embankment). Feet on the ground barely
    count, because the error is weighted by how fast each foot is moving.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    feet = robot.data.body_pos_w[:, asset_cfg.body_ids, :]
    clearance = feet[..., 2] - ground_height_under(env, feet, sensor_name)
    error = (clearance - target_height) ** 2
    foot_speed = torch.norm(robot.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2)
    swinging = torch.tanh(tanh_mult * foot_speed)
    return torch.exp(-torch.sum(error * swinging, dim=1) / std)


def feet_stumble_penalty(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, ratio: float = 2.0) -> torch.Tensor:
    """Number of feet being pushed more sideways than up, i.e. a toe hitting the side of
    something (a rail, a step edge) instead of landing on top of it."""
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :]
    sideways = torch.norm(forces[..., :2], dim=-1)
    upward = forces[..., 2].abs()
    stumbling = (sideways > ratio * upward) & (sideways > 1.0)  # ignore tiny forces
    return stumbling.sum(dim=1).float()
