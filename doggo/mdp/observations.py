"""Doggo's own observation terms."""

import torch

from isaaclab.managers import SceneEntityCfg


def feet_contact_obs(env, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    """1 for each foot on the ground (more than `threshold` newtons), 0 for each foot in the air.

    Only the critic gets this. A real robot can't measure foot contact reliably, but during
    training it helps the critic judge the gait.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    force = torch.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1)
    return (force > threshold).float()


def height_command_obs(env, command_name: str, nominal: float = 0.44, span: float = 0.19) -> torch.Tensor:
    """The body height command, scaled so the normal height is 0 and the lowest (0.25 m) is -1.
    On the real robot: (target_height - 0.44) / 0.19."""
    return (env.command_manager.get_command(command_name) - nominal) / span
