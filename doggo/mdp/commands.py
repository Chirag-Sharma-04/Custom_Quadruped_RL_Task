"""Body height command: how high the body should be above the ground, in metres.

The fourth command next to forward speed, sideways speed and turning. On the real robot it
comes from the joystick or a planner (for example: "there's a 35 cm gap ahead, go to 0.28 m").
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from .rewards import body_height_above_ground

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class BodyHeightCommand(CommandTerm):
    """A random target height per robot, redrawn every few seconds."""

    cfg: BodyHeightCommandCfg

    def __init__(self, cfg: BodyHeightCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.height = torch.full((self.num_envs, 1), cfg.nominal, device=self.device)
        self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        return f"BodyHeightCommand: {self.cfg.range[0]:.2f}-{self.cfg.range[1]:.2f} m, nominal {self.cfg.nominal:.2f} m"

    @property
    def command(self) -> torch.Tensor:
        """(envs, 1) target body height in metres."""
        return self.height

    def _update_metrics(self):
        # average |error| over an episode, same bookkeeping as the velocity command
        steps = self._env.max_episode_length_s / self._env.step_dt
        actual = body_height_above_ground(self._env, self.robot, self.cfg.sensor_name)
        self.metrics["error_height"] += (actual - self.height[:, 0]).abs() / steps

    def _resample_command(self, env_ids: Sequence[int]):
        n = len(env_ids)
        h = torch.empty(n, device=self.device).uniform_(*self.cfg.range)
        # some robots always get the normal height, so plain walking stays the main skill
        nominal = torch.rand(n, device=self.device) < self.cfg.rel_nominal_envs
        h[nominal] = self.cfg.nominal
        self.height[env_ids, 0] = h

    def _update_command(self):
        pass


@configclass
class BodyHeightCommandCfg(CommandTermCfg):
    class_type: type = BodyHeightCommand
    asset_name: str = "robot"
    sensor_name: str = "height_scanner"
    range: tuple[float, float] = (0.25, 0.44)
    nominal: float = 0.44
    rel_nominal_envs: float = 0.3
    resampling_time_range: tuple[float, float] = (5.0, 10.0)
