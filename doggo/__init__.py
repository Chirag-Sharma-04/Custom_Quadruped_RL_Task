"""Doggo walking tasks. This folder is symlinked into Isaac Lab as
IsaacLab/source/isaaclab_tasks/.../locomotion/velocity/config/doggo, which is how Isaac Lab
finds and registers these four tasks:

  Isaac-Velocity-Flat-Doggo-v0         train on flat ground (stage 1)
  Isaac-Velocity-Flat-Doggo-Play-v0    watch the flat policy
  Isaac-Velocity-Rough-Doggo-v0        train on rough ground, slopes, steps and railway
  Isaac-Velocity-Rough-Doggo-Play-v0   watch the rough policy
"""

import gymnasium as gym

from . import agents

TASKS = [
    # (task name, env settings, PPO settings)
    ("Isaac-Velocity-Flat-Doggo-v0", "flat_env_cfg:DoggoFlatEnvCfg", "DoggoFlatPPORunnerCfg"),
    ("Isaac-Velocity-Flat-Doggo-Play-v0", "flat_env_cfg:DoggoFlatEnvCfg_PLAY", "DoggoFlatPPORunnerCfg"),
    ("Isaac-Velocity-Rough-Doggo-v0", "rough_env_cfg:DoggoRoughEnvCfg", "DoggoRoughPPORunnerCfg"),
    ("Isaac-Velocity-Rough-Doggo-Play-v0", "rough_env_cfg:DoggoRoughEnvCfg_PLAY", "DoggoRoughPPORunnerCfg"),
]

for name, env_cfg, ppo_cfg in TASKS:
    gym.register(
        id=name,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{env_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{ppo_cfg}",
        },
    )
