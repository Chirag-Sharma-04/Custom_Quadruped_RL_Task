"""Check that a Doggo task works before spending hours training it.

Builds the task, runs it for a few seconds (random or zero actions), and prints:
  - what the policy and critic see, and how big each part is
  - whether any observation or reward ever came out as NaN / infinity
  - the average of every reward term, to spot one that is always 0 or blows up
  - the mirror check: flipping an observation twice must give it back exactly, and with
    --standing a robot standing still on flat ground must look the same as its mirror image
    (that proves the height scan is centred and the hip signs are flipped correctly)

    cd ~/IsaacLab
    ./isaaclab.sh -p $DOGGO/doggo/scripts/check_env.py                      # rough task
    ./isaaclab.sh -p $DOGGO/doggo/scripts/check_env.py --standing --num_envs 8
    ./isaaclab.sh -p $DOGGO/doggo/scripts/check_env.py --task Isaac-Velocity-Rough-Doggo-Play-v0 \
        --only railway --level 0.8 --num_envs 4 --actions zero --video $DOGGO/out/railway.mp4
"""

import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Rough-Doggo-v0")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--only", default=None, help="use just one terrain type, e.g. railway")
parser.add_argument("--level", type=float, default=None, help="make every tile this difficulty (0..1)")
parser.add_argument("--actions", choices=["zero", "random"], default="random")
parser.add_argument("--standing", action="store_true", help="still robots on flat ground, for the mirror check")
parser.add_argument("--video", default=None, help="save a video of robot 0 here")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = args.video is not None
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

from isaaclab_tasks.manager_based.locomotion.velocity.config.doggo.mdp.symmetry import (  # noqa: E402
    Mirror,
    compute_symmetric_states,
)


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    terrain = cfg.scene.terrain.terrain_generator

    if args.standing:
        args.only, args.actions = "flat", "zero"
        cfg.events.push_robot = None
        cfg.events.reset_base.params["velocity_range"] = {}
        cfg.events.reset_base.params["pose_range"] = {}
        cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
        cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
        for name in ("add_base_mass", "base_com", "actuator_gains"):
            if hasattr(cfg.events, name):
                setattr(cfg.events, name, None)
        cfg.observations.policy.enable_corruption = False
        cfg.commands.base_velocity.rel_standing_envs = 1.0
    if args.only:
        only = terrain.sub_terrains[args.only]
        only.proportion = 1.0
        terrain.sub_terrains = {args.only: only}
    if args.level is not None:
        terrain.difficulty_range = (args.level, args.level)
        terrain.curriculum = False
        terrain.num_rows, terrain.num_cols = 2, 4
        cfg.scene.terrain.max_init_terrain_level = None
    if args.video:
        cfg.viewer.eye = (2.2, 2.2, 1.4)
        cfg.viewer.lookat = (0.0, 0.0, 0.2)
        cfg.viewer.origin_type = "asset_root"
        cfg.viewer.asset_name = "robot"

    env = gym.make(args.task, cfg=cfg, render_mode="rgb_array" if args.video else None)
    sim = env.unwrapped
    obs, _ = env.reset()

    print("\n== what the networks see ==", flush=True)
    manager = sim.observation_manager
    for group, names in manager.active_terms.items():
        parts = ", ".join(f"{n} {tuple(s)}" for n, s in zip(names, manager.group_obs_term_dim[group]))
        print(f"  {group}: {obs[group].shape[1]} numbers = {parts}", flush=True)

    # ---- run it ----
    n_actions = sim.action_manager.total_action_dim
    reward_sum = torch.zeros(len(sim.reward_manager.active_terms), device=sim.device)
    broken, falls, frames = 0, 0, []
    for k in range(args.steps):
        if args.actions == "zero":
            action = torch.zeros(sim.num_envs, n_actions, device=sim.device)
        else:
            action = 0.5 * torch.randn(sim.num_envs, n_actions, device=sim.device)
        obs, reward, fell, _, _ = env.step(action)
        falls += int(fell.sum())
        reward_sum += sim.reward_manager._step_reward.mean(0)
        broken += sum(int((~torch.isfinite(obs[g])).sum()) for g in obs.keys())
        broken += int((~torch.isfinite(reward)).sum())
        if args.video and k % 2 == 0:
            frames.append(env.render())

    print(f"\n== {args.steps} steps with {args.actions} actions: {broken} NaN/inf values, {falls} falls ==", flush=True)
    print("  average reward per term (per second):", flush=True)
    for name, value in zip(sim.reward_manager.active_terms, (reward_sum / args.steps).tolist()):
        print(f"    {name:24s} {value:+9.4f}", flush=True)

    # ---- mirror checks ----
    print("\n== mirror check ==", flush=True)
    mirror = Mirror(sim)
    for group in mirror.layout:
        x = obs[group]
        twice = (mirror.flip(group, mirror.flip(group, x)) - x).abs().max().item()
        print(f"  {group}: flipped twice vs original, biggest difference {twice:.1e} (should be 0)", flush=True)
        if args.standing:
            once = mirror.flip(group, x)
            diffs = ", ".join(f"{name} {(once[:, a:b] - x[:, a:b]).abs().max().item():.3f}"
                              for name, a, b in mirror.layout[group])
            print(f"    standing robot vs its mirror image (should all be small): {diffs}", flush=True)

    # the same call PPO makes during training
    batch = TensorDict({g: obs[g] for g in obs.keys()}, batch_size=[sim.num_envs])
    doubled_obs, doubled_actions = compute_symmetric_states(env, batch, torch.zeros(sim.num_envs, n_actions, device=sim.device))
    print(f"  training call: {sim.num_envs} samples in -> {doubled_obs.batch_size[0]} observations "
          f"and {doubled_actions.shape[0]} actions out", flush=True)

    if frames:
        import imageio

        path = os.path.expanduser(args.video)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        imageio.mimsave(path, frames, fps=25)
        print(f"\nvideo: {path}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
