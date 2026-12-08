"""Score a trained Doggo policy terrain by terrain.

Builds one test field: one column per terrain type and one row per difficulty level. Robots
are spread evenly over it, each told to walk forward at --speed m/s in whatever direction
it spawned facing (so on the railway some cross the tracks and some walk along them). After
--seconds it prints, per terrain and level:

  success  % of robots that stayed up AND covered at least half the commanded distance
  falls    % whose body or upper leg hit the ground
  dist     mean distance covered (m)
  v_err    mean |forward speed - command| while upright (m/s)
  height   mean body height above the ground while upright (m); with --body_height, aim for that

    ./isaaclab.sh -p $DOGGO/doggo/scripts/evaluate.py \
        --checkpoint ~/IsaacLab/logs/rsl_rl/doggo_rough/<run>/model_15000.pt

--checkpoint random runs an untrained network, only to check the script itself works.
"""

import argparse
import csv
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Rough-Doggo-Play-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--levels", type=int, default=5, help="number of difficulty rows")
parser.add_argument("--robots_per_cell", type=int, default=8)
parser.add_argument("--speed", type=float, default=0.8)
parser.add_argument("--seconds", type=float, default=15.0)
parser.add_argument("--csv", default=None, help="also write the table here")
parser.add_argument("--body_height", type=float, default=None, help="body height command (m), for policies that take one")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

from importlib.metadata import version  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from isaaclab_tasks.manager_based.locomotion.velocity.config.doggo.mdp.rewards import body_height_above_ground  # noqa: E402


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    gen = cfg.scene.terrain.terrain_generator
    terrains = list(gen.sub_terrains)
    # one column per terrain type, equal proportions -> column c is terrain c
    for sub in gen.sub_terrains.values():
        sub.proportion = 1.0 / len(terrains)
    gen.num_cols, gen.num_rows = len(terrains), args.levels
    gen.curriculum = True                    # row r = difficulty band r
    cfg.curriculum.terrain_levels = None     # ...and never move robots between rows
    cfg.scene.num_envs = len(terrains) * args.levels * args.robots_per_cell
    cfg.scene.env_spacing = 2.5

    # same task for everyone: walk forward, no pushes, one long episode
    c = cfg.commands.base_velocity
    c.ranges.lin_vel_x = (args.speed, args.speed)
    c.ranges.lin_vel_y = (0.0, 0.0)
    c.ranges.ang_vel_z = (0.0, 0.0)
    c.rel_standing_envs = 0.0
    c.heading_command = False  # straight ahead, no heading target
    c.resampling_time_range = (1e6, 1e6)
    if args.body_height is not None:
        h = cfg.commands.body_height
        h.range = (args.body_height, args.body_height)
        h.rel_nominal_envs = 0.0
        h.resampling_time_range = (1e6, 1e6)
    cfg.events.push_robot = None
    cfg.episode_length_s = args.seconds + 5.0
    cfg.terminations.terrain_out_of_bounds = None

    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
    sim = env.unwrapped

    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    if args.checkpoint != "random":
        runner.load(os.path.expanduser(args.checkpoint))
    policy = runner.get_inference_policy(device=sim.device)

    # pin every robot to its cell, then start
    n = sim.num_envs
    ids = torch.arange(n, device=sim.device)
    col = ids % len(terrains)
    row = (ids // len(terrains)) % args.levels
    terrain = sim.scene.terrain
    terrain.terrain_levels[:] = row
    terrain.terrain_types[:] = col
    terrain.env_origins[:] = terrain.terrain_origins[row, col]
    res = env.reset()
    obs = res[0] if isinstance(res, tuple) else res

    robot = sim.scene["robot"]
    start = robot.data.root_pos_w[:, :2].clone()
    alive = torch.ones(n, dtype=torch.bool, device=sim.device)
    dist = torch.zeros(n, device=sim.device)
    verr_sum = torch.zeros(n, device=sim.device)
    verr_cnt = torch.zeros(n, device=sim.device)
    h_sum = torch.zeros(n, device=sim.device)
    steps = int(args.seconds / sim.step_dt)
    with torch.inference_mode():
        for _ in range(steps):
            obs, _, dones, _ = env.step(policy(obs))[:4]
            fell = dones.bool() & ~sim.termination_manager.time_outs
            dist = torch.where(alive, torch.norm(robot.data.root_pos_w[:, :2] - start, dim=1), dist)
            verr = (robot.data.root_lin_vel_b[:, 0] - args.speed).abs()
            verr_sum += torch.where(alive, verr, torch.zeros_like(verr))
            verr_cnt += alive.float()
            h_sum += torch.where(alive, body_height_above_ground(sim, robot), torch.zeros_like(verr))
            alive &= ~fell

    need = 0.5 * args.speed * args.seconds
    rows = []
    hcmd = "" if args.body_height is None else f", body height {args.body_height:.2f} m"
    print(f"\n==== {args.checkpoint}: walk {args.speed} m/s{hcmd} for {args.seconds:.0f} s "
          f"(success = upright and >= {need:.1f} m) ====", flush=True)
    print(f"  {'terrain':12s} {'level':>5s} {'robots':>6s} {'success':>8s} {'falls':>6s} {'dist m':>7s} {'v_err':>6s} {'height':>6s}")
    for t, name in enumerate(terrains):
        for r in range(args.levels):
            m = (col == t) & (row == r)
            k = int(m.sum())
            ok = (alive & (dist >= need) & m).sum().item() / k
            falls = (~alive & m).sum().item() / k
            d = dist[m].mean().item()
            ve = (verr_sum[m] / verr_cnt[m].clamp(min=1)).mean().item()
            hh = (h_sum[m] / verr_cnt[m].clamp(min=1)).mean().item()
            rows.append([name, r, k, ok, falls, d, ve, hh])
            print(f"  {name:12s} {r:5d} {k:6d} {100*ok:7.0f}% {100*falls:5.0f}% {d:7.2f} {ve:6.2f} {hh:6.3f}", flush=True)
    print(f"  overall success {100*sum(x[3] for x in rows)/len(rows):.0f}%", flush=True)

    if args.csv:
        os.makedirs(os.path.dirname(os.path.expanduser(args.csv)) or ".", exist_ok=True)
        with open(os.path.expanduser(args.csv), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["terrain", "level", "robots", "success", "falls", "dist_m", "v_err", "height_m"])
            w.writerows(rows)
        print(f"csv: {args.csv}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
