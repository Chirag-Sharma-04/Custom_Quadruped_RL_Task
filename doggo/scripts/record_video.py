"""Record a video of a trained Doggo policy, with the camera following the robot.

Instead of random commands, the robot gets a fixed script so every video shows the same
things: walk forward, turn, walk sideways, back up, stand still.

    cd ~/IsaacLab
    ./isaaclab.sh -p $DOGGO/doggo/scripts/record_video.py \
        --checkpoint ~/IsaacLab/logs/rsl_rl/doggo_flat/<run>/model_199.pt \
        --out $DOGGO/out/doggo_flat.mp4

For the rough task add --task Isaac-Velocity-Rough-Doggo-Play-v0 (and --only railway to
film just the railway tiles). With a policy that takes a body height command, --body_height 0.3
films the whole clip at that height and --crouch runs a crouch / walk-low / rise demo.
"""

import argparse
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Flat-Doggo-Play-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", default=os.path.join(REPO, "out", "doggo.mp4"))
parser.add_argument("--only", default=None, help="rough task only: film one terrain type, e.g. railway")
parser.add_argument("--level", type=float, default=0.5, help="difficulty when --only is used")
parser.add_argument("--closeup", action="store_true", help="low camera on the feet")
parser.add_argument("--tiles", type=int, default=5, help="with --only: a tiles x tiles field, so the robot stays on that terrain")
parser.add_argument("--straight", action="store_true", help="mostly walk straight (good for crossing rails)")
parser.add_argument("--body_height", type=float, default=None, help="body height command (m) for the whole clip, for policies that take one")
parser.add_argument("--crouch", action="store_true", help="height demo: stand, crouch, walk low, come back up")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

from importlib.metadata import version  # noqa: E402

import gymnasium as gym  # noqa: E402
import imageio  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from isaaclab_tasks.manager_based.locomotion.velocity.config.doggo.mdp.rewards import body_height_above_ground  # noqa: E402

# (seconds, forward m/s, sideways m/s, turn rad/s, what's happening)
SCRIPT = [
    (2.0, 0.0, 0.0, 0.0, "standing"),
    (5.0, 0.8, 0.0, 0.0, "walk forward"),
    (4.0, 0.8, 0.0, 0.8, "walk and turn left"),
    (3.0, 0.0, 0.0, -1.2, "turn on the spot"),
    (3.0, 0.0, 0.4, 0.0, "walk sideways"),
    (3.0, -0.5, 0.0, 0.0, "walk backwards"),
    (4.0, 1.3, 0.0, 0.0, "faster"),
    (3.0, 0.0, 0.0, 0.0, "stop and stand"),
]
# --straight: mostly straight lines, so on a railway field the robot crosses tracks
STRAIGHT = [
    (2.0, 0.0, 0.0, 0.0, "standing"),
    (10.0, 0.6, 0.0, 0.0, "walk straight"),
    (3.0, 0.6, 0.0, 0.5, "curve left"),
    (10.0, 0.6, 0.0, 0.0, "walk straight"),
    (3.0, 0.0, 0.0, 0.0, "stop and stand"),
]
# --crouch: the same kind of moves at different body heights (6th value, metres)
CROUCH = [
    (2.0, 0.0, 0.0, 0.0, "standing", 0.44),
    (3.0, 0.0, 0.0, 0.0, "crouch to 0.25 m", 0.25),
    (3.0, 0.0, 0.0, 0.0, "back up to 0.44 m", 0.44),
    (5.0, 0.6, 0.0, 0.0, "walk at 0.44 m", 0.44),
    (5.0, 0.6, 0.0, 0.0, "walk at 0.30 m", 0.30),
    (4.0, 0.4, 0.0, 0.5, "turn at 0.25 m", 0.25),
    (4.0, 0.6, 0.0, 0.0, "rise while walking", 0.44),
    (3.0, 0.0, 0.0, 0.0, "stop and stand", 0.44),
]


def main():
    script = CROUCH if args.crouch else STRAIGHT if args.straight else SCRIPT
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    cfg.events.push_robot = None
    cfg.episode_length_s = sum(s[0] for s in script) + 5.0
    cfg.commands.base_velocity.resampling_time_range = (1e6, 1e6)  # we set the command ourselves
    cfg.commands.base_velocity.debug_vis = False
    has_height = hasattr(cfg.commands, "body_height")
    if has_height:
        cfg.commands.body_height.resampling_time_range = (1e6, 1e6)
    elif args.body_height is not None or args.crouch:
        raise SystemExit("this task has no body height command")
    cfg.scene.terrain.debug_vis = False  # hide the arrows marking where each tile starts
    cfg.terminations.terrain_out_of_bounds = None
    cfg.viewer.eye = (0.35, -0.9, 0.0) if args.closeup else (1.8, -1.8, 0.9)  # side view of the feet / behind-left
    cfg.viewer.lookat = (0.35, 0.1, -0.38) if args.closeup else (0.0, 0.1, 0.2)
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.asset_name = "robot"
    terrain = cfg.scene.terrain.terrain_generator
    if args.only:
        only = terrain.sub_terrains[args.only]
        only.proportion = 1.0
        terrain.sub_terrains = {args.only: only}
        terrain.difficulty_range = (args.level, args.level)
        terrain.curriculum = False
        terrain.num_rows, terrain.num_cols = args.tiles, args.tiles


    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg, render_mode="rgb_array"))
    sim = env.unwrapped

    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(os.path.expanduser(args.checkpoint))
    policy = runner.get_inference_policy(device=sim.device)

    res = env.reset()
    obs = res[0] if isinstance(res, tuple) else res
    command = sim.command_manager.get_term("base_velocity")
    height_cmd = sim.command_manager.get_term("body_height") if has_height else None
    robot = sim.scene["robot"]
    contacts = sim.scene.sensors["contact_forces"]
    feet = [i for i, n in enumerate(contacts.body_names) if n.endswith("_foot")]
    frames, falls = [], 0
    with torch.inference_mode():
        print("  what it was asked            asked fwd/side/turn    actual fwd/side/turn (average)"
              "    % of time each foot is down (fl fr hl hr)   height asked/actual (m)", flush=True)
        for seconds, vx, vy, wz, label, *rest in script:
            h_target = rest[0] if rest else args.body_height if args.body_height is not None else 0.44
            h_sum = 0.0
            actual = torch.zeros(3, device=sim.device)
            down = torch.zeros(len(feet), device=sim.device)
            steps = int(seconds / sim.step_dt)
            for k in range(steps):
                command.vel_command_b[:] = torch.tensor([vx, vy, wz], device=sim.device)
                command.is_standing_env[:] = vx == vy == wz == 0.0
                command.is_heading_env[:] = False  # we give the turn rate directly
                if height_cmd is not None:
                    height_cmd.height[:] = h_target
                obs, _, dones, _ = env.step(policy(obs))[:4]
                falls += int(dones.sum())
                frames.append(sim.render())
                if k >= steps // 4:  # skip the first quarter, while it speeds up / slows down
                    v = robot.data.root_lin_vel_b[0]
                    actual += torch.stack([v[0], v[1], robot.data.root_ang_vel_b[0, 2]])
                    down += (contacts.data.net_forces_w[0, feet].norm(dim=-1) > 1.0).float()
                    if height_cmd is not None:
                        h_sum += body_height_above_ground(sim, robot)[0].item()
            n = steps - steps // 4
            actual /= n
            feet_down = " ".join(f"{100 * d / n:3.0f}" for d in down.tolist())
            height = f"   {h_target:.2f} / {h_sum / n:.3f}" if height_cmd is not None else ""
            print(f"  {label:26s} {vx:+5.2f} {vy:+5.2f} {wz:+5.2f}      {actual[0]:+5.2f} {actual[1]:+5.2f} {actual[2]:+5.2f}"
                  f"           {feet_down}{height}", flush=True)

    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    imageio.mimsave(out, frames, fps=round(1 / sim.step_dt))
    print(f"video: {out}  ({len(frames) * sim.step_dt:.0f} s, falls during recording: {falls})", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
