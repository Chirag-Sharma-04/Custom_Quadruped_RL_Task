"""Drop the robot on flat ground with no policy and check that it stands.

The policy output is held at zero, which means "hold the standing pose", so this shows
whether the robot can carry itself in its starting pose. It also prints what we measured
about the robot: part masses, joint limits, where the feet are, which parts touch the
ground, and how much torque standing takes.

    cd ~/IsaacLab
    ./isaaclab.sh -p $DOGGO/doggo/scripts/drop_test.py                 # with a video
    ./isaaclab.sh -p $DOGGO/doggo/scripts/drop_test.py --no_video      # numbers only

Good result: height settles around 0.43-0.45 m, tilt stays under ~3 degrees, and only the
four feet are touching the ground.
"""

import argparse
import math
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Flat-Doggo-Play-v0")
parser.add_argument("--seconds", type=float, default=6.0)
parser.add_argument("--out", default=os.path.join(REPO, "out", "drop_test.mp4"))
parser.add_argument("--no_video", action="store_true")
parser.add_argument("--closeup", action="store_true", help="low camera on the feet, to see if the toes touch the ground")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = not args.no_video
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401  (this registers the Doggo tasks)
from isaaclab.utils.math import quat_apply_inverse  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)

    # Just the robot and gravity: no random shoves, mass changes or joint offsets,
    # and don't end the episode if something touches the ground (we want to see it).
    for name in ("push_robot", "add_base_mass", "base_com", "actuator_gains"):
        if hasattr(cfg.events, name):
            setattr(cfg.events, name, None)
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    cfg.terminations.body_contact = None
    # always test on a flat tile (play tasks mix in bumps, slopes, rails...)
    terrain = cfg.scene.terrain.terrain_generator
    flat = terrain.sub_terrains["flat"]
    flat.proportion = 1.0
    terrain.sub_terrains = {"flat": flat}
    cfg.episode_length_s = args.seconds + 2.0
    # camera follows the robot
    cfg.viewer.eye = (0.35, -0.9, 0.0) if args.closeup else (1.6, 1.6, 0.9)
    cfg.viewer.lookat = (0.35, 0.1, -0.38) if args.closeup else (0.0, 0.1, 0.3)
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.asset_name = "robot"

    env = gym.make(args.task, cfg=cfg, render_mode=None if args.no_video else "rgb_array")
    sim = env.unwrapped
    robot = sim.scene["robot"]
    contacts = sim.scene.sensors["contact_forces"]

    masses = robot.root_physx_view.get_masses()[0]
    print("\n== parts and masses (kg) ==", flush=True)
    for name, m in zip(robot.body_names, masses.tolist()):
        print(f"  {name:10s} {m:6.3f}", flush=True)
    print(f"  {'total':10s} {masses.sum().item():6.3f}", flush=True)

    motor = cfg.scene.robot.actuators["doggo_legs"]
    print(f"\n== motors: stiffness {motor.stiffness}, damping {motor.damping}, "
          f"max torque {motor.effort_limit} Nm, max speed {motor.velocity_limit} rad/s ==", flush=True)
    limits = robot.data.joint_pos_limits[0]
    for i, name in enumerate(robot.joint_names):
        print(f"  {name:6s} range [{limits[i, 0]:+.2f}, {limits[i, 1]:+.2f}] rad, "
              f"standing pose {robot.data.default_joint_pos[0, i]:+.2f}", flush=True)

    # ---- drop it and watch ----
    env.reset()
    hold_pose = torch.zeros(1, sim.action_manager.total_action_dim, device=sim.device)
    feet = [i for i, n in enumerate(robot.body_names) if n.endswith("_foot")]
    frames = []
    print("\n== drop test ==\n  time s   height m   tilt deg   lowest foot m", flush=True)
    steps = int(args.seconds / sim.step_dt)
    for k in range(steps):
        env.step(hold_pose)
        if not args.no_video and k % 2 == 0:
            frames.append(env.render())
        if k % 25 == 0 or k == steps - 1:
            height = robot.data.root_pos_w[0, 2].item()
            down = -robot.data.projected_gravity_b[0, 2].item()  # 1.0 when perfectly level
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, down))))
            lowest_foot = robot.data.body_pos_w[0, feet, 2].min().item()
            print(f"  {k * sim.step_dt:6.2f}   {height:8.3f}   {tilt:8.2f}   {lowest_foot:8.3f}", flush=True)

    # ---- where things are once it has settled, in the body frame (x forward, y left) ----
    print("\n== at rest, body frame (m) ==", flush=True)
    origin, rot = robot.data.root_pos_w[0], robot.data.root_quat_w[0:1]

    def in_body_frame(p):
        return quat_apply_inverse(rot, (p - origin).unsqueeze(0))[0].tolist()

    for i, name in enumerate(robot.body_names):
        if name.endswith(("_foot", "_hip")):
            x, y, z = in_body_frame(robot.data.body_pos_w[0, i])
            print(f"  {name:10s} x {x:+.3f}  y {y:+.3f}  z {z:+.3f}", flush=True)
    com = (robot.data.body_com_pos_w[0] * masses.to(sim.device)[:, None]).sum(0) / masses.sum()
    x, y, z = in_body_frame(com)
    print(f"  {'whole CoM':10s} x {x:+.3f}  y {y:+.3f}  z {z:+.3f}", flush=True)

    force = contacts.data.net_forces_w[0].norm(dim=-1)
    touching = [f"{n} {f:.1f} N" for n, f in zip(contacts.body_names, force.tolist()) if f > 0.5]
    print("  touching the ground: " + (", ".join(touching) or "nothing"), flush=True)
    # lowest point of each lower-leg and foot collision shape, above the ground under the robot
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics
    from isaaclab.utils.math import quat_apply

    stage = omni.usd.get_context().get_stage()
    ground_z = sim.scene.env_origins[0, 2].item()
    print("  lowest point of each collision shape above the ground (m):", flush=True)
    for i, name in enumerate(robot.body_names):
        if not name.endswith(("_lleg", "_foot")):
            continue
        body = stage.GetPrimAtPath(f"/World/envs/env_0/Robot/{name}")
        body_m = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        lowest = []
        for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if not (prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsActive()):
                continue
            for mesh in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                if mesh.IsA(UsdGeom.Mesh):
                    pts = torch.tensor(UsdGeom.Mesh(mesh).GetPointsAttr().Get(), dtype=torch.float32)
                elif mesh.IsA(UsdGeom.Sphere):
                    r = UsdGeom.Sphere(mesh).GetRadiusAttr().Get()
                    pts = torch.tensor([[0.0, 0.0, -r], [0.0, 0.0, r]])  # rough: only valid if upright
                else:
                    continue
                # mesh points -> body frame (USD, static offsets) -> world (simulated body pose)
                m = torch.tensor(UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                                 * body_m.GetInverse(), dtype=torch.float32)
                p_body = pts @ m[:3, :3] + m[3, :3]
                p_world = quat_apply(robot.data.body_quat_w[0, i].cpu().expand(len(p_body), 4), p_body) \
                    + robot.data.body_pos_w[0, i].cpu()
                k = int(p_world[:, 2].argmin())
                foot_i = robot.body_names.index(name.replace("_lleg", "_foot"))
                from_foot = (p_world[k] - robot.data.body_pos_w[0, foot_i].cpu()).norm().item()
                lowest.append(f"{prim.GetName()} {p_world[k, 2].item() - ground_z:+.4f} "
                              f"(that point is {from_foot * 100:.1f} cm from the foot centre)")
        print(f"    {name:8s} " + ", ".join(lowest), flush=True)

    torque = robot.data.applied_torque[0]
    print("  torque to stand (Nm): " + ", ".join(f"{n} {t:+.1f}" for n, t in zip(robot.joint_names, torque.tolist())),
          flush=True)

    if frames:
        import imageio

        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        imageio.mimsave(args.out, frames, fps=round(1 / (2 * sim.step_dt)))
        print(f"\nvideo: {args.out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
