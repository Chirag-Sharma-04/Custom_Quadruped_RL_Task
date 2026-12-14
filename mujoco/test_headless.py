"""Acceptance test: walk straight at a fixed speed over every tile; report falls and speed error."""
import argparse
import sys

import numpy as np

import build_scene
from sim import DoggoSim

p = argparse.ArgumentParser()
p.add_argument("--speed", type=float, default=0.8)
p.add_argument("--seconds", type=float, default=14.0)
p.add_argument("--tiles", nargs="*")
p.add_argument("--difficulty", type=float, default=1.0)
p.add_argument("--policy", default=None)
p.add_argument("--height", type=float, default=0.44)
p.add_argument("--noise", type=float, default=1.0, help="training sensor noise scale (0 = none)")
args = p.parse_args()
from sim import DEFAULT_POLICY
args.policy = args.policy or DEFAULT_POLICY

path, tiles = build_scene.build(difficulty=args.difficulty)
sim = DoggoSim(path, policy=args.policy, noise=args.noise, start="standing")
print(f"{'tile':12s} {'fell':5s} {'dist m':>7s} {'mean vx':>8s} {'err':>6s} {'min up':>7s} {'max z':>6s}")
for name, xy, yaw in tiles:
    if args.tiles and name not in args.tiles:
        continue
    sim.reset(xy, yaw); sim.height_cmd = args.height
    for _ in range(50):  # 1 s settle with zero command
        sim.step((0, 0, 0))
    x0 = sim.data.xpos[sim.body].copy()
    vx, minup, maxz, fell = [], 1.0, 0.0, False
    for _ in range(int(args.seconds / 0.02)):
        sim.step((args.speed, 0, 0))
        vx.append(sim.data.qvel[0] * np.cos(sim.yaw()) + sim.data.qvel[1] * np.sin(sim.yaw()))
        minup = min(minup, sim.upright()); maxz = max(maxz, sim.data.xpos[sim.body][2])
        if sim.fallen():
            fell = True
            break
    x1 = sim.data.xpos[sim.body]
    print(f"{name:12s} {str(fell):5s} {np.linalg.norm(x1[:2]-x0[:2]):7.2f} {np.mean(vx):8.2f} "
          f"{abs(np.mean(vx)-args.speed):6.2f} {minup:7.2f} {maxz:6.2f}", flush=True)
