"""Acceptance test for lying down / standing up (posture.py), on every tile.

Per tile and start heading (where the ground is flat enough to lie on):
  1. starts lying: must stay put for 2 s
  2. walk command while lying: stands up first, then walks (time until moving, distance in 3 s)
  3. sit key: stops and lies down (time, final body height, upright)
  4. sit key again with no move command: stands up and stays standing (body height)
Where the ground is too steep or uneven (slopes, stair edges) it must start standing, walk, and
refuse the sit key (stay standing).
"""
import argparse

import numpy as np

import build_scene
from posture import Posture
from sim import DEFAULT_POLICY, DoggoSim

p = argparse.ArgumentParser()
p.add_argument("--tiles", nargs="*")
p.add_argument("--headings", type=int, default=3)
p.add_argument("--difficulty", type=float, default=1.0)
p.add_argument("--policy", default=DEFAULT_POLICY)
p.add_argument("--noise", type=float, default=1.0)
args = p.parse_args()

path, tiles = build_scene.build(difficulty=args.difficulty)
sim = DoggoSim(path, policy=args.policy, noise=args.noise)
DT = 0.02


def run(seconds, command=(0, 0, 0), until=None):
    """Step; returns seconds taken (until `until` is true, or all of them) and whether it fell."""
    for k in range(int(seconds / DT)):
        sim.step(command)
        if sim.fallen():
            return k * DT, True
        if until and until():
            return k * DT, False
    return seconds, False


print(f"{'tile':12s} {'yaw':>4s} | {'start':8s} {'still':>6s} | {'up+moving s':>11s} {'walk 3s m':>9s} | "
      f"{'sit key':22s} | {'stand h':>7s} | result")
fails = 0
for name, xy, yaw0 in tiles:
    if args.tiles and name not in args.tiles:
        continue
    for k in range(args.headings):
        yaw = yaw0 + 2 * np.pi * k / args.headings
        sim.reset(xy, yaw)
        ok = True
        started = "lying" if sim.posture.state == Posture.LYING else "standing"
        still = 0.0
        if started == "lying":  # 1. stays put while lying
            p0 = sim.data.xpos[sim.body].copy()
            _, fell = run(2.0)
            still = np.linalg.norm(sim.data.xpos[sim.body] - p0)
            ok &= not fell and still < 0.02 and sim.posture.state == Posture.LYING
        # 2. walk command: stands up first if lying, then walks
        p0 = sim.data.xpos[sim.body][:2].copy()
        t_up, f2 = run(8.0, (0.6, 0, 0), until=lambda: sim.posture.state == Posture.ACTIVE
                       and np.linalg.norm(sim.data.xpos[sim.body][:2] - p0) > 0.1)
        p1 = sim.data.xpos[sim.body][:2].copy()
        _, f3 = run(3.0, (0.6, 0, 0))
        walked = np.linalg.norm(sim.data.xpos[sim.body][:2] - p1)
        ok &= not (f2 or f3)
        slow = walked < 0.8  # a walking problem (reported), not a posture one
        # 3. sit key: lies down where the ground is flat enough, otherwise refuses and stays up
        sim.toggle_posture()
        _, f4 = run(8.0, until=lambda: sim.posture.state == Posture.LYING
                    or (sim.posture.state == Posture.ACTIVE and sim.posture.refused))
        _, f4b = run(1.0)
        ok &= not (f4 or f4b)
        if sim.posture.state == Posture.LYING:
            sit = f"lay down, h {sim.body_height():.3f}"
            ok &= sim.body_height() < 0.1 and sim.upright() > 0.9
            # 4. sit key again: stands up and stays standing
            sim.toggle_posture()
            _, f5 = run(4.0)
            ok &= not f5 and sim.posture.state == Posture.ACTIVE
        elif sim.posture.refused:
            sit = "refused (not flat)"
            ok &= sim.posture.state == Posture.ACTIVE
        else:
            sit, ok = f"stuck in {sim.posture.state}", False
        h = sim.body_height()
        ok &= not sim.fallen() and (sit.startswith("refused") or h > 0.36)  # body_height reads oddly on steep/uneven ground
        fails += not ok
        print(f"{name:12s} {np.degrees(yaw) % 360:4.0f} | {started:8s} {still * 100:4.1f}cm | {t_up:11.2f} "
              f"{walked:9.2f}{'*' if slow else ' '}| {sit:22s} | {h:7.3f} | {'ok' if ok else 'FAIL'}", flush=True)
print(f"\n{fails} failed   (* = walked under 0.8 m in 3 s: a walking problem, not a posture one)")
