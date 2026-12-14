"""Release-to-stand and resume on the hard tiles (keys released mid-terrain), plus Shift runs."""
import math
import numpy as np
import build_scene
from sim import DoggoSim
from play import Teleop

path, tiles = build_scene.build()
sim, tp = DoggoSim(path, start="standing"), Teleop()
K = dict(fwd=False, back=False, left=False, right=False, turn_l=False, turn_r=False, fast=False, stop=False)
T = {n: xy for n, xy, _ in tiles}
fails = 0


def run(secs, **keys):
    k = dict(K); k.update(keys)
    for _ in range(int(secs / 0.02)):
        cmd, stand = tp.update(k, sim.yaw(), 0.02)
        sim.step(cmd, stand=stand)
        if sim.fallen():
            return False
    return True


def case(tile, label, walk_s, turn_first=False, fast=False, stand_s=3.0, resume_s=2.5):
    global fails
    sim.reset(T[tile], 0.0); tp.reset(0.0)
    for _ in range(50): sim.step((0, 0, 0), stand=True)
    ok = True
    if turn_first:
        ok &= run(walk_s / 2, fwd=True, fast=fast)
        ok &= run(1.0, turn_l=True)
        ok &= run(walk_s / 2, fwd=True, fast=fast)
    else:
        ok &= run(walk_s, fwd=True, fast=fast)
    z0 = sim.data.xpos[sim.body][2]; p0 = sim.data.xpos[sim.body][:2].copy()
    ok_stand = ok and run(stand_s)
    slide = np.linalg.norm(sim.data.xpos[sim.body][:2] - p0)
    ok_resume = ok_stand and run(resume_s, fwd=True, fast=fast)
    up = sim.upright()
    good = ok and ok_stand and ok_resume
    fails += not good
    print(f"{tile:12s} {label:34s} {'OK ' if good else 'FAIL'} stand:{'ok' if ok_stand else 'FELL'} resume:{'ok' if ok_resume else 'FELL'} "
          f"z {sim.data.xpos[sim.body][2]:.2f} upright {up:.2f} slide-in-stand {slide:.2f} m", flush=True)


for tile, times in (("slope_up", (2.0, 5.0, 8.0)), ("slope_down", (2.0, 5.0, 8.0)), ("stairs_up", (2.0, 3.5, 5.5)),
                    ("stairs_down", (2.0, 4.0, 6.0)), ("railway", (3.0, 4.0, 5.0))):
    for w in times:
        case(tile, f"W {w:.1f}s, release, stand, resume", w)
case("slope_up", "W, turn left mid-slope, release", 6.0, turn_first=True)
case("slope_down", "W, turn left mid-slope, release", 6.0, turn_first=True)
for tile, w in (("stairs_up", 4.0), ("stairs_down", 4.0), ("railway", 4.0), ("slope_up", 6.0), ("slope_down", 6.0)):
    case(tile, "SHIFT run (1.2 m/s), release, resume", w, fast=True)
print("FAILURES:", fails)
