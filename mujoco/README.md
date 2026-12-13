# Doggo in MuJoCo: the training terrain, driven from the keyboard

Runs the trained policies from `../policy/` in MuJoCo on a 3x3 course of the nine training tile
types (hardest row), with keyboard control. No Isaac Sim needed: the actor is read straight from the
rsl-rl `.pt` checkpoint with numpy (no torch).

    flat   rough   waves          (row 0)
    boxes  slope_up  slope_down   (row 1)
    stairs_up  stairs_down  railway   (row 2)

![stairs](screenshots/stairs.png)

## Run

```bash
pip install -r requirements.txt            # mujoco, numpy, glfw, Pillow, imageio
python play.py                             # interactive window (policy: walking_standing_height_8298)
python play.py --tile railway --scan       # start on a tile, draw the height-scan rays
python play.py --policy ../policy/walking_standing_5998.pt   # a 235-input policy (no height command)
python play.py --shot out.png --tile stairs_up --seconds 7 --speed 0.8     # offscreen render
python test_headless.py                    # walk every tile at 0.8 m/s: falls, speed error
python test_release.py                     # release keys / stand / resume on every hard tile
```

The first run generates `generated/` (git-ignored): the robot model converted from `../assets/doggo_v2.urdf`
(the torso is split per OBJ material so its original colours survive) and procedural textures.

## Keys (hold to move, release = stand; the window needs focus)

| key | action |
| --- | --- |
| W / S | forward / back |
| A / D | turn |
| Q / E | strafe |
| Shift | faster (1.2 m/s) |
| Space | stop |
| Z / X | body lower / higher, 0.25-0.44 m (height-command policy only) |
| 1-9, Tab | jump to a tile |
| R | reset |
| C | camera: chase / orbit / top |
| V | show the height-scan rays |
| P / F / H / Esc | pause / screenshot / hide help / quit |

## How it matches training
* 500 Hz physics, 50 Hz policy, `action = default + 0.25 * out`, delayed PD (kp 30, kd 0.75, 25 Nm, 2-step delay).
* Observation: lin vel, ang vel, gravity, command, joint pos/vel, last action, the 187-ray height scan
  (17 x 11, 0.1 m, x fastest, centre (+0.06, +0.099), yaw-aligned, `body_z - hit_z - 0.5`, clip +-1), and for
  the 8298 policy the body-height command `(h - 0.44) / 0.19` as the last input. Rays only hit terrain.
* Collision follows `doggo_v2_feet.usd`: toe hull (<8 cm from the foot) on the foot body, the rest of the
  lower leg as 6 convex slabs.
* Terrain parameters from `../doggo/terrains.py`: 29 deg bumpy slopes, 3-14 cm steps, rails 15 cm, embankment
  12 cm, boxes +-12 cm, waves +-15 cm, rough 1-8 cm. `--difficulty` scales them.
* Appearance (lights, textures, signs, sky) lives in `build_scene.py` / `make_textures.py` and never touches
  physics or the policy.

## What was measured (MuJoCo, not Isaac)
* `walking_standing_5998`: walks all nine tiles at 0.8 m/s with no falls (speed error 0.02-0.15 m/s). It still
  crouches when told to stand, so a brake-and-hold stand controller is used for 235-input policies
  (21/21 release / resume cases pass in `test_release.py`).
* `walking_standing_height_8298`: stands properly and tracks the height command (0.434 / 0.354 / 0.305 / 0.260 m
  for 0.44 / 0.35 / 0.30 / 0.25). But on rough, slope_up and sometimes stairs_up it can freeze mid-walk at a
  0.8 m/s command, and crouched walking is slower than commanded (about 0.26 m/s for 0.6). The freeze moves
  with friction / motor delay / height command, so it looks like a sim-to-sim sensitivity, not one wrong
  constant. Worth checking the same start-then-walk case in Isaac Lab.
* Not compared numerically with Isaac Lab. Random per-episode effects (mass, CoM, motor gain, pushes) are
  off; friction is a fixed 0.65. The railway lies on flat ground like in training (no rail-on-a-hill tile).
