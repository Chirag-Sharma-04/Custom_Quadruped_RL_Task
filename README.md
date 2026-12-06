# Doggo locomotion

Walking policy for Doggo, a 7 kg, 12-joint quadruped, trained in Isaac Lab. It handles rough
ground, bumpy slopes up to about 29°, steps up to 14 cm, and walking along or across railway
tracks with rails up to 15 cm high, and it stands still at full height when told to stop. It
uses a height scan around the body, which on the real robot will come from a lidar or depth
camera on the front. So far it has only run in sim.

![Doggo walking on all nine terrain types](docs/img/terrains.gif)

*The trained policy on the hardest level of every terrain it was trained on. Full videos:
[flat](videos/terrains/flat.mp4) ·
[rough](videos/terrains/rough.mp4) ·
[waves](videos/terrains/waves.mp4) ·
[boxes](videos/terrains/boxes.mp4) ·
[slope up](videos/terrains/slope_up.mp4) ·
[slope down](videos/terrains/slope_down.mp4) ·
[stairs up](videos/terrains/stairs_up.mp4) ·
[stairs down](videos/terrains/stairs_down.mp4) ·
[railway](videos/terrains/railway.mp4)*

## What's in here

```
assets/            robot model
  doggo_v2.urdf      URDF + meshes/ (the original CAD export)
  doggo_v2.usd       original USD
  doggo_v2_feet.usd  USD with fixed foot/shin collision -- this is what training uses
  prepare_usd.py     makes doggo_v2_feet.usd from doggo_v2.usd
doggo/             the Isaac Lab task (envs, rewards, terrains, PPO config)
  isaaclab_copy/     the locomotion template and Spot rewards it builds on, copied from Isaac Lab
  scripts/           drop test, env check, terrain preview, evaluation, video recording
policy/            trained policies (rsl-rl)
  model_5998.pt      current one: same walking, stands up properly
  params/            env.yaml and agent.yaml it was trained with
  model_5199.pt      previous one: walks fine, but squats when standing still
  params_5199/       its settings
docs/              doggo_setup.html: the full write-up of what was done and why
videos/
  terrains/          one clip per terrain, hardest level, walking straight
  doggo_run2_*.mp4   full command sequence (walk, turn, sideways, back up, stop)
  standing_before_after.mp4   the squat fix, old policy on the left
```

## Setup

Tested with Isaac Lab 2.3.2, Isaac Sim 5.1 and rsl-rl-lib 5.0.1.

The task borrows Isaac Lab's locomotion template and most of Spot's reward terms. Those are
copied into `doggo/isaaclab_copy/` rather than imported, so a newer Isaac Lab can't quietly
change the rewards, the terrain curriculum or the scene under the trained policy. What still
comes from Isaac Lab is the core API (managers, sensors, terrain generator, PPO runner), so a
much newer version may still need small fixes.

Isaac Lab picks up tasks from its `config/` folder, so link the task in there:

```bash
git clone <this repo> ~/doggo-locomotion
export DOGGO=~/doggo-locomotion     # the scripts' usage notes assume this

ln -s $DOGGO/doggo \
  ~/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/doggo
```

That registers four tasks: `Isaac-Velocity-Flat-Doggo-v0`, `Isaac-Velocity-Rough-Doggo-v0`,
and a `-Play-v0` version of each.

## Running the trained policy

From `~/IsaacLab`:

```bash
# watch it walk
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Velocity-Rough-Doggo-Play-v0 --num_envs 50 \
    --checkpoint $DOGGO/policy/model_5998.pt

# success rate per terrain type and difficulty
./isaaclab.sh -p $DOGGO/doggo/scripts/evaluate.py \
    --checkpoint $DOGGO/policy/model_5998.pt --seconds 5 --robots_per_cell 32

# record a video on one terrain
./isaaclab.sh -p $DOGGO/doggo/scripts/record_video.py \
    --task Isaac-Velocity-Rough-Doggo-Play-v0 --checkpoint $DOGGO/policy/model_5998.pt --only railway --level 1.0 --straight
```

play.py normally also exports `policy.pt` and `policy.onnx` next to the checkpoint, but with
rsl-rl-lib 5.0.1 that step fails (`'_TorchMLPModel' object has no attribute 'save'`) and stops
the script. Until that's sorted, wrap the two `export_policy_to_*` calls near the end of play.py
in a try/except to just watch the policy.

## Training

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Rough-Doggo-v0 --headless
```

4096 robots, about 20-23 s per iteration on an NVIDIA GB10.

How the current policy got there:

| run | iterations | what changed |
| --- | --- | --- |
| flat test | 0-199 | flat ground only, to check the gait before adding terrain |
| rough, run 1 | 0-2200 | first rough-terrain run. Walked well, but the curriculum stalled (robots were given turn rates and walked in circles) and the stance was too wide |
| rough, run 2 | 2200-5199 | resumed with heading commands, narrower stance and fixed spawn height on rails. Terrain level levelled off by about 2500 |
| rough, run 3 | 5199-5998 | resumed to fix the squat when standing still (new body-height penalty, stronger pull back to the standing pose) |

To continue from the current policy rather than start over, copy `policy/` into a run folder under
`~/IsaacLab/logs/rsl_rl/doggo_rough/` and add `--resume --load_run <that folder> --checkpoint model_5998.pt`.
`--max_iterations` then counts from the loaded iteration.

## Results

Each robot walks at 0.8 m/s for 5 s, 32 robots per cell, hardest two difficulty levels:

| terrain | success | falls | speed error |
| --- | --- | --- | --- |
| flat, rough, waves, boxes | 100% | 0% | 0.09-0.12 m/s |
| slopes up / down | 100% | 0% | 0.11-0.15 m/s |
| stairs up / down | 100% | 0% | 0.10-0.14 m/s |
| railway | 100% | 0% | 0.11-0.12 m/s |

Across all five levels, 44 of 45 cells were 100%. The other one was one fall out of 32 on a
middle railway level.

It trots, with each foot down about half the time, and walks with its feet 21-24 cm from the centre line.

Standing still on flat ground (64 robots, 4 s):

| | body height | pitch | knees off the standing pose | mean torque |
| --- | --- | --- | --- | --- |
| model_5998 | 0.455 m | 1.1° | 0.02-0.12 rad | 1.8 Nm |
| model_5199 | 0.222 m | 6.4° | about 0.85 rad | 2.8 Nm |
| standing pose, no policy | 0.450 m | 0.4° | - | 1.6 Nm |

The old policy had learned to squat when told to stop, since nothing asked it to stand tall.
See [standing_before_after.mp4](videos/standing_before_after.mp4).

Known weak spots:
- With model_5199 it slowed to about 0.45 m/s crossing rails when asked for 0.6, and when told to
  stop on the tracks it kept shuffling instead of settling. In the new railway clip it holds
  0.6 m/s and stands with all four feet down, but neither has been tested properly yet.
- Walking along the end of a track (over the sleeper ends rather than across the rails), an
  upper leg can catch a rail. Seen once in model_5199's railway video.
- Standing still on boxes, it can end up on three legs with one foot hanging over a lower box.
  The pull back to the standing pose holds the leg at its standing angle instead of reaching down.
- The motor numbers (25 Nm, stiffness 30) are placeholders until we have the real motor specs.
- The body frame in the CAD is about 10 cm off-centre sideways. The height scan and mirroring
  account for it, but anything new that uses the body position needs to as well.

More detail in `docs/doggo_setup.html`.
