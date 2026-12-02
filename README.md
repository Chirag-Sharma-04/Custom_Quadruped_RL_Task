# Doggo locomotion

Walking policy for Doggo, a 7 kg, 12-joint quadruped, trained in Isaac Lab. It handles rough
ground, bumpy slopes up to about 29°, steps up to 14 cm, and walking along or across railway
tracks with rails up to 15 cm high. It uses a height scan around the body, which on the real
robot will come from a lidar or depth camera on the front. So far it has only run in sim.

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
policy/            trained policy
  model_5199.pt      final checkpoint (rsl-rl)
  params/            env.yaml and agent.yaml it was trained with
docs/              doggo_setup.html: the full write-up of what was done and why
videos/
  terrains/          one clip per terrain, hardest level, walking straight
  doggo_run2_*.mp4   full command sequence (walk, turn, sideways, back up, stop)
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
# watch it walk (also exports policy.pt / policy.onnx next to the checkpoint)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Velocity-Rough-Doggo-Play-v0 --num_envs 50 \
    --checkpoint $DOGGO/policy/model_5199.pt

# success rate per terrain type and difficulty
./isaaclab.sh -p $DOGGO/doggo/scripts/evaluate.py \
    --checkpoint $DOGGO/policy/model_5199.pt --seconds 5 --robots_per_cell 32

# record a video on one terrain
./isaaclab.sh -p $DOGGO/doggo/scripts/record_video.py \
    --task Isaac-Velocity-Rough-Doggo-Play-v0 --checkpoint $DOGGO/policy/model_5199.pt --only railway --level 1.0 --straight
```

## Training

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Rough-Doggo-v0 --headless
```

4096 robots, about 23 s per iteration on an NVIDIA GB10. The checkpoint here is from iteration
5199, and the terrain curriculum had levelled off by about 2500.

## Results

Each robot walks at 0.8 m/s for 5 s, 32 robots per cell, hardest two difficulty levels:

| terrain | success | falls | speed error |
| --- | --- | --- | --- |
| flat, rough, waves, boxes | 100% | 0% | 0.09-0.12 m/s |
| slopes up / down | 100% | 0% | 0.13-0.17 m/s |
| stairs up / down | 100% | 0% | 0.11-0.14 m/s |
| railway | 100% | 0% | 0.12-0.13 m/s |

It trots, with each foot down about half the time, and walks with its feet 21-24 cm from the centre line.

Known weak spots:
- It slows to about 0.45 m/s crossing rails when asked for 0.6.
- Told to stop on the tracks, it keeps shuffling instead of settling.
- Walking along the end of a track (over the sleeper ends rather than across the rails), an
  upper leg can catch a rail. It happened once in the railway video above (around 12 s).
- The motor numbers (25 Nm, stiffness 30) are placeholders until we have the real motor specs.
- The body frame in the CAD is about 10 cm off-centre sideways. The height scan and mirroring
  account for it, but anything new that uses the body position needs to as well.

More detail in `docs/doggo_setup.html`.
