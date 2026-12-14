"""Doggo rough-terrain policy in MuJoCo: observations, PD motors, height scan.

Everything here mirrors the training task (Custom_Quadruped_RL_Task/doggo/rough_env_cfg.py,
policy/params/env.yaml): 500 Hz physics, 50 Hz policy, action = default + 0.25 * output, a delayed
PD motor (kp 30, kd 0.75, 25 Nm), and a 235-number observation:

    base_lin_vel(3) base_ang_vel(3) projected_gravity(3) command(3)
    joint_pos - default(12) joint_vel(12) last_action(12) height_scan(187)

The scan is 17 x 11 rays on a 0.1 m grid (x changes fastest), centred (+0.06, +0.099) from the
body-frame origin, turning with the robot's yaw only, shot from 20 m up. Value per ray:
    clip(body_z - hit_z - 0.5, -1, 1)
"""
from __future__ import annotations

import re
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

from load_policy import Actor
from posture import LIE, RISE_TIME, Posture
from terrain import GROUP as TERRAIN_GROUP

REPO = Path(__file__).resolve().parent.parent  # the training repo root (policy/ lives here)
DEFAULT_POLICY = REPO / "policy" / "walking_standing_height_8298.pt"
H_NOMINAL, H_SPAN, H_MIN = 0.44, 0.19, 0.25  # body-height command: obs = (h - 0.44) / 0.19, trained 0.25-0.44 m

# PhysX lists the articulation breadth-first: all hx, then all hy, then all kn (fl, fr, hl, hr)
POLICY_JOINTS = [f"{leg}_{j}" for j in ("hx", "hy", "kn") for leg in ("fl", "fr", "hl", "hr")]
DEFAULTS = {r"[fh]l_hx": 0.05, r"[fh]r_hx": -0.05, r"f[rl]_hy": 0.9, r"h[rl]_hy": 1.1, r".*_kn": -1.5}
KP, KD, EFFORT, SCALE = 30.0, 0.75, 25.0, 0.25
DT, DECIMATION = 0.002, 10
SCAN_ORIGIN = np.array([-0.04 + 0.10, 0.099])  # (SCAN_X, SCAN_Y) in the body frame
SCAN_X = np.arange(-0.8, 0.8 + 1e-6, 0.1)
SCAN_Y = np.arange(-0.5, 0.5 + 1e-6, 0.1)
SLOPE_TILT_COS = float(np.cos(np.radians(12.0)))  # tilted more than this: stand with the policy
SPAWN_HEIGHT = 0.53  # body frame height above the ground at reset (training value)
LIE_SPAWN_HEIGHT = 0.12  # lying start: dropped from just above its resting height (0.047 m), then settled
# Sensor noise the policy was trained with (doggo/rough_env_cfg.py, uniform +-): body velocity 0.1,
# angular velocity 0.2, gravity 0.05, joint angles 0.02, joint speeds 1.0, height scan 0.05.
# It matters here: without it the MuJoCo robot stands perfectly level, the policy never picks which
# pair of feet to lift first, and it can stay planted when told to walk (in Isaac a small CAD lean
# breaks that tie). With noise=1.0 it starts walking like it does in Isaac.
# Contact stiffness (MuJoCo solref time constant), kept at MuJoCo's default 0.02 s. Tried stiffer
# (Dec 2026): it stops the policy freezing on the steepest uphill, but makes it fall instead (hardest
# boxes, one heading: 6/6 falls at 0.01 s vs 0/6 at 0.02 s; slope_up 3/12 falls at 0.005 s). A freeze
# is safer than a fall, so the default stays until MuJoCo is calibrated against Isaac properly.
CONTACT_TIMECONST = 0.02
COLLAPSED_HEIGHT = 0.12  # m: meant to be standing but the body is this low -> it's on the ground (e.g. it
                         # was left unpowered): go back to lying and do the scripted stand-up
LIE_TILT_COS = float(np.cos(np.radians(10.0)))  # lying down needs the body this level...
LIE_GROUND_SPREAD = 0.06                         # ...and the ground under it within 6 cm
NOISE = {"lin_vel": 0.1, "ang_vel": 0.2, "gravity": 0.05, "joint_pos": 0.02, "joint_vel": 1.0, "height_scan": 0.05}


class DoggoSim:
    def __init__(self, scene_xml, policy=DEFAULT_POLICY, delay=2, scan_noise=0.0, noise=1.0, start="lying"):
        """noise: scale of the training sensor noise (1 = as trained, 0 = none).
        start: "lying" (on the belly, stands up when asked) or "standing" (straight to the policy)."""
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = DT
        self.model.geom_solref[:, 0] = CONTACT_TIMECONST
        self.actor = Actor(policy)
        if self.actor.n_obs not in (235, 236):
            raise ValueError(f"expected a 235- or 236-input rough policy, got {self.actor.n_obs}")
        self.has_height = self.actor.n_obs == 236  # newer policies also take a body-height command
        self.height_cmd = H_NOMINAL
        m = self.model
        jid = [m.joint(n).id for n in POLICY_JOINTS]
        self.qadr = m.jnt_qposadr[jid]
        self.vadr = m.jnt_dofadr[jid]
        self.aid = np.array([m.actuator(n).id for n in POLICY_JOINTS])
        self.default = np.array([next(v for p, v in DEFAULTS.items() if re.fullmatch(p, n)) for n in POLICY_JOINTS])
        self.body = m.body("body").id
        self.delay = int(delay)
        self.scan_noise = scan_noise
        self.noise = float(noise)
        self.start = start
        self.posture = Posture(has_height=self.has_height)
        self.controller_off = False  # set while step_motors_off() is being used
        self.rng = np.random.default_rng(0)
        self.terrain_mask = np.zeros(6, dtype=np.uint8)
        self.terrain_mask[TERRAIN_GROUP] = 1
        gx, gy = np.meshgrid(SCAN_X, SCAN_Y)  # shape (11, 17); flatten -> x fastest
        self.grid = np.stack([gx.ravel() + SCAN_ORIGIN[0], gy.ravel() + SCAN_ORIGIN[1]], 1)  # (187, 2)
        self.feet = [m.geom(f"toe_{l}").id for l in ("fl", "fr", "hl", "hr")]
        # scan points under the body (real centre is (-0.04, +0.099) from the body frame)
        self.footprint = (np.abs(self.grid[:, 0] + 0.04) <= 0.40) & (np.abs(self.grid[:, 1] - 0.099) <= 0.22)
        self.reset()

    # ---------------------------------------------------------------- state
    def ground_height(self, x, y):
        gid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(self.model, self.data, np.array([x, y, 50.0]), np.array([0.0, 0.0, -1.0]),
                             self.terrain_mask, 1, -1, gid)
        return 50.0 - dist if dist >= 0 else 0.0

    def reset(self, xy=(0.0, 0.0), yaw=0.0, ground=None, start=None):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)  # static geoms need their world poses before ray queries
        if ground is None:
            ground = self.ground_height(*xy)
        d.qpos[:3] = (xy[0], xy[1], ground + SPAWN_HEIGHT)
        d.qpos[3:7] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        d.qpos[self.qadr] = self.default
        self.last_action = np.zeros(12)
        self.targets = deque([self.default.copy()] * (self.delay + 1), maxlen=self.delay + 1)
        self.mode, self.mode_time = "WALK", 0.0
        self.height_cmd = H_NOMINAL
        self.previous_target = self.default.copy()
        self.transition_start = self.default.copy()
        self.obs_height = H_NOMINAL
        if (start or self.start) == "lying" and not self.flat_enough_to_lie(xy, yaw):
            start = "standing"  # e.g. spawned on a steep slope: lying there would slide
        if (start or self.start) == "lying":
            d.qpos[2] = ground + LIE_SPAWN_HEIGHT
            d.qpos[self.qadr] = LIE
            self.posture.start_lying()
            self.targets = deque([LIE.copy()] * (self.delay + 1), maxlen=self.delay + 1)
            self.last_action = (LIE - self.default) / SCALE
            self.previous_target = LIE.copy()
            mujoco.mj_forward(m, d)
            for _ in range(50):  # 1 s: settle onto the belly, so it starts at rest
                self._apply(LIE, KD)
        else:
            self.posture.start_active()
        mujoco.mj_forward(m, d)

    def flat_enough_to_lie(self, xy=None, yaw=None):
        """Is the ground under the body flat enough to lie down on? Uses the current pose, or a
        planned spawn point (xy, yaw). Clean height scan (no noise), body footprint only."""
        if xy is None:
            if self.upright() < LIE_TILT_COS:
                return False
            centre, yaw = self.data.xpos[self.body][:2], self.yaw()
        else:
            centre = np.asarray(xy, dtype=float)
        c, s = np.cos(yaw), np.sin(yaw)
        local = self.grid[self.footprint]
        pts = centre + local @ np.array([[c, s], [-s, c]])
        z = np.array([self.ground_height(x, y) for x, y in pts])
        return float(z.max() - z.min()) < LIE_GROUND_SPREAD

    def status(self):
        """What the robot is doing, for displays: the posture, or the walking mode when active."""
        if self.controller_off:
            return "controller off"
        if self.posture.state == Posture.ACTIVE and self.posture.time < RISE_TIME:
            return Posture.RISING  # the policy is still rising to full height
        if self.posture.state == Posture.ACTIVE:
            return self.mode.lower() + ("  (too steep/uneven to lie down here)" if self.posture.refused else "")
        return self.posture.state

    def toggle_posture(self):
        """Sit/stand key: lie down, or stand up. Returns True if it is now meant to be standing."""
        return self.posture.toggle()

    def yaw(self):
        r = self.data.xmat[self.body].reshape(3, 3)
        return float(np.arctan2(r[1, 0], r[0, 0]))

    def upright(self):
        """+1 level, 0 on its side, -1 upside down."""
        return float(self.data.xmat[self.body].reshape(3, 3)[2, 2])

    def body_height(self):
        """Body-frame height above the ground directly below it (what the height command asks for)."""
        p = self.data.xpos[self.body]
        return float(p[2] - self.ground_height(p[0], p[1]))

    def fallen(self):
        return self.upright() < 0.3

    # ---------------------------------------------------------------- observations
    def height_scan(self):
        d = self.data
        pos = d.xpos[self.body]  # body-frame origin, like the training ray caster's prim
        yaw = self.yaw()
        c, s = np.cos(yaw), np.sin(yaw)
        start_xy = pos[:2] + self.grid @ np.array([[c, s], [-s, c]])  # rotate (x, y) by yaw
        down = np.array([0.0, 0.0, -1.0])
        gid = np.zeros(1, dtype=np.int32)
        out = np.empty(len(self.grid))
        z0 = pos[2] + 20.0
        for i, (x, y) in enumerate(start_xy):
            dist = mujoco.mj_ray(self.model, d, np.array([x, y, z0]), down, self.terrain_mask, 1, -1, gid)
            out[i] = -1.0 if dist < 0 else np.clip(pos[2] - (z0 - dist) - 0.5, -1.0, 1.0)
        if self.scan_noise:
            out = np.clip(out + self.rng.uniform(-self.scan_noise, self.scan_noise, out.shape), -1, 1)
        return out

    def observation(self, command):
        d = self.data
        rot = d.xmat[self.body].reshape(3, 3)
        vel = np.zeros(6)  # [angular, linear] at the body's centre of mass, world frame
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, self.body, vel, 0)
        parts = [rot.T @ vel[3:], rot.T @ vel[:3], rot.T @ np.array([0.0, 0.0, -1.0]),
                 d.qpos[self.qadr] - self.default, d.qvel[self.vadr], self.height_scan()]
        if self.noise:
            for i, key in enumerate(("lin_vel", "ang_vel", "gravity", "joint_pos", "joint_vel", "height_scan")):
                a = self.noise * NOISE[key]
                parts[i] = parts[i] + self.rng.uniform(-a, a, parts[i].shape)
            parts[5] = np.clip(parts[5], -1.0, 1.0)  # Isaac clips the scan after adding noise
        lin, ang, grav, q, qd, scan = parts
        return np.concatenate((lin, ang, grav, command, q, qd, self.last_action, scan,
                               [(self.obs_height - H_NOMINAL) / H_SPAN] if self.has_height else [])).astype(np.float32)

    # ---------------------------------------------------------------- control
    def body_velocity(self):
        """(vx, vy, wz) of the body in its own frame."""
        rot = self.data.xmat[self.body].reshape(3, 3)
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.body, vel, 0)
        return rot.T @ vel[3:], rot.T @ vel[:3]

    def step(self, command, stand=False):
        """One policy step (20 ms).

        stand=False: observe -> policy -> PD targets (the trained behaviour).
        stand=True : the policy is weak at standing still (README: it keeps shuffling, and here it
                     sinks into a deep crouch), so this brakes with the
                     policy first, then holds the joint pose it ended braking in with a plain PD. Walking again blends
                     back into the policy over 0.2 s.
        """
        dt = DT * DECIMATION
        command = np.asarray(command, dtype=np.float32)
        self.controller_off = False
        # Lying down / standing up (posture.py): either a scripted pose, or the policy with the
        # command and body height the posture controller allows right now.
        lin, ang = self.body_velocity()
        if (self.posture.state == Posture.ACTIVE and self.upright() > 0.5
                and self.body_height() < COLLAPSED_HEIGHT):
            self.posture.start_lying()
            self.posture.want_stand = True
        stopping = self.posture.state == Posture.STOPPING
        decision = self.posture.update(dt, self.data.qpos[self.qadr], command, self.height_cmd, self.upright(),
                                       float(np.linalg.norm(lin[:2])), float(ang[2]), self.body_height(),
                                       can_lie=self.flat_enough_to_lie() if stopping else True)
        if decision.kind == "script":
            target = decision.target
            self.mode = "WALK"  # the policy starts fresh when the script hands over
            self.last_action, self.previous_target = (target - self.default) / SCALE, target.copy()
            self._apply(target, KD)
            return
        command = decision.command
        self.obs_height = decision.height if decision.height is not None else self.height_cmd
        if self.has_height:
            stand = False  # these policies stand properly on a zero command: no stand controller needed
        if stand and self.mode in ("WALK", "RESUME"):
            self.mode, self.mode_time = "BRAKE", 0.0
        if not stand and self.mode in ("BRAKE", "STAND"):
            self.mode, self.mode_time = "RESUME", 0.0
            self.transition_start = self.previous_target.copy()
        self.mode_time += dt
        damping = KD
        if self.mode == "BRAKE":
            lin, ang = self.body_velocity()
            if (np.linalg.norm(lin[:2]) < 0.25 and abs(ang[2]) < 0.4) or self.mode_time >= 1.2:
                self.mode, self.mode_time = "STAND", 0.0
                self.transition_start = self.data.qpos[self.qadr].copy()
            else:
                command = np.clip(-1.2 * np.array([lin[0], lin[1], ang[2]]), [-1, -0.8, -1], [1, 0.8, 1]).astype(np.float32)
        if self.mode == "STAND" and self.upright() < SLOPE_TILT_COS:
            # On a steep slope a fixed pose slides and tips; the policy was trained to stand there.
            action = self.actor(self.observation(np.zeros(3, dtype=np.float32))).astype(np.float64)
            target = self.default + SCALE * action
            self.transition_start = self.data.qpos[self.qadr].copy()  # so resuming/holding starts from here
        elif self.mode == "STAND":
            # Hold the pose the robot had when braking finished. Snapping to the flat-ground default
            # pose topples it on slopes and uneven treads; this keeps whatever posture it had adapted.
            target = self.transition_start
            damping = 3.0
            action = (target - self.default) / SCALE
        else:
            action = self.actor(self.observation(command)).astype(np.float64)
            if not np.isfinite(action).all():
                raise RuntimeError("policy produced non-finite actions")
            target = self.default + SCALE * action
            if self.mode == "RESUME":
                blend = min(1.0, self.mode_time / 0.2)
                target = (1 - blend) * self.transition_start + blend * target
                damping = (1 - blend) * 3.0 + blend * KD
                action = (target - self.default) / SCALE
                if blend >= 1.0:
                    self.mode = "WALK"
        self.last_action, self.previous_target = np.asarray(action, dtype=np.float64), target.copy()
        self._apply(target, damping)

    def step_motors_off(self):
        """One policy step (20 ms) of physics with no controller: zero motor torque. For scenes where
        Doggo's controller hasn't been started yet (e.g. sharing the world with a drone)."""
        self.controller_off = True
        for _ in range(DECIMATION):
            self.data.ctrl[self.aid] = 0.0
            mujoco.mj_step(self.model, self.data)

    def _apply(self, target, damping):
        """Hold the joint target for one policy step (10 physics steps) with the delayed PD motors."""
        d = self.data
        for _ in range(DECIMATION):
            self.targets.append(target)
            torque = KP * (self.targets[0] - d.qpos[self.qadr]) - damping * d.qvel[self.vadr]
            d.ctrl[self.aid] = np.clip(torque, -EFFORT, EFFORT)
            mujoco.mj_step(self.model, d)
        if not np.isfinite(d.qpos).all():
            raise RuntimeError("simulation produced non-finite state")
