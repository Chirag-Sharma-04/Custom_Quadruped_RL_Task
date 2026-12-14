"""Lying down and standing up: a scripted bridge between lying on the belly and the walking policy.

The walking policy never learned to lie down or get up, but it does know how to stand and walk
anywhere from a 0.25 m crouch up to 0.44 m. So only the part between the belly and that crouch is
scripted; the policy does the rest:

    stand up:  LYING -> tuck feet under -> push up to the 0.25 m crouch -> policy rises to full height
    lie down:  policy stops -> policy lowers to 0.25 m -> fold legs back in -> spread them -> LYING

The scripted moves are smooth joint-angle interpolations (cosine ease-in/out) between fixed poses,
sent through the same PD motors the policy uses. The crouch pose is training's 0.25 m crouch
(CROUCH_POSES in doggo/mdp/rewards.py), so the policy takes over from a pose it was trained in.

Pure numpy, no MuJoCo or window code: the same controller can run in any simulator or on the robot.
Joint order (like the policy): hx (fl fr hl hr), hy (fl fr hl hr), kn (fl fr hl hr).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def pose(hx_front, hx_hind, hy_front, hy_hind, kn_front, kn_hind):
    """Left legs get +hx, right legs -hx (outward is + on the left)."""
    return np.array([hx_front, -hx_front, hx_hind, -hx_hind, hy_front, hy_front, hy_hind, hy_hind,
                     kn_front, kn_front, kn_hind, kn_hind])


# Lying: belly on the ground, legs folded beside the body. This is where the robot comes to rest by
# itself with the motors off from a folded pose, so it is stable even unpowered.
LIE = pose(0.43, 0.66, 1.35, 1.22, -2.75, -2.67)
# Belly still down, feet pulled in under the hips: ready to push straight up.
TUCK = pose(0.05, 0.05, 1.6, 1.6, -2.7, -2.7)
# Training's 0.25 m crouch: the standing pose + CROUCH_POSES[0.25]
CROUCH = pose(0.05, 0.05, 0.9 + 0.434, 1.1 + 0.547, -1.5 - 0.753, -1.5 - 0.724)
STAND = pose(0.05, 0.05, 0.9, 1.1, -1.5, -1.5)  # the default pose
CROUCH_HEIGHT = 0.25

# seconds
TUCK_TIME, PUSH_TIME, SETTLE_TIME = 0.6, 1.0, 0.3  # stand up, scripted part
PUSH_TIME_FULL = 1.4                               # no height command: push all the way to STAND
RISE_TIME = 0.8                                    # policy: 0.25 m -> full height
STOP_TIME_MAX = 1.5                                # policy: brake before lying down
LOWER_TIME, LOWER_HOLD = 0.8, 0.3                  # policy: full height -> 0.25 m
FOLD_TIME, SPREAD_TIME = 1.0, 0.8                  # scripted: crouch -> tuck -> lying
UPRIGHT_MIN = np.cos(np.radians(20.0))             # checks before handing over to the policy
# Lying down is only allowed where the ground under the body is fairly flat: the scripted moves
# don't adapt to the ground, and on a 29 deg slope or across stair steps the robot slides or can't
# push back up level. The check itself (tilt and ground spread under the body) lives in sim.py.
LIFTED_MIN = 0.15                                  # m of body height after the scripted push


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * t)


@dataclass
class Decision:
    """What to do this step. script: hold `target` with the PD motors. policy: run the walking
    policy with `command`, and with `height` as its body-height command if not None."""

    kind: str
    target: np.ndarray | None = None
    command: np.ndarray | None = None
    height: float | None = None


class Posture:
    LYING, RISING, ACTIVE, STOPPING, LOWERING, LYING_DOWN = (
        "lying", "standing up", "active", "stopping", "lowering", "lying down")

    def __init__(self, has_height: bool):
        self.has_height = has_height  # the policy takes a body-height command (can stand up from a crouch)
        self.state = self.LYING
        self.want_stand = False
        self.segments: list[tuple[np.ndarray, np.ndarray, float]] = []
        self.seg_time = 0.0
        self.time = 0.0
        self.target = LIE.copy()
        self.rise_from = CROUCH_HEIGHT
        self.retried = False
        self.retry_after_fold = False  # a failed stand-up folds back down first, then tries once more
        self.refused = False  # last lie-down request was refused (ground not flat enough)

    # ------------------------------------------------------------------ requests
    def start_lying(self):
        self.state, self.want_stand, self.target, self.segments = self.LYING, False, LIE.copy(), []

    def start_active(self):
        self.state, self.want_stand, self.segments = self.ACTIVE, True, []
        self.time = RISE_TIME  # no rise ramp

    def toggle(self):
        """Sit/stand key."""
        self.want_stand = not self.want_stand
        return self.want_stand

    # ------------------------------------------------------------------ helpers
    def _script(self, start, segments):
        """segments: list of (pose, seconds); the first one starts from `start`."""
        self.segments, frm = [], np.asarray(start, dtype=float).copy()
        for to, secs in segments:
            self.segments.append((frm, to, secs))
            frm = to
        self.seg_time = 0.0

    def _advance(self, dt):
        """Next scripted target; returns True when the last segment has finished."""
        frm, to, secs = self.segments[0]
        self.seg_time += dt
        self.target = frm + ease(self.seg_time / secs) * (to - frm)
        if self.seg_time >= secs:
            self.segments.pop(0)
            self.seg_time = 0.0
        return not self.segments

    def _begin_rise(self, q):
        top = CROUCH if self.has_height else STAND
        self._script(q, [(TUCK, TUCK_TIME), (top, PUSH_TIME if self.has_height else PUSH_TIME_FULL),
                         (top, SETTLE_TIME)])
        self.state = self.RISING

    def _begin_fold(self, q):
        steps = [(TUCK, FOLD_TIME), (LIE, SPREAD_TIME)]
        if not self.has_height:
            steps.insert(0, (CROUCH, FOLD_TIME))
        self._script(q, steps)
        self.state = self.LYING_DOWN

    # ------------------------------------------------------------------ every policy step
    def update(self, dt, q, command, user_height, upright, speed, turn_rate, height, can_lie=True):
        """q: joint angles; command: (vx, vy, wz) asked for; user_height: body-height setting;
        upright: body z-axis . world z; speed, turn_rate: measured; height: body above ground;
        can_lie: the ground under the body is flat enough to lie down on."""
        moving_asked = bool(np.any(np.abs(command) > 1e-3))
        zero = np.zeros(3, dtype=np.float32)
        self.time += dt
        if self.state == self.LYING:
            if self.want_stand or moving_asked:
                if not self.retry_after_fold:
                    self.retried = False
                self.want_stand, self.retry_after_fold = True, False
                self._begin_rise(q)  # from where the joints really are (they may have sagged unpowered)
            else:
                return Decision("script", target=LIE.copy())

        if self.state == self.RISING:
            if not self.want_stand:  # changed its mind: fold back down from wherever it is
                self._begin_fold(self.target)
            elif self._advance(dt):
                if upright < UPRIGHT_MIN or height < LIFTED_MIN:  # did not come up cleanly
                    if self.retried:
                        self.want_stand = False  # second failure: stay lying
                    self.retried = True
                    self.retry_after_fold = self.want_stand
                    self._begin_fold(self.target)
                else:
                    self.state, self.time = self.ACTIVE, 0.0
                    self.rise_from = CROUCH_HEIGHT
                    return Decision("policy", command=zero, height=CROUCH_HEIGHT if self.has_height else None)
            if self.state == self.RISING:
                return Decision("script", target=self.target.copy())

        if self.state == self.ACTIVE:
            if not self.want_stand:
                self.state, self.time, self.refused = self.STOPPING, 0.0, False
            elif self.time < RISE_TIME:  # still rising: no moving until fully up
                h = self.rise_from + ease(self.time / RISE_TIME) * (user_height - self.rise_from)
                return Decision("policy", command=zero, height=h if self.has_height else None)
            else:
                return Decision("policy", command=np.asarray(command, dtype=np.float32), height=None)

        if self.state == self.STOPPING:
            if self.want_stand:
                self.state, self.time = self.ACTIVE, RISE_TIME
            elif (speed < 0.15 and abs(turn_rate) < 0.3 and self.time > 0.3) or self.time > STOP_TIME_MAX:
                if not can_lie:  # stopped, but not on ground it can lie on: stay standing
                    self.want_stand, self.refused = True, True
                    self.state, self.time = self.ACTIVE, RISE_TIME
                    return Decision("policy", command=zero, height=None)
                if self.has_height:
                    self.state, self.time, self.rise_from = self.LOWERING, 0.0, user_height
                else:
                    self._begin_fold(q)
            if self.state == self.STOPPING:
                return Decision("policy", command=zero, height=None)

        if self.state == self.LOWERING:
            h = self.rise_from + ease(self.time / LOWER_TIME) * (CROUCH_HEIGHT - self.rise_from)
            if self.want_stand:  # stand back up from wherever it got to
                self.state, self.time, self.rise_from = self.ACTIVE, 0.0, h
                return Decision("policy", command=zero, height=h)
            if self.time >= LOWER_TIME + LOWER_HOLD:
                self._begin_fold(q)
            else:
                return Decision("policy", command=zero, height=h)

        if self.state == self.LYING_DOWN:
            if self.want_stand and not self.retry_after_fold:
                self._begin_rise(self.target)
                return Decision("script", target=self.target.copy())
            if self._advance(dt):
                self.state, self.target = self.LYING, LIE.copy()
            return Decision("script", target=self.target.copy())

        return Decision("script", target=self.target.copy())
