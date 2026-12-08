"""Mirror images for training: every sample PPO learns from is also given to it flipped
left-to-right.

If the robot sees a rail on its left and steps over it, the mirrored sample shows a rail on
its right being stepped over with the other legs. That doubles the data and pushes the policy
towards a gait that is the same on both sides, which is a big part of it looking natural.

We only flip left/right. Flipping front/back (which Isaac Lab's ANYmal example also does)
only works if the front and hind legs are mirror images of each other. On Doggo all four
knees bend the same way, so it doesn't apply.

How each kind of observation changes when the world is mirrored (y -> -y):
    velocity, gravity direction   sideways part flips sign
    turning speed                 roll and yaw flip sign, pitch doesn't
    command (fwd, side, turn)     side and turn flip sign
    height command                unchanged
    joints                        left and right legs swap; sideways hip (hx) flips sign
    height scan                   the grid flips left to right
    foot contacts                 left and right feet swap
"""

import torch

SIGNS = {
    "base_lin_vel": (1, -1, 1),
    "base_ang_vel": (-1, 1, -1),
    "projected_gravity": (1, -1, 1),
    "velocity_commands": (1, -1, -1),
    "height_command": (1,),  # a height is the same in the mirror
}
JOINT_TERMS = ("joint_pos", "joint_vel", "actions")
SWAP = {"fl_": "fr_", "fr_": "fl_", "hl_": "hr_", "hr_": "hl_"}


class Mirror:
    """Knows the robot's joint order and the observation layout, and flips them."""

    def __init__(self, env):
        robot = env.scene["robot"]
        dev = env.device
        joints = robot.joint_names
        feet = [n for n in robot.body_names if n.endswith("_foot")]
        # for joint i, where does its mirror twin sit (e.g. fl_kn <-> fr_kn)
        self.joint_order = torch.tensor([joints.index(SWAP[n[:3]] + n[3:]) for n in joints], device=dev)
        self.joint_sign = torch.tensor([-1.0 if n.endswith("_hx") else 1.0 for n in joints], device=dev)
        self.foot_order = torch.tensor([feet.index(SWAP[n[:3]] + n[3:]) for n in feet], device=dev)

        if "height_scanner" in env.scene.sensors:
            grid = env.scene.sensors["height_scanner"].cfg.pattern_cfg
            nx = round(grid.size[0] / grid.resolution) + 1  # points front to back
            ny = round(grid.size[1] / grid.resolution) + 1  # points side to side
            self.scan_shape = (ny, nx)  # Isaac lists the points row by row, x changing fastest

        # where each observation term sits inside each group's flat vector
        self.layout = {}
        manager = env.observation_manager
        for group, names in manager.active_terms.items():
            start, spans = 0, []
            for name, shape in zip(names, manager.group_obs_term_dim[group]):
                size = int(torch.tensor(shape).prod())
                spans.append((name, start, start + size))
                start += size
            self.layout[group] = spans

    def joints(self, x):
        return x[:, self.joint_order] * self.joint_sign

    def flip(self, group, obs):
        out = obs.clone()
        for name, a, b in self.layout[group]:
            part = obs[:, a:b]
            if name in SIGNS:
                out[:, a:b] = part * torch.tensor(SIGNS[name], dtype=obs.dtype, device=obs.device)
            elif name in JOINT_TERMS:
                out[:, a:b] = self.joints(part)
            elif name == "feet_contact":
                out[:, a:b] = part[:, self.foot_order]
            elif name == "height_scan":
                ny, nx = self.scan_shape
                out[:, a:b] = part.reshape(-1, ny, nx).flip(1).reshape(-1, ny * nx)
            else:
                # better to stop than to train on a wrongly mirrored observation
                raise KeyError(f"Don't know how to mirror observation '{name}'. Add a rule in mdp/symmetry.py.")
        return out


_mirrors = {}


@torch.no_grad()
def compute_symmetric_states(env, obs=None, actions=None):
    """Called by rsl_rl during training. Returns the batch with its mirror image appended."""
    env = env.unwrapped
    if id(env) not in _mirrors:
        _mirrors[id(env)] = Mirror(env)
    mirror = _mirrors[id(env)]

    if obs is not None:
        n = obs.batch_size[0]
        obs = obs.repeat(2)
        for group in mirror.layout:
            if group in obs.keys():
                obs[group][n:] = mirror.flip(group, obs[group][:n])
    if actions is not None:
        actions = torch.cat([actions, mirror.joints(actions)])
    return obs, actions
