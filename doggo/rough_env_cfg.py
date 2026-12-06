"""Stages 2-4: Doggo on rough ground, uneven slopes, steps and railway tracks.

Everything from the flat task (flat_env_cfg.py) carries over. On top of that:

  terrain     the mix in terrains.py. Robots start on easy tiles; one that walks far
              enough gets moved to a harder row next time (Isaac Lab's terrain curriculum).
  height scan 187 ground heights in a 1.6 m x 1.0 m grid around the robot. On the real
              robot this would come from the face lidar / depth camera.
  critic      during training the critic (the part of PPO that judges how good a state is)
              gets clean, noise-free data plus foot contacts. The policy itself only gets
              what a real robot would have.
  rewards     foot lift measured from the ground under the foot, penalties for toes
              catching edges and shins hitting things, a softer body-tilt penalty.
  robustness  sensor noise, random centre of mass, random motor strength, pushes.
"""

import copy
import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from . import mdp
from .isaaclab_copy.velocity_env_cfg import CurriculumCfg

from . import mdp as doggo_mdp
from .flat_env_cfg import DoggoEventCfg, DoggoFlatEnvCfg, DoggoRewardsCfg, DoggoTerminationsCfg
from .terrains import DOGGO_ROUGH_TERRAINS_CFG

# Where to centre the height scan, in the body frame (metres).
# The body frame is not in the middle of the robot: at rest the feet are at y = +0.38 and
# -0.18, so the real centre line is at y = +0.099, and the middle front-to-back is x = -0.04.
# We centre the scan on y = 0.099 so it is the same on both sides, and shift it 10 cm forward
# because the ground ahead matters more than the ground behind.
SCAN_X = -0.04 + 0.10
SCAN_Y = 0.099


def height_scan_term(noise: bool) -> ObsTerm:
    """Ground heights under and around the robot, clipped to +-1 m."""
    return ObsTerm(
        func=mdp.height_scan,
        params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        noise=Unoise(n_min=-0.05, n_max=0.05) if noise else None,  # ~what a depth camera map gives
        clip=(-1.0, 1.0),
    )


@configclass
class DoggoRoughObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """What the policy sees: the flat task's 48 numbers + 187 ground heights = 235."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.02, n_max=0.02))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.0, n_max=1.0))
        actions = ObsTerm(func=mdp.last_action)
        height_scan = height_scan_term(noise=True)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """What the critic sees during training: the same, without noise, plus foot contacts."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        height_scan = height_scan_term(noise=False)
        feet_contact = ObsTerm(
            func=doggo_mdp.feet_contact_obs,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class DoggoRoughEventCfg(DoggoEventCfg):
    # the body's centre of mass is never exactly where the CAD says (battery, sensor mounts)
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.02, 0.02), "z": (-0.02, 0.02)},
        },
    )
    # motors are +-15% stronger or weaker than the model (unit differences, temperature)
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.85, 1.15),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )

    def __post_init__(self):
        self.push_robot.interval_range_s = (8.0, 12.0)  # shoves a bit more often than on flat ground


@configclass
class DoggoRoughRewardsCfg(DoggoRewardsCfg):
    # toes hitting the side of a rail or a step edge
    feet_stumble = RewardTermCfg(
        func=doggo_mdp.feet_stumble_penalty,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"), "ratio": 2.0},
    )
    # shins or hips touching the terrain. Only a penalty: brushing a rail with a shin is
    # survivable, and ending the episode for it would teach the robot to stay away from tracks.
    leg_contact = RewardTermCfg(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_lleg", ".*_hip"]), "threshold": 1.0},
    )
    # Stand tall: body ~44 cm above the ground under it (the default pose gives 45 cm, walking
    # ~43 cm). Mild while walking, 5x when told to stand, where it used to squat to 22 cm.
    base_height = RewardTermCfg(
        func=doggo_mdp.base_height_penalty,
        weight=-20.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "target_height": 0.44,
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.5,
        },
    )

    def __post_init__(self):
        # Spot's foot-lift reward measures height above z = 0, which means nothing on a 1 m
        # high slope. This one measures from the ground right under each foot.
        self.foot_clearance = RewardTermCfg(
            func=doggo_mdp.foot_clearance_terrain_reward,
            weight=0.75,
            params={
                "std": 0.05,
                "tanh_mult": 2.0,
                "target_height": 0.10,
                "sensor_name": "height_scanner",
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            },
        )
        # let the body lean a little with slopes and steps (flat task: -3)
        self.base_orientation.weight = -1.5


@configclass
class DoggoRoughTerminationsCfg(DoggoTerminationsCfg):
    def __post_init__(self):
        # here only the body or an upper leg touching the ground counts as a fall
        self.body_contact.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=["body", ".*_uleg"])


@configclass
class DoggoRoughEnvCfg(DoggoFlatEnvCfg):
    observations: DoggoRoughObservationsCfg = DoggoRoughObservationsCfg()
    events: DoggoRoughEventCfg = DoggoRoughEventCfg()
    rewards: DoggoRoughRewardsCfg = DoggoRoughRewardsCfg()
    terminations: DoggoRoughTerminationsCfg = DoggoRoughTerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()  # moves robots to harder rows as they improve

    def __post_init__(self):
        super().__post_init__()

        # our terrain mix; everyone starts somewhere in the easiest 6 of the 10 rows
        self.scene.terrain.terrain_generator = copy.deepcopy(DOGGO_ROUGH_TERRAINS_CFG)
        self.scene.terrain.max_init_terrain_level = 5
        self.scene.terrain.visual_material = None  # plain grey; the marble texture is slow to render

        # the height scan: rays shot straight down from 20 m above the robot, on a 0.1 m grid.
        # "yaw" means the grid turns with the robot but stays level when it tilts.
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/body",
            offset=RayCasterCfg.OffsetCfg(pos=(SCAN_X, SCAN_Y, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # Commands as headings, not turn rates. The robot gets a direction to face, turns to it,
        # then walks straight. With plain turn rates (Spot's flat setting) every robot walks in
        # circles and can never end up 4 m from its start, which is what the terrain curriculum
        # needs to promote it: run 1 sat on the easiest rows for 2000+ iterations because of it.
        cmd = self.commands.base_velocity
        cmd.heading_command = True
        cmd.rel_heading_envs = 1.0
        cmd.heading_control_stiffness = 0.5
        cmd.ranges.heading = (-math.pi, math.pi)

        # rails and boxes create far more contacts than flat ground; give PhysX room for them
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # camera for videos (train.py --video, play.py): follow robot 0 from behind-left, a bit
        # above, close enough to see the legs. Spot's setting sat 15 m away at ground level.
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.env_index = 0
        self.viewer.eye = (2.0, -2.0, 1.2)
        self.viewer.lookat = (0.0, 0.1, 0.0)


@configclass
class DoggoRoughEnvCfg_PLAY(DoggoRoughEnvCfg):
    """50 robots, every terrain and level mixed, no noise and no shoves: for watching a policy."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        gen = self.scene.terrain.terrain_generator
        gen.num_rows = 5
        gen.num_cols = 9
        gen.curriculum = False
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
