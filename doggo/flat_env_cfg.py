"""Stage 1: Doggo learns to walk on (mostly) flat ground.

This started as a copy of Isaac Lab's Spot flat task. What's different for Doggo:
  - the robot (doggo_cfg.py) and its spawn height
  - commands, mass changes and reset kicks scaled down for a 7 kg robot (Spot is ~32 kg)
  - extra penalties against the "criss-cross" gait, where the feet swing across the body's
    centre line (found on the first training runs on the laptop)
  - 20% of robots get a "stand still" command so it learns to stop properly

The rough-terrain task (rough_env_cfg.py) builds on top of this file, so most rewards and
settings here are used there too.
"""

import copy

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.envs import ViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from . import mdp
from .isaaclab_copy.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

from . import mdp as doggo_mdp
from .doggo_cfg import DOGGO_CFG

# Spot's "flat" ground: mostly plane with a few lightly bumpy tiles (2-5 cm).
COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=9,
    num_cols=21,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.2),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.2, noise_range=(0.02, 0.05), noise_step=0.02, border_width=0.25
        ),
    },
)


@configclass
class DoggoActionsCfg:
    # The policy outputs 12 numbers. Each one is a joint angle offset from the standing pose,
    # in units of 0.25 rad, and the motors then try to reach that angle.
    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True)


@configclass
class DoggoCommandsCfg:
    # What we ask the robot to do: walk at (forward, sideways) speed and turn at a yaw rate.
    # A new random command every 10 s.
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.2,  # 20% of robots are told to stand still
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            # Spot uses up to 3 m/s. Doggo's legs are 0.45 m long, so we keep it to a walk/trot.
            lin_vel_x=(-1.0, 1.5),  # m/s
            lin_vel_y=(-0.6, 0.6),  # m/s
            ang_vel_z=(-1.5, 1.5),  # rad/s
        ),
    )


@configclass
class DoggoObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """What the policy sees every step (48 numbers), with a bit of sensor noise added."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))  # which way is down
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.05, n_max=0.05))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True  # add the noise above (Spot's file had it switched off)
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class DoggoEventCfg:
    """Random changes to the world, so the policy doesn't overfit to one exact robot."""

    # grip of every part of the robot (once, at startup)
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 0.8),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    # extra weight on the body: 0.5 kg lighter up to 1.5 kg of payload (lidar, battery, cables).
    # Spot's +-2.5 kg would be +-35% of Doggo.
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "mass_distribution_params": (-0.5, 1.5),
            "operation": "add",
        },
    )

    # placeholder kept from Spot's config: zero force, so it does nothing
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "force_range": (0.0, 0.0),
            "torque_range": (0.0, 0.0),
        },
    )

    # at every reset: random position and facing, plus a small random shove
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.2, 0.2),
                "roll": (-0.3, 0.3),
                "pitch": (-0.3, 0.3),
                "yaw": (-0.5, 0.5),
            },
        },
    )

    # at every reset: joints a little off the standing pose
    reset_robot_joints = EventTerm(
        func=doggo_mdp.reset_joints_around_default,
        mode="reset",
        params={
            "position_range": (-0.2, 0.2),
            "velocity_range": (-2.5, 2.5),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # every 10-15 s someone gives the robot a shove of up to 0.5 m/s
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)},
        },
    )


@configclass
class DoggoRewardsCfg:
    """Positive terms are what we want, negative ones are what we don't. Mostly Spot's set."""

    # ---- what we want ----
    # follow the speed and turn commands
    base_linear_velocity = RewardTermCfg(
        func=doggo_mdp.base_linear_velocity_reward,
        weight=5.0,
        params={"std": 1.0, "ramp_rate": 0.5, "ramp_at_vel": 1.0, "asset_cfg": SceneEntityCfg("robot")},
    )
    base_angular_velocity = RewardTermCfg(
        func=doggo_mdp.base_angular_velocity_reward,
        weight=5.0,
        params={"std": 2.0, "asset_cfg": SceneEntityCfg("robot")},
    )
    # proper steps: each foot in the air ~0.3 s while walking, all feet down while standing
    air_time = RewardTermCfg(
        func=doggo_mdp.air_time_reward,
        weight=5.0,
        params={
            "mode_time": 0.3,
            "velocity_threshold": 0.5,
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },
    )
    # a trot: diagonal feet (front-left + hind-right, front-right + hind-left) move together
    gait = RewardTermCfg(
        func=doggo_mdp.GaitReward,
        weight=10.0,
        params={
            "std": 0.1,
            "max_err": 0.2,
            "velocity_threshold": 0.5,
            "synced_feet_pair_names": (("fl_foot", "hr_foot"), ("fr_foot", "hl_foot")),
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces"),
        },
    )
    # lift swinging feet about 10 cm (measured from z = 0, fine on flat ground;
    # the rough task swaps in a version that measures from the ground under the foot)
    foot_clearance = RewardTermCfg(
        func=doggo_mdp.foot_clearance_reward,
        weight=0.5,
        params={
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": 0.1,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )

    # ---- what we don't want ----
    action_smoothness = RewardTermCfg(func=doggo_mdp.action_smoothness_penalty, weight=-1.0)  # jerky commands
    air_time_variance = RewardTermCfg(  # legs stepping with different rhythms (limping)
        func=doggo_mdp.air_time_variance_penalty,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
    )
    base_motion = RewardTermCfg(  # body bouncing up/down and rocking
        func=doggo_mdp.base_motion_penalty, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot")}
    )
    base_orientation = RewardTermCfg(  # body tilted
        func=doggo_mdp.base_orientation_penalty, weight=-3.0, params={"asset_cfg": SceneEntityCfg("robot")}
    )
    foot_slip = RewardTermCfg(  # feet sliding while on the ground
        func=doggo_mdp.foot_slip_penalty,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "threshold": 1.0,
        },
    )
    # Keep each foot 8-26 cm from the body's centre line.
    # Closer than 8 cm: the "criss-cross" gait (feet swinging across under the body).
    # Further than 26 cm: a splayed stance. Standing, the feet sit at 21-22 cm; the first rough
    # policy walked at 31-33 cm, which looked wrong.
    # The body frame is 0.099 m to one side of the robot's real centre, hence the offset.
    feet_lateral_distance = RewardTermCfg(
        func=doggo_mdp.feet_lateral_distance_penalty,
        weight=-50.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "threshold": 0.08,
            "max_distance": 0.26,
            "body_y_offset": 0.099,
        },
    )
    # Keep joints near the standing pose. Split per joint type so each gets its own weight:
    # sideways hip (hx) strongest, to keep the legs apart (also part of the criss-cross fix).
    # All three are 5x stronger when told to stand still. With only the fore/aft hip scaled
    # (until Dec 2026) the policy stood with its knees bent ~50 deg extra, squatting at 22 cm.
    joint_pos_hx = RewardTermCfg(
        func=doggo_mdp.joint_position_penalty,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hx"),
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.5,
        },
    )
    joint_pos_kn = RewardTermCfg(
        func=doggo_mdp.joint_position_penalty,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_kn"),
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.5,
        },
    )
    joint_pos = RewardTermCfg(  # forward/back hip
        func=doggo_mdp.joint_position_penalty,
        weight=-0.7,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hy"),
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.5,
        },
    )
    # wasted effort (these three always look at all 12 joints)
    joint_acc = RewardTermCfg(func=doggo_mdp.joint_acceleration_penalty, weight=-1.0e-4,
                              params={"asset_cfg": SceneEntityCfg("robot")})
    joint_torques = RewardTermCfg(func=doggo_mdp.joint_torques_penalty, weight=-5.0e-4,
                                  params={"asset_cfg": SceneEntityCfg("robot")})
    joint_vel = RewardTermCfg(func=doggo_mdp.joint_velocity_penalty, weight=-1.0e-2,
                              params={"asset_cfg": SceneEntityCfg("robot")})


@configclass
class DoggoTerminationsCfg:
    # episode ends after 20 s ...
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # ... or when the body or any leg segment (not a foot) touches the ground, i.e. a fall
    body_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["body", ".*leg"]), "threshold": 1.0},
    )
    # ... or when it walks off the edge of the terrain
    terrain_out_of_bounds = DoneTerm(
        func=mdp.terrain_out_of_bounds,
        params={"asset_cfg": SceneEntityCfg("robot"), "distance_buffer": 3.0},
        time_out=True,
    )


@configclass
class DoggoFlatEnvCfg(LocomotionVelocityRoughEnvCfg):
    observations: DoggoObservationsCfg = DoggoObservationsCfg()
    actions: DoggoActionsCfg = DoggoActionsCfg()
    commands: DoggoCommandsCfg = DoggoCommandsCfg()
    rewards: DoggoRewardsCfg = DoggoRewardsCfg()
    terminations: DoggoTerminationsCfg = DoggoTerminationsCfg()
    events: DoggoEventCfg = DoggoEventCfg()

    viewer = ViewerCfg(eye=(10.5, 10.5, 0.3), origin_type="world", env_index=0, asset_name="robot")

    def __post_init__(self):
        super().__post_init__()

        # physics at 500 Hz, policy at 50 Hz (one decision every 10 physics steps)
        self.decimation = 10
        self.sim.dt = 0.002
        self.sim.render_interval = self.decimation
        self.episode_length_s = 20.0
        self.sim.physics_material.static_friction = 1.0
        self.sim.physics_material.dynamic_friction = 1.0
        self.sim.physics_material.friction_combine_mode = "multiply"
        self.sim.physics_material.restitution_combine_mode = "multiply"
        self.scene.contact_forces.update_period = self.sim.dt

        self.scene.robot = DOGGO_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=copy.deepcopy(COBBLESTONE_ROAD_CFG),
            max_init_terrain_level=COBBLESTONE_ROAD_CFG.num_rows - 1,
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            visual_material=sim_utils.MdlFileCfg(
                mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
                project_uvw=True,
                texture_scale=(0.25, 0.25),
            ),
            debug_vis=True,
        )

        # the robot is blind on flat ground; the rough task adds the height scan
        self.scene.height_scanner = None


@configclass
class DoggoFlatEnvCfg_PLAY(DoggoFlatEnvCfg):
    """Fewer robots and no noise, for watching a trained policy."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        gen = self.scene.terrain.terrain_generator
        gen.num_rows = 5
        gen.num_cols = 5
        gen.curriculum = False
        self.observations.policy.enable_corruption = False
