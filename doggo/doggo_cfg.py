"""The Doggo robot: which file to load, how it starts, and how its motors behave.

Doggo has 12 joints, three per leg:
    hx  hip, swings the leg out to the side and back in
    hy  hip, swings the leg forward and back
    kn  knee
Legs are named fl / fr / hl / hr (front-left, front-right, hind-left, hind-right). The names
follow Spot's, which is why Spot's reward functions work on Doggo unchanged.

Numbers we measured with scripts/drop_test.py (Nov 2026):
    total mass 7.0 kg (body 3.0 kg)
    standing height of the body frame 0.42-0.45 m
    largest torque while standing 4.7 Nm (hind knees)
"""

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

# doggo_v2_feet.usd is the original doggo_v2.usd with new foot and shin collision shapes cut
# from the real leg mesh, made by assets/prepare_usd.py. With the original file the
# robot stood on its shins (the foot spheres never touched the ground).
# Set DOGGO_USD_PATH to try a different file without touching this code.
DEFAULT_USD = Path(__file__).resolve().parent.parent / "assets" / "doggo_v2_feet.usd"
DOGGO_USD_PATH = os.environ.get("DOGGO_USD_PATH", str(DEFAULT_USD))

if not Path(DOGGO_USD_PATH).is_file():
    raise FileNotFoundError(
        f"Can't find the Doggo USD at {DOGGO_USD_PATH}. "
        "Run assets/prepare_usd.py to create it, or point DOGGO_USD_PATH at another file."
    )


DOGGO_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=DOGGO_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            # Off on purpose: the USD has no rules saying which neighbouring parts may touch,
            # so turning this on makes the hips collide with the body all the time.
            enabled_self_collisions=False,
            solver_position_iteration_count=32,
            solver_velocity_iteration_count=1,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # Spawn high enough that no toe starts inside the ground, even with the random joint
        # offsets added at every reset (+-0.2 rad). A toe shape that starts deep in the ground can
        # be pushed out the wrong side and fall through the floor (seen at 0.45 m once the legs
        # were brought in). The robot drops a few cm and settles. The old 0.65 m dropped it 20+ cm.
        pos=(0.0, 0.0, 0.53),
        joint_pos={
            # legs almost straight down, a touch outward (left positive, right negative).
            # Was 0.2 rad (from the criss-cross fix): that splayed the feet ~9 cm wider, and the
            # "stay near the starting pose" penalty then pulled them wide. The trained policy ended
            # up walking at ~0.3 rad, feet 31-33 cm from the centre line, which looked unnatural.
            "[fh]l_hx": 0.05,
            "[fh]r_hx": -0.05,
            # hips bent forward, hind ones a bit more
            "f[rl]_hy": 0.9,
            "h[rl]_hy": 1.1,
            # knees bent, well inside their range of -2.79 to -0.25
            ".*_kn": -1.5,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        # One motor model for all 12 joints. The motor tries to hold the angle the policy asks
        # for, like a spring (stiffness) with a shock absorber (damping), and the command
        # arrives 0-8 ms late, like on real hardware.
        #
        # These were Spot's numbers (100 Nm, stiffness 60), which are far too strong for a
        # 7 kg robot. 25 Nm gives about 5x what standing needs and is what robots this size
        # have (Unitree Go1, 12 kg: 23.7 Nm). Swap in the real motor specs once we have them.
        "doggo_legs": DelayedPDActuatorCfg(
            joint_names_expr=[".*_h[xy]", ".*_kn"],
            effort_limit=25.0,     # Nm
            velocity_limit=20.0,   # rad/s
            stiffness=30.0,        # Nm per rad
            damping=0.75,          # Nm per rad/s
            min_delay=0,           # in physics steps of 2 ms
            max_delay=4,
        ),
    },
)
