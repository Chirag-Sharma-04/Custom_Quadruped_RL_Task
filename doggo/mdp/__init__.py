"""All the reward, event, observation and termination functions the Doggo tasks use.

Order matters: later imports win when two modules define the same name.
    1. Isaac Lab's general functions (observations, events, terminations, commands, actions)
    2. the locomotion and Spot functions, from our own copy in doggo/isaaclab_copy/
    3. Doggo's own functions. joint_position_penalty exists in Spot's set too; ours replaces it.
"""

from isaaclab.envs.mdp import *  # noqa: F401, F403

from ..isaaclab_copy.spot_events import *  # noqa: F401, F403
from ..isaaclab_copy.spot_rewards import *  # noqa: F401, F403
from ..isaaclab_copy.velocity_curriculums import *  # noqa: F401, F403
from ..isaaclab_copy.velocity_rewards import *  # noqa: F401, F403
from ..isaaclab_copy.velocity_terminations import *  # noqa: F401, F403

from .commands import BodyHeightCommand, BodyHeightCommandCfg  # noqa: F401
from .observations import feet_contact_obs, height_command_obs  # noqa: F401
from .rewards import (  # noqa: F401
    base_height_penalty,
    base_height_tracking_reward,
    body_height_above_ground,
    crouch_offset,
    feet_lateral_distance_penalty,
    feet_stumble_penalty,
    foot_clearance_terrain_reward,
    joint_position_penalty,
)
