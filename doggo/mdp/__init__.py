"""All the reward, event and observation functions the Doggo tasks use.

Spot's locomotion functions are imported first (they work on Doggo because the body names
match). Doggo's own come after, so where a name exists in both (joint_position_penalty),
Doggo's version wins.
"""

from isaaclab_tasks.manager_based.locomotion.velocity.config.spot.mdp.events import *  # noqa: F401, F403
from isaaclab_tasks.manager_based.locomotion.velocity.config.spot.mdp.rewards import *  # noqa: F401, F403

from .observations import feet_contact_obs  # noqa: F401
from .rewards import (  # noqa: F401
    feet_lateral_distance_penalty,
    feet_stumble_penalty,
    foot_clearance_terrain_reward,
    joint_position_penalty,
)
