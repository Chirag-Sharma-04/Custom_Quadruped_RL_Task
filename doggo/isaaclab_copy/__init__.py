"""Files copied unchanged from Isaac Lab 2.3.2 (BSD-3-Clause, see the header in each file).

    velocity_env_cfg.py        isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py
    velocity_curriculums.py    .../locomotion/velocity/mdp/curriculums.py
    velocity_rewards.py        .../locomotion/velocity/mdp/rewards.py
    velocity_terminations.py   .../locomotion/velocity/mdp/terminations.py
    spot_events.py             .../locomotion/velocity/config/spot/mdp/events.py
    spot_rewards.py            .../locomotion/velocity/config/spot/mdp/rewards.py

The Doggo task is built on Isaac Lab's locomotion template and borrows most of Spot's reward
terms. Keeping our own copy means a newer Isaac Lab can't quietly change the rewards, the
terrain curriculum or the base scene under a trained policy. The only edit is one import line
in velocity_env_cfg.py, so it uses Doggo's mdp module instead of Isaac Lab's.
"""
