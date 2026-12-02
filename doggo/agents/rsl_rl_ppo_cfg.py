"""PPO training settings for the Doggo tasks (rsl_rl).

Both use Spot's PPO numbers. The rough one adds two things:
  - the critic reads its own "critic" observations (clean data + foot contacts)
  - every batch is also fed in mirrored left/right (mdp/symmetry.py)
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

from ..mdp.symmetry import compute_symmetric_states


def ppo(symmetry=False):
    return RslRlPpoAlgorithmCfg(
        value_loss_coef=0.5,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(use_data_augmentation=True, data_augmentation_func=compute_symmetric_states)
        if symmetry
        else None,
    )


@configclass
class DoggoFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24  # steps each robot takes before every update (24 x 4096 robots)
    max_iterations = 5000
    save_interval = 100
    experiment_name = "doggo_flat"
    store_code_state = False
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,  # was 1.5: too much random flailing at the start for a light robot
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = ppo()


@configclass
class DoggoRoughPPORunnerCfg(DoggoFlatPPORunnerCfg):
    max_iterations = 15000
    save_interval = 200
    experiment_name = "doggo_rough"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    algorithm = ppo(symmetry=True)
