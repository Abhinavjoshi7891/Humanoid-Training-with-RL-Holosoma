"""Lightweight policy replay script.

Loads only the actor network from a training checkpoint and runs inference
in a single environment for visualization. Avoids allocating training
infrastructure (replay buffers, critics, optimizers) so it works on
memory-constrained GPUs.
"""

from __future__ import annotations

import dataclasses
import itertools

import tyro
from loguru import logger

from holosoma.config_types.env import get_tyro_env_config
from holosoma.config_types.experiment import ExperimentConfig
from holosoma.config_values.experiment import AnnotatedExperimentConfig
from holosoma.utils.eval_utils import (
    init_sim_imports,
    load_checkpoint,
)
from holosoma.utils.helpers import get_class
from holosoma.utils.sim_utils import close_simulation_app
from holosoma.utils.tyro_utils import TYRO_CONIFG


def replay(tyro_config: ExperimentConfig):
    """Replay a trained policy in a single environment for visualization.

    This function:
    1. Forces num_envs=1 for minimal memory usage
    2. Creates the environment and loads only the actor network
    3. Runs a simple inference loop without any training infrastructure
    """
    if tyro_config.training.checkpoint is None:
        raise ValueError("Checkpoint must be provided for replay using --training.checkpoint")

    # Force single environment for visualization to save memory
    tyro_config = dataclasses.replace(
        tyro_config,
        training=dataclasses.replace(tyro_config.training, num_envs=1),
    )

    simulation_app = init_sim_imports(tyro_config)

    import torch

    from holosoma.agents.fast_sac.fast_sac import Actor
    from holosoma.agents.fast_sac.fast_sac_utils import EmpiricalNormalization
    from holosoma.utils.common import seeding

    seeding(42, torch_deterministic=False)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Create environment with 1 env
    env_target = tyro_config.env_class
    tyro_env_config = get_tyro_env_config(tyro_config)
    env = get_class(env_target)(tyro_env_config, device=device)

    # Enable camera tracking so viewer follows the robot
    env.simulator.simulator_config = dataclasses.replace(
        env.simulator.simulator_config,
        viewer=dataclasses.replace(env.simulator.simulator_config.viewer, enable_tracking=True),
    )

    # Load checkpoint (actor weights only)
    checkpoint_path = load_checkpoint(tyro_config.training.checkpoint, "/tmp/replay_logs")
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)

    # Reconstruct actor from checkpoint state dict
    actor_state = ckpt["actor_state_dict"]
    obs_norm_state = ckpt.get("obs_normalizer_state", None)

    # Infer dimensions from the checkpoint
    # First linear layer weight shape: [hidden_dim, input_dim]
    first_weight_key = next(k for k in actor_state if k.endswith("net.0.weight"))
    actor_obs_dim = actor_state[first_weight_key].shape[1]
    # Output layer
    fc_mu_key = next(k for k in actor_state if k.endswith("fc_mu.0.weight"))
    n_act = actor_state[fc_mu_key].shape[0]
    hidden_dim = actor_state[first_weight_key].shape[0]

    logger.info(f"Replay: actor_obs_dim={actor_obs_dim}, n_act={n_act}, hidden_dim={hidden_dim}")

    # Build observation index mapping from algo config
    algo_config = tyro_config.algo.config
    actor_obs_keys = algo_config.actor_obs_keys

    # Get observation dimensions from the environment's observation manager
    obs_dim_dict = env.observation_manager.get_obs_dims()
    history_length_dict: dict[str, int] = {}
    for group_cfg in env.observation_manager.cfg.groups.values():
        history_len = getattr(group_cfg, "history_length", 1)
        for term_name in group_cfg.terms:
            history_length_dict[term_name] = history_len

    actor_obs_indices: dict[str, dict[str, int]] = {}
    offset = 0
    for obs_key in actor_obs_keys:
        history_len = history_length_dict.get(obs_key, 1)
        obs_size = obs_dim_dict[obs_key] * history_len
        actor_obs_indices[obs_key] = {"start": offset, "end": offset + obs_size, "size": obs_size}
        offset += obs_size

    # Create a minimal actor (no replay buffer, no critic, no optimizers)
    actor = Actor(
        obs_indices=actor_obs_indices,
        obs_keys=list(actor_obs_keys),
        n_act=n_act,
        num_envs=1,
        hidden_dim=hidden_dim,
        log_std_max=algo_config.log_std_max,
        log_std_min=algo_config.log_std_min,
        use_tanh=algo_config.use_tanh,
        use_layer_norm=algo_config.use_layer_norm,
        device=device,
    )
    actor.load_state_dict(actor_state)
    actor.eval()

    # Load observation normalizer if present
    use_obs_norm = algo_config.obs_normalization
    if use_obs_norm and obs_norm_state is not None:
        obs_normalizer = EmpiricalNormalization(shape=actor_obs_dim, device=device)
        obs_normalizer.load_state_dict(obs_norm_state)
        obs_normalizer.eval()
    else:
        obs_normalizer = None

    logger.info("Policy loaded successfully. Starting replay...")

    # Reset environment and get initial observations
    obs_dict = env.reset_all()
    obs = torch.cat([obs_dict[k] for k in actor_obs_keys], dim=1)

    # Simple inference loop
    with torch.no_grad():
        for step in itertools.count():
            if obs_normalizer is not None:
                norm_obs = obs_normalizer(obs, update=False)
            else:
                norm_obs = obs

            # Get deterministic actions (mean only, no sampling)
            actions = actor(norm_obs)[0]

            # Step environment
            obs_dict, _, dones, _ = env.step({"actions": actions})
            obs = torch.cat([obs_dict[k] for k in actor_obs_keys], dim=1)

    close_simulation_app(simulation_app)


def main() -> None:
    tyro_cfg = tyro.cli(AnnotatedExperimentConfig, config=TYRO_CONIFG)
    replay(tyro_cfg)


if __name__ == "__main__":
    main()
