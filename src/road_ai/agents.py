"""Konstruktor agentów Stable-Baselines3."""

from typing import Any

from road_ai.config import ExperimentConfig


def create_agent(config: ExperimentConfig, environment: Any) -> Any:
    """Tworzy DQN albo PPO ze wspólnym interfejsem Stable-Baselines3."""
    if config.algorithm == "dqn":
        from stable_baselines3 import DQN

        agent_class = DQN
    else:
        from stable_baselines3 import PPO

        agent_class = PPO

    return agent_class(
        "MlpPolicy",
        environment,
        seed=config.seed,
        verbose=1,
    )


def load_agent(config: ExperimentConfig, model_path: str, environment: Any) -> Any:
    """Ładuje wytrenowanego agenta wybranego algorytmu."""
    if config.algorithm == "dqn":
        from stable_baselines3 import DQN

        agent_class = DQN
    else:
        from stable_baselines3 import PPO

        agent_class = PPO

    return agent_class.load(model_path, env=environment)
