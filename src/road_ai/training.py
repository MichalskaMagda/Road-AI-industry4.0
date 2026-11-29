"""Trening i zapisywanie modeli."""

from pathlib import Path

from road_ai.agents import create_agent
from road_ai.config import ExperimentConfig
from road_ai.environment import make_environment


def model_path(config: ExperimentConfig) -> Path:
    destination = config.output_dir / "models" / config.scenario
    if config.scenario in ("merge_light", "merge_dense"):
        destination /= "ego-on-ramp-v1"
    return (
        destination
        / config.algorithm
        / f"steps-{config.total_timesteps}"
        / f"see-behind-{int(config.see_behind)}"
        / f"seed-{config.seed}"
        / "agent"
    )


def train(config: ExperimentConfig) -> Path:
    """Trenuje agenta i zwraca ścieżkę zapisanego modelu."""
    environment = make_environment(config)
    try:
        agent = create_agent(config, environment)
        agent.learn(total_timesteps=config.total_timesteps)

        destination = model_path(config)
        destination.parent.mkdir(parents=True, exist_ok=True)
        agent.save(str(destination))
        return destination
    finally:
        environment.close()
