"""Wspólne ustawienia eksperymentów i punkt wyjścia dla scenariuszy."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ScenarioName = Literal[
    "merge_light",
    "merge_dense",
    "exit_light",
    "exit_dense",
    "full",
    "jam",
]
AlgorithmName = Literal["dqn", "ppo"]


@dataclass(frozen=True)
class ScenarioConfig:
    env_id: str
    vehicles_count: int
    environment_options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentConfig:
    scenario: ScenarioName
    algorithm: AlgorithmName
    seed: int = 0
    total_timesteps: int = 100_000
    episodes: int = 100
    see_behind: bool = True
    output_dir: Path = Path("runs")

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS:
            raise ValueError(f"Nieznany scenariusz: {self.scenario}")
        if self.algorithm not in ("dqn", "ppo"):
            raise ValueError("algorithm musi mieć wartość 'dqn' albo 'ppo'")
        if self.seed < 0:
            raise ValueError("seed musi być nieujemny")
        if self.total_timesteps <= 0:
            raise ValueError("total_timesteps musi być większe od zera")
        if self.episodes <= 0:
            raise ValueError("episodes musi być większe od zera")


# Wartości liczbowe są punktami startowymi; raport opisuje gęstość i długości
# względnie, bez podawania gotowych parametrów highway-env.
SCENARIOS: dict[str, ScenarioConfig] = {
    "merge_light": ScenarioConfig(
        "road-ai-merge-v0",
        5,
        {"parallel_merge_length": 120},
    ),
    "merge_dense": ScenarioConfig(
        "road-ai-merge-v0",
        15,
        {"parallel_merge_length": 40},
    ),
    "exit_light": ScenarioConfig(
        "road-ai-exit-v0",
        10,
        {"exit_length": 160},
    ),
    "exit_dense": ScenarioConfig(
        "road-ai-exit-v0",
        30,
        {"exit_length": 60},
    ),
    "full": ScenarioConfig("highway-v0", 30),
    "jam": ScenarioConfig("highway-v0", 50),
}
