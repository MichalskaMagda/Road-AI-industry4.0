"""Ewaluacja wytrenowanych agentów i eksport metryk epizodów do CSV."""

import csv
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from road_ai.agents import load_agent
from road_ai.config import ExperimentConfig
from road_ai.environment import make_environment
from road_ai.training import model_path


@dataclass(frozen=True)
class EpisodeMetrics:
    scenario: str
    algorithm: str
    seed: int
    episode: int
    success: bool | None
    collision_count: int
    mean_speed: float
    episode_steps: int
    total_reward: float


def evaluate(config: ExperimentConfig, agent: Any, environment: Any) -> list[EpisodeMetrics]:
    """Uruchamia ustaloną liczbę epizodów i zwraca jeden rekord na epizod."""
    results = []
    for episode in range(1, config.episodes + 1):
        observation, _ = environment.reset(seed=config.seed + episode - 1)
        terminated = False
        truncated = False
        total_reward = 0.0
        speeds = []
        steps = 0

        while not terminated and not truncated:
            action, _ = agent.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = environment.step(action)
            total_reward += float(reward)
            steps += 1

            vehicle = getattr(environment.unwrapped, "vehicle", None)
            if vehicle is not None:
                speeds.append(float(vehicle.speed))

        vehicle = getattr(environment.unwrapped, "vehicle", None)
        crashed = bool(getattr(vehicle, "crashed", False))
        reported_success = info.get("is_success")
        success = (
            bool(reported_success)
            if reported_success is not None
            else (
                bool(terminated and not truncated and not crashed)
                if config.scenario in ("merge_light", "merge_dense")
                else None
            )
        )
        results.append(
            EpisodeMetrics(
                scenario=config.scenario,
                algorithm=config.algorithm,
                seed=config.seed + episode - 1,
                episode=episode,
                success=success,
                collision_count=int(crashed),
                mean_speed=sum(speeds) / len(speeds) if speeds else 0.0,
                episode_steps=steps,
                total_reward=total_reward,
            )
        )
    return results


def save_results(results: list[EpisodeMetrics], destination: Path) -> None:
    """Dopisuje rekordy do CSV ze stałym nagłówkiem współdzielonym przez moduły."""
    if not results:
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    write_header = not destination.exists() or destination.stat().st_size == 0
    with destination.open("a", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(asdict(results[0]).keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(asdict(result) for result in results)


def evaluate_saved_model(
    config: ExperimentConfig,
    saved_model: Path | None = None,
    render: bool = False,
    record_video: bool = False,
) -> Path:
    """Ocenia model, zapisuje metryki CSV i opcjonalnie nagrania MP4."""
    if render and record_video:
        raise ValueError("Opcje render i record_video nie mogą być użyte jednocześnie")

    if record_video:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        video_dir = (
            config.output_dir
            / "videos"
            / f"{config.scenario}_{config.algorithm}_seed{config.seed}_{timestamp}"
        )
        environment = make_environment(config, render_mode="rgb_array")
        from gymnasium.wrappers import RecordVideo

        environment = RecordVideo(
            environment,
            video_folder=str(video_dir),
            episode_trigger=lambda _episode: True,
            name_prefix=f"{config.scenario}_{config.algorithm}_seed{config.seed}",
            disable_logger=True,
        )
    else:
        environment = make_environment(
            config,
            render_mode="human" if render else None,
        )
    try:
        agent = load_agent(config, str(saved_model or model_path(config)), environment)
        results = evaluate(config, agent, environment)
    finally:
        environment.close()

    result_filename = (
        "merge_ramp_results.csv"
        if config.scenario in ("merge_light", "merge_dense")
        else "results.csv"
    )
    destination = config.output_dir / result_filename
    save_results(results, destination)
    return destination
