"""Fabryka środowisk highway-env używana przez trening i ewaluację."""

from typing import Any

from road_ai.config import SCENARIOS, ExperimentConfig


def make_environment(
    config: ExperimentConfig,
    render_mode: str | None = None,
) -> Any:
    """Tworzy środowisko dla scenariusza z konfiguracji eksperymentu."""
    import gymnasium
    import highway_env
    from gymnasium.envs.registration import register, registry

    gymnasium.register_envs(highway_env)
    scenario = SCENARIOS[config.scenario]
    if "road-ai-merge-v0" not in registry:
        register(
            id="road-ai-merge-v0",
            entry_point="road_ai.custom_envs:ConfigurableMergeEnv",
        )
    if "road-ai-exit-v0" not in registry:
        register(
            id="road-ai-exit-v0",
            entry_point="road_ai.custom_envs:ConfigurableExitEnv",
        )

    env_config = dict(scenario.environment_options)
    env_config["vehicles_count"] = scenario.vehicles_count
    env_config["observation"] = {
        "type": "Kinematics",
        "see_behind": config.see_behind,
    }
    return gymnasium.make(
        scenario.env_id,
        config=env_config,
        render_mode=render_mode,
    )
