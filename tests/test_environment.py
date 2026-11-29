import sys
import types
import unittest
from unittest.mock import Mock, patch

from road_ai.config import ExperimentConfig
from road_ai.environment import make_environment


class EnvironmentTests(unittest.TestCase):
    def test_environment_factory_uses_scenario_and_observation_settings(self):
        gymnasium = types.ModuleType("gymnasium")
        gymnasium.make = Mock(return_value="environment")
        gymnasium.register_envs = Mock()
        registration = types.ModuleType("gymnasium.envs.registration")
        registration.registry = set()
        registration.register = Mock()
        envs = types.ModuleType("gymnasium.envs")
        envs.__path__ = []
        highway_env = types.ModuleType("highway_env")
        config = ExperimentConfig("merge_dense", "dqn", see_behind=False)

        with patch.dict(
            sys.modules,
            {
                "gymnasium": gymnasium,
                "gymnasium.envs": envs,
                "gymnasium.envs.registration": registration,
                "highway_env": highway_env,
            },
        ):
            result = make_environment(config)

        self.assertEqual(result, "environment")
        gymnasium.make.assert_called_once_with(
            "road-ai-merge-v0",
            config={
                "parallel_merge_length": 40,
                "vehicles_count": 15,
                "observation": {
                    "type": "Kinematics",
                    "see_behind": False,
                },
            },
            render_mode=None,
        )

    def test_controlled_merge_vehicle_starts_on_ramp_and_can_merge_safely(self):
        config = ExperimentConfig("merge_light", "dqn")
        environment = make_environment(config)
        try:
            _, _ = environment.reset(seed=0)
            merge_env = environment.unwrapped
            ego = merge_env.vehicle
            self.assertEqual(ego.lane_index[:2], ("j", "k"))

            action_type = merge_env.action_type
            lane_left = action_type.actions_indexes["LANE_LEFT"]
            idle = action_type.actions_indexes["IDLE"]
            terminated = False
            info = {}
            for _ in range(50):
                available_actions = action_type.get_available_actions()
                action = lane_left if lane_left in available_actions else idle
                _, _, terminated, truncated, info = environment.step(action)
                if terminated or truncated:
                    break

            self.assertTrue(terminated)
            self.assertTrue(info["is_success"])
            self.assertFalse(info["crashed"])
        finally:
            environment.close()

    def test_merge_fails_if_ego_reaches_end_of_ramp_without_changing_lanes(self):
        config = ExperimentConfig("merge_light", "dqn")
        environment = make_environment(config)
        try:
            _, _ = environment.reset(seed=0)
            merge_env = environment.unwrapped
            idle = merge_env.action_type.actions_indexes["IDLE"]

            for _ in range(50):
                _, reward, terminated, truncated, info = environment.step(idle)
                if terminated or truncated:
                    break

            self.assertTrue(terminated)
            self.assertFalse(info["is_success"])
            self.assertEqual(reward, -1.0)
        finally:
            environment.close()


if __name__ == "__main__":
    unittest.main()
