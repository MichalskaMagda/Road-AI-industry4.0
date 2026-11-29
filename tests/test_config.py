import unittest

from road_ai.config import SCENARIOS, ExperimentConfig


class ExperimentConfigTests(unittest.TestCase):
    def test_scenarios_share_expected_environment_families(self):
        self.assertEqual(SCENARIOS["merge_light"].env_id, "road-ai-merge-v0")
        self.assertEqual(SCENARIOS["merge_dense"].env_id, "road-ai-merge-v0")
        self.assertEqual(SCENARIOS["exit_light"].env_id, "road-ai-exit-v0")
        self.assertEqual(SCENARIOS["exit_dense"].env_id, "road-ai-exit-v0")
        self.assertGreater(
            SCENARIOS["merge_light"].environment_options["parallel_merge_length"],
            SCENARIOS["merge_dense"].environment_options["parallel_merge_length"],
        )
        self.assertGreater(
            SCENARIOS["exit_light"].environment_options["exit_length"],
            SCENARIOS["exit_dense"].environment_options["exit_length"],
        )

    def test_experiment_config_rejects_invalid_values(self):
        with self.assertRaisesRegex(ValueError, "seed"):
            ExperimentConfig("merge_light", "dqn", seed=-1)

        with self.assertRaisesRegex(ValueError, "episodes"):
            ExperimentConfig("merge_light", "ppo", episodes=0)


if __name__ == "__main__":
    unittest.main()
