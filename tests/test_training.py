import unittest

from road_ai.config import ExperimentConfig
from road_ai.training import model_path


class TrainingTests(unittest.TestCase):
    def test_model_path_separates_observation_and_training_budget(self):
        standard = model_path(
            ExperimentConfig("merge_light", "dqn", total_timesteps=1000)
        )
        different_observation = model_path(
            ExperimentConfig(
                "merge_light",
                "dqn",
                total_timesteps=1000,
                see_behind=False,
            )
        )
        different_budget = model_path(
            ExperimentConfig("merge_light", "dqn", total_timesteps=2000)
        )

        self.assertNotEqual(standard, different_observation)
        self.assertNotEqual(standard, different_budget)
        self.assertIn("ego-on-ramp-v1", standard.parts)


if __name__ == "__main__":
    unittest.main()
