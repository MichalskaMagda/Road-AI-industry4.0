import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from road_ai.config import ExperimentConfig
from road_ai.evaluation import (
    EpisodeMetrics,
    evaluate,
    evaluate_saved_model,
    save_results,
)


class FakeVehicle:
    crashed = False
    speed = 12.0


class FakeEnvironment:
    def __init__(self, success=None):
        self.unwrapped = self
        self.vehicle = FakeVehicle()
        self.seeds = []
        self.success = success

    def reset(self, seed):
        self.seeds.append(seed)
        return "observation", {}

    def step(self, action):
        info = {} if self.success is None else {"is_success": self.success}
        return "next", 2.0, True, False, info


class FakeAgent:
    def predict(self, observation, deterministic):
        return 0, None


class EvaluationTests(unittest.TestCase):
    def test_evaluate_returns_shared_metrics_and_increments_seeds(self):
        config = ExperimentConfig("merge_light", "dqn", seed=7, episodes=2)
        environment = FakeEnvironment()

        results = evaluate(config, FakeAgent(), environment)

        self.assertEqual(environment.seeds, [7, 8])
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].mean_speed, 12.0)
        self.assertEqual(results[0].total_reward, 2.0)
        self.assertTrue(results[0].success)

    def test_success_is_unknown_for_full_scenario_without_environment_signal(self):
        config = ExperimentConfig("full", "ppo", episodes=1)

        result = evaluate(config, FakeAgent(), FakeEnvironment())[0]

        self.assertIsNone(result.success)

    def test_exit_uses_success_signal_from_environment(self):
        config = ExperimentConfig("exit_light", "ppo", episodes=1)

        result = evaluate(config, FakeAgent(), FakeEnvironment(success=True))[0]

        self.assertTrue(result.success)

    def test_merge_failure_signal_is_not_counted_as_success(self):
        config = ExperimentConfig("merge_light", "dqn", episodes=1)

        result = evaluate(
            config,
            FakeAgent(),
            FakeEnvironment(success=False),
        )[0]

        self.assertFalse(result.success)

    def test_save_results_appends_records_with_shared_csv_header(self):
        result = EpisodeMetrics("merge_light", "dqn", 0, 1, True, 0, 12.0, 4, 8.0)
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "results.csv"

            save_results([result], destination)
            save_results([result], destination)

            with destination.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["scenario"], "merge_light")
        self.assertEqual(rows[0]["success"], "True")

    def test_video_evaluation_uses_rgb_array_and_records_all_episodes(self):
        base_environment = MagicMock()
        recording_environment = MagicMock()
        with (
            tempfile.TemporaryDirectory() as temporary_directory,
            patch(
                "road_ai.evaluation.make_environment",
                return_value=base_environment,
            ) as make_env,
            patch("road_ai.evaluation.load_agent", return_value=FakeAgent()),
            patch("road_ai.evaluation.evaluate", return_value=[]),
            patch("road_ai.evaluation.save_results"),
            patch("gymnasium.wrappers.RecordVideo", return_value=recording_environment) as recorder,
        ):
            config = ExperimentConfig(
                "merge_light",
                "dqn",
                seed=4,
                episodes=1,
                output_dir=Path(temporary_directory),
            )
            results_path = evaluate_saved_model(config, record_video=True)

        make_env.assert_called_once_with(config, render_mode="rgb_array")
        self.assertEqual(
            results_path,
            Path(temporary_directory) / "merge_ramp_results.csv",
        )
        recorder.assert_called_once()
        self.assertTrue(
            recorder.call_args.kwargs["video_folder"].startswith(
                str(Path(temporary_directory) / "videos" / "merge_light_dqn_seed4_")
            )
        )
        self.assertTrue(recorder.call_args.kwargs["episode_trigger"](0))
        recording_environment.close.assert_called_once()

    def test_live_render_and_video_recording_are_mutually_exclusive(self):
        config = ExperimentConfig("merge_light", "dqn", episodes=1)

        with self.assertRaises(ValueError):
            evaluate_saved_model(config, render=True, record_video=True)


if __name__ == "__main__":
    unittest.main()
