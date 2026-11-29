"""Proste polecenia wiersza poleceń: trening i ewaluacja."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from road_ai.config import ExperimentConfig
from road_ai.evaluation import evaluate_saved_model
from road_ai.training import train


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="road-ai")
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument(
        "--scenario",
        choices=(
            "merge_light",
            "merge_dense",
            "exit_light",
            "exit_dense",
            "full",
            "jam",
        ),
        default="merge_light",
    )
    parser.add_argument("--algorithm", choices=("dqn", "ppo"), default="dqn")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument(
        "--see-behind",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--render",
        action="store_true",
        help="Pokaż okno highway-env podczas ewaluacji (nie używaj przy treningu)",
    )
    parser.add_argument(
        "--record-video",
        action="store_true",
        help="Zapisz każdy epizod ewaluacji jako MP4 w runs/videos/",
    )
    args = parser.parse_args(argv)

    if args.command == "train" and (args.render or args.record_video):
        parser.error("--render i --record-video działają tylko z komendą evaluate")
    if args.render and args.record_video:
        parser.error("--render i --record-video nie mogą być użyte jednocześnie")

    config = ExperimentConfig(
        scenario=args.scenario,
        algorithm=args.algorithm,
        seed=args.seed,
        total_timesteps=args.timesteps,
        episodes=args.episodes,
        see_behind=args.see_behind,
    )
    if args.command == "train":
        print(f"Model zapisany w: {train(config)}")
    else:
        results_path = evaluate_saved_model(
            config,
            saved_model=args.model,
            render=args.render,
            record_video=args.record_video,
        )
        print(f"Wyniki zapisane w: {results_path}")
        if args.record_video:
            print(f"Wideo zapisano w: {config.output_dir / 'videos'}")


if __name__ == "__main__":
    main()
