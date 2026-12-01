"""Command line interface."""

import argparse
import logging

from triage.config import DATASETS


def main() -> None:
    args = _parse_args()
    logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("triage").setLevel(logging.INFO)

    # imported on demand: the analysis runs without the training dependencies
    match args.command:
        case "prepare":
            from triage.data import prepare

            prepare()
        case "train":
            from triage.training import train

            train(args.dataset)
        case "analyze":
            from triage.experiments import run_all

            run_all()
        case "figures":
            from triage.figures import draw_all

            draw_all()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="triage",
        epilog="prepare and train need the extra dependencies: pip install -e .[train]",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="extract the data sets and index the images")
    train = commands.add_parser("train", help="train the networks and store their logits")
    train.add_argument("dataset", choices=DATASETS)
    commands.add_parser("analyze", help="compute the result tables")
    commands.add_parser("figures", help="draw the figures of the paper")
    return parser.parse_args()


if __name__ == "__main__":
    main()
