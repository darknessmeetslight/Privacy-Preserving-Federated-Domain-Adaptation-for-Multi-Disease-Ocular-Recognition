import argparse

from src.training.federated_local_test import run_local_test_evaluation
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate local-test federated learning model.")
    parser.add_argument("--config", required=True, help="Path to config yaml.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint.")
    parser.add_argument(
        "--csv-output-dir",
        default=None,
        help="Directory used to save generated prediction CSV files.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    run_local_test_evaluation(config, checkpoint, csv_output_dir=args.csv_output_dir)


if __name__ == "__main__":
    main()
