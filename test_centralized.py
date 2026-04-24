import argparse

from src.training.centralized_baseline import run_centralized_evaluation
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate centralized ocular baseline model.")
    parser.add_argument("--config", required=True, help="Path to config yaml.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint .pt file.")
    parser.add_argument(
        "--csv-output-dir",
        default=None,
        help="Optional directory to save prediction CSVs and metrics log.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    run_centralized_evaluation(config, checkpoint, csv_output_dir=args.csv_output_dir)


if __name__ == "__main__":
    main()
