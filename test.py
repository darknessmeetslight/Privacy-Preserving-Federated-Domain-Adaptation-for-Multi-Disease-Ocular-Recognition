import argparse
import json

from src.training.federated import run_evaluation
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate privacy-preserving federated learning model.")
    parser.add_argument("--config", required=True, help="Path to config yaml.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint.")
    parser.add_argument(
        "--csv-output-dir",
        default=None,
        help="Directory used to save generated prediction csv files for author evaluation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    metrics = run_evaluation(config, checkpoint, csv_output_dir=args.csv_output_dir)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
