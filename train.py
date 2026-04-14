import argparse
import json

from src.training.federated import run_training
from src.utils.config import load_config, save_config


def parse_args():
    parser = argparse.ArgumentParser(description="Train privacy-preserving federated learning model.")
    parser.add_argument("--config", required=True, help="Path to config yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    save_config(config, f"{config['experiment']['output_dir']}/config_used.yaml")
    metrics = run_training(config)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
