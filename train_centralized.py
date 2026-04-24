import argparse

from src.training.centralized_baseline import run_centralized_training
from src.utils.config import load_config, save_config


def parse_args():
    parser = argparse.ArgumentParser(description="Train centralized ocular baseline model.")
    parser.add_argument("--config", required=True, help="Path to config yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    save_config(config, f"{config['experiment']['output_dir']}/config_used.yaml")
    run_centralized_training(config)


if __name__ == "__main__":
    main()
