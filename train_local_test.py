import argparse

from src.training.federated_local_test import run_local_test_training
from src.utils.config import load_config, save_config


def parse_args():
    parser = argparse.ArgumentParser(description="Train local-test federated learning model.")
    parser.add_argument("--config", required=True, help="Path to config yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    save_config(config, f"{config['experiment']['output_dir']}/config_used.yaml")
    run_local_test_training(config)


if __name__ == "__main__":
    main()
