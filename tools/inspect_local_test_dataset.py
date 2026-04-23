import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.odir_local_test import build_local_test_dataset_bundle
from src.utils.config import load_config


def _label_counter(dataset, label_names):
    counts = Counter()
    for record in dataset.records:
        labels = record["labels"]
        for label_name, value in zip(label_names, labels):
            counts[label_name] += int(value)
    return counts


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect merged local-test OIA-ODIR split.")
    parser.add_argument("--config", required=True, help="Path to config yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    bundle = build_local_test_dataset_bundle(config)
    label_names = config["task"]["label_names"] if config["task"]["name"] == "eight_category" else ["abnormal"]

    report = {
        "num_sites": len(bundle.site_train_sets),
        "site_train_sizes": [len(site_dataset) for site_dataset in bundle.site_train_sets],
        "site_test_sizes": [len(site_dataset) for site_dataset in bundle.site_test_sets],
        "site_train_patient_sizes": [len(patient_ids) for patient_ids in bundle.site_train_patient_ids],
        "site_test_patient_sizes": [len(patient_ids) for patient_ids in bundle.site_test_patient_ids],
        "pooled_test_size": len(bundle.pooled_test_set),
        "site_train_label_counts": [_label_counter(site_dataset, label_names) for site_dataset in bundle.site_train_sets],
        "site_test_label_counts": [_label_counter(site_dataset, label_names) for site_dataset in bundle.site_test_sets],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
