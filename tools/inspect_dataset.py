import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.odir import build_dataset_bundle
from src.utils.config import load_config


def _label_counter(dataset, label_names):
    counts = Counter()
    for record in dataset.records:
        labels = record["labels"]
        for label_name, value in zip(label_names, labels):
            counts[label_name] += int(value)
    return counts


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect OIA-ODIR splits and federated site partition.")
    parser.add_argument("--config", required=True, help="Path to config yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    bundle = build_dataset_bundle(config)
    label_names = config["task"]["label_names"] if config["task"]["name"] == "eight_category" else ["abnormal"]

    report = {
        "num_sites": len(bundle.site_train_sets),
        "site_sizes": [len(site_dataset) for site_dataset in bundle.site_train_sets],
        "site_patient_sizes": [len(site_patients) for site_patients in bundle.site_patient_ids],
        "on_site_size": len(bundle.on_site_test_set),
        "off_site_size": len(bundle.off_site_test_set),
        "site_label_counts": [_label_counter(site_dataset, label_names) for site_dataset in bundle.site_train_sets],
        "on_site_label_counts": _label_counter(bundle.on_site_test_set, label_names),
        "off_site_label_counts": _label_counter(bundle.off_site_test_set, label_names),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
