import csv
from pathlib import Path

from src.data.common import LABEL_COLUMNS, SPLIT_SPECS, convert_task_labels, patient_id_from_image_name


def build_monocular_records(dataset_root, split_name, task_name):
    dataset_root = Path(dataset_root)
    if split_name not in SPLIT_SPECS:
        raise ValueError(f"Unsupported split name: {split_name}")

    split_spec = SPLIT_SPECS[split_name]
    image_dir = dataset_root / split_spec["image_dir"]
    label_file = dataset_root / split_spec["single_eye_label_file"]

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found for split '{split_name}': {image_dir}")
    if not label_file.is_file():
        raise FileNotFoundError(f"Single-eye label file not found for split '{split_name}': {label_file}")

    records = []
    with open(label_file, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            image_name = row["ID"].strip()
            labels_8 = [int(row[column]) for column in LABEL_COLUMNS]
            records.append(
                {
                    "sample_id": image_name,
                    "patient_id": patient_id_from_image_name(image_name),
                    "image_path": image_dir / image_name,
                    "labels": convert_task_labels(labels_8, task_name),
                }
            )
    return records
