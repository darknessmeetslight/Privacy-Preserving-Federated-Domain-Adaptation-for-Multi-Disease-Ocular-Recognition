from pathlib import Path

import xlrd

from src.data.common import (
    LABEL_COLUMNS,
    LEFT_FUNDUS_COLUMN,
    PATIENT_ID_COLUMN,
    RIGHT_FUNDUS_COLUMN,
    SPLIT_SPECS,
    convert_task_labels,
    normalize_scalar,
    normalize_string,
)


def _read_annotation_rows(annotation_path):
    workbook = xlrd.open_workbook(str(annotation_path))
    sheet = workbook.sheet_by_index(0)
    headers = [normalize_string(value) for value in sheet.row_values(0)]

    rows = []
    for row_idx in range(1, sheet.nrows):
        row_values = sheet.row_values(row_idx)
        row = {}
        for col_idx, header in enumerate(headers):
            cell_value = row_values[col_idx] if col_idx < len(row_values) else ""
            row[header] = normalize_scalar(cell_value)
        rows.append(row)
    return rows


def _parse_patient_labels(row):
    return [int(row[column]) for column in LABEL_COLUMNS]


def build_binocular_records(dataset_root, split_name, task_name):
    dataset_root = Path(dataset_root)
    if split_name not in SPLIT_SPECS:
        raise ValueError(f"Unsupported split name: {split_name}")

    split_spec = SPLIT_SPECS[split_name]
    image_dir = dataset_root / split_spec["image_dir"]
    annotation_file = dataset_root / split_spec["annotation_file"]

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found for split '{split_name}': {image_dir}")
    if not annotation_file.is_file():
        raise FileNotFoundError(f"Annotation file not found for split '{split_name}': {annotation_file}")

    records = []
    for row in _read_annotation_rows(annotation_file):
        patient_id = normalize_string(row[PATIENT_ID_COLUMN])
        left_image_name = normalize_string(row[LEFT_FUNDUS_COLUMN])
        right_image_name = normalize_string(row[RIGHT_FUNDUS_COLUMN])

        if not left_image_name or not right_image_name:
            continue

        records.append(
            {
                "sample_id": patient_id,
                "patient_id": patient_id,
                "left_image_path": image_dir / left_image_name,
                "right_image_path": image_dir / right_image_name,
                "labels": convert_task_labels(_parse_patient_labels(row), task_name),
            }
        )
    return records
