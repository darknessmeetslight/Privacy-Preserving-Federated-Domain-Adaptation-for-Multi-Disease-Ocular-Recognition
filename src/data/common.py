import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


LABEL_COLUMNS = ["N", "D", "G", "C", "A", "H", "M", "O"]
PATIENT_ID_COLUMN = "ID"
LEFT_FUNDUS_COLUMN = "Left-Fundus"
RIGHT_FUNDUS_COLUMN = "Right-Fundus"
SPLIT_SPECS = {
    "train": {
        "image_dir": "Training Set/Images",
        "annotation_file": "Training Set/Annotation/training annotation (English).xlsx",
        "single_eye_label_file": "Single-eye label/labels.csv",
    },
    "on_site": {
        "image_dir": "On-site Test Set/Images",
        "annotation_file": "On-site Test Set/Annotation/on-site test annotation (English).xlsx",
        "single_eye_label_file": "Single-eye label/labels_val.csv",
    },
    "off_site": {
        "image_dir": "Off-site Test Set/Images",
        "annotation_file": "Off-site Test Set/Annotation/off-site test annotation (English).xlsx",
        "single_eye_label_file": "Single-eye label/labels_test.csv",
    },
}


@dataclass
class DatasetBundle:
    site_train_sets: list
    on_site_test_set: Dataset
    off_site_test_set: Dataset
    site_patient_ids: list


def sort_patient_ids(patient_ids):
    def _key(value):
        try:
            return (0, int(value))
        except ValueError:
            return (1, value)

    return sorted(patient_ids, key=_key)


def normalize_scalar(value):
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def normalize_string(value):
    value = normalize_scalar(value)
    return str(value).strip()


def patient_id_from_image_name(image_name):
    return normalize_string(image_name).split("_", 1)[0]


def convert_task_labels(labels_8, task_name):
    if task_name == "eight_category":
        return labels_8
    if task_name == "two_category":
        abnormal = int(any(labels_8[1:]))
        return [abnormal]
    raise ValueError(f"Unsupported task name: {task_name}")


def split_patients_into_sites(records, num_sites, seed=42, shuffle=True):
    patient_ids = sort_patient_ids({record["patient_id"] for record in records})
    if shuffle:
        random.Random(seed).shuffle(patient_ids)

    chunk_size = int(math.ceil(len(patient_ids) / float(num_sites)))
    site_patient_ids = []
    for site_idx in range(num_sites):
        start = site_idx * chunk_size
        end = min(len(patient_ids), start + chunk_size)
        site_patient_ids.append(patient_ids[start:end])

    site_records = []
    for patient_list in site_patient_ids:
        patient_set = set(patient_list)
        site_records.append([record for record in records if record["patient_id"] in patient_set])

    return site_records, site_patient_ids


class ODIRSingleEyeDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = Image.open(record["image_path"]).convert("RGB")
        image = self.transform(image)
        labels = torch.tensor(record["labels"], dtype=torch.long)
        return {
            "sample_id": record["sample_id"],
            "patient_id": record["patient_id"],
            "image": image,
            "labels": labels,
        }


class ODIRBinocularDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        left_image = Image.open(record["left_image_path"]).convert("RGB")
        right_image = Image.open(record["right_image_path"]).convert("RGB")
        labels = torch.tensor(record["labels"], dtype=torch.long)
        return {
            "sample_id": record["sample_id"],
            "patient_id": record["patient_id"],
            "left_image": self.transform(left_image),
            "right_image": self.transform(right_image),
            "labels": labels,
        }


def build_dataset(records, input_mode, transform):
    if input_mode == "monocular":
        return ODIRSingleEyeDataset(records, transform)
    if input_mode == "binocular":
        return ODIRBinocularDataset(records, transform)
    raise ValueError(f"Unsupported input mode: {input_mode}")
