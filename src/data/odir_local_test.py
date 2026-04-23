from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random

from src.data.common import build_dataset, sort_patient_ids, split_patients_into_sites
from src.data.monocular import build_monocular_records
from src.data.transforms import build_transforms


@dataclass
class LocalTestDatasetBundle:
    site_train_sets: list
    site_test_sets: list
    pooled_test_set: object
    site_train_patient_ids: list
    site_test_patient_ids: list
    site_all_patient_ids: list


def _eye_side_from_sample_id(sample_id):
    normalized = Path(str(sample_id)).stem.lower()
    if normalized.endswith("_left") or "_left_" in normalized:
        return "left"
    if normalized.endswith("_right") or "_right_" in normalized:
        return "right"
    return None


def _group_records_by_patient(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[record["patient_id"]].append(record)
    return grouped


def _patient_has_complete_pair(records):
    side_counts = defaultdict(int)
    for record in records:
        side = _eye_side_from_sample_id(record["sample_id"])
        if side is not None:
            side_counts[side] += 1
    return side_counts.get("left", 0) == 1 and side_counts.get("right", 0) == 1


def _flatten_records(grouped_records, patient_ids):
    ordered_records = []
    for patient_id in sort_patient_ids(patient_ids):
        ordered_records.extend(sorted(grouped_records[patient_id], key=lambda record: record["sample_id"]))
    return ordered_records


def _split_site_records_into_train_test(site_records, test_ratio, seed, require_complete_pairs):
    grouped_records = _group_records_by_patient(site_records)
    patient_ids = sort_patient_ids(grouped_records.keys())
    if len(patient_ids) < 2:
        raise ValueError("Each local site must contain at least two patients for train/test splitting.")

    candidate_test_ids = [
        patient_id
        for patient_id in patient_ids
        if (not require_complete_pairs) or _patient_has_complete_pair(grouped_records[patient_id])
    ]
    if not candidate_test_ids:
        raise ValueError("No patients satisfy the complete left/right pairing requirement for local test split.")

    rng = random.Random(seed)
    shuffled_candidate_ids = list(candidate_test_ids)
    rng.shuffle(shuffled_candidate_ids)

    requested_test_count = int(round(len(patient_ids) * float(test_ratio)))
    requested_test_count = max(1, requested_test_count)
    requested_test_count = min(requested_test_count, len(shuffled_candidate_ids))
    if requested_test_count >= len(patient_ids):
        requested_test_count = len(patient_ids) - 1

    test_patient_ids = sort_patient_ids(shuffled_candidate_ids[:requested_test_count])
    test_patient_id_set = set(test_patient_ids)
    train_patient_ids = sort_patient_ids([patient_id for patient_id in patient_ids if patient_id not in test_patient_id_set])
    if not train_patient_ids:
        raise ValueError("Local train split became empty after local test partition.")

    train_records = _flatten_records(grouped_records, train_patient_ids)
    test_records = _flatten_records(grouped_records, test_patient_ids)
    return train_records, test_records, train_patient_ids, test_patient_ids


def build_local_test_dataset_bundle(config):
    if config["data"]["input_mode"] != "monocular":
        raise ValueError("`build_local_test_dataset_bundle` currently only supports monocular experiments.")

    dataset_root = config["data"]["dataset_root"]
    task_name = config["task"]["name"]
    site_cfg = config["data"]["site_split"]
    local_test_cfg = config["data"]["local_test_split"]

    merged_splits = local_test_cfg.get("merged_splits", ["train", "on_site", "off_site"])
    if not merged_splits:
        raise ValueError("`data.local_test_split.merged_splits` must contain at least one split name.")

    train_transform = build_transforms(config, is_train=True)
    eval_transform = build_transforms(config, is_train=False)

    merged_records = []
    for split_name in merged_splits:
        merged_records.extend(build_monocular_records(dataset_root, split_name, task_name))

    site_records, site_all_patient_ids = split_patients_into_sites(
        merged_records,
        num_sites=int(site_cfg["num_sites"]),
        seed=int(site_cfg["seed"]),
        shuffle=bool(site_cfg.get("shuffle", True)),
    )

    site_train_sets = []
    site_test_sets = []
    site_train_patient_ids = []
    site_test_patient_ids = []
    pooled_test_records = []

    local_split_seed = int(local_test_cfg.get("seed", site_cfg["seed"]))
    test_ratio = float(local_test_cfg.get("test_ratio", 0.2))
    require_complete_pairs = bool(local_test_cfg.get("require_complete_pairs", True))

    for site_idx, records in enumerate(site_records):
        train_records, test_records, train_patient_ids, test_patient_ids = _split_site_records_into_train_test(
            records,
            test_ratio=test_ratio,
            seed=local_split_seed + site_idx,
            require_complete_pairs=require_complete_pairs,
        )
        site_train_sets.append(build_dataset(train_records, "monocular", train_transform))
        site_test_sets.append(build_dataset(test_records, "monocular", eval_transform))
        site_train_patient_ids.append(train_patient_ids)
        site_test_patient_ids.append(test_patient_ids)
        pooled_test_records.extend(test_records)

    pooled_test_set = build_dataset(
        sorted(pooled_test_records, key=lambda record: (record["patient_id"], record["sample_id"])),
        "monocular",
        eval_transform,
    )

    return LocalTestDatasetBundle(
        site_train_sets=site_train_sets,
        site_test_sets=site_test_sets,
        pooled_test_set=pooled_test_set,
        site_train_patient_ids=site_train_patient_ids,
        site_test_patient_ids=site_test_patient_ids,
        site_all_patient_ids=site_all_patient_ids,
    )
