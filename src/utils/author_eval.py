import csv
import importlib.util
from pathlib import Path

import numpy as np


AUTHOR_EVAL_FILE = "evaluation.py"
AUTHOR_HEADER = ["ID", "N", "D", "G", "C", "A", "H", "M", "O"]


def _repo_root():
    return Path(__file__).resolve().parents[2]


def load_author_evaluation_module():
    module_path = _repo_root() / AUTHOR_EVAL_FILE
    if not module_path.exists():
        raise FileNotFoundError(f"Author evaluation file not found: {module_path}")

    spec = importlib.util.spec_from_file_location("odir_author_evaluation", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def get_annotation_xlsx(dataset_root, split_name):
    dataset_root = Path(dataset_root)
    if split_name == "on_site":
        return dataset_root / "On-site Test Set/Annotation/on-site test annotation (English).xlsx"
    if split_name == "off_site":
        return dataset_root / "Off-site Test Set/Annotation/off-site test annotation (English).xlsx"
    raise ValueError(f"Unsupported author evaluation split: {split_name}")


def load_ground_truth_ids(dataset_root, split_name):
    author_module = load_author_evaluation_module()
    gt_path = get_annotation_xlsx(dataset_root, split_name)
    gt_data = author_module.importGT(str(gt_path))
    return [int(value) for value in gt_data[:, 0].tolist()]


def _normalize_patient_id(patient_id):
    if isinstance(patient_id, (int, np.integer)):
        return int(patient_id)
    return int(str(patient_id))


def _aggregate_predictions(patient_ids, probabilities, method="mean"):
    grouped = {}
    for patient_id, probability in zip(patient_ids, probabilities):
        grouped.setdefault(_normalize_patient_id(patient_id), []).append(np.asarray(probability, dtype=np.float64))

    aggregated = {}
    for patient_id, patient_probabilities in grouped.items():
        stacked = np.stack(patient_probabilities, axis=0)
        if method == "mean":
            aggregated[patient_id] = stacked.mean(axis=0)
        elif method == "max":
            aggregated[patient_id] = stacked.max(axis=0)
        else:
            raise ValueError(f"Unsupported aggregation method: {method}")
    return aggregated


def write_author_submission_csv(csv_path, gt_ids, patient_ids, probabilities, aggregation="mean"):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    aggregated = _aggregate_predictions(patient_ids, probabilities, method=aggregation)
    missing_ids = [patient_id for patient_id in gt_ids if int(patient_id) not in aggregated]
    if missing_ids:
        raise ValueError(f"Missing predictions for patient ids: {missing_ids[:10]}")

    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(AUTHOR_HEADER)
        for patient_id in gt_ids:
            probability = aggregated[int(patient_id)]
            writer.writerow([int(patient_id)] + [float(value) for value in probability.tolist()])

    return csv_path


def run_author_evaluation(dataset_root, split_name, csv_path):
    author_module = load_author_evaluation_module()
    gt_path = get_annotation_xlsx(dataset_root, split_name)
    gt_data = author_module.importGT(str(gt_path))
    pr_data, wrong_col_order, wrong_row_order, missing_results = author_module.importPR(gt_data, str(csv_path))

    if wrong_col_order:
        raise ValueError(f"Author evaluation failed for {split_name}: submission columns are out of order.")
    if wrong_row_order:
        raise ValueError(f"Author evaluation failed for {split_name}: submission rows are out of order.")
    if missing_results:
        raise ValueError(f"Author evaluation failed for {split_name}: submission is incomplete.")

    kappa, f1, auc, final_score = author_module.ODIR_Metrics(gt_data[:, 1:], pr_data[:, 1:])
    return {
        "used": True,
        "metric_source": "dataset_author_evaluation_py",
        "evaluation_level": "patient_level",
        "ground_truth_xlsx": str(gt_path),
        "prediction_csv": str(csv_path),
        "kappa": float(kappa),
        "f1": float(f1),
        "auc": float(auc),
        "final_score": float(final_score),
    }
