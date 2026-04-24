from dataclasses import dataclass

from torch.utils.data import Dataset

from src.data.common import build_dataset
from src.data.transforms import build_transforms


def _build_records(dataset_root, split_name, input_mode, task_name):
    if input_mode == "monocular":
        from src.data.monocular import build_monocular_records

        return build_monocular_records(dataset_root, split_name, task_name)
    if input_mode == "binocular":
        from src.data.binocular import build_binocular_records

        return build_binocular_records(dataset_root, split_name, task_name)
    raise ValueError(f"Unsupported input mode: {input_mode}")


@dataclass
class CentralizedDatasetBundle:
    train_set: Dataset
    on_site_test_set: Dataset
    off_site_test_set: Dataset


def build_centralized_dataset_bundle(config):
    dataset_root = config["data"]["dataset_root"]
    input_mode = config["data"]["input_mode"]
    task_name = config["task"]["name"]

    train_transform = build_transforms(config, is_train=True)
    eval_transform = build_transforms(config, is_train=False)

    train_set = build_dataset(
        _build_records(dataset_root, "train", input_mode, task_name),
        input_mode,
        train_transform,
    )
    on_site_test_set = build_dataset(
        _build_records(dataset_root, "on_site", input_mode, task_name),
        input_mode,
        eval_transform,
    )
    off_site_test_set = build_dataset(
        _build_records(dataset_root, "off_site", input_mode, task_name),
        input_mode,
        eval_transform,
    )

    return CentralizedDatasetBundle(
        train_set=train_set,
        on_site_test_set=on_site_test_set,
        off_site_test_set=off_site_test_set,
    )
