from src.data.common import DatasetBundle, build_dataset, split_patients_into_sites
from src.data.transforms import build_transforms


def _build_records(dataset_root, split_name, input_mode, task_name):
    if input_mode == "monocular":
        from src.data.monocular import build_monocular_records

        return build_monocular_records(dataset_root, split_name, task_name)
    if input_mode == "binocular":
        from src.data.binocular import build_binocular_records

        return build_binocular_records(dataset_root, split_name, task_name)
    raise ValueError(f"Unsupported input mode: {input_mode}")


def build_dataset_bundle(config):
    dataset_root = config["data"]["dataset_root"]
    input_mode = config["data"]["input_mode"]
    task_name = config["task"]["name"]
    site_cfg = config["data"]["site_split"]

    train_transform = build_transforms(config, is_train=True)
    eval_transform = build_transforms(config, is_train=False)

    train_records = _build_records(dataset_root, "train", input_mode, task_name)
    site_records, site_patient_ids = split_patients_into_sites(
        train_records,
        num_sites=int(site_cfg["num_sites"]),
        seed=int(site_cfg["seed"]),
        shuffle=bool(site_cfg.get("shuffle", True)),
    )

    site_train_sets = [build_dataset(records, input_mode, train_transform) for records in site_records]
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

    return DatasetBundle(
        site_train_sets=site_train_sets,
        on_site_test_set=on_site_test_set,
        off_site_test_set=off_site_test_set,
        site_patient_ids=site_patient_ids,
    )
