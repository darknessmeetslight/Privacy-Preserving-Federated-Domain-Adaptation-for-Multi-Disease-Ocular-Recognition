from contextlib import nullcontext
from copy import deepcopy
import gc
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.odir import build_dataset_bundle
from src.models.backbone import build_model
from src.models.domain_adaptation import DomainDiscriminator, gradient_reverse
from src.utils.checkpoint import cpu_state_dict, save_checkpoint
from src.utils.common import choose_device, clone_state_dict, move_batch_to_device
from src.utils.metrics import compute_metrics
from src.utils.prediction_csv import write_prediction_csv
from src.utils.reporting import RunLogger, build_metric_lines, emit_lines
from src.utils.seed import set_seed


def _build_dataloader(dataset, batch_size, num_workers, shuffle):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )


def _make_optimizer(parameters, optimizer_cfg):
    name = optimizer_cfg["name"].lower()
    lr = float(optimizer_cfg["lr"])
    weight_decay = float(optimizer_cfg.get("weight_decay", 0.0))

    if name == "sgd":
        return torch.optim.SGD(parameters, lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)

    raise ValueError(f"Unsupported optimizer: {optimizer_cfg['name']}")


def _forward_model(model, batch):
    if model.input_mode == "monocular":
        return model(batch["image"])
    return model(batch["left_image"], batch["right_image"])


def _extract_features(model, batch):
    if model.input_mode == "monocular":
        return model.extract_features(batch["image"])
    return model.extract_features(batch["left_image"], batch["right_image"])


def _multitask_ce_loss(logits, labels):
    losses = []
    for task_idx in range(logits.shape[1]):
        losses.append(F.cross_entropy(logits[:, task_idx, :], labels[:, task_idx].long()))
    return torch.stack(losses).mean()


def _set_requires_grad(module, enabled):
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


class _NoOpGradScaler:
    def scale(self, loss):
        return loss

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        return None


def _use_mixed_precision(config, device):
    return bool(config["train"].get("mixed_precision", False)) and device.type == "cuda"


def _autocast_context(device, enabled):
    if not enabled:
        return nullcontext()

    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type)

    if device.type == "cuda":
        return torch.cuda.amp.autocast()

    return nullcontext()


def _make_grad_scaler(device, enabled):
    if not enabled:
        return _NoOpGradScaler()

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device=device.type)
        except TypeError:
            return torch.amp.GradScaler()

    if device.type == "cuda":
        return torch.cuda.amp.GradScaler()

    return _NoOpGradScaler()


def _build_eval_loaders(dataset_bundle, batch_size, num_workers, split_names):
    split_to_dataset = {
        "on_site": dataset_bundle.on_site_test_set,
        "off_site": dataset_bundle.off_site_test_set,
    }
    eval_loaders = {}
    for split_name in split_names:
        if split_name not in split_to_dataset:
            raise ValueError(f"Unsupported eval split: {split_name}")
        eval_loaders[split_name] = _build_dataloader(
            split_to_dataset[split_name],
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
        )
    return eval_loaders


def _collect_classifier_outputs(model, loader, device):
    model.eval()
    all_probs = []
    all_labels = []
    all_sample_ids = []
    all_patient_ids = []

    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            logits = _forward_model(model, batch)
            probs = model.logits_to_probs(logits)
            all_probs.append(probs.cpu())
            all_labels.append(batch["labels"].cpu())
            all_sample_ids.extend(list(batch["sample_id"]))
            all_patient_ids.extend(list(batch["patient_id"]))

    return {
        "sample_ids": all_sample_ids,
        "patient_ids": all_patient_ids,
        "y_prob": torch.cat(all_probs, dim=0).numpy(),
        "y_true": torch.cat(all_labels, dim=0).numpy(),
    }


def _validate_output_alignment(reference, candidate):
    if reference["sample_ids"] != candidate["sample_ids"]:
        raise ValueError("Prediction alignment failed: sample_ids are inconsistent across models.")
    if reference["patient_ids"] != candidate["patient_ids"]:
        raise ValueError("Prediction alignment failed: patient_ids are inconsistent across models.")
    if not np.array_equal(reference["y_true"], candidate["y_true"]):
        raise ValueError("Prediction alignment failed: y_true is inconsistent across models.")


def _average_output_blocks(output_blocks):
    if not output_blocks:
        raise ValueError("No prediction outputs were provided for averaging.")

    reference = output_blocks[0]
    for candidate in output_blocks[1:]:
        _validate_output_alignment(reference, candidate)

    mean_probabilities = np.mean([output["y_prob"] for output in output_blocks], axis=0)
    return {
        "sample_ids": list(reference["sample_ids"]),
        "patient_ids": list(reference["patient_ids"]),
        "y_prob": mean_probabilities,
        "y_true": reference["y_true"].copy(),
    }


def _eye_side_from_sample_id(sample_id):
    normalized = Path(str(sample_id)).stem.lower()
    if normalized.endswith("_left") or "_left_" in normalized:
        return "left"
    if normalized.endswith("_right") or "_right_" in normalized:
        return "right"
    return None


def _aggregate_pair_labels(left_labels, right_labels):
    if left_labels.shape[0] == 1:
        return np.asarray([int(bool(left_labels[0]) or bool(right_labels[0]))], dtype=np.int64)

    aggregated = np.zeros_like(left_labels, dtype=np.int64)
    aggregated[0] = int(bool(left_labels[0]) and bool(right_labels[0]))
    aggregated[1:] = np.logical_or(left_labels[1:].astype(bool), right_labels[1:].astype(bool)).astype(np.int64)
    return aggregated


def _aggregate_pair_probabilities(left_probabilities, right_probabilities):
    if left_probabilities.shape[0] == 1:
        abnormal = 1.0 - (1.0 - left_probabilities[0]) * (1.0 - right_probabilities[0])
        return np.asarray([abnormal], dtype=np.float64)

    aggregated = np.zeros_like(left_probabilities, dtype=np.float64)
    aggregated[0] = left_probabilities[0] * right_probabilities[0]
    aggregated[1:] = 1.0 - (1.0 - left_probabilities[1:]) * (1.0 - right_probabilities[1:])
    return aggregated


def _aggregate_monocular_outputs_to_patient(outputs):
    patient_order = []
    grouped_indices = {}
    for index, (sample_id, patient_id) in enumerate(zip(outputs["sample_ids"], outputs["patient_ids"])):
        side = _eye_side_from_sample_id(sample_id)
        if side is None:
            continue
        if patient_id not in grouped_indices:
            patient_order.append(patient_id)
            grouped_indices[patient_id] = {"left": [], "right": []}
        grouped_indices[patient_id][side].append(index)

    aggregated_sample_ids = []
    aggregated_patient_ids = []
    aggregated_labels = []
    aggregated_probabilities = []
    dropped_patient_ids = []

    for patient_id in patient_order:
        side_indices = grouped_indices[patient_id]
        if len(side_indices["left"]) != 1 or len(side_indices["right"]) != 1:
            dropped_patient_ids.append(patient_id)
            continue

        left_index = side_indices["left"][0]
        right_index = side_indices["right"][0]
        aggregated_sample_ids.append(patient_id)
        aggregated_patient_ids.append(patient_id)
        aggregated_labels.append(
            _aggregate_pair_labels(outputs["y_true"][left_index], outputs["y_true"][right_index])
        )
        aggregated_probabilities.append(
            _aggregate_pair_probabilities(outputs["y_prob"][left_index], outputs["y_prob"][right_index])
        )

    if not aggregated_sample_ids:
        raise ValueError("No matched left/right monocular pairs were available for patient-level aggregation.")

    return {
        "sample_ids": aggregated_sample_ids,
        "patient_ids": aggregated_patient_ids,
        "y_true": np.stack(aggregated_labels, axis=0),
        "y_prob": np.stack(aggregated_probabilities, axis=0),
        "aggregation": {
            "method": "monocular_patient_probability_or",
            "dropped_unpaired_patients": len(dropped_patient_ids),
        },
    }


def _expand_binary_outputs_to_normal_abnormal(outputs):
    y_true = np.asarray(outputs["y_true"])
    y_prob = np.asarray(outputs["y_prob"])
    if y_true.ndim == 1:
        y_true = y_true[:, None]
        y_prob = y_prob[:, None]
    if y_true.shape[1] != 1:
        return outputs

    abnormal_true = y_true[:, 0].astype(np.int64)
    abnormal_prob = y_prob[:, 0]
    expanded = dict(outputs)
    expanded["y_true"] = np.stack([1 - abnormal_true, abnormal_true], axis=1)
    expanded["y_prob"] = np.stack([1.0 - abnormal_prob, abnormal_prob], axis=1)
    return expanded


def _prepare_outputs_for_evaluation(config, outputs, label_names):
    eval_cfg = config.get("eval", {})
    prepared_outputs = outputs
    prepared_label_names = label_names
    use_author_metric = False

    if eval_cfg.get("aggregate_monocular_to_patient", False):
        if config["data"]["input_mode"] != "monocular":
            raise ValueError("`aggregate_monocular_to_patient` is only supported for monocular experiments.")
        prepared_outputs = _aggregate_monocular_outputs_to_patient(prepared_outputs)

    if config["task"]["name"] == "two_category" and eval_cfg.get("use_author_metric_for_binary", False):
        prepared_outputs = _expand_binary_outputs_to_normal_abnormal(prepared_outputs)
        prepared_label_names = ["normal", "abnormal"]
        use_author_metric = True

    return prepared_outputs, prepared_label_names, use_author_metric


def _release_model(model, device):
    if model is None:
        return
    model.to("cpu")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _evaluation_scope(config):
    if config["data"]["input_mode"] == "monocular" and config.get("eval", {}).get(
        "aggregate_monocular_to_patient",
        False,
    ):
        return "monocular_patient_level_aggregated"
    if config["data"]["input_mode"] == "monocular":
        return "single_eye_sample_level"
    return "binocular_patient_level"


def _build_metric_block(config, split_name, outputs, threshold, label_names, prediction_csv_path=None, extra_fields=None):
    eval_outputs, eval_label_names, use_author_metric = _prepare_outputs_for_evaluation(config, outputs, label_names)
    metric_suite = compute_metrics(
        eval_outputs["y_true"],
        eval_outputs["y_prob"],
        threshold=threshold,
        label_names=eval_label_names,
        use_author_metric=use_author_metric,
    )
    metric_block = {
        "author_eval": metric_suite["author_eval"],
        "macro_eval": metric_suite["macro_eval"],
        "per_label_eval": metric_suite["per_label_eval"],
        "evaluation_scope": _evaluation_scope(config),
    }
    if prediction_csv_path is not None:
        metric_block["prediction_csv"] = str(
            write_prediction_csv(
                prediction_csv_path,
                eval_outputs["sample_ids"],
                eval_outputs["y_prob"],
                eval_label_names,
            )
        )
    if "aggregation" in eval_outputs:
        metric_block["aggregation"] = eval_outputs["aggregation"]
    if extra_fields:
        metric_block.update(extra_fields)
    return metric_block


def _evaluate_model_over_splits(
    config,
    model,
    eval_loaders,
    device,
    threshold,
    label_names,
    prediction_csv_path_resolver=None,
):
    results = {}
    for split_name, loader in eval_loaders.items():
        csv_path = None if prediction_csv_path_resolver is None else prediction_csv_path_resolver(split_name)
        results[split_name] = _build_metric_block(
            config,
            split_name,
            _collect_classifier_outputs(model, loader, device),
            threshold,
            label_names,
            prediction_csv_path=csv_path,
        )
    return results


def _build_model_from_state(config, model_state, device):
    model = build_model(config)
    model.load_state_dict(model_state)
    model.to(device)
    return model


def _collect_outputs_for_state_over_splits(config, model_state, eval_loaders, device):
    model = _build_model_from_state(config, model_state, device)
    try:
        return {
            split_name: _collect_classifier_outputs(model, loader, device)
            for split_name, loader in eval_loaders.items()
        }
    finally:
        _release_model(model, device)


def _evaluate_state_over_splits(
    config,
    model_state,
    eval_loaders,
    device,
    threshold,
    label_names,
    prediction_csv_path_resolver=None,
):
    outputs_by_split = _collect_outputs_for_state_over_splits(config, model_state, eval_loaders, device)
    results = {}
    for split_name, outputs in outputs_by_split.items():
        csv_path = None if prediction_csv_path_resolver is None else prediction_csv_path_resolver(split_name)
        results[split_name] = _build_metric_block(
            config,
            split_name,
            outputs,
            threshold,
            label_names,
            prediction_csv_path=csv_path,
        )
    return results


def _evaluate_equal_vote_from_states_over_splits(
    config,
    model_states,
    eval_loaders,
    device,
    threshold,
    label_names,
    prediction_csv_path_resolver=None,
):
    extra_fields = {
        "vote_strategy": "equal_mean",
        "num_models": len(model_states),
    }
    split_output_blocks = {split_name: [] for split_name in eval_loaders.keys()}
    for model_state in model_states:
        outputs_by_split = _collect_outputs_for_state_over_splits(config, model_state, eval_loaders, device)
        for split_name, outputs in outputs_by_split.items():
            split_output_blocks[split_name].append(outputs)

    results = {}
    for split_name, output_blocks in split_output_blocks.items():
        csv_path = None if prediction_csv_path_resolver is None else prediction_csv_path_resolver(split_name)
        results[split_name] = _build_metric_block(
            config,
            split_name,
            _average_output_blocks(output_blocks),
            threshold,
            label_names,
            prediction_csv_path=csv_path,
            extra_fields=extra_fields,
        )
    return results


def _train_local_model(base_model, loader, device, config):
    model = deepcopy(base_model).to(device)
    optimizer = _make_optimizer(model.parameters(), config["train"]["optimizer"])
    local_epochs = int(config["train"]["local_epochs"])
    log_interval = int(config["train"].get("log_interval", 20))
    use_amp = _use_mixed_precision(config, device)
    scaler = _make_grad_scaler(device, use_amp)

    model.train()
    for epoch_idx in range(local_epochs):
        progress = tqdm(loader, desc=f"Local Epoch {epoch_idx + 1}/{local_epochs}", leave=False)
        for step_idx, batch in enumerate(progress):
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device, use_amp):
                logits = _forward_model(model, batch)
                loss = _multitask_ce_loss(logits, batch["labels"])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if step_idx % log_interval == 0:
                progress.set_postfix(loss=f"{loss.item():.4f}")

    return model


def _iter_result_blocks(results):
    for model_name, split_results in results.items():
        if model_name == "local_cnns":
            for site_name, site_split_results in split_results.items():
                yield f"local_cnn_{site_name}", site_split_results
            continue
        yield model_name, split_results


def _log_result_suite(loggers, results, prefix=None):
    for model_name, split_results in _iter_result_blocks(results):
        for split_name, metric_block in split_results.items():
            emit_lines(loggers, build_metric_lines(split_name, model_name, metric_block, prefix=prefix))


def _selection_score_from_split_metrics(split_metrics):
    official_scores = []
    for split_name in ("on_site", "off_site"):
        metric_block = split_metrics.get(split_name)
        if metric_block is None:
            continue
        author_eval = metric_block.get("author_eval", {})
        if "final_score" in author_eval:
            official_scores.append(float(author_eval["final_score"]))

    if official_scores:
        return float(np.mean(official_scores)), "mean(on_site_final_score, off_site_final_score)"

    fallback_scores = []
    for metric_block in split_metrics.values():
        fallback_scores.append(float(metric_block["macro_eval"]["macro_f1"]))
    if fallback_scores:
        return float(np.mean(fallback_scores)), "mean(macro_f1)"

    return float("-inf"), "unavailable"


def _is_better_score(candidate, best_score):
    if best_score is None:
        return True
    if np.isnan(best_score):
        return not np.isnan(candidate)
    if np.isnan(candidate):
        return False
    return candidate > best_score


def _model_csv_path(csv_output_dir, split_name, model_name):
    return Path(csv_output_dir) / split_name / f"{model_name}.csv"


def _make_private_state(global_state, trained_state, privacy_cfg):
    if not privacy_cfg.get("enabled", False):
        return {key: value.clone() for key, value in trained_state.items()}

    clip_norm = float(privacy_cfg.get("clip_norm", 1.0))
    noise_std = float(privacy_cfg.get("noise_std", 0.0))
    sensitivity = float(privacy_cfg.get("sensitivity", 1.0))

    deltas = {}
    total_sq_norm = 0.0
    for key, global_value in global_state.items():
        trained_value = trained_state[key]
        if trained_value.dtype.is_floating_point:
            delta = trained_value - global_value
            deltas[key] = delta
            total_sq_norm += float(delta.pow(2).sum().item())
        else:
            deltas[key] = None

    total_norm = total_sq_norm ** 0.5
    scale = 1.0
    if clip_norm > 0 and total_norm > clip_norm:
        scale = clip_norm / (total_norm + 1e-12)

    private_state = {}
    for key, global_value in global_state.items():
        trained_value = trained_state[key]
        if not trained_value.dtype.is_floating_point:
            private_state[key] = trained_value.clone()
            continue
        delta = deltas[key] * scale
        if noise_std > 0:
            noise = torch.randn_like(delta) * (noise_std * sensitivity)
            delta = delta + noise
        private_state[key] = global_value + delta

    return private_state


def _average_state_dicts(state_dicts, weights):
    averaged = {}
    for key in state_dicts[0].keys():
        first_value = state_dicts[0][key]
        if first_value.dtype.is_floating_point:
            averaged[key] = sum(weight * state[key] for weight, state in zip(weights, state_dicts))
        else:
            averaged[key] = first_value.clone()
    return averaged


def _train_domain_confusion_site(global_model, local_state, loader, site_idx, device, config):
    domain_cfg = config["domain_adaptation"]["domain_confusion"]
    site_global_model = deepcopy(global_model).to(device)
    site_local_model = build_model(config).to(device)
    site_local_model.load_state_dict(local_state)
    discriminator = DomainDiscriminator(
        input_dim=site_global_model.feature_dim,
        hidden_dim=int(domain_cfg.get("hidden_dim", 512)),
    ).to(device)

    global_optimizer = _make_optimizer(site_global_model.parameters(), domain_cfg["optimizer"])
    local_optimizer = _make_optimizer(site_local_model.parameters(), domain_cfg["optimizer"])
    discriminator_optimizer = _make_optimizer(discriminator.parameters(), domain_cfg["optimizer"])
    lambda_cls = float(domain_cfg.get("lambda_cls", 1.0))
    lambda_dis = float(domain_cfg.get("lambda_dis", 0.1))
    grl_lambda = float(domain_cfg.get("grl_lambda", 1.0))
    epochs = int(domain_cfg.get("epochs", 1))
    use_amp = _use_mixed_precision(config, device)
    discriminator_scaler = _make_grad_scaler(device, use_amp)
    model_scaler = _make_grad_scaler(device, use_amp)

    for epoch_idx in range(epochs):
        progress = tqdm(loader, desc=f"Domain Confusion {epoch_idx + 1}/{epochs} site={site_idx + 1}", leave=False)
        for batch in progress:
            batch = move_batch_to_device(batch, device)

            site_global_model.train()
            site_local_model.train()
            discriminator.train()

            with torch.no_grad():
                with _autocast_context(device, use_amp):
                    detached_global_features = _extract_features(site_global_model, batch)
                    detached_local_features = _extract_features(site_local_model, batch)

            domain_labels = torch.cat(
                [
                    torch.zeros(detached_global_features.size(0), dtype=torch.long, device=device),
                    torch.ones(detached_local_features.size(0), dtype=torch.long, device=device),
                ],
                dim=0,
            )

            discriminator_optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device, use_amp):
                discriminator_inputs = torch.cat([detached_global_features, detached_local_features], dim=0)
                discriminator_loss = F.cross_entropy(discriminator(discriminator_inputs), domain_labels)
            discriminator_scaler.scale(discriminator_loss).backward()
            discriminator_scaler.step(discriminator_optimizer)
            discriminator_scaler.update()

            global_optimizer.zero_grad(set_to_none=True)
            local_optimizer.zero_grad(set_to_none=True)
            _set_requires_grad(discriminator, False)

            with _autocast_context(device, use_amp):
                global_features = _extract_features(site_global_model, batch)
                local_features = _extract_features(site_local_model, batch)
                local_logits = site_local_model.classify_features(local_features)
                classification_loss = _multitask_ce_loss(local_logits, batch["labels"])

                adversarial_inputs = torch.cat(
                    [gradient_reverse(global_features, grl_lambda), gradient_reverse(local_features, grl_lambda)],
                    dim=0,
                )
                adversarial_loss = F.cross_entropy(discriminator(adversarial_inputs), domain_labels)
                total_loss = lambda_cls * classification_loss + lambda_dis * adversarial_loss
            model_scaler.scale(total_loss).backward()
            model_scaler.step(global_optimizer)
            model_scaler.step(local_optimizer)
            model_scaler.update()

            _set_requires_grad(discriminator, True)
            progress.set_postfix(
                cls=f"{classification_loss.item():.4f}",
                adv=f"{adversarial_loss.item():.4f}",
                dis=f"{discriminator_loss.item():.4f}",
            )

    site_global_state = cpu_state_dict(site_global_model)
    site_local_state = cpu_state_dict(site_local_model)
    _release_model(site_global_model, device)
    _release_model(site_local_model, device)
    _release_model(discriminator, device)
    return site_global_state, site_local_state


def _train_domain_confusion(global_model, local_model_states, site_loaders, device, config, logger=None):
    domain_cfg = config["domain_adaptation"]["domain_confusion"]
    if not domain_cfg.get("enabled", False):
        return cpu_state_dict(global_model), [{key: value.clone() for key, value in state.items()} for state in local_model_states]

    adapted_global_states = []
    adapted_local_states = []

    for site_idx, (local_state, loader) in enumerate(zip(local_model_states, site_loaders)):
        if logger is not None:
            logger.info(f"[Domain Confusion] site {site_idx + 1}/{len(site_loaders)}")
        site_global_state, site_local_state = _train_domain_confusion_site(
            global_model=global_model,
            local_state=local_state,
            loader=loader,
            site_idx=site_idx,
            device=device,
            config=config,
        )
        adapted_global_states.append(site_global_state)
        adapted_local_states.append(site_local_state)

    weights = [1.0 / len(adapted_global_states)] * len(adapted_global_states)
    domain_adaptive_state = _average_state_dicts(adapted_global_states, weights)
    return domain_adaptive_state, adapted_local_states


def run_training(config):
    set_seed(int(config["train"]["seed"]))
    device = choose_device(config["train"].get("device", "auto"))
    output_dir = Path(config["experiment"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    legacy_metrics_path = output_dir / "metrics_last.json"
    if legacy_metrics_path.exists():
        legacy_metrics_path.unlink()
    train_logger = RunLogger(output_dir / "train.log", echo=True, mode="w")

    try:
        dataset_bundle = build_dataset_bundle(config)
        batch_size = int(config["train"]["batch_size"])
        eval_batch_size = int(config["eval"].get("batch_size", batch_size))
        num_workers = int(config["train"]["num_workers"])
        eval_splits = config["eval"].get("splits", ["on_site", "off_site"])
        label_names = config["task"]["label_names"] if config["task"]["name"] == "eight_category" else ["abnormal"]
        threshold = float(config["eval"].get("threshold", 0.5))

        site_loaders = [
            _build_dataloader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
            for dataset in dataset_bundle.site_train_sets
        ]
        eval_loaders = _build_eval_loaders(dataset_bundle, eval_batch_size, num_workers, eval_splits)

        global_model = build_model(config).to(device)
        history = []
        best_score = None
        best_score_rule = None
        best_round = None
        best_federated_global_state = None
        best_local_model_states = None

        for round_idx in range(int(config["train"]["federated_rounds"])):
            round_number = round_idx + 1
            train_logger.info(f"[Round {round_number}] start")
            global_state = cpu_state_dict(global_model)
            aggregated_local_states = []
            local_model_states = []

            for site_idx, loader in enumerate(site_loaders):
                train_logger.info(f"[Round {round_number}] train local site {site_idx + 1}/{len(site_loaders)}")
                local_model = _train_local_model(global_model, loader, device, config)
                trained_state = cpu_state_dict(local_model)
                _release_model(local_model, device)
                local_model_states.append(trained_state)
                private_state = _make_private_state(global_state, trained_state, config["privacy"])
                aggregated_local_states.append(private_state)

            weights = [1.0 / len(aggregated_local_states)] * len(aggregated_local_states)
            averaged_state = _average_state_dicts(aggregated_local_states, weights)
            global_model.load_state_dict(averaged_state)

            round_metrics = _evaluate_model_over_splits(
                config,
                global_model,
                eval_loaders,
                device,
                threshold,
                label_names,
            )
            round_results = {"federated_global_cnn": round_metrics}
            _log_result_suite([train_logger], round_results, prefix=f"[Round {round_number}]")

            selection_score, selection_rule = _selection_score_from_split_metrics(round_metrics)
            train_logger.info(
                f"[Round {round_number}] Federated Global 选优分数: "
                f"Score={selection_score:.4f} Rule={selection_rule}"
            )

            history.append(
                {
                    "round": round_number,
                    "selection_score": selection_score,
                    "selection_rule": selection_rule,
                }
            )

            if _is_better_score(selection_score, best_score):
                best_score = selection_score
                best_score_rule = selection_rule
                best_round = round_number
                best_federated_global_state = clone_state_dict(cpu_state_dict(global_model))
                best_local_model_states = [clone_state_dict(state) for state in local_model_states]
                train_logger.info(
                    f"[Round {round_number}] 更新当前最佳 Federated Global 模型: "
                    f"Score={selection_score:.4f}"
                )

        if best_federated_global_state is None or best_local_model_states is None:
            raise RuntimeError("No federated round completed successfully; best federated global model was not selected.")

        best_global_model = build_model(config).to(device)
        best_global_model.load_state_dict(best_federated_global_state)
        _release_model(global_model, device)
        train_logger.info(
            f"[Domain Confusion] 使用 Round {best_round} 的最佳 Federated Global 模型作为起点 "
            f"(Score={best_score:.4f}, Rule={best_score_rule})"
        )

        domain_adaptive_state, adapted_local_states = _train_domain_confusion(
            best_global_model,
            best_local_model_states,
            site_loaders,
            device,
            config,
            logger=train_logger,
        )
        _release_model(best_global_model, device)

        final_metrics = {
            "federated_global_cnn": _evaluate_state_over_splits(
                config,
                best_federated_global_state,
                eval_loaders,
                device,
                threshold,
                label_names,
            ),
            "domain_adaptive_cnn": _evaluate_state_over_splits(
                config,
                domain_adaptive_state,
                eval_loaders,
                device,
                threshold,
                label_names,
            ),
            "local_cnns": {
                f"site_{site_idx + 1}": _evaluate_state_over_splits(
                    config,
                    local_state,
                    eval_loaders,
                    device,
                    threshold,
                    label_names,
                )
                for site_idx, local_state in enumerate(adapted_local_states)
            },
        }

        vote_cfg = config["domain_adaptation"].get("multi_expert", {})
        if vote_cfg.get("enabled", False):
            strategy = vote_cfg.get("strategy", "mean")
            if strategy != "mean":
                raise ValueError(f"Unsupported multi_expert vote strategy: {strategy}")
            final_metrics["final_output_vote"] = _evaluate_equal_vote_from_states_over_splits(
                config,
                [domain_adaptive_state] + adapted_local_states,
                eval_loaders,
                device,
                threshold,
                label_names,
            )

        _log_result_suite([train_logger], final_metrics, prefix="[Final]")

        checkpoint_payload = {
            "config": config,
            "history": history,
            "best_federated_round": best_round,
            "best_federated_score": best_score,
            "best_federated_rule": best_score_rule,
            "global_model_state": best_federated_global_state,
            "domain_adaptive_state": domain_adaptive_state,
            "domain_model_state": domain_adaptive_state,
            "local_model_states": adapted_local_states,
            "expert_states": adapted_local_states,
        }
        save_checkpoint(output_dir / "checkpoint_last.pt", checkpoint_payload)
        train_logger.info(f"[Final] 已保存模型: {output_dir / 'checkpoint_last.pt'}")
        return final_metrics
    finally:
        train_logger.close()


def run_evaluation(config, checkpoint, csv_output_dir=None):
    device = choose_device(config["train"].get("device", "auto"))
    threshold = float(config["eval"].get("threshold", 0.5))
    label_names = config["task"]["label_names"] if config["task"]["name"] == "eight_category" else ["abnormal"]
    batch_size = int(config["eval"].get("batch_size", config["train"]["batch_size"]))
    num_workers = int(config["train"]["num_workers"])
    eval_splits = config["eval"].get("splits", ["on_site", "off_site"])
    csv_output_dir = (
        Path(csv_output_dir)
        if csv_output_dir is not None
        else Path(config["experiment"]["output_dir"]) / "prediction_csvs"
    )

    dataset_bundle = build_dataset_bundle(config)
    eval_loaders = _build_eval_loaders(dataset_bundle, batch_size, num_workers, eval_splits)

    domain_adaptive_state = checkpoint.get("domain_adaptive_state", checkpoint.get("domain_model_state"))
    if domain_adaptive_state is None:
        raise KeyError("Checkpoint is missing `domain_adaptive_state`.")

    local_model_states = checkpoint.get("local_model_states", checkpoint.get("expert_states", []))

    results = {
        "federated_global_cnn": _evaluate_state_over_splits(
            config,
            checkpoint["global_model_state"],
            eval_loaders,
            device,
            threshold,
            label_names,
            prediction_csv_path_resolver=lambda split_name: _model_csv_path(
                csv_output_dir,
                split_name,
                "federated_global_cnn",
            ),
        ),
        "domain_adaptive_cnn": _evaluate_state_over_splits(
            config,
            domain_adaptive_state,
            eval_loaders,
            device,
            threshold,
            label_names,
            prediction_csv_path_resolver=lambda split_name: _model_csv_path(
                csv_output_dir,
                split_name,
                "domain_adaptive_cnn",
            ),
        ),
        "local_cnns": {
            f"site_{site_idx + 1}": _evaluate_state_over_splits(
                config,
                local_state,
                eval_loaders,
                device,
                threshold,
                label_names,
                prediction_csv_path_resolver=lambda split_name, site_idx=site_idx: _model_csv_path(
                    csv_output_dir,
                    split_name,
                    f"local_cnn_site_{site_idx + 1}",
                ),
            )
            for site_idx, local_state in enumerate(local_model_states)
        },
    }

    vote_cfg = config["domain_adaptation"].get("multi_expert", {})
    if vote_cfg.get("enabled", False):
        strategy = vote_cfg.get("strategy", "mean")
        if strategy != "mean":
            raise ValueError(f"Unsupported multi_expert vote strategy: {strategy}")
        results["final_output_vote"] = _evaluate_equal_vote_from_states_over_splits(
            config,
            [domain_adaptive_state] + local_model_states,
            eval_loaders,
            device,
            threshold,
            label_names,
            prediction_csv_path_resolver=lambda split_name: _model_csv_path(
                csv_output_dir,
                split_name,
                "final_output_vote",
            ),
        )

    console_logger = RunLogger(log_path=None, echo=True)
    split_loggers = {
        split_name: RunLogger(Path(csv_output_dir) / split_name / "metrics.log", echo=False, mode="w")
        for split_name in eval_loaders.keys()
    }
    try:
        for model_name, split_results in _iter_result_blocks(results):
            for split_name, metric_block in split_results.items():
                lines = build_metric_lines(split_name, model_name, metric_block, prefix="[Test]")
                emit_lines([console_logger, split_loggers[split_name]], lines)
    finally:
        console_logger.close()
        for logger in split_loggers.values():
            logger.close()

    return results
