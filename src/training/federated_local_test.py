from contextlib import nullcontext
from copy import deepcopy
import gc
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.odir_local_test import build_local_test_dataset_bundle
from src.models.backbone import build_model
from src.models.domain_adaptation import DomainDiscriminator, gradient_reverse
from src.utils.checkpoint import cpu_state_dict, save_checkpoint
from src.utils.common import choose_device, clone_state_dict, move_batch_to_device
from src.utils.metrics import compute_metrics
from src.utils.prediction_csv import write_prediction_csv
from src.utils.reporting import RunLogger, format_metric_value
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
    return model(batch["image"])


def _extract_features(model, batch):
    return model.extract_features(batch["image"])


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


def _prepare_outputs_for_metric_view(config, outputs, label_names, aggregate_to_patient):
    prepared_outputs = outputs
    prepared_label_names = list(label_names)
    use_author_metric = False

    if aggregate_to_patient:
        prepared_outputs = _aggregate_monocular_outputs_to_patient(prepared_outputs)

    if config["task"]["name"] == "two_category" and config["eval"].get("use_author_metric_for_binary", False):
        prepared_outputs = _expand_binary_outputs_to_normal_abnormal(prepared_outputs)
        prepared_label_names = ["normal", "abnormal"]
        use_author_metric = True

    return prepared_outputs, prepared_label_names, use_author_metric


def _build_metric_block(
    config,
    outputs,
    threshold,
    label_names,
    aggregate_to_patient,
    prediction_csv_path=None,
    extra_fields=None,
):
    prepared_outputs, prepared_label_names, use_author_metric = _prepare_outputs_for_metric_view(
        config,
        outputs,
        label_names,
        aggregate_to_patient=aggregate_to_patient,
    )
    metric_suite = compute_metrics(
        prepared_outputs["y_true"],
        prepared_outputs["y_prob"],
        threshold=threshold,
        label_names=prepared_label_names,
        use_author_metric=use_author_metric,
    )
    metric_block = {
        "author_eval": metric_suite["author_eval"],
        "macro_eval": metric_suite["macro_eval"],
        "per_label_eval": metric_suite["per_label_eval"],
        "evaluation_scope": "monocular_patient_level_aggregated" if aggregate_to_patient else "single_eye_sample_level",
    }
    if prediction_csv_path is not None:
        metric_block["prediction_csv"] = str(
            write_prediction_csv(
                prediction_csv_path,
                prepared_outputs["sample_ids"],
                prepared_outputs["y_prob"],
                prepared_label_names,
            )
        )
    if "aggregation" in prepared_outputs:
        metric_block["aggregation"] = prepared_outputs["aggregation"]
    if extra_fields:
        metric_block.update(extra_fields)
    return metric_block


def _build_metric_views(config, outputs, threshold, label_names, prediction_csv_paths=None, extra_fields=None):
    prediction_csv_paths = prediction_csv_paths or {}
    return {
        "single_eye": _build_metric_block(
            config,
            outputs,
            threshold,
            label_names,
            aggregate_to_patient=False,
            prediction_csv_path=prediction_csv_paths.get("single_eye"),
            extra_fields=extra_fields,
        ),
        "patient": _build_metric_block(
            config,
            outputs,
            threshold,
            label_names,
            aggregate_to_patient=True,
            prediction_csv_path=prediction_csv_paths.get("patient"),
            extra_fields=extra_fields,
        ),
    }


def _release_model(model, device):
    if model is None:
        return
    model.to("cpu")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _build_model_from_state(config, model_state, device):
    model = build_model(config)
    model.load_state_dict(model_state)
    model.to(device)
    return model


def _evaluate_state_on_loader(
    config,
    model_state,
    loader,
    device,
    threshold,
    label_names,
    prediction_csv_paths=None,
):
    model = _build_model_from_state(config, model_state, device)
    try:
        outputs = _collect_classifier_outputs(model, loader, device)
    finally:
        _release_model(model, device)
    return _build_metric_views(
        config,
        outputs,
        threshold,
        label_names,
        prediction_csv_paths=prediction_csv_paths,
    )


def _evaluate_equal_vote_from_states_on_loader(
    config,
    model_states,
    loader,
    device,
    threshold,
    label_names,
    prediction_csv_paths=None,
):
    output_blocks = []
    for model_state in model_states:
        model = _build_model_from_state(config, model_state, device)
        try:
            output_blocks.append(_collect_classifier_outputs(model, loader, device))
        finally:
            _release_model(model, device)

    return _build_metric_views(
        config,
        _average_output_blocks(output_blocks),
        threshold,
        label_names,
        prediction_csv_paths=prediction_csv_paths,
        extra_fields={
            "vote_strategy": "equal_mean",
            "num_models": len(model_states),
        },
    )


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


def _format_split_name(split_name):
    if split_name == "all_sites_pooled_test":
        return "All-Sites Pooled Test"
    if split_name.startswith("site_") and split_name.endswith("_test"):
        site_idx = split_name.split("_")[1]
        return f"Site {site_idx} Test"
    return split_name


def _format_model_name(model_name):
    if model_name.startswith("local_cnn_site_"):
        return f"Local CNN Site {model_name.rsplit('_', 1)[-1]}"
    if model_name == "domain_adaptive_cnn":
        return "Global / Domain Adaptive CNN"
    if model_name.startswith("local_global_vote_site_"):
        return f"Local + Global Vote Site {model_name.rsplit('_', 1)[-1]}"
    if model_name == "all_expert_vote":
        return "Domain Adaptive CNN + 5 Local CNN"
    if model_name == "federated_global_cnn":
        return "Federated Global CNN"
    return model_name


def _format_view_name(view_name):
    return {"single_eye": "Single-eye", "patient": "Patient"}.get(view_name, view_name)


def _build_metric_lines(split_name, model_name, view_name, metric_block, prefix=None):
    header_parts = []
    if prefix:
        header_parts.append(prefix)
    header_parts.append(f"[{_format_split_name(split_name)}]")
    header_parts.append(f"[{_format_model_name(model_name)}]")
    header_parts.append(f"[{_format_view_name(view_name)}]")
    header = "".join(header_parts)

    lines = [f"{header} {'-' * 36}"]
    author_eval = metric_block.get("author_eval", {})
    if "final_score" in author_eval:
        lines.append(
            f"{header} 论文作者评估指标："
            f"Kappa={format_metric_value(author_eval.get('kappa'))} "
            f"Official-F1={format_metric_value(author_eval.get('official_f1'))} "
            f"AUC={format_metric_value(author_eval.get('auc'))} "
            f"Final Score={format_metric_value(author_eval.get('final_score'))}"
        )
    else:
        lines.append(
            f"{header} 论文作者评估指标："
            f"F1={format_metric_value(author_eval.get('f1'))} "
            f"AUC={format_metric_value(author_eval.get('auc'))}"
        )

    macro_eval = metric_block.get("macro_eval", {})
    lines.append(
        f"{header} 类别平均："
        f"Macro-AUC={format_metric_value(macro_eval.get('macro_auc'))} "
        f"Macro-F1={format_metric_value(macro_eval.get('macro_f1'))}"
    )

    for label_metric in metric_block.get("per_label_eval", {}).get("metrics", []):
        lines.append(
            f"{header} 类别-{label_metric.get('label')}: "
            f"AUC={format_metric_value(label_metric.get('auc'))} "
            f"F1={format_metric_value(label_metric.get('f1'))}"
        )

    if "vote_strategy" in metric_block:
        lines.append(
            f"{header} 投票信息: Strategy={metric_block.get('vote_strategy')} "
            f"NumModels={metric_block.get('num_models')}"
        )

    if "aggregation" in metric_block:
        aggregation = metric_block["aggregation"]
        lines.append(
            f"{header} 聚合信息: Method={aggregation.get('method')} "
            f"DroppedUnpairedPatients={aggregation.get('dropped_unpaired_patients', 0)}"
        )

    if "prediction_csv" in metric_block:
        lines.append(f"{header} Prediction CSV: {metric_block['prediction_csv']}")

    return lines


def _log_metric_views(loggers, split_name, model_name, metric_views, prefix=None):
    for view_name, metric_block in metric_views.items():
        for line in _build_metric_lines(split_name, model_name, view_name, metric_block, prefix=prefix):
            for logger in loggers:
                logger.info(line)


def _model_csv_paths(csv_output_dir, split_name, model_name):
    csv_output_dir = Path(csv_output_dir)
    return {
        "single_eye": csv_output_dir / split_name / "single_eye" / f"{model_name}.csv",
        "patient": csv_output_dir / split_name / "patient" / f"{model_name}.csv",
    }


def _evaluate_local_test_results(
    config,
    federated_global_state,
    domain_adaptive_state,
    adapted_local_states,
    site_test_loaders,
    pooled_test_loader,
    device,
    threshold,
    label_names,
    csv_output_dir=None,
):
    results = {
        "site_results": {},
        "pooled_results": {},
    }

    for site_idx, (site_loader, local_state) in enumerate(zip(site_test_loaders, adapted_local_states)):
        split_name = f"site_{site_idx + 1}_test"
        results["site_results"][split_name] = {
            f"local_cnn_site_{site_idx + 1}": _evaluate_state_on_loader(
                config,
                local_state,
                site_loader,
                device,
                threshold,
                label_names,
                prediction_csv_paths=None
                if csv_output_dir is None
                else _model_csv_paths(csv_output_dir, split_name, f"local_cnn_site_{site_idx + 1}"),
            ),
            "domain_adaptive_cnn": _evaluate_state_on_loader(
                config,
                domain_adaptive_state,
                site_loader,
                device,
                threshold,
                label_names,
                prediction_csv_paths=None
                if csv_output_dir is None
                else _model_csv_paths(csv_output_dir, split_name, "domain_adaptive_cnn"),
            ),
            f"local_global_vote_site_{site_idx + 1}": _evaluate_equal_vote_from_states_on_loader(
                config,
                [local_state, domain_adaptive_state],
                site_loader,
                device,
                threshold,
                label_names,
                prediction_csv_paths=None
                if csv_output_dir is None
                else _model_csv_paths(csv_output_dir, split_name, f"local_global_vote_site_{site_idx + 1}"),
            ),
        }

    pooled_split_name = "all_sites_pooled_test"
    results["pooled_results"]["federated_global_cnn"] = _evaluate_state_on_loader(
        config,
        federated_global_state,
        pooled_test_loader,
        device,
        threshold,
        label_names,
        prediction_csv_paths=None
        if csv_output_dir is None
        else _model_csv_paths(csv_output_dir, pooled_split_name, "federated_global_cnn"),
    )
    results["pooled_results"]["all_expert_vote"] = _evaluate_equal_vote_from_states_on_loader(
        config,
        [domain_adaptive_state] + adapted_local_states,
        pooled_test_loader,
        device,
        threshold,
        label_names,
        prediction_csv_paths=None
        if csv_output_dir is None
        else _model_csv_paths(csv_output_dir, pooled_split_name, "all_expert_vote"),
    )
    return results


def _log_local_test_results(loggers, results, prefix=None):
    for split_name, model_results in results["site_results"].items():
        for model_name, metric_views in model_results.items():
            _log_metric_views(loggers, split_name, model_name, metric_views, prefix=prefix)

    pooled_split_name = "all_sites_pooled_test"
    for model_name, metric_views in results["pooled_results"].items():
        _log_metric_views(loggers, pooled_split_name, model_name, metric_views, prefix=prefix)


def run_local_test_training(config):
    if config["data"]["input_mode"] != "monocular":
        raise ValueError("`run_local_test_training` currently only supports monocular experiments.")

    set_seed(int(config["train"]["seed"]))
    device = choose_device(config["train"].get("device", "auto"))
    output_dir = Path(config["experiment"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    train_logger = RunLogger(output_dir / "train.log", echo=True, mode="w")

    try:
        dataset_bundle = build_local_test_dataset_bundle(config)
        batch_size = int(config["train"]["batch_size"])
        eval_batch_size = int(config["eval"].get("batch_size", batch_size))
        num_workers = int(config["train"]["num_workers"])
        label_names = config["task"]["label_names"] if config["task"]["name"] == "eight_category" else ["abnormal"]
        threshold = float(config["eval"].get("threshold", 0.5))

        for site_idx, (train_set, test_set) in enumerate(
            zip(dataset_bundle.site_train_sets, dataset_bundle.site_test_sets),
            start=1,
        ):
            train_logger.info(
                f"[Data] site {site_idx}: "
                f"train_patients={len(dataset_bundle.site_train_patient_ids[site_idx - 1])} "
                f"test_patients={len(dataset_bundle.site_test_patient_ids[site_idx - 1])} "
                f"train_samples={len(train_set)} "
                f"test_samples={len(test_set)}"
            )
        train_logger.info(f"[Data] pooled_test_samples={len(dataset_bundle.pooled_test_set)}")

        site_train_loaders = [
            _build_dataloader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
            for dataset in dataset_bundle.site_train_sets
        ]
        site_test_loaders = [
            _build_dataloader(dataset, batch_size=eval_batch_size, num_workers=num_workers, shuffle=False)
            for dataset in dataset_bundle.site_test_sets
        ]
        pooled_test_loader = _build_dataloader(
            dataset_bundle.pooled_test_set,
            batch_size=eval_batch_size,
            num_workers=num_workers,
            shuffle=False,
        )

        global_model = build_model(config).to(device)
        last_local_model_states = None

        for round_idx in range(int(config["train"]["federated_rounds"])):
            round_number = round_idx + 1
            train_logger.info(f"[Round {round_number}] start")
            global_state = cpu_state_dict(global_model)
            aggregated_local_states = []
            local_model_states = []

            for site_idx, loader in enumerate(site_train_loaders):
                train_logger.info(f"[Round {round_number}] train local site {site_idx + 1}/{len(site_train_loaders)}")
                local_model = _train_local_model(global_model, loader, device, config)
                trained_state = cpu_state_dict(local_model)
                _release_model(local_model, device)
                local_model_states.append(trained_state)
                private_state = _make_private_state(global_state, trained_state, config["privacy"])
                aggregated_local_states.append(private_state)

            weights = [1.0 / len(aggregated_local_states)] * len(aggregated_local_states)
            averaged_state = _average_state_dicts(aggregated_local_states, weights)
            global_model.load_state_dict(averaged_state)
            last_local_model_states = [clone_state_dict(state) for state in local_model_states]
            train_logger.info(f"[Round {round_number}] complete")

        if last_local_model_states is None:
            raise RuntimeError("No federated round completed successfully.")

        federated_global_state = clone_state_dict(cpu_state_dict(global_model))
        final_global_model = build_model(config).to(device)
        final_global_model.load_state_dict(federated_global_state)
        _release_model(global_model, device)

        train_logger.info("[Domain Confusion] start from final federated global model")
        domain_adaptive_state, adapted_local_states = _train_domain_confusion(
            final_global_model,
            last_local_model_states,
            site_train_loaders,
            device,
            config,
            logger=train_logger,
        )
        _release_model(final_global_model, device)

        final_results = _evaluate_local_test_results(
            config,
            federated_global_state,
            domain_adaptive_state,
            adapted_local_states,
            site_test_loaders,
            pooled_test_loader,
            device,
            threshold,
            label_names,
        )
        _log_local_test_results([train_logger], final_results, prefix="[Final]")

        checkpoint_payload = {
            "config": config,
            "global_model_state": federated_global_state,
            "domain_adaptive_state": domain_adaptive_state,
            "domain_model_state": domain_adaptive_state,
            "local_model_states": adapted_local_states,
            "expert_states": adapted_local_states,
            "site_train_patient_ids": dataset_bundle.site_train_patient_ids,
            "site_test_patient_ids": dataset_bundle.site_test_patient_ids,
        }
        save_checkpoint(output_dir / "checkpoint_last.pt", checkpoint_payload)
        train_logger.info(f"[Final] 已保存模型: {output_dir / 'checkpoint_last.pt'}")
        return final_results
    finally:
        train_logger.close()


def run_local_test_evaluation(config, checkpoint, csv_output_dir=None):
    if config["data"]["input_mode"] != "monocular":
        raise ValueError("`run_local_test_evaluation` currently only supports monocular experiments.")

    device = choose_device(config["train"].get("device", "auto"))
    threshold = float(config["eval"].get("threshold", 0.5))
    label_names = config["task"]["label_names"] if config["task"]["name"] == "eight_category" else ["abnormal"]
    batch_size = int(config["eval"].get("batch_size", config["train"]["batch_size"]))
    num_workers = int(config["train"]["num_workers"])
    csv_output_dir = (
        Path(csv_output_dir)
        if csv_output_dir is not None
        else Path(config["experiment"]["output_dir"]) / "prediction_csvs_local_test"
    )

    dataset_bundle = build_local_test_dataset_bundle(config)
    site_test_loaders = [
        _build_dataloader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
        for dataset in dataset_bundle.site_test_sets
    ]
    pooled_test_loader = _build_dataloader(
        dataset_bundle.pooled_test_set,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
    )

    domain_adaptive_state = checkpoint.get("domain_adaptive_state", checkpoint.get("domain_model_state"))
    if domain_adaptive_state is None:
        raise KeyError("Checkpoint is missing `domain_adaptive_state`.")

    local_model_states = checkpoint.get("local_model_states", checkpoint.get("expert_states", []))
    results = _evaluate_local_test_results(
        config,
        checkpoint["global_model_state"],
        domain_adaptive_state,
        local_model_states,
        site_test_loaders,
        pooled_test_loader,
        device,
        threshold,
        label_names,
        csv_output_dir=csv_output_dir,
    )

    console_logger = RunLogger(log_path=None, echo=True)
    file_logger = RunLogger(Path(csv_output_dir) / "metrics.log", echo=False, mode="w")
    try:
        _log_local_test_results([console_logger, file_logger], results, prefix="[Test]")
    finally:
        console_logger.close()
        file_logger.close()

    return results
