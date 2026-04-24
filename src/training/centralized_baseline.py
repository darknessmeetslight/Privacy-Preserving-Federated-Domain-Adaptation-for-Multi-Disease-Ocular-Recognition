from contextlib import nullcontext
import gc
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.odir_centralized import build_centralized_dataset_bundle
from src.models.backbone import build_model
from src.utils.checkpoint import cpu_state_dict, save_checkpoint
from src.utils.common import choose_device, clone_state_dict, move_batch_to_device
from src.utils.metrics import compute_metrics
from src.utils.prediction_csv import write_prediction_csv
from src.utils.reporting import RunLogger, emit_lines, format_metric_value
from src.utils.seed import set_seed


def _build_dataloader(dataset, batch_size, num_workers, shuffle):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )


def _build_eval_loaders(dataset_bundle, batch_size, num_workers, eval_splits):
    available = {
        "on_site": dataset_bundle.on_site_test_set,
        "off_site": dataset_bundle.off_site_test_set,
    }
    loaders = {}
    for split_name in eval_splits:
        if split_name not in available:
            raise ValueError(f"Unsupported eval split: {split_name}")
        loaders[split_name] = _build_dataloader(
            available[split_name],
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
        )
    return loaders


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


def _forward_model(model, batch, input_mode):
    if input_mode == "monocular":
        return model(batch["image"])
    if input_mode == "binocular":
        return model(batch["left_image"], batch["right_image"])
    raise ValueError(f"Unsupported input mode: {input_mode}")


def _multitask_ce_loss(logits, labels):
    losses = []
    for task_idx in range(logits.shape[1]):
        losses.append(F.cross_entropy(logits[:, task_idx, :], labels[:, task_idx].long()))
    return torch.stack(losses).mean()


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


def _collect_classifier_outputs(model, loader, device, input_mode):
    model.eval()
    all_probs = []
    all_labels = []
    all_sample_ids = []
    all_patient_ids = []

    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            logits = _forward_model(model, batch, input_mode)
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


def _prepare_outputs_for_metric_view(config, outputs, label_names, view_name):
    prepared_outputs = outputs
    prepared_label_names = list(label_names)
    use_author_metric = False

    if view_name == "patient" and config["data"]["input_mode"] == "monocular":
        prepared_outputs = _aggregate_monocular_outputs_to_patient(prepared_outputs)

    if config["task"]["name"] == "two_category" and config["eval"].get("use_author_metric_for_binary", False):
        prepared_outputs = _expand_binary_outputs_to_normal_abnormal(prepared_outputs)
        prepared_label_names = ["normal", "abnormal"]
        use_author_metric = True

    return prepared_outputs, prepared_label_names, use_author_metric


def _metric_scope(input_mode, view_name):
    if input_mode == "binocular":
        return "binocular_patient_level"
    if view_name == "patient":
        return "monocular_patient_level_aggregated"
    return "single_eye_sample_level"


def _build_metric_block(
    config,
    outputs,
    threshold,
    label_names,
    view_name,
    prediction_csv_path=None,
):
    prepared_outputs, prepared_label_names, use_author_metric = _prepare_outputs_for_metric_view(
        config,
        outputs,
        label_names,
        view_name=view_name,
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
        "evaluation_scope": _metric_scope(config["data"]["input_mode"], view_name),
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
    return metric_block


def _metric_views_for_input_mode(input_mode):
    if input_mode == "monocular":
        return ["single_eye", "patient"]
    return ["patient"]


def _build_metric_views(config, outputs, threshold, label_names, prediction_csv_paths=None):
    prediction_csv_paths = prediction_csv_paths or {}
    views = {}
    for view_name in _metric_views_for_input_mode(config["data"]["input_mode"]):
        views[view_name] = _build_metric_block(
            config,
            outputs,
            threshold,
            label_names,
            view_name=view_name,
            prediction_csv_path=prediction_csv_paths.get(view_name),
        )
    return views


def _format_split_name(split_name):
    return {"on_site": "On-site", "off_site": "Off-site"}.get(split_name, split_name)


def _format_model_name(model_name):
    return {"centralized_cnn": "Centralized CNN"}.get(model_name, model_name)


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

    per_label_eval = metric_block.get("per_label_eval", {})
    for label_metric in per_label_eval.get("metrics", []):
        lines.append(
            f"{header} 类别-{label_metric.get('label')}: "
            f"AUC={format_metric_value(label_metric.get('auc'))} "
            f"F1={format_metric_value(label_metric.get('f1'))}"
        )

    if "selection_score" in metric_block:
        lines.append(
            f"{header} 当前选优分数: "
            f"Score={format_metric_value(metric_block.get('selection_score'))} "
            f"Rule={metric_block.get('selection_rule', 'unknown')}"
        )

    if "aggregation" in metric_block:
        aggregation = metric_block["aggregation"]
        lines.append(
            f"{header} 聚合信息: Method={aggregation.get('method')} "
            f"DroppedUnpairedPatients={aggregation.get('dropped_unpaired_patients', 0)}"
        )

    if "prediction_csv" in metric_block:
        lines.append(f"{header} 预测CSV: {metric_block['prediction_csv']}")

    return lines


def _log_result_suite(loggers, results, prefix=None, model_name="centralized_cnn"):
    for split_name, view_results in results.items():
        for view_name, metric_block in view_results.items():
            emit_lines(loggers, _build_metric_lines(split_name, model_name, view_name, metric_block, prefix=prefix))


def _primary_view_for_selection(config):
    if config["data"]["input_mode"] == "binocular":
        return "patient"
    if config["eval"].get("aggregate_monocular_to_patient", False):
        return "patient"
    return "single_eye"


def _selection_score_from_split_metrics(split_metrics, primary_view):
    official_scores = []
    for split_name in ("on_site", "off_site"):
        metric_block = split_metrics.get(split_name, {}).get(primary_view)
        if metric_block is None:
            continue
        author_eval = metric_block.get("author_eval", {})
        if "final_score" in author_eval:
            official_scores.append(float(author_eval["final_score"]))

    if official_scores:
        return float(np.mean(official_scores)), f"mean({primary_view}_final_score)"

    fallback_scores = []
    for split_name in ("on_site", "off_site"):
        metric_block = split_metrics.get(split_name, {}).get(primary_view)
        if metric_block is None:
            continue
        fallback_scores.append(float(metric_block["macro_eval"]["macro_f1"]))
    if fallback_scores:
        return float(np.mean(fallback_scores)), f"mean({primary_view}_macro_f1)"

    return float("-inf"), "unavailable"


def _is_better_score(candidate, best_score):
    if best_score is None:
        return True
    if np.isnan(best_score):
        return not np.isnan(candidate)
    if np.isnan(candidate):
        return False
    return candidate > best_score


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


def _evaluate_model_over_splits(config, model, eval_loaders, device, threshold, label_names):
    results = {}
    input_mode = config["data"]["input_mode"]
    for split_name, loader in eval_loaders.items():
        outputs = _collect_classifier_outputs(model, loader, device, input_mode)
        results[split_name] = _build_metric_views(config, outputs, threshold, label_names)
    return results


def _evaluate_state_over_splits(
    config,
    model_state,
    eval_loaders,
    device,
    threshold,
    label_names,
    csv_output_dir=None,
):
    model = _build_model_from_state(config, model_state, device)
    try:
        results = {}
        input_mode = config["data"]["input_mode"]
        for split_name, loader in eval_loaders.items():
            outputs = _collect_classifier_outputs(model, loader, device, input_mode)
            prediction_csv_paths = None
            if csv_output_dir is not None:
                prediction_csv_paths = _view_csv_paths(csv_output_dir, split_name, input_mode, "centralized_cnn")
            results[split_name] = _build_metric_views(
                config,
                outputs,
                threshold,
                label_names,
                prediction_csv_paths=prediction_csv_paths,
            )
        return results
    finally:
        _release_model(model, device)


def _view_csv_paths(csv_output_dir, split_name, input_mode, model_name):
    view_paths = {}
    for view_name in _metric_views_for_input_mode(input_mode):
        view_paths[view_name] = Path(csv_output_dir) / split_name / view_name / f"{model_name}.csv"
    return view_paths


def _train_one_epoch(model, loader, optimizer, device, config):
    input_mode = config["data"]["input_mode"]
    log_interval = int(config["train"].get("log_interval", 20))
    use_amp = _use_mixed_precision(config, device)
    scaler = _make_grad_scaler(device, use_amp)
    model.train()

    running_loss = 0.0
    total_samples = 0
    progress = tqdm(loader, desc="Train", leave=False)
    for step_idx, batch in enumerate(progress, start=1):
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        with _autocast_context(device, use_amp):
            logits = _forward_model(model, batch, input_mode)
            loss = _multitask_ce_loss(logits, batch["labels"])

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = batch["labels"].shape[0]
        running_loss += float(loss.item()) * batch_size
        total_samples += int(batch_size)

        if step_idx % log_interval == 0:
            progress.set_postfix(loss=f"{loss.item():.4f}")

    if total_samples == 0:
        return float("nan")
    return running_loss / float(total_samples)


def run_centralized_training(config):
    set_seed(int(config["train"]["seed"]))
    device = choose_device(config["train"].get("device", "auto"))
    output_dir = Path(config["experiment"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    train_logger = RunLogger(output_dir / "train.log", echo=True, mode="w")

    try:
        dataset_bundle = build_centralized_dataset_bundle(config)
        batch_size = int(config["train"]["batch_size"])
        eval_batch_size = int(config["eval"].get("batch_size", batch_size))
        num_workers = int(config["train"]["num_workers"])
        train_shuffle = bool(config["train"].get("shuffle", True))
        eval_splits = config["eval"].get("splits", ["on_site", "off_site"])
        eval_interval = int(config["eval"].get("eval_interval", 10))
        epochs = int(config["train"]["epochs"])
        label_names = config["task"]["label_names"] if config["task"]["name"] == "eight_category" else ["abnormal"]
        threshold = float(config["eval"].get("threshold", 0.5))
        primary_view = _primary_view_for_selection(config)

        train_loader = _build_dataloader(
            dataset_bundle.train_set,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=train_shuffle,
        )
        eval_loaders = _build_eval_loaders(dataset_bundle, eval_batch_size, num_workers, eval_splits)

        model = build_model(config).to(device)
        optimizer = _make_optimizer(model.parameters(), config["train"]["optimizer"])

        history = []
        best_score = None
        best_score_rule = None
        best_epoch = None
        best_model_state = None
        last_results = None

        for epoch_idx in range(epochs):
            epoch = epoch_idx + 1
            train_logger.info(f"[Epoch {epoch}] start")
            train_loss = _train_one_epoch(model, train_loader, optimizer, device, config)
            train_logger.info(f"[Epoch {epoch}] train_loss={train_loss:.4f}")

            history_item = {"epoch": epoch, "train_loss": train_loss}
            should_eval = (epoch % eval_interval == 0) or (epoch == epochs)
            if should_eval:
                epoch_results = _evaluate_model_over_splits(
                    config,
                    model,
                    eval_loaders,
                    device,
                    threshold,
                    label_names,
                )
                _log_result_suite([train_logger], epoch_results, prefix=f"[Epoch {epoch}]")

                selection_score, selection_rule = _selection_score_from_split_metrics(epoch_results, primary_view)
                train_logger.info(
                    f"[Epoch {epoch}] 选优分数: "
                    f"Score={selection_score:.4f} Rule={selection_rule}"
                )
                history_item["selection_score"] = selection_score
                history_item["selection_rule"] = selection_rule
                last_results = epoch_results

                if _is_better_score(selection_score, best_score):
                    best_score = selection_score
                    best_score_rule = selection_rule
                    best_epoch = epoch
                    best_model_state = clone_state_dict(cpu_state_dict(model))
                    train_logger.info(
                        f"[Epoch {epoch}] 更新当前最佳模型: "
                        f"Score={selection_score:.4f}"
                    )

            history.append(history_item)

        last_model_state = cpu_state_dict(model)
        if best_model_state is None:
            best_model_state = clone_state_dict(last_model_state)
            best_epoch = epochs
            best_score = float("nan")
            best_score_rule = "final_epoch_fallback"

        save_checkpoint(
            output_dir / "checkpoint_last.pt",
            {
                "config": config,
                "history": history,
                "model_state": last_model_state,
                "selected_view": primary_view,
                "best_epoch": best_epoch,
                "best_score": best_score,
                "best_score_rule": best_score_rule,
            },
        )
        save_checkpoint(
            output_dir / "checkpoint_best.pt",
            {
                "config": config,
                "history": history,
                "model_state": best_model_state,
                "selected_view": primary_view,
                "best_epoch": best_epoch,
                "best_score": best_score,
                "best_score_rule": best_score_rule,
            },
        )
        train_logger.info(f"[Final] 已保存模型: {output_dir / 'checkpoint_last.pt'}")
        train_logger.info(f"[Final] 已保存模型: {output_dir / 'checkpoint_best.pt'}")
        if last_results is not None:
            train_logger.info(
                f"[Final] 最佳模型来自 Epoch {best_epoch}: "
                f"Score={format_metric_value(best_score)} Rule={best_score_rule}"
            )
        return last_results
    finally:
        train_logger.close()


def run_centralized_evaluation(config, checkpoint, csv_output_dir=None):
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

    dataset_bundle = build_centralized_dataset_bundle(config)
    eval_loaders = _build_eval_loaders(dataset_bundle, batch_size, num_workers, eval_splits)

    results = _evaluate_state_over_splits(
        config,
        checkpoint["model_state"],
        eval_loaders,
        device,
        threshold,
        label_names,
        csv_output_dir=csv_output_dir,
    )

    console_logger = RunLogger(log_path=None, echo=True)
    file_logger = RunLogger(Path(csv_output_dir) / "metrics.log", echo=False, mode="w")
    try:
        _log_result_suite([console_logger, file_logger], results, prefix="[Test]")
    finally:
        console_logger.close()
        file_logger.close()

    return results
