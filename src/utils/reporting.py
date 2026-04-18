from datetime import datetime
from pathlib import Path

from tqdm import tqdm


def format_split_name(split_name):
    mapping = {
        "on_site": "On-site",
        "off_site": "Off-site",
    }
    return mapping.get(split_name, split_name)


def format_model_name(model_name):
    mapping = {
        "federated_global_cnn": "Federated Global CNN",
        "domain_adaptive_cnn": "Domain Adaptive CNN",
        "final_output_vote": "Final Output Vote",
    }
    if model_name.startswith("local_cnn_site_"):
        suffix = model_name.rsplit("_", 1)[-1]
        return f"Local CNN Site {suffix}"
    return mapping.get(model_name, model_name)


def format_metric_value(value):
    if value is None:
        return "n/a"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if value != value:
        return "nan"
    return f"{value:.4f}"


class RunLogger:
    def __init__(self, log_path=None, echo=True, mode="w"):
        self.echo = echo
        self.handle = None
        if log_path is not None:
            log_path = Path(log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self.handle = open(log_path, mode, encoding="utf-8")

    def info(self, message):
        line = f"[{datetime.now().strftime('%m/%d %H:%M:%S')}]: {message}"
        if self.echo:
            tqdm.write(line)
        if self.handle is not None:
            self.handle.write(line + "\n")
            self.handle.flush()

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None


def emit_lines(loggers, lines):
    for line in lines:
        for logger in loggers:
            logger.info(line)


def build_metric_lines(split_name, model_name, metric_block, prefix=None):
    header_parts = []
    if prefix:
        header_parts.append(prefix)
    header_parts.append(f"[{format_split_name(split_name)}]")
    header_parts.append(f"[{format_model_name(model_name)}]")
    header = "".join(header_parts)

    lines = [f"{header} {'-' * 48}"]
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

    return lines
