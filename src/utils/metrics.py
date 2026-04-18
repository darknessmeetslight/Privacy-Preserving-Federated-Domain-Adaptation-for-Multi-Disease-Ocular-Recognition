import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score


def _as_2d(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    if y_true.ndim == 1:
        y_true = y_true[:, None]
        y_prob = y_prob[:, None]

    return y_true, y_prob


def _safe_auc(y_true, y_prob):
    if np.unique(y_true).size < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true, y_prob))
    except ValueError:
        return float("nan")


def _safe_mean(values):
    values = [value for value in values if not np.isnan(value)]
    return float(np.mean(values)) if values else float("nan")


def compute_metrics(y_true, y_prob, threshold=0.5, label_names=None, use_author_metric=False):
    y_true, y_prob = _as_2d(y_true, y_prob)
    y_pred = (y_prob > threshold).astype(np.int64)

    per_label = []
    for label_idx in range(y_true.shape[1]):
        auc = _safe_auc(y_true[:, label_idx], y_prob[:, label_idx])
        f1 = float(f1_score(y_true[:, label_idx], y_pred[:, label_idx], zero_division=0))
        per_label.append(
            {
                "label": label_names[label_idx] if label_names else str(label_idx),
                "auc": auc,
                "f1": f1,
            }
        )

    macro_auc = _safe_mean([metric["auc"] for metric in per_label])
    f1_values = [metric["f1"] for metric in per_label]
    macro_f1 = float(np.mean(f1_values)) if f1_values else float("nan")

    author_eval = {
        "metric_source": "author_evaluation",
        "threshold": float(threshold),
    }
    if y_true.shape[1] == 8 or use_author_metric:
        flat_true = y_true.flatten()
        flat_prob = y_prob.flatten()
        flat_pred = y_pred.flatten()
        kappa = float(cohen_kappa_score(flat_true, flat_pred))
        official_f1 = float(f1_score(flat_true, flat_pred, average="micro", zero_division=0))
        auc = _safe_auc(flat_true, flat_prob)
        final_score = float(np.mean([kappa, official_f1, auc])) if not np.isnan(auc) else float("nan")
        author_eval.update(
            {
                "evaluation_type": "eight_category" if y_true.shape[1] == 8 else "binary_author_metric",
                "kappa": kappa,
                "official_f1": official_f1,
                "auc": auc,
                "final_score": final_score,
            }
        )
    else:
        author_eval.update(
            {
                "evaluation_type": "binary",
                "f1": macro_f1,
                "auc": macro_auc,
            }
        )

    return {
        "author_eval": author_eval,
        "macro_eval": {
            "metric_source": "label_average",
            "aggregation": "macro_over_labels",
            "macro_auc": macro_auc,
            "macro_f1": macro_f1,
        },
        "per_label_eval": {
            "metric_source": "label_wise",
            "aggregation": "label_wise",
            "metrics": per_label,
        },
    }
