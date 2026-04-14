import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def compute_metrics(y_true, y_prob, threshold=0.5, label_names=None):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(np.int64)

    if y_true.ndim == 1:
        y_true = y_true[:, None]
        y_prob = y_prob[:, None]
        y_pred = y_pred[:, None]

    per_label = []
    for label_idx in range(y_true.shape[1]):
        try:
            auc = float(roc_auc_score(y_true[:, label_idx], y_prob[:, label_idx]))
        except ValueError:
            auc = float("nan")

        f1 = float(f1_score(y_true[:, label_idx], y_pred[:, label_idx], zero_division=0))
        per_label.append(
            {
                "label": label_names[label_idx] if label_names else str(label_idx),
                "auc": auc,
                "f1": f1,
            }
        )

    auc_values = [metric["auc"] for metric in per_label if not np.isnan(metric["auc"])]
    f1_values = [metric["f1"] for metric in per_label]

    return {
        "paper_author_eval": {
            "metric_source": "paper_reproduction",
            "aggregation": "macro_over_labels",
            "macro_auc": float(np.mean(auc_values)) if auc_values else float("nan"),
            "macro_f1": float(np.mean(f1_values)) if f1_values else float("nan"),
        },
        "per_label_eval": {
            "metric_source": "paper_reproduction",
            "aggregation": "label_wise",
            "metrics": per_label,
        },
    }
