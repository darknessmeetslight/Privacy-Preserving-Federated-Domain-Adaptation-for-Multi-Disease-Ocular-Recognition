import csv
from pathlib import Path


def write_prediction_csv(csv_path, sample_ids, probabilities, label_names):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID"] + list(label_names))
        for sample_id, probability in zip(sample_ids, probabilities):
            writer.writerow([sample_id] + [float(value) for value in probability.tolist()])

    return csv_path
