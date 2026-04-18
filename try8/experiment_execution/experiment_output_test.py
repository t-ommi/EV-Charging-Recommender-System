import csv
import json
import math
import os
from typing import Any

ROW_LABELS = [
    "iterations",
    "gt_vector",
    "gt_route_id",
    "gt_route_features",
    "gt_route_features_norm",
    "chosen_route_id",
    "chosen_route_features",
    "chosen_route_features_norm",
    "agg_vector",
    "agg_route_id",
    "agg_route_features",
    "agg_route_features_norm",
    "best_vector",
    "best_route_id",
    "best_route_features",
    "best_route_features_norm",
    "RMSE",
]

ROW_MAP = {label: idx for idx, label in enumerate(ROW_LABELS)}

def export(file, iteration, data):
    """
    Export one iteration of experiment output to a CSV summary file.

    Parameters
    ----------
    file : str | None
        Output CSV path. If ``None`` or empty, export is skipped.
    iteration : int
        1-based iteration index used as the CSV column.
    data : dict
        Output payload produced by ``data_package``.
    """
    if not file:
        return

    gt = data.get("gt", {})
    chosen = data.get("chosen", {})
    agg = data.get("agg", {})
    best = data.get("best", {})

    writes = {
        "gt_vector": gt.get("vector"),
        "gt_route_id": gt.get("route_id"),
        "gt_route_features": gt.get("features"),
        "gt_route_features_norm": gt.get("norm_features"),
        "chosen_route_id": chosen.get("route_id"),
        "chosen_route_features": chosen.get("features"),
        "chosen_route_features_norm": chosen.get("norm_features"),
        "agg_vector": agg.get("vector"),
        "agg_route_id": agg.get("route_id"),
        "agg_route_features": agg.get("features"),
        "agg_route_features_norm": agg.get("norm_features"),
        "best_vector": best.get("vector"),
        "best_route_id": best.get("route_id"),
        "best_route_features": best.get("features"),
        "best_route_features_norm": best.get("norm_features"),
        "RMSE": _compute_rmse(gt.get("vector"), agg.get("vector")),
    }

    for row, value in writes.items():
        export_data(file=file, iteration=iteration, row=row, value=value)

def export_data(file, iteration, row, value):
    if row not in ROW_MAP:
        raise ValueError(f"Invalid row name: {row}")

    data = _initialise_table(file)
    header = data[0]

    # Add new iteration columns if needed.
    while len(header) <= iteration:
        header.append(str(len(header)))
        for i in range(1, len(data)):
            data[i].append("")

    row_idx = ROW_MAP[row]
    col_idx = iteration  # column 0 holds the row label
    data[row_idx][col_idx] = _serialise(value)

    with open(file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(data)

def _initialise_table(file):
    if not os.path.exists(file):
        return [[label] for label in ROW_LABELS]

    with open(file, "r", newline="") as f:
        existing = list(csv.reader(f))

    if not existing:
        return [[label] for label in ROW_LABELS]

    header = existing[0] if existing[0] else ["iterations"]
    if not header:
        header = ["iterations"]
    if header[0] != "iterations":
        header[0] = "iterations"

    existing_rows = {}
    for row in existing[1:]:
        if not row:
            continue
        label = row[0]
        existing_rows[label] = row[:]
        existing_rows[label][0] = label

    data = [header[:]]
    target_len = len(header)
    for label in ROW_LABELS[1:]:
        row = existing_rows.get(label, [label])
        if len(row) < target_len:
            row = row + [""] * (target_len - len(row))
        else:
            row = row[:target_len]
        data.append(row)

    return data

def _serialise(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return str(value)

def _normalise_weight_vector_if_signed_unit_interval(vec):
    """
    Convert a weight vector from [-1, 1] to [0, 1] and renormalise it to sum to 1.

    If every component lies in [-1, 1], each value is mapped with ``(x + 1) / 2``
    and then scaled so the vector sums to 1. If the mapped vector sums to zero,
    a uniform vector is returned instead.

    Vectors with any component outside [-1, 1] are returned unchanged.
    """
    if vec is None:
        return None

    values = [float(x) for x in vec]
    if not values:
        return values

    if all(-1.0 <= x <= 1.0 for x in values):
        mapped = [(x + 1.0) / 2.0 for x in values]
        total = sum(mapped)
        if total <= 0.0:
            return [1.0 / len(mapped)] * len(mapped)
        return [x / total for x in mapped]

    return values


def _compute_rmse(a, b):
    if a is None or b is None:
        return None

    a = _normalise_weight_vector_if_signed_unit_interval(a)
    b = _normalise_weight_vector_if_signed_unit_interval(b)

    if len(a) != len(b):
        raise ValueError("Cannot compute RMSE for vectors of different lengths")
    mse = sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)) / len(a)
    return math.sqrt(mse)
