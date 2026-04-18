from pathlib import Path
from typing import Optional
import ast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Folder containing case folders such as case_0, case_1, ...
ROOT = Path("D:/Tommy/University/Year 3/part3project/try8/experiment_execution/experiment_runs/run_20260418_134429")

# Cases to plot
SELECTED_CASES = [
11,
14,
19,
21,
]
# For all cases:
# SELECTED_CASES = list(range(66))

# Custom legend labels, one per selected case.
# Set to None to use the default labels: "Case X"
LABELS = ["[5,4,3,2,1]","[16,8,4,2,1]","[4,2,0,-2,-4]","[1]"]
# Example:
# LABELS = ["Baseline", "Normalised"]

# Set to True to show a shaded standard-deviation band.
SHOW_STD_BAND = False

# Cases 38 to 65 need agg_vector normalised to [0, 1] and to sum to 1
NORMALISE_AGG_CASE_RANGE = range(38, 66)


def parse_vector(cell_value):
    """Parse a CSV cell containing a Python-style list into a float numpy array."""
    if pd.isna(cell_value):
        raise ValueError("Vector cell is NaN")

    if isinstance(cell_value, str):
        try:
            parsed = ast.literal_eval(cell_value)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"Could not parse vector: {cell_value}") from exc
    else:
        parsed = cell_value

    vector = np.asarray(parsed, dtype=float)
    if vector.ndim != 1:
        raise ValueError(f"Expected a 1D vector, got shape {vector.shape}")

    return vector


def normalise_to_unit_interval_and_sum_one(vector: np.ndarray) -> np.ndarray:
    """
    Min-max normalise a vector to [0, 1], then scale it so the elements sum to 1.

    Edge cases:
    - If all values are identical, return a uniform vector.
    - If the post-normalisation sum is 0, return a uniform vector.
    """
    vector = np.asarray(vector, dtype=float)

    if vector.size == 0:
        raise ValueError("Cannot normalise an empty vector")

    min_value = np.min(vector)
    max_value = np.max(vector)

    if np.isclose(max_value, min_value):
        return np.full(vector.shape, 1.0 / vector.size, dtype=float)

    normalised = (vector - min_value) / (max_value - min_value)
    normalised = np.clip(normalised, 0.0, 1.0)

    total = np.sum(normalised)
    if np.isclose(total, 0.0):
        return np.full(vector.shape, 1.0 / vector.size, dtype=float)

    return normalised / total


def compute_rmse(agg_vector: np.ndarray, gt_vector: np.ndarray) -> float:
    if agg_vector.shape != gt_vector.shape:
        raise ValueError(
            f"agg_vector and gt_vector shapes do not match: "
            f"{agg_vector.shape} vs {gt_vector.shape}"
        )
    return float(np.sqrt(np.mean((agg_vector - gt_vector) ** 2)))


def get_rmse_series(csv_path: Path, case: int):
    """
    Compute RMSE at each iteration directly from agg_vector and gt_vector.
    For cases 38..65 inclusive, agg_vector is first normalised to [0, 1]
    and then scaled so its entries sum to 1.
    """
    df = pd.read_csv(csv_path)

    if "iterations" not in df.columns:
        raise ValueError(f"No 'iterations' column found in {csv_path}")

    gt_row = df.loc[df["iterations"].astype(str) == "gt_vector"]
    agg_row = df.loc[df["iterations"].astype(str) == "agg_vector"]

    if gt_row.empty:
        raise ValueError(f"No gt_vector row found in {csv_path}")
    if agg_row.empty:
        raise ValueError(f"No agg_vector row found in {csv_path}")

    iteration_cols = [c for c in df.columns if c != "iterations"]
    try:
        iterations = np.array([int(c) for c in iteration_cols])
    except ValueError as exc:
        raise ValueError(f"Non-integer iteration columns found in {csv_path}") from exc

    rmse_values = []

    for col in iteration_cols:
        gt_vector = parse_vector(gt_row.iloc[0][col])
        agg_vector = parse_vector(agg_row.iloc[0][col])

        if case in NORMALISE_AGG_CASE_RANGE:
            agg_vector = normalise_to_unit_interval_and_sum_one(agg_vector)

        rmse_values.append(compute_rmse(agg_vector, gt_vector))

    rmse_values = np.asarray(rmse_values, dtype=float)

    if np.isnan(rmse_values).all():
        raise ValueError(f"No valid computed RMSE values found in {csv_path}")

    return iterations, rmse_values


def resolve_case_dir(root: Path, case: int) -> Optional[Path]:
    """Support both the old and new experiment folder naming."""
    candidates = [root / f"case_{case}", root / str(case)]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate
    return None



def find_case_csv_files(case_dir: Path):
    """
    Support both layouts:
      old: case_dir/replication_XXX.csv
      new: case_dir/gt_XXX/seed_XXX.csv
    """
    seed_csvs = sorted(case_dir.glob("gt_*/seed_*.csv"))
    if seed_csvs:
        return seed_csvs, "new"

    replication_csvs = sorted(case_dir.glob("replication_*.csv"))
    if replication_csvs:
        return replication_csvs, "old"

    return [], "unknown"



def count_ground_truths(csv_files):
    gt_names = {
        csv_file.parent.name
        for csv_file in csv_files
        if csv_file.parent.name.startswith("gt_")
    }
    return len(gt_names)



def main():
    if LABELS is not None and len(LABELS) != len(SELECTED_CASES):
        raise ValueError(
            f"LABELS has {len(LABELS)} entries but "
            f"SELECTED_CASES has {len(SELECTED_CASES)} entries. They must match."
        )

    plt.figure(figsize=(12, 7))
    summary = []

    for idx, case in enumerate(SELECTED_CASES):
        case_dir = resolve_case_dir(ROOT, case)

        if case_dir is None:
            print(f"Skipping case {case}: folder not found")
            continue

        csv_files, layout = find_case_csv_files(case_dir)
        if not csv_files:
            print(f"Skipping case {case}: no result CSV files found")
            continue

        runs = []
        iterations_ref = None

        for csv_file in csv_files:
            try:
                iterations, rmse_values = get_rmse_series(csv_file, case)

                if iterations_ref is None:
                    iterations_ref = iterations
                elif not np.array_equal(iterations_ref, iterations):
                    raise ValueError(f"Iteration columns do not match in {csv_file.name}")

                runs.append(rmse_values)

            except Exception as e:
                print(f"Skipping {csv_file}: {e}")

        if not runs:
            print(f"Skipping case {case}: no valid runs")
            continue

        runs = np.vstack(runs)  # shape = (n_runs, n_iterations)

        mean_rmse = runs.mean(axis=0)
        std_rmse = runs.std(axis=0)

        line_label = LABELS[idx] if LABELS is not None else f"Case {case}"
        plt.plot(iterations_ref, mean_rmse, marker="o", label=line_label)

        if SHOW_STD_BAND:
            plt.fill_between(
                iterations_ref,
                mean_rmse - std_rmse,
                mean_rmse + std_rmse,
                alpha=0.2,
            )

        n_ground_truths = count_ground_truths(csv_files) if layout == "new" else np.nan
        seeds_per_ground_truth = (
            int(len(csv_files) / n_ground_truths)
            if layout == "new" and n_ground_truths > 0
            else np.nan
        )

        summary.append(
            {
                "case": case,
                "label": LABELS[idx] if LABELS is not None else f"Case {case}",
                "layout": layout,
                "n_runs": runs.shape[0],
                "n_ground_truths": n_ground_truths,
                "seeds_per_ground_truth": seeds_per_ground_truth,
                "final_mean_rmse": mean_rmse[-1],
                "final_std_rmse": std_rmse[-1],
            }
        )

    plt.xlabel("Iteration")
    plt.ylabel("RMSE")
    plt.title("Average RMSE by iteration across all runs")
    plt.grid(True, alpha=0.3)

    if summary:
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()
    plt.show()

    if summary:
        summary_df = pd.DataFrame(summary).sort_values("case")
        print(summary_df)
    else:
        print("No valid cases were plotted.")


if __name__ == "__main__":
    main()
