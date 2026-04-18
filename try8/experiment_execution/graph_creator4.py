from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Folder containing case folders such as case_0, case_1, ...
ROOT = Path("D:/Tommy/University/Year 3/part3project/try8/experiment_execution/experiment_runs/run_20260413_231151")
# Cases to plot
SELECTED_CASES = [
    33,
    34,
    35,
    36,
    37,

]

# For all cases:
# SELECTED_CASES = list(range(66))

# Plot mean RMSE with a shaded +/-1 standard deviation band.
SHOW_STD_BAND = True
SELECTED_GT = 3

def get_rmse_series(csv_path: Path):
    df = pd.read_csv(csv_path)

    if "iterations" not in df.columns:
        raise ValueError(f"No 'iterations' column found in {csv_path}")

    rmse_row = df.loc[df["iterations"].astype(str) == "RMSE"]
    if rmse_row.empty:
        raise ValueError(f"No RMSE row found in {csv_path}")

    iteration_cols = [c for c in df.columns if c != "iterations"]
    try:
        iterations = np.array([int(c) for c in iteration_cols])
    except ValueError as exc:
        raise ValueError(f"Non-integer iteration columns found in {csv_path}") from exc

    rmse_values = pd.to_numeric(
        rmse_row.iloc[0][iteration_cols],
        errors="coerce",
    ).to_numpy(dtype=float)

    if np.isnan(rmse_values).all():
        raise ValueError(f"No numeric RMSE values found in {csv_path}")

    return iterations, rmse_values



def resolve_case_dir(root: Path, case: int) -> Optional[Path]:
    """Support both the old and new experiment folder naming."""
    candidates = [root / f"case_{case}", root / str(case)]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate
    return None



def find_case_csv_files(case_dir: Path, selected_gt=None):
    """
    Support both layouts:
      old: case_dir/replication_XXX.csv
      new: case_dir/gt_XXX/seed_XXX.csv

    If selected_gt is provided, only include all seeds from that ground truth.
    """
    if selected_gt is not None:
        gt_dir_candidates = [
            case_dir / f"gt_{selected_gt}",
            case_dir / f"gt_{selected_gt:03d}",
        ]

        for gt_dir in gt_dir_candidates:
            if gt_dir.exists():
                seed_csvs = sorted(gt_dir.glob("seed_*.csv"))
                if seed_csvs:
                    return seed_csvs, "new"

        return [], "unknown"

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


plt.figure(figsize=(12, 7))
summary = []

for case in SELECTED_CASES:
    case_dir = resolve_case_dir(ROOT, case)

    if case_dir is None:
        print(f"Skipping case {case}: folder not found")
        continue

    csv_files, layout = find_case_csv_files(case_dir, SELECTED_GT)
    if not csv_files:
        print(f"Skipping case {case}: no result CSV files found")
        continue

    runs = []
    iterations_ref = None

    for csv_file in csv_files:
        try:
            iterations, rmse_values = get_rmse_series(csv_file)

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

    plt.plot(iterations_ref, mean_rmse, marker="o", label=f"Case {case}")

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
plt.title("Average RMSE by iteration with standard deviation across all runs")
plt.grid(True, alpha=0.3)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.show()

summary_df = pd.DataFrame(summary).sort_values("case")
print(summary_df)
