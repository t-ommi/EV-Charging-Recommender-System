from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Folder containing case folders 0, 1, 2, ..., 65
ROOT = Path("D:/Tommy/University/Year 3/part3project/try8/experiment_execution/experiment_runs/run_20260413_224016")

# Cases to plot
SELECTED_CASES = [32,
33,
34,
35,
36,]

# For all cases:
# SELECTED_CASES = list(range(66))


def get_rmse_series(csv_path: Path):
    df = pd.read_csv(csv_path)

    rmse_row = df.loc[df["iterations"] == "RMSE"]
    if rmse_row.empty:
        raise ValueError(f"No RMSE row found in {csv_path}")

    iteration_cols = [c for c in df.columns if c != "iterations"]
    iterations = np.array([int(c) for c in iteration_cols])
    rmse_values = pd.to_numeric(rmse_row.iloc[0][iteration_cols], errors="coerce").to_numpy()

    if np.isnan(rmse_values).all():
        raise ValueError(f"No numeric RMSE values found in {csv_path}")

    return iterations, rmse_values


plt.figure(figsize=(12, 7))
summary = []

for case in SELECTED_CASES:
    case_dir = ROOT / str(case)

    if not case_dir.exists():
        print(f"Skipping case {case}: folder not found")
        continue

    csv_files = sorted(case_dir.glob("replication_*.csv"))
    if not csv_files:
        print(f"Skipping case {case}: no replication files found")
        continue

    replications = []
    iterations_ref = None

    for csv_file in csv_files:
        try:
            iterations, rmse_values = get_rmse_series(csv_file)

            if iterations_ref is None:
                iterations_ref = iterations
            elif not np.array_equal(iterations_ref, iterations):
                raise ValueError(f"Iteration columns do not match in {csv_file.name}")

            replications.append(rmse_values)

        except Exception as e:
            print(f"Skipping {csv_file}: {e}")

    if not replications:
        print(f"Skipping case {case}: no valid replications")
        continue

    replications = np.vstack(replications)  # shape = (n_replications, n_iterations)

    mean_rmse = replications.mean(axis=0)
    std_rmse = replications.std(axis=0)

    # Mean line
    plt.plot(iterations_ref, mean_rmse, marker="o", label=f"Case {case}")


    summary.append({
        "case": case,
        "n_replications": replications.shape[0],
        "final_mean_rmse": mean_rmse[-1],
        "final_std_rmse": std_rmse[-1]
    })

plt.xlabel("Iteration")
plt.ylabel("RMSE")
plt.title("Average RMSE by iteration across replications")
plt.grid(True, alpha=0.3)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.show()

summary_df = pd.DataFrame(summary).sort_values("case")
print(summary_df)