"""
plot_rmse.py
------------
Compute mean RMSE, std and 95% CI for the final iteration across all
ground-truth / seed combinations and produce a bar chart.

Edit the variables in the CONFIG section below, then run:
    python plot_rmse.py
"""

import ast
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# ===========================================================================
# CONFIG — edit these variables
# ===========================================================================

# Path to the run zip file or extracted run directory
SOURCE = "D:/Tommy/University/Year 3/part3project/try8/experiment_execution/experiment_runs/run_20260413_231151.zip"

# Case IDs to include on the bar chart.
# Set to None to include all cases, or provide a list e.g. [0, 1, 5, 10]
CASES = [
11,
14,
19,
21,
]
# Custom x-axis labels, one per case.
# Set to None to auto-generate labels from each case's config.
# If provided, must have the same number of entries as CASES.
LABELS = [
    "[5,4,3,2,1]",
    "[16,8,4,2,1]",
    "[4,2,0,-2,-4]",
    "[1]"] # e.g. ["Fixed-10", "Fixed-5", "Evo"]

# Error bar type: "std" for standard deviation, "ci" for 95% confidence interval
ERROR_TYPE = "ci"  # "std" or "ci"

# Confidence level used when ERROR_TYPE = "ci"  (0.0 – 1.0)
CONFIDENCE = 0.95

# Path to save the figure.  Set to None to skip saving.
OUTPUT = None  # e.g. "rmse_bar.png"

# Show the plot in an interactive window?
SHOW = True

# Cases 38 to 65 need agg_vector remapped from [-1, 1] to [0, 1],
# then scaled so the vector sums to 1.
NORMALISE_AGG_CASE_RANGE = range(38, 66)

# ===========================================================================


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def _open_run_dir(source: str) -> tuple[Path, tempfile.TemporaryDirectory | None]:
    """Return (run_root, tmpdir_or_None).  Extracts zip to a temp dir if needed."""
    p = Path(source)
    if p.is_dir():
        return p, None
    if not p.exists():
        sys.exit(f"[ERROR] Source not found: {source}")
    if not zipfile.is_zipfile(p):
        sys.exit(f"[ERROR] Not a zip file: {source}")

    tmp = tempfile.TemporaryDirectory()
    with zipfile.ZipFile(p) as zf:
        zf.extractall(tmp.name)

    # The zip may contain one top-level folder — find the run root
    top = Path(tmp.name)
    children = [c for c in top.iterdir() if c.is_dir()]
    if len(children) == 1:
        return children[0], tmp
    return top, tmp



def load_config(case_dir: Path) -> dict:
    cfg_path = case_dir / "config.json"
    if not cfg_path.exists():
        return {}
    text = cfg_path.read_text(encoding="utf-8").replace("NaN", "null")
    return json.loads(text)



def list_cases(run_root: Path) -> list[int]:
    pattern = re.compile(r"^case_(\d+)$")
    ids = []
    for d in run_root.iterdir():
        m = pattern.match(d.name)
        if m and d.is_dir():
            ids.append(int(m.group(1)))
    return sorted(ids)



def parse_vector(cell_value) -> np.ndarray:
    """Parse a CSV cell containing a Python-style list into a 1D float array."""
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



def remap_signed_unit_to_unit_interval(vector: np.ndarray) -> np.ndarray:
    """Remap values from [-1, 1] to [0, 1], clipping minor floating-point overshoot."""
    return np.clip((vector + 1.0) / 2.0, 0.0, 1.0)



def normalise_to_sum_one(vector: np.ndarray) -> np.ndarray:
    """Scale a non-negative vector so its entries sum to 1."""
    total = float(np.sum(vector))
    if total <= 0.0:
        if len(vector) == 0:
            raise ValueError("Cannot normalise an empty vector")
        return np.full_like(vector, 1.0 / len(vector), dtype=float)
    return vector / total



def compute_rmse(agg_vector: np.ndarray, gt_vector: np.ndarray) -> float:
    if agg_vector.shape != gt_vector.shape:
        raise ValueError(
            f"agg_vector and gt_vector shapes do not match: "
            f"{agg_vector.shape} vs {gt_vector.shape}"
        )
    return float(np.sqrt(np.mean((agg_vector - gt_vector) ** 2)))



def collect_final_rmse(case_dir: Path, case_id: int) -> np.ndarray:
    """
    Return 1-D array of RMSE values at the final iteration for one case.

    RMSE is computed directly from the final-iteration agg_vector and gt_vector.
    For cases 38..65 inclusive, agg_vector is first remapped from [-1, 1] to [0, 1]
    and then scaled so its entries sum to 1.
    """
    values = []
    for gt_dir in sorted(case_dir.glob("gt_*")):
        for csv_file in sorted(gt_dir.glob("seed_*.csv")):
            if csv_file.suffix != ".csv":
                continue
            try:
                df = pd.read_csv(csv_file)
                if "iterations" not in df.columns:
                    continue

                gt_row = df.loc[df["iterations"].astype(str) == "gt_vector"]
                agg_row = df.loc[df["iterations"].astype(str) == "agg_vector"]
                if gt_row.empty or agg_row.empty:
                    continue

                iteration_cols = [c for c in df.columns if c != "iterations"]
                if not iteration_cols:
                    continue

                final_col = iteration_cols[-1]
                gt_vector = parse_vector(gt_row.iloc[0][final_col])
                agg_vector = parse_vector(agg_row.iloc[0][final_col])

                if case_id in NORMALISE_AGG_CASE_RANGE:
                    agg_vector = remap_signed_unit_to_unit_interval(agg_vector)
                    agg_vector = normalise_to_sum_one(agg_vector)

                final_val = compute_rmse(agg_vector, gt_vector)
                values.append(final_val)
            except Exception as e:
                print(f"  [WARN] Could not parse {csv_file}: {e}", file=sys.stderr)
    return np.array(values, dtype=float)



def auto_label(cfg: dict, case_id: int) -> str:
    """Build a short descriptive label from the case config."""
    if not cfg:
        return f"case_{case_id}"
    c = cfg.get("case", {})
    method = c.get("method", "?")
    est = c.get("est_value", "?")
    wmode = c.get("weight_mode", "?")
    rewards = c.get("rewards")
    if rewards is None:
        reward_str = "None"
    elif isinstance(rewards, list) and len(rewards) <= 3:
        reward_str = str(rewards)
    else:
        reward_str = f"{rewards[0]}…{rewards[-1]}"
    return f"c{case_id}: {method}\nest={est}, {wmode}\nr={reward_str}"


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def compute_stats(values: np.ndarray, confidence: float = 0.95) -> dict:
    n = len(values)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if n > 1 else 0.0
    if n > 1:
        se = stats.sem(values)
        t_crit = stats.t.ppf((1 + confidence) / 2, df=n - 1)
        ci_half = float(t_crit * se)
    else:
        ci_half = 0.0
    return {"n": n, "mean": mean, "std": std, "ci_half": ci_half}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_bar(
    labels: list[str],
    means: list[float],
    errors: list[float],
    error_type: str,
    case_ids: list[int],
    stats_list: list[dict],
    output_path: str | None,
    show: bool,
) -> None:

    n_bars = len(labels)
    x = np.arange(n_bars)
    bar_width = max(0.35, min(0.6, 6 / n_bars))

    fig_w = max(7, n_bars * 1.4)
    fig, ax = plt.subplots(figsize=(fig_w, 6))

    bars = ax.bar(
        x,
        means,
        width=bar_width,
        yerr=errors,
        capsize=6,
        color=plt.cm.tab10(np.linspace(0, 0.9, n_bars)),  # type: ignore[arg-type]
        edgecolor="black",
        linewidth=0.8,
        error_kw={"elinewidth": 1.5, "ecolor": "black"},
        zorder=3,
    )

    # Annotate bar tops with mean value
    for bar, mean_val, err_val in zip(bars, means, errors):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + err_val + (max(means) * 0.01),
            f"{mean_val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#333333",
        )

    # --- labels & formatting ---
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("RMSE (final iteration)", fontsize=11)
    ax.set_xlabel("Case", fontsize=11)

    error_label = "±std" if error_type == "std" else "±95% CI"
    ax.set_title(f"Mean RMSE at Final Iteration  [{error_label}]", fontsize=13, pad=12)

    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- summary table below plot ---
    col_headers = ["Case", "n", "Mean", "Std", "95% CI"]
    table_data = []
    for cid, s in zip(case_ids, stats_list):
        ci_str = f"[{s['mean'] - s['ci_half']:.4f}, {s['mean'] + s['ci_half']:.4f}]"
        table_data.append([
            f"case_{cid}",
            str(s["n"]),
            f"{s['mean']:.4f}",
            f"{s['std']:.4f}",
            ci_str,
        ])

    print("\n" + "=" * 72)
    print(f"{'Case':<12} {'n':>5} {'Mean':>10} {'Std':>10} {'95% CI'}")
    print("-" * 72)
    for row in table_data:
        print(f"{row[0]:<12} {row[1]:>5} {row[2]:>10} {row[3]:>10}  {row[4]}")
    print("=" * 72 + "\n")

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"[INFO] Figure saved to: {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    # --- Validate config ---
    if ERROR_TYPE not in ("std", "ci"):
        sys.exit(f"[ERROR] ERROR_TYPE must be 'std' or 'ci', got: {ERROR_TYPE!r}")
    if not (0 < CONFIDENCE < 1):
        sys.exit(f"[ERROR] CONFIDENCE must be between 0 and 1, got: {CONFIDENCE}")

    # --- Open source ---
    run_root, tmpdir = _open_run_dir(SOURCE)
    try:
        available = list_cases(run_root)
        if not available:
            sys.exit(f"[ERROR] No case_* directories found in: {run_root}")

        # --- Resolve requested cases ---
        case_ids = CASES if CASES is not None else available
        missing = [c for c in case_ids if c not in available]
        if missing:
            sys.exit(f"[ERROR] Case IDs not found: {missing}.\nAvailable: {available}")

        # --- Validate labels ---
        if LABELS is not None and len(LABELS) != len(case_ids):
            sys.exit(
                f"[ERROR] LABELS has {len(LABELS)} entries but "
                f"CASES has {len(case_ids)} entries. They must match."
            )

        # --- Collect data ---
        labels, means, errors, stats_list, valid_ids = [], [], [], [], []

        for i, cid in enumerate(case_ids):
            case_dir = run_root / f"case_{cid}"
            print(f"[INFO] Loading case_{cid} ...", end=" ", flush=True)

            values = collect_final_rmse(case_dir, cid)
            if len(values) == 0:
                print(f"\n[WARN] No RMSE data found for case_{cid} — skipping.")
                continue

            s = compute_stats(values, confidence=CONFIDENCE)
            stats_list.append(s)
            valid_ids.append(cid)

            lbl = LABELS[i] if LABELS is not None else auto_label(load_config(case_dir), cid)
            labels.append(lbl)
            means.append(s["mean"])
            errors.append(s["std"] if ERROR_TYPE == "std" else s["ci_half"])

            print(
                f"n={s['n']}, mean={s['mean']:.4f}, "
                f"std={s['std']:.4f}, 95%CI±{s['ci_half']:.4f}"
            )

        if not labels:
            sys.exit("[ERROR] No valid data collected.")

        # --- Plot ---
        plot_bar(
            labels=labels,
            means=means,
            errors=errors,
            error_type=ERROR_TYPE,
            case_ids=valid_ids,
            stats_list=stats_list,
            output_path=OUTPUT,
            show=SHOW,
        )

    finally:
        if tmpdir is not None:
            tmpdir.cleanup()


if __name__ == "__main__":
    main()
