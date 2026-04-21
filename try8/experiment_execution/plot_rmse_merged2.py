from __future__ import annotations

import ast
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# ===========================================================================
# CONFIG — edit these variables
# ===========================================================================

# Path to the run zip file or extracted run directory
SOURCE = "C:/Users/Tommy/University/Year 3/project/part3project/try8/experiment_execution/experiment_runs/run_20260418_134429"
# What to generate: "line", "bar", or "both"
PLOT_MODE = "both"

# Case IDs to include. Set to None to include all discovered cases.
CASES = [
1,
3,
5,
7,
9,
10,
]

# Custom labels, one per selected case. Set to None to auto-generate.
LABELS =[
"Within 5%",
    "Within 25%",
    "All",
    "Top 10",
    "Top 50",
    "Top 100",
]
# Colours used consistently across both plots.
# Options:
#   PLOT_COLORS = None
#       -> use matplotlib's default colours
#   PLOT_COLORS = "tab:blue"
#       -> use the same colour for every case in both plots
#   PLOT_COLORS = ["tab:blue", "tab:orange", ...]
#       -> one colour per case, reused in both plots
PLOT_COLORS = ["tab:red", "tab:orange", "tab:green", "tab:blue", "tab:purple", "tab:pink"]

# ----- Font sizes: line chart -----
LINE_FONT_SIZE_BASE = 18
LINE_FONT_SIZE_TITLE = 24
LINE_FONT_SIZE_LABEL = 24
LINE_FONT_SIZE_TICK = 24
LINE_FONT_SIZE_LEGEND = 24

# ----- Font sizes: bar chart -----
BAR_FONT_SIZE_BASE = 18
BAR_FONT_SIZE_TITLE = 20
BAR_FONT_SIZE_LABEL = 18
BAR_FONT_SIZE_TICK = 16
BAR_FONT_SIZE_LEGEND = 16
BAR_FONT_SIZE_BAR_TEXT = 16

# ----- Line-plot options -----
SHOW_STD_BAND = False
LINE_OUTPUT = None  # e.g. "rmse_line.png"
LINE_SHOW = True

# ----- Bar-chart options -----
ERROR_TYPE = "ci"  # "std" or "ci"
CONFIDENCE = 0.95
BAR_OUTPUT = None  # e.g. "rmse_bar.png"
BAR_SHOW = True

# Cases 38..65 need agg_vector normalised before RMSE is computed.
# This merged script uses the more general min-max -> [0,1] approach from the
# line-plot script, then scales to sum to 1.
NORMALISE_AGG_CASE_RANGE = range(38, 67)

# ===========================================================================


# ---------------------------------------------------------------------------
# Source opening helpers
# ---------------------------------------------------------------------------

def open_run_dir(source: str) -> tuple[Path, tempfile.TemporaryDirectory | None]:
    """Return (run_root, tmpdir_or_None). Extract zip to a temp dir if needed."""
    p = Path(source)
    if p.is_dir():
        return p, None

    if not p.exists():
        sys.exit(f"[ERROR] Source not found: {source}")

    if not zipfile.is_zipfile(p):
        sys.exit(f"[ERROR] SOURCE must be a run directory or a zip file: {source}")

    tmp = tempfile.TemporaryDirectory()
    with zipfile.ZipFile(p) as zf:
        zf.extractall(tmp.name)

    top = Path(tmp.name)
    children = [c for c in top.iterdir() if c.is_dir()]
    if len(children) == 1:
        return children[0], tmp
    return top, tmp


# ---------------------------------------------------------------------------
# Case / file discovery
# ---------------------------------------------------------------------------

def resolve_case_dir(root: Path, case_id: int) -> Optional[Path]:
    """Support both case_XX and XX folder naming."""
    candidates = [root / f"case_{case_id}", root / str(case_id)]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate
    return None


def list_cases(run_root: Path) -> list[int]:
    """Discover case IDs from case_XX and plain numeric folder names."""
    ids: set[int] = set()

    case_pattern = re.compile(r"^case_(\d+)$")
    numeric_pattern = re.compile(r"^\d+$")

    for entry in run_root.iterdir():
        if not entry.is_dir():
            continue
        m = case_pattern.match(entry.name)
        if m:
            ids.add(int(m.group(1)))
        elif numeric_pattern.match(entry.name):
            ids.add(int(entry.name))

    return sorted(ids)


def find_case_csv_files(case_dir: Path) -> tuple[list[Path], str]:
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


def count_ground_truths(csv_files: list[Path]) -> int:
    gt_names = {
        csv_file.parent.name
        for csv_file in csv_files
        if csv_file.parent.name.startswith("gt_")
    }
    return len(gt_names)


# ---------------------------------------------------------------------------
# Data parsing / RMSE helpers
# ---------------------------------------------------------------------------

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

    min_value = float(np.min(vector))
    max_value = float(np.max(vector))

    if np.isclose(max_value, min_value):
        return np.full(vector.shape, 1.0 / vector.size, dtype=float)

    normalised = (vector - min_value) / (max_value - min_value)
    normalised = np.clip(normalised, 0.0, 1.0)

    total = float(np.sum(normalised))
    if np.isclose(total, 0.0):
        return np.full(vector.shape, 1.0 / vector.size, dtype=float)

    return normalised / total


def maybe_normalise_agg_vector(agg_vector: np.ndarray, case_id: int) -> np.ndarray:
    if case_id in NORMALISE_AGG_CASE_RANGE:
        return normalise_to_unit_interval_and_sum_one(agg_vector)
    return agg_vector


def compute_rmse(agg_vector: np.ndarray, gt_vector: np.ndarray) -> float:
    if agg_vector.shape != gt_vector.shape:
        raise ValueError(
            "agg_vector and gt_vector shapes do not match: "
            f"{agg_vector.shape} vs {gt_vector.shape}"
        )
    return float(np.sqrt(np.mean((agg_vector - gt_vector) ** 2)))


def get_rmse_series(csv_path: Path, case_id: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute RMSE at each iteration directly from agg_vector and gt_vector.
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
        iterations = np.array([int(c) for c in iteration_cols], dtype=int)
    except ValueError as exc:
        raise ValueError(f"Non-integer iteration columns found in {csv_path}") from exc

    rmse_values: list[float] = []
    for col in iteration_cols:
        gt_vector = parse_vector(gt_row.iloc[0][col])
        agg_vector = parse_vector(agg_row.iloc[0][col])
        agg_vector = maybe_normalise_agg_vector(agg_vector, case_id)
        rmse_values.append(compute_rmse(agg_vector, gt_vector))

    rmse_array = np.asarray(rmse_values, dtype=float)
    if np.isnan(rmse_array).all():
        raise ValueError(f"No valid computed RMSE values found in {csv_path}")

    return iterations, rmse_array


def collect_final_rmse(case_dir: Path, case_id: int) -> np.ndarray:
    """Return final-iteration RMSE values across all runs for one case."""
    csv_files, _ = find_case_csv_files(case_dir)
    values: list[float] = []

    for csv_file in csv_files:
        try:
            _, rmse_series = get_rmse_series(csv_file, case_id)
            values.append(float(rmse_series[-1]))
        except Exception as exc:
            print(f"  [WARN] Could not parse {csv_file}: {exc}", file=sys.stderr)

    return np.asarray(values, dtype=float)


# ---------------------------------------------------------------------------
# Labels / configs
# ---------------------------------------------------------------------------

def load_config(case_dir: Path) -> dict:
    cfg_path = case_dir / "config.json"
    if not cfg_path.exists():
        return {}
    text = cfg_path.read_text(encoding="utf-8").replace("NaN", "null")
    return json.loads(text)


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
    elif isinstance(rewards, list) and rewards:
        reward_str = f"{rewards[0]}…{rewards[-1]}"
    else:
        reward_str = str(rewards)

    return f"c{case_id}: {method}\nest={est}, {wmode}\nr={reward_str}"


def resolve_plot_colors(n_cases: int) -> list[str] | None:
    """Resolve the configured colour setting into one colour per case."""
    if PLOT_COLORS is None:
        return None

    if isinstance(PLOT_COLORS, str):
        return [PLOT_COLORS] * n_cases

    if isinstance(PLOT_COLORS, (list, tuple, np.ndarray)):
        colors = list(PLOT_COLORS)
        if len(colors) != n_cases:
            sys.exit(
                f"[ERROR] PLOT_COLORS has {len(colors)} entries but there are {n_cases} selected cases."
            )
        return colors

    sys.exit(
        "[ERROR] PLOT_COLORS must be None, a single matplotlib colour string, "
        "or a list/tuple of one colour per case."
    )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_stats(values: np.ndarray, confidence: float = 0.95) -> dict:
    n = int(len(values))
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

def plot_line(
    run_root: Path,
    case_ids: list[int],
    labels: list[str],
    colors: list[str] | None,
    show_std_band: bool,
    output_path: str | None,
    show: bool,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    summary: list[dict] = []
    plotted_any = False

    for idx, case_id in enumerate(case_ids):
        case_dir = resolve_case_dir(run_root, case_id)
        if case_dir is None:
            print(f"[WARN] Skipping case {case_id}: folder not found")
            continue

        csv_files, layout = find_case_csv_files(case_dir)
        if not csv_files:
            print(f"[WARN] Skipping case {case_id}: no CSV files found")
            continue

        runs: list[np.ndarray] = []
        iterations_ref: Optional[np.ndarray] = None

        for csv_file in csv_files:
            try:
                iterations, rmse_values = get_rmse_series(csv_file, case_id)
                if iterations_ref is None:
                    iterations_ref = iterations
                elif not np.array_equal(iterations_ref, iterations):
                    raise ValueError(f"Iteration columns do not match in {csv_file.name}")
                runs.append(rmse_values)
            except Exception as exc:
                print(f"[WARN] Skipping {csv_file}: {exc}")

        if not runs or iterations_ref is None:
            print(f"[WARN] Skipping case {case_id}: no valid runs")
            continue

        runs_array = np.vstack(runs)
        mean_rmse = runs_array.mean(axis=0)
        std_rmse = runs_array.std(axis=0)

        line_color = None if colors is None else colors[idx]
        ax.plot(
            iterations_ref,
            mean_rmse,
            marker="o",
            label=str(labels[idx]),
            color=line_color,
            linewidth=2,
            markersize=6,
        )

        if show_std_band:
            ax.fill_between(
                iterations_ref,
                mean_rmse - std_rmse,
                mean_rmse + std_rmse,
                alpha=0.2,
                color=line_color,
            )

        n_ground_truths = count_ground_truths(csv_files) if layout == "new" else np.nan
        seeds_per_ground_truth = (
            int(len(csv_files) / n_ground_truths)
            if layout == "new" and n_ground_truths > 0
            else np.nan
        )

        summary.append(
            {
                "case": case_id,
                "label": labels[idx],
                "layout": layout,
                "n_runs": runs_array.shape[0],
                "n_ground_truths": n_ground_truths,
                "seeds_per_ground_truth": seeds_per_ground_truth,
                "final_mean_rmse": mean_rmse[-1],
                "final_std_rmse": std_rmse[-1],
            }
        )
        plotted_any = True

    if not plotted_any:
        print("[ERROR] No valid cases were plotted for the line chart.")
        plt.close(fig)
        return

    ax.set_xlabel("Iteration", fontsize=LINE_FONT_SIZE_LABEL)
    ax.set_ylabel("RMSE", fontsize=LINE_FONT_SIZE_LABEL)
    ax.set_title("Average RMSE by iteration across all runs", fontsize=LINE_FONT_SIZE_TITLE)
    ax.tick_params(axis="both", labelsize=LINE_FONT_SIZE_TICK)
    ax.grid(True, alpha=0.3)
    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=LINE_FONT_SIZE_LEGEND,
    )

    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"[INFO] Line figure saved to: {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    summary_df = pd.DataFrame(summary).sort_values("case")
    print("\nLine-plot summary:")
    print(summary_df.to_string(index=False))


def plot_bar(
    labels: list[str],
    means: list[float],
    errors: list[float],
    error_type: str,
    case_ids: list[int],
    stats_list: list[dict],
    colors: list[str] | None,
    output_path: str | None,
    show: bool,
) -> None:
    n_bars = len(labels)
    x = np.arange(n_bars)
    bar_width = max(0.35, min(0.6, 6 / n_bars))

    fig_w = max(7, n_bars * 1.4)
    fig, ax = plt.subplots(figsize=(fig_w, 6))

    bar_colors = colors if colors is not None else plt.cm.tab10(np.linspace(0, 0.9, n_bars))

    bars = ax.bar(
        x,
        means,
        width=bar_width,
        yerr=errors,
        capsize=6,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.8,
        error_kw={"elinewidth": 1.5, "ecolor": "black"},
        zorder=3,
    )

    for bar, mean_val, err_val in zip(bars, means, errors):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + err_val + (max(means) * 0.01 if means else 0.0),
            f"{mean_val:.4f}",
            ha="center",
            va="bottom",
            fontsize=BAR_FONT_SIZE_BAR_TEXT,
            color="#333333",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([str(label) for label in labels], fontsize=BAR_FONT_SIZE_TICK)
    ax.set_ylabel("RMSE (final iteration)", fontsize=BAR_FONT_SIZE_LABEL)
    ax.set_xlabel("Case", fontsize=BAR_FONT_SIZE_LABEL)

    error_label = "±std" if error_type == "std" else "±95% CI"
    ax.set_title(
        f"Mean RMSE at Final Iteration [{error_label}]",
        fontsize=BAR_FONT_SIZE_TITLE,
        pad=12,
    )

    ax.tick_params(axis="y", labelsize=BAR_FONT_SIZE_TICK)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    print("\n" + "=" * 72)
    print(f"{'Case':<12} {'n':>5} {'Mean':>10} {'Std':>10} {'95% CI'}")
    print("-" * 72)
    for cid, s in zip(case_ids, stats_list):
        ci_str = f"[{s['mean'] - s['ci_half']:.4f}, {s['mean'] + s['ci_half']:.4f}]"
        print(f"case_{cid:<7} {s['n']:>5} {s['mean']:>10.4f} {s['std']:>10.4f}  {ci_str}")
    print("=" * 72 + "\n")

    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"[INFO] Bar figure saved to: {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Validation / orchestration
# ---------------------------------------------------------------------------

def validate_config(discovered_cases: list[int]) -> tuple[list[int], list[str]]:
    if PLOT_MODE not in {"line", "bar", "both"}:
        sys.exit(f"[ERROR] PLOT_MODE must be 'line', 'bar', or 'both', got: {PLOT_MODE!r}")

    if ERROR_TYPE not in {"std", "ci"}:
        sys.exit(f"[ERROR] ERROR_TYPE must be 'std' or 'ci', got: {ERROR_TYPE!r}")

    if not (0 < CONFIDENCE < 1):
        sys.exit(f"[ERROR] CONFIDENCE must be between 0 and 1, got: {CONFIDENCE}")

    case_ids = CASES if CASES is not None else discovered_cases
    if not case_ids:
        sys.exit("[ERROR] No cases selected.")

    missing = [case_id for case_id in case_ids if case_id not in discovered_cases]
    if missing:
        sys.exit(f"[ERROR] Case IDs not found: {missing}. Available: {discovered_cases}")

    if LABELS is not None:
        if len(LABELS) != len(case_ids):
            sys.exit(
                f"[ERROR] LABELS has {len(LABELS)} entries but CASES has {len(case_ids)} entries."
            )
        labels = LABELS
    else:
        labels = [None] * len(case_ids)  # type: ignore[assignment]

    return list(case_ids), list(labels) if LABELS is not None else []


def build_labels(run_root: Path, case_ids: list[int]) -> list[str]:
    if LABELS is not None:
        return [str(x) for x in LABELS]

    built: list[str] = []
    for case_id in case_ids:
        case_dir = resolve_case_dir(run_root, case_id)
        cfg = load_config(case_dir) if case_dir is not None else {}
        built.append(auto_label(cfg, case_id))
    return built


def main() -> None:
    run_root, tmpdir = open_run_dir(SOURCE)
    try:
        discovered_cases = list_cases(run_root)
        if not discovered_cases:
            sys.exit(f"[ERROR] No case folders found in: {run_root}")

        case_ids, _ = validate_config(discovered_cases)
        labels = build_labels(run_root, case_ids)
        colors = resolve_plot_colors(len(case_ids))

        if PLOT_MODE in {"line", "both"}:
            plot_line(
                run_root=run_root,
                case_ids=case_ids,
                labels=labels,
                colors=colors,
                show_std_band=SHOW_STD_BAND,
                output_path=LINE_OUTPUT,
                show=LINE_SHOW,
            )

        if PLOT_MODE in {"bar", "both"}:
            means: list[float] = []
            errors: list[float] = []
            stats_list: list[dict] = []
            valid_case_ids: list[int] = []
            valid_labels: list[str] = []

            for case_id, label in zip(case_ids, labels):
                case_dir = resolve_case_dir(run_root, case_id)
                if case_dir is None:
                    print(f"[WARN] Skipping case {case_id}: folder not found")
                    continue

                print(f"[INFO] Loading case_{case_id} ...", end=" ", flush=True)
                values = collect_final_rmse(case_dir, case_id)
                if len(values) == 0:
                    print("no RMSE data found — skipping.")
                    continue

                stats_dict = compute_stats(values, confidence=CONFIDENCE)
                stats_list.append(stats_dict)
                valid_case_ids.append(case_id)
                valid_labels.append(label)
                means.append(stats_dict["mean"])
                errors.append(stats_dict["std"] if ERROR_TYPE == "std" else stats_dict["ci_half"])

                print(
                    f"n={stats_dict['n']}, mean={stats_dict['mean']:.4f}, "
                    f"std={stats_dict['std']:.4f}, 95%CI±{stats_dict['ci_half']:.4f}"
                )

            if not valid_labels:
                sys.exit("[ERROR] No valid data collected for the bar chart.")

            valid_colors = (
                [colors[case_ids.index(case_id)] for case_id in valid_case_ids]
                if colors is not None else None
            )

            plot_bar(
                labels=valid_labels,
                means=means,
                errors=errors,
                error_type=ERROR_TYPE,
                case_ids=valid_case_ids,
                stats_list=stats_list,
                colors=valid_colors,
                output_path=BAR_OUTPUT,
                show=BAR_SHOW,
            )
    finally:
        if tmpdir is not None:
            tmpdir.cleanup()


if __name__ == "__main__":
    main()