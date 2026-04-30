import ast
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.random import default_rng

from try8.preferences.preference_elicitation_fixed import (
    generate_estimators,
    import_routes_df,
    preference_elicitation_fixed,
)
from try8.preferences.preference_elicitation_evolutionary import (
    preference_elicitation_evolutionary,
)


def read_experiment_cases(file):
    df = pd.read_csv(file)

    # Convert rewards string -> tuple
    df['rewards'] = df['rewards'].apply(
        lambda x: tuple(ast.literal_eval(x)) if pd.notna(x) and x != 'NULL' else None
    )

    # Convert lower_is_better string -> list of bools
    df['lower_is_better'] = df['lower_is_better'].apply(
        lambda x: ast.literal_eval(x) if pd.notna(x) and x != 'NULL' else None
    )

    # Convert ranges string -> list of tuples (if present)
    df['ranges'] = df['ranges'].apply(
        lambda x: ast.literal_eval(x) if pd.notna(x) and x != 'NULL' else None
    )

    return df.to_dict(orient='records')


def _json_safe(value):
    """Convert numpy / Path / tuple-heavy objects into JSON-serializable values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    return value


def _write_json(file_path: Path, payload: dict):
    file_path.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")



def _save_replication_csv(pred_weights, csv_path: Path, ground_truth):
    """
    Save the result to CSV even if the elicitation function does not export directly.
    Handles common return shapes: DataFrame, Series, ndarray, list, tuple, dict, scalar.
    """
    if isinstance(pred_weights, pd.DataFrame):
        df = pred_weights.copy()
    elif isinstance(pred_weights, pd.Series):
        df = pred_weights.to_frame(name="value")
    elif isinstance(pred_weights, np.ndarray):
        if pred_weights.ndim == 1:
            df = pd.DataFrame(
                [pred_weights],
                columns=[f"pred_weight_{i}" for i in range(len(pred_weights))],
            )
        else:
            df = pd.DataFrame(pred_weights)
    elif isinstance(pred_weights, dict):
        df = pd.json_normalize(_json_safe(pred_weights))
    elif isinstance(pred_weights, (list, tuple)):
        if pred_weights and all(isinstance(x, dict) for x in pred_weights):
            df = pd.DataFrame([_json_safe(x) for x in pred_weights])
        else:
            df = pd.DataFrame([_json_safe(list(pred_weights))])
    else:
        df = pd.DataFrame([{"result": _json_safe(pred_weights)}])

    # Add ground-truth columns if they are not already present and shapes line up.
    ground_truth = np.asarray(ground_truth)
    for idx, value in enumerate(ground_truth):
        col_name = f"ground_truth_{idx}"
        if col_name not in df.columns:
            df[col_name] = value

    df.to_csv(csv_path, index=False)



def _build_ground_truth_bank(experiment_cases, num_ground_truths: int, ground_truth_seed: int):
    """
    Create a reusable bank of sampled ground truths keyed by w_vector_size.
    Cases with the same weight-vector size will use the same ground truths,
    which keeps comparisons fair across those cases.
    """
    w_vector_sizes = sorted({case['w_vector_size'] for case in experiment_cases})
    ground_truth_bank = {}

    for w_vector_size in w_vector_sizes:
        rng = default_rng(ground_truth_seed + w_vector_size)
        ground_truth_bank[w_vector_size] = [
            rng.dirichlet(np.ones(w_vector_size)) for _ in range(num_ground_truths)
        ]

    return ground_truth_bank



def _write_ground_truth_bank(run_dir: Path, ground_truth_bank: dict, ground_truth_seed: int):
    """
    Persist the sampled ground truths to disk.
    If there is only one weight-vector size, files are written directly under
    run_dir/ground_truths/. If there are multiple sizes, a subfolder is created
    for each size.
    """
    ground_truth_root = run_dir / "ground_truths"
    ground_truth_root.mkdir(parents=True, exist_ok=True)

    multiple_sizes = len(ground_truth_bank) > 1

    for w_vector_size, ground_truths in ground_truth_bank.items():
        size_dir = (
            ground_truth_root / f"w_vector_size_{w_vector_size:03d}"
            if multiple_sizes
            else ground_truth_root
        )
        size_dir.mkdir(parents=True, exist_ok=True)

        for ground_truth_idx, ground_truth in enumerate(ground_truths):
            _write_json(
                size_dir / f"ground_truth_{ground_truth_idx:03d}.json",
                {
                    "ground_truth_index": ground_truth_idx,
                    "w_vector_size": w_vector_size,
                    "ground_truth_seed_base": ground_truth_seed,
                    "weights": ground_truth,
                },
            )



def run_experiments(
    experiment_cases,
    num_ground_truths: int = 10,
    seeds_per_ground_truth: int = 10,
    output_root: str = "experiment_runs",
    ground_truth_seed: int = 10_000,
):
    """
    Create one timestamped directory per execution of the experiment runner.

    Structure:
      run_<timestamp>/
        - run_config.json
        - ground_truths/ground_truth_XXX.json
        - case_<id>/config.json
        - case_<id>/gt_XXX/seed_XXX.csv

    If experiment cases contain multiple weight-vector sizes, ground truths are
    shared within each size group and stored under:
      ground_truths/w_vector_size_<size>/ground_truth_XXX.json
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_root) / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    ground_truth_bank = _build_ground_truth_bank(
        experiment_cases=experiment_cases,
        num_ground_truths=num_ground_truths,
        ground_truth_seed=ground_truth_seed,
    )
    _write_ground_truth_bank(run_dir, ground_truth_bank, ground_truth_seed)

    run_config = {
        "timestamp": timestamp,
        "num_cases": len(experiment_cases),
        "num_ground_truths": num_ground_truths,
        "seeds_per_ground_truth": seeds_per_ground_truth,
        "total_runs_per_case": num_ground_truths * seeds_per_ground_truth,
        "total_runs": len(experiment_cases) * num_ground_truths * seeds_per_ground_truth,
        "ground_truth_seed": ground_truth_seed,
        "w_vector_sizes": sorted(ground_truth_bank.keys()),
        "ground_truths_shared_within_w_vector_size": True,
        "case_ids": [case["id"] for case in experiment_cases],
    }
    _write_json(run_dir / "run_config.json", run_config)

    for case in experiment_cases:
        method = case['method']
        base_method_seed = case['seed']
        case_id = case['id']
        w_vector_size = case['w_vector_size']

        case_dir = run_dir / f"case_{case_id}"
        case_dir.mkdir(parents=True, exist_ok=True)

        multiple_sizes = len(ground_truth_bank) > 1
        ground_truth_path_template = (
            f"ground_truths/w_vector_size_{w_vector_size:03d}/ground_truth_{{ground_truth_idx:03d}}.json"
            if multiple_sizes
            else "ground_truths/ground_truth_{ground_truth_idx:03d}.json"
        )

        _write_json(
            case_dir / "config.json",
            {
                "case_id": case_id,
                "method": method,
                "base_method_seed": base_method_seed,
                "num_ground_truths": num_ground_truths,
                "seeds_per_ground_truth": seeds_per_ground_truth,
                "w_vector_size": w_vector_size,
                "ground_truth_path_template": ground_truth_path_template,
                "case": case,
            },
        )

        # Estimator Parameters
        est_params = {
            "num_est": case['n_estimators'],
            "selection": (case['est_method'], case['est_value']),
            "w_vector_params": {
                "weight_mode": case['weight_mode'],
                "w_vector_size": w_vector_size,
                "ranges": case['ranges'],
            },
        }

        # Route Parameters
        route_df = import_routes_df(case['routes_file'])
        route_matrices = route_df.to_numpy()
        route_ids = route_df.index.to_numpy()

        route = {
            "routes_ids": route_ids,
            "routes_matrix": route_matrices,
            "routes_df": route_df,
            "lower_is_better": case['lower_is_better'],
        }

        # Route Selection Parameters
        r_selection_params = {
            "iterations": case['iterations'],
            "num_choices": case['num_choices'],
            "rewards": case['rewards'],
            "random": case['random'],
        }

        case_ground_truths = ground_truth_bank[w_vector_size]

        for ground_truth_idx, ground_truth in enumerate(case_ground_truths):
            gt_dir = case_dir / f"gt_{ground_truth_idx:03d}"
            gt_dir.mkdir(parents=True, exist_ok=True)

            for seed_idx in range(seeds_per_ground_truth):
                method_seed = base_method_seed + ground_truth_idx * seeds_per_ground_truth + seed_idx
                replication_csv = gt_dir / f"seed_{seed_idx:03d}.csv"
                replication_meta = gt_dir / f"seed_{seed_idx:03d}_meta.json"

                print(
                    f"Running case {case_id}, ground truth {ground_truth_idx}, seed {seed_idx} "
                    f"(method seed={method_seed})"
                )

                exp_params = {
                    "ground_truth": ground_truth,
                    "manual": False,
                    "export_file": str(replication_csv),
                }

                if method == "fixed":
                    pred_weights = preference_elicitation_fixed(
                        routes=route,
                        estimators_params=est_params,
                        route_selection_params=r_selection_params,
                        experiment_params=exp_params,
                        seed=method_seed,
                    )
                elif method == "evolutionary":
                    evolution_params = {
                        "random_perc": case['random_perc'],
                        "fail_thresh": case['fail_threshold'],
                    }

                    pred_weights = preference_elicitation_evolutionary(
                        routes=route,
                        estimators_params=est_params,
                        route_selection_params=r_selection_params,
                        experiment_params=exp_params,
                        evolutionary_params=evolution_params,
                        seed=method_seed,
                    )
                elif method == "improved_evolutionary":
                    raise NotImplementedError("'improved_evolutionary' has not been implemented yet.")
                else:
                    raise ValueError(
                        "Method must be either 'fixed' or 'evolutionary' or 'improved_evolutionary'"
                    )

                # Fallback: if the underlying method did not write the CSV itself,
                # save the returned object.
                if not replication_csv.exists():
                    _save_replication_csv(pred_weights, replication_csv, ground_truth)

                _write_json(
                    replication_meta,
                    {
                        "case_id": case_id,
                        "method": method,
                        "ground_truth_index": ground_truth_idx,
                        "seed_index": seed_idx,
                        "method_seed": method_seed,
                        "output_file": replication_csv.name,
                    },
                )

    print(f"Experiment run saved to: {run_dir.resolve()}")
    return run_dir


if __name__ == '__main__':
    file = "evo_params_single.csv"
    exp_cases = read_experiment_cases(file)

    run_experiments(
        experiment_cases=exp_cases,
        num_ground_truths=10,
        seeds_per_ground_truth=10,
    )
