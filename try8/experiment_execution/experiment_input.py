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
    lambda x: tuple(ast.literal_eval(x)) if pd.notna(
        x) and x != 'NULL' else None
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
            df = pd.DataFrame([pred_weights], columns=[f"pred_weight_{i}" for i in range(len(pred_weights))])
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

def run_experiments(experiment_cases, replications: int, output_root: str = "experiment_runs"):
    """
    Create one timestamped directory per execution of the experiment runner.
    Inside it, create one folder per case ID containing:
      - config.json with the case configuration
      - replication_XXX.csv for each replication
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_root) / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    run_config = {
        "timestamp": timestamp,
        "replications": replications,
        "num_cases": len(experiment_cases),
        "case_ids": [case["id"] for case in experiment_cases],
    }
    _write_json(run_dir / "run_config.json", run_config)

    for case in experiment_cases:
        method = case['method']
        seed = case['seed']
        case_id = case['id']

        case_dir = run_dir / str(case_id)
        case_dir.mkdir(parents=True, exist_ok=True)

        _write_json(
            case_dir / "config.json",
            {
                "case_id": case_id,
                "method": method,
                "seed": seed,
                "replications": replications,
                "case": case,
            },
        )

        # Estimator Parameters
        est_params = {
            "num_est": case['n_estimators'],
            "selection": (case['est_method'], case['est_value']),
            "w_vector_params": {
                "weight_mode": case['weight_mode'],
                "w_vector_size": case['w_vector_size'],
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

        for replication_idx in range(replications):
            print(f"Running case {case_id}, replication {replication_idx}")
            rng = default_rng(seed + replication_idx)
            ground_truth = rng.dirichlet(np.ones(est_params["w_vector_params"]["w_vector_size"]))

            replication_csv = case_dir / f"replication_{replication_idx:03d}.csv"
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
                    seed=42,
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
                    seed=42,
                )
            elif method == "improved_evolutionary":
                raise NotImplementedError("'improved_evolutionary' has not been implemented yet.")
            else:
                raise ValueError(
                    "Method must be either 'fixed' or 'evolutionary' or 'improved_evolutionary'"
                )

            # Fallback: if the underlying method did not write the CSV itself, save the returned object.
            if not replication_csv.exists():
                _save_replication_csv(pred_weights, replication_csv, ground_truth)

    print(f"Experiment run saved to: {run_dir.resolve()}")
    return run_dir


if __name__ == '__main__':
    file = "experiment_parameters.csv"
    exp_cases = read_experiment_cases(file)
    repl = 5

    run_experiments(exp_cases, repl)
