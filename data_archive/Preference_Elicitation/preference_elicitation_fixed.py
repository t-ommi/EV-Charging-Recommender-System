import csv
import os

import numpy as np
import pandas as pd

from try8.experiment_execution.experiment_output import export
from try8.preferences.estimators import generate_estimators, \
    aggregate_weight_vector
from try8.preferences.routes_handling import remove_duplicate_routes, \
    normalise_routes, generate_choices, route_choice, import_routes_df, \
    best_route_from_weights


def predict(routes: np.ndarray, routes_id: np.ndarray, estimator: dict,
top_k: int = 3) -> np.ndarray:
    """
    Given an estimator, predict the estimator's best route with its utility function

    Scores every route by computing the dot product of its feature vector with the
    estimator's weight vector.
    Then returns the IDs of the ``top_k`` highest-scoring routes.

    Parameters
    ----------
    routes: np.ndarray of shape (n_routes, n_features)
        All candidate routes normalised feature matrix
    routes_id: np.ndarray of shape (n_routes,)
        Unique route id
    estimator: dict
        A single estimator containing "weights" key with an array of shape (n_features,)
    top_k: int
        Number of top-ranked routes IDs to return

    Returns
    -------
    ranked_ids: np.ndarray of shape (top_k,)
        The IDs of the top-ranked routes, ordered from highest to lowest predicted utility.
    """
    routes_utility = routes @ estimator["weights"]
    ranked_pos = np.argsort(routes_utility)[::-1]

    # map positions → route_id
    ranked_ids = routes_id[ranked_pos]

    return ranked_ids[:top_k]


def evaluation_one(route_chosen, route_choices, route_choices_id, estimators,
rewards=(5, 3, 1), iteration: int = None):
    """
    Score estimators using a rank-based reward scheme

    For each estimator, the function checks whether its predicted ranking places
    the user-chosen route within the top 'len(rewards)' positions. Estimators
    that rank the chosen route at position ``k`` receive ``rewards[k]`` points.

    Two scoring modes are available:
        Cumulative (``iteration=None``): the reward is added directly to ``"success"``.
        Running average (``iteration`` is an ``int``): the score is updated as a running mean

    Parameters
    ----------
    route_chosen : int or float
        The route ID selected.
    route_choices : np.ndarray of shape (k, n_features)
        Normalised feature matrix of the routes shown to the user at this iteration.
    route_choices_id : np.ndarray of shape (k, )
        Route IDs
    estimators : list of dict
        The full list of estimators
    rewards : tuple of int or float
        Reward values indexed by rank.
        The length of ``rewards`` also determines how many ranks are eligible for a reward.
    iteration: int or None
        Current iteration index (0-based).

    Returns
    -------
    estimators: list of dictionaries
        The updated estimator list.
    """
    top_k = len(rewards)
    route_chosen = int(route_chosen)

    for est in estimators:
        # predict the top_k routes this estimator would have ranked highest
        ranked_ids = predict(route_choices, route_choices_id, est, top_k=top_k)

        reward = 0.0
        for rank, rid in enumerate(ranked_ids):
            if int(rid) == route_chosen and rank < len(rewards):
                reward = rewards[rank]
                break  # each estimator can only receive one reward per iteration

        if iteration is None:  # cumulative mode: add reward directly to the running total
            est["success"] += reward
        else:  # running average mode: fold reward (including zeros) into the mean
            est["success"] = ((est["success"] * iteration) + reward) / (iteration + 1)
    return estimators


def preference_elicitation_fixed(routes: dict, estimators_params: dict,
route_selection_params: dict, experiment_params: dict, seed: int = 42):
    """
    Run the iterative preference elicitation loop for a fixed number of rounds.

    At each iteration, the function:
        * Computes the ensemble's current aggregated weight vector.
        * Generates a choice set via `generate_choices`.
        * Presents the choice to the user (or simulation) via `route_choice`.
        * Updates all estimator scores via `evaluation_one` using running-average mode.
        * Prints the best-performing estimator's current weights and score.

    Each iteration uses a distinct RNG seed (``seed`` + ``i``) to avoid correlated choice sets across rounds.

    Parameters
    ----------
    routes : dict
        Dictionary containing all route information
        - "routes_ids" : array
            Route ID array
        - "routes_matrix" : array (n_routes, n_features)
            Raw route feature matrix
        - "routes_df" : pd.DataFrame
            DataFrame indexed by route ID"
        - "lower_is_better" : tuple[bool]
            Per-feature direction flag.
            ``True`` inverts that column so that lower raw values map to higher normalised scores
            (e.g., cost, travel time).
            ``None`` treats all features as higher-is-better.
    estimators_params : dict
        Configuration dictionary with the following required keys:
        - "num_est" : int
            Number of estimators to generate.
        - "w_vector_params" : dict
            Parameter dictionary passed to ``sample_weight_vector``.
        - selection : tuple(bool, int)
            A selection strategy for estimators when calculating the aggregate weight vector.
                selection[0] - if true, uses the k highest scoring estimators. Else, false uses the highest scoring estimator and estimators within k% of highest.
                selection[1] - k
    route_selection_params : dict
        - iterations : int
            Number of elicitation rounds to run.
        - num_choices : int
            Number of routes to present to the user per iteration.
        - rewards
            Ranked reward values. The length also determines how many predicted ranks are eligible for a reward.
        - random : bool
            Choice-set selection strategy.
            ``True`` samples non-best routes randomly; ``False`` selects greedily.
    experiment_params : dict
        - export_weight_vector : np.ndarray of shape (n_features,) or None
            Ground-truth weight vector for display or automatic simulation.
        - manual : bool
            ``True`` for interactive user input; ``False`` to simulate with ``export_weight_vector``.
        - export_file : str
            Export file path.
    seed : int
        Base RNG seed. Iteration ``i`` uses ``seed`` + ``i``.

    Returns
    -------
    aggregated_w_vector: np.ndarray of shape (n_features,)
        The final aggregated weight vector after all iterations, as returned by `calc_aggregated_weight_vector`.
    """

    # Remove duplicate routes
    routes["routes_matrix"], routes["routes_ids"] = remove_duplicate_routes(
    routes=routes)
    routes["routes_df"] = routes["routes_df"].loc[routes["routes_ids"]]
    # Normalise
    routes_norm = normalise_routes(routes=routes)

    estimators = generate_estimators(seed=seed,
                                     estimator_params=estimators_params)

    predicted_weights = aggregate_weight_vector(estimators=estimators,
                                                estimator_params=estimators_params)

    for i in range(route_selection_params["iterations"]):
        # recompute the aggregated vector each round as estimator scores change

        best_route_idx, other_route_idx = generate_choices(
        routes_matrix=routes_norm, aggregated_weights=predicted_weights,
        route_selection_params=route_selection_params,
        seed=seed + i)  # seed + i ensures each iteration gets a different random choice set

        chosen_id, chosen_idx = route_choice(best_idx=best_route_idx,
                                             other_idxs=other_route_idx,
                                             routes=routes,
                                             norm_routes=routes_norm,
                                             ground_truth=experiment_params[
                                                 "ground_truth"],
                                             predicted_w_vector=predicted_weights,
                                             manual=experiment_params["manual"])

        # reconstruct the displayed subset so evaluation sees the same routes the user saw
        display_indices = [best_route_idx] + list(
        np.atleast_1d(other_route_idx))
        chosen_norm = routes_norm[display_indices]
        chosen_ids = routes["routes_ids"][display_indices]

        evaluation_one(route_chosen=chosen_id, route_choices=chosen_norm,
                       route_choices_id=chosen_ids, estimators=estimators,
                       rewards=route_selection_params["rewards"], iteration=i)

        #update the predicted weights after evaluating estimators
        predicted_weights = aggregate_weight_vector(estimators=estimators,
                                                    estimator_params=estimators_params)

        ### ------ Experiment Data Exporting ------ ###
        data = data_package(routes,routes_norm,experiment_params,predicted_weights,estimators, chosen_idx)
        export(experiment_params["export_file"], iteration=i+1,data=data)

        ### ------------------------------------------------ ###



    # returns the aggregated vector after all rounds
    return predicted_weights

def best_estimator(estimators):
    """
    Return the estimator with the highest ``"success"`` score.

    Scans the full ensemble and returns the single dictionary whose ``"success"``
    value is maximal.

    Parameters
    ----------
    estimators : list of dict
        The full estimator ensemble.

    Returns
    -------
    best_est: dict
        The estimator dictionary with the maximum ``"success"`` value.
    """

    best_est = max(estimators, key=lambda est: est["success"])
    return best_est

def data_package(routes, routes_norm, experiment_params, predicted_weights, estimators, chosen_idx):
    def as_feature_array(values):
        return np.asarray(values, dtype=float).tolist()

    def route_payload(idx, vector=None):
        payload = {
            "route_id": int(routes["routes_ids"][idx]),
            "features": as_feature_array(routes["routes_matrix"][idx]),
            "norm_features": as_feature_array(routes_norm[idx]),
        }
        if vector is not None:
            payload["vector"] = np.asarray(vector, dtype=float).tolist()
        return payload

    gt_info = None
    if experiment_params["ground_truth"] is not None:
        gt_info = best_route_from_weights(
            experiment_params["ground_truth"],
            routes
        )

    agg_info = best_route_from_weights(predicted_weights, routes)

    best_est = best_estimator(estimators)
    best_info = best_route_from_weights(best_est["weights"], routes)

    data = {
        "gt": (
            route_payload(
                gt_info["idx"],
                vector=experiment_params["ground_truth"]
            )
            if gt_info is not None
            else {
                "vector": None,
                "route_id": None,
                "features": None,
                "norm_features": None,
            }
        ),
        "chosen": route_payload(chosen_idx),
        "agg": route_payload(agg_info["idx"], vector=predicted_weights),
        "best": route_payload(best_info["idx"], vector=best_est["weights"]),
    }

    return data

if __name__ == '__main__':
    est_params = {"num_est": 5000, "selection": (True, 100),
                  "w_vector_params": {"weight_mode": "dirichlet",
                                      "w_vector_size": 4, "ranges": None, }}

    r_selection_params = {"iterations": 25, "num_choices": 5,
                          "rewards": (8, 4, 0, -4, -8), "random": True, }

    exp_params = {"ground_truth": np.array([0.7, 0.1, 0.2, 0.0]),
                  "manual": False, "export_file": "export.csv"}
    route_df = import_routes_df("../../route_folder/sougla.csv")
    routes_list = route_df.to_numpy()
    route_ids = route_df.index.to_numpy()

    route = {"routes_ids": route_ids, "routes_matrix": routes_list,
             "routes_df": route_df,
             "lower_is_better": [True, True, True, True], }

    top_routes = preference_elicitation_fixed(routes=route,
                                              estimators_params=est_params,
                                              route_selection_params=r_selection_params,
                                              experiment_params=exp_params,
                                              seed=42)
