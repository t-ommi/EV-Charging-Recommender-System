import csv
import os

import numpy as np
import pandas as pd

from try7.preferences.estimators import generate_estimators
from try7.preferences.routes_handling import remove_duplicate_routes, normalise_routes, \
    generate_choices, route_choice, import_routes_df


def predict(routes: np.ndarray, routes_id: np.ndarray, estimator: dict, top_k: int = 3) -> np.ndarray:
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


def evaluation_one(route_chosen, route_choices, route_choices_id,
estimators, rewards=(5, 3, 1), iteration: int = None):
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

        for rank, rid in enumerate(ranked_ids):
            if int(rid) == route_chosen and rank < len(rewards):
                if iteration is None: # cumulative mode: add reward directly to the running total
                    est["success"] += rewards[rank]
                else: # running average mode: fold reward into the mean without storing history
                    est["success"] = ((est["success"] * iteration) + rewards[rank]) / (iteration + 1)
                break # each estimator can only receive one reward per iteration
    return estimators

def preference_elicitation_fixed(iterations, routes, routes_ids, estimators, num_choices,
                                 routes_df=None, rewards=(5, 3, 1),
                                 lower_is_better=None,
                                 export_weight_vector=None, random=True, seed=42,manual=True,export_file=None,selection=(False,100)):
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
    iterations : int
        Number of elicitation rounds to run.
    routes : array of shape (n_routes, n_features)
        Raw route feature matrix. Duplicates are removed and values are normalised.
    routes_ids
        Route ID array
    estimators
        The estimator ensemble.
    num_choices : int
        Number of routes to present to the user per iteration.
    routes_df : pd.DataFrame or None
        DataFrame indexed by route ID for human-readable display.
    rewards
        Ranked reward values. The length also determines how many predicted ranks are eligible for a reward.
    lower_is_better
        Per-feature direction flag.
        ``True`` inverts that column so that lower raw values map to higher normalised scores
        (e.g., cost, travel time).
        ``None`` treats all features as higher-is-better.
    export_weight_vector : np.ndarray of shape (n_features,) or None
        Ground-truth weight vector for display or automatic simulation.
    random : bool
        Choice-set selection strategy.
        ``True`` samples non-best routes randomly; ``False`` selects greedily.
    seed : int
        Base RNG seed. Iteration ``i`` uses ``seed`` + ``i``.
    manual : bool
        ``True`` for interactive user input; ``False`` to simulate with ``export_weight_vector``.
    export_file : str
        Export file path.
    selection : tuple(bool, int)
        A selection strategy for estimators when calculating the aggregate weight vector.
        selection[0] - if true, uses the k highest scoring estimators. Else, false uses the highest scoring estimator and estimators within k% of highest.
        selection[1] - k

    Returns
    -------
    aggregated_w_vector: np.ndarray of shape (n_features,)
        The final aggregated weight vector after all iterations, as returned by `calc_aggregated_weight_vector`.
    """

    # Remove duplicate routes
    routes, routes_ids = remove_duplicate_routes(routes, routes_ids)
    routes_df = routes_df.loc[routes_ids]
    # Normalise
    routes_norm = normalise_routes(routes, lower_is_better)


    for i in range(iterations):
        # recompute the aggregated vector each round as estimator scores change
        aggregated_weights = calc_aggregated_weight_vector(estimators,selection)

        best_route_idx, other_route_idx = generate_choices(routes_norm, aggregated_weights, num_choices, random, seed + i) # seed + i ensures each iteration gets a different random choice set
        chosen_id, chosen_idx = route_choice(best_route_idx, other_route_idx,routes_ids,routes,routes_norm,ground_truth=export_weight_vector,predicted_w_vector = aggregated_weights,manual =manual,routes_df=routes_df)

        # reconstruct the displayed subset so evaluation sees the same routes the user saw
        display_indices = [best_route_idx] + list(np.atleast_1d(other_route_idx))
        chosen_norm = routes_norm[display_indices]
        chosen_ids = routes_ids[display_indices]

        evaluation_one(chosen_id, chosen_norm, chosen_ids, estimators,
                             rewards, i)
        best_est = best_estimator(estimators)

        if i+1 == iterations:
            print("\nBest estimator so far:")
            print(f"Score: {best_est['success']:.4f}")
            print(f"Weights: {np.round(best_est['weights'], 4)}")
            print(f"Iteration: {i}")
            print(export_weight_vector)
        # # ---- EXPORT CSV HERE ----
        # filename = f"iteration_{i}_routes.csv"
        #
        # # Compute aggregated utility for ALL routes, not only top_k
        # all_total_utility = np.zeros(routes_norm.shape[0], dtype=float)
        # for est in estimators:
        #     fitness = max(est["success"], 0)
        #     all_total_utility += fitness * calc_all_route_utility(routes_norm, est)
        #
        # export_df = routes_original_df.copy()
        # export_df["aggregated_utility"] = all_total_utility
        #
        # # Optional: utility from a specific weight vector
        # if export_weight_vector is not None:
        #     export_df["given_weight_utility"] = calc_utility_for_weight_vector(
        #         routes_norm, export_weight_vector
        #     )
        #
        # export_df.to_csv(filename, index=True)
        # #--------------------------


    # final call recomputes and returns the aggregated vector after all rounds
    return calc_aggregated_weight_vector(estimators,selection)

def calc_aggregated_weight_vector(estimators,selection):
    """
    Compute the fitness-weighted average of all or a selection of estimator weight vectors.

    Each estimator contributes to the aggregate in proportion to its ``"success"``
    score (clamped to zero for negative values). The result is the ensemble's
    current best estimate of the user's latent preference weights.

    Parameters
    ----------
    estimators : list of dict
        The full estimator ensemble.
    selection : tuple(bool,int)
        A selection strategy.
        selection[0] - if true, uses the k highest scoring estimators. Else, false uses the highest scoring estimator and estimators within k% of highest.
        selection[1] - k

    Returns
    -------
    aggregated_w_vector: np.ndarray of shape (n_features,)
        The fitness-weighted aggregate weight vector.
    """
    if selection[0]:
        # Top-k mode: pick the k highest-scoring estimators
        scores = np.array([est["success"] for est in estimators])
        top_k_indices = np.argsort(scores)[::-1][:selection[1]]
        selected = [estimators[i] for i in top_k_indices]
    else:
        # Threshold mode: pick the best estimator plus any within k% of its score
        scores = np.array([est["success"] for est in estimators])
        best_score = scores.max()
        threshold = best_score * (1 - selection[1] / 100)
        selected = [est for est, score in zip(estimators, scores) if
                    score >= threshold]

    effective_weights = np.zeros_like(selected[0]["weights"])  # initialise to zero, matching the weight vector shape
    total_fitness = 0

    for est in estimators:
        fitness = max(est["success"], 0) # clamp negative scores to zero so poor estimators don't pull the vector in the wrong direction
        effective_weights += fitness * est["weights"]
        total_fitness += fitness

    if total_fitness > 0:
        # normalise by total fitness to produce a weighted average rather than a weighted sum
        effective_weights /= total_fitness

    return effective_weights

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

def export_data(file, iteration, row, value):
    row_map = {
        "gt_vector": 1,
        "gt_route": 2,
        "agg_vector": 3,
        "agg_route": 4,
        "best_vector": 5,
        "RMSE": 6
    }

    if row not in row_map:
        raise ValueError(f"Invalid row name: {row}")

    # Initialize file if it doesn't exist
    if not os.path.exists(file):
        data = [
            ["iterations"],
            ["gt_vector"],
            ["gt_route"],
            ["agg_vector"],
            ["agg_route"],
            ["best_vector"],
            ["RMSE"],
        ]
    else:
        with open(file, "r", newline="") as f:
            data = list(csv.reader(f))

    header = data[0]

    # 🔹 Add new iteration columns if needed
    while len(header) <= iteration:
        header.append(str(len(header)))  # next iteration number

        # Expand all rows to match new column
        for i in range(1, len(data)):
            data[i].append("")

    # Get indices
    row_idx = row_map[row]
    col_idx = iteration  # col 0 = label

    # Write value
    data[row_idx][col_idx] = str(value)

    # Save back
    with open(file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(data)

if __name__ == '__main__':
    set_estimators = generate_estimators(42, 4, 50, True)

    route_df = import_routes_df("../../route_folder/sougla.csv")
    routes_list = route_df.to_numpy()
    route_ids = route_df.index.to_numpy()

    top_routes = preference_elicitation_fixed(
        25, routes_list, route_ids,
        set_estimators, 5,
        routes_df=route_df,
        lower_is_better=[True, True, True, True],
        rewards=(8, 4, 0, -4, -8),
        export_weight_vector=np.array([0.7, 0.1, 0.2, 0.0]),
        random=True, seed=42,manual=False
    )
