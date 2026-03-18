import numpy as np
import pandas as pd
from numpy.random import default_rng


def generate_estimators(seed, w_vector_size, amount, simplex=True, ranges=None):
    estimators = []
    rng = default_rng(seed)
    for _ in range(amount):
        raw = rng.random(w_vector_size)
        weights = np.empty(w_vector_size, dtype=float)

        if not simplex: #If simplex not used, use the ranges provided
            for j in range(w_vector_size):
                low, high = ranges[j]
                weights[j] = ((high - low) * raw[j]) + low
        else: #If simplex is requested, ignore ranges
            weights = rng.dirichlet(np.ones(w_vector_size))

        estimators.append({"weights": weights, "success": 0, "fail": 0})
    return estimators


def calc_all_route_utility(routes, estimator):
    """
    Given the route parameters and an estimator, calculate the utility for all routes
    Parameters
    ----------
    routes
    estimator

    Returns
    -------
    Array of utility scores for each route
    """
    routes = np.asarray(routes)
    return routes @ estimator["weights"]

def calc_utility(routes, w_vector):
    routes = np.asarray(routes)
    w_vector = np.asarray(w_vector, dtype=float)
    return routes @ w_vector

def predict(routes, routes_id, estimator, top_k=3):
    """
    Given an estimator, predict the estimator's best route with its utility function
    Parameters
    ----------
    routes
    routes_id
    estimator
    top_k

    Returns
    -------
    The ids of the top_k routes
    """
    routes_utility = calc_all_route_utility(routes, estimator)
    ranked_pos = np.argsort(routes_utility)[::-1]

    # map positions → route_id
    ranked_ids = routes_id[ranked_pos]

    return ranked_ids[:top_k]


def evaluation_one_borda(route_chosen, route_choices, route_choices_id,
estimators, rewards=(5, 3, 1), iteration: int = None):
    """
    Give points to estimators that have been able to predict or nearly predict correctly

    Parameters
    ----------
    route_chosen
    route_choices
    route_choices_id
    estimators
    rewards
    iteration

    Returns
    -------

    """
    top_k = len(rewards)
    route_chosen = int(route_chosen)

    for est in estimators:
        ranked_ids = predict(route_choices, route_choices_id, est, top_k=top_k)

        for rank, rid in enumerate(ranked_ids):
            if int(rid) == route_chosen and rank < len(rewards):
                if iteration is None:
                    est["success"] += rewards[rank]
                else:
                    est["success"] = ((est["success"] * iteration) + rewards[
                        rank]) / (iteration + 1)
                break
    return estimators


def generate_choices(routes, aggregated_weights, num_choices=3, random=True, seed=42):
    """
    Select the top_k routes, based on the best estimators where high-performing estimators are weighted more heavily
    Parameters
    ----------
    routes
    aggregated_weights
    num_choices
    random
    seed

    Returns
    -------
    ids of top_k routes, routes parameters, the ranking from aggregated utility, utility score
    """
    rng = default_rng(seed)
    routes = np.asarray(routes, dtype=float)
    total_utility = calc_utility(routes, aggregated_weights)

    best_idx = int(np.argmax(total_utility))
    remaining_idxs = np.delete(np.arange(len(routes)), best_idx)

    if random:
        other_idx = rng.choice(remaining_idxs, size=num_choices - 1,replace=False)
    else:
        sorted_remaining = remaining_idxs[np.argsort(total_utility[remaining_idxs])[::-1]]
        other_idx = sorted_remaining[:num_choices - 1]

    return best_idx, other_idx

def route_choice(best_idx, other_idxs, r_ids, routes, norm_routes, ground_truth, predicted_w_vector, manual,routes_df=None):
    """

    Parameters
    ----------
    routes_df
    best_idx
    other_idxs
    r_ids
    routes
    norm_routes
    ground_truth
    predicted_w_vector
    manual

    Returns
    -------

    """

    routes = np.asarray(routes, dtype=float)
    r_ids = np.asarray(r_ids, dtype=int)
    norm_routes = np.asarray(norm_routes, dtype=float)

    indices = [best_idx] + list(np.atleast_1d(other_idxs))

    # Pre-compute given weight utilities for the displayed routes
    predicted_utilities = None
    ground_truth_utilities = None
    if predicted_w_vector is not None:
        predicted_utilities = calc_utility(norm_routes[indices],predicted_w_vector)
    if ground_truth is not None:
        ground_truth_utilities = calc_utility(norm_routes[indices],ground_truth)


    if manual:
        print("\nRoutes to choose from:\n")

        for i, idx in enumerate(indices, start=1):
            rid = r_ids[idx]
            print(f"[{i}] Route ID: {rid}")
            if routes_df is not None and rid in routes_df.index:
                row = routes_df.loc[rid]
                for col, val in row.items():
                    print(f"    {col}: {val}")
            else:
                print(f"    Values: {routes[idx]}")
            if predicted_utilities is not None:
                print(f"    Predicted Weight Utility: {predicted_utilities[i - 1]:.4f}")
            if ground_truth_utilities is not None:
                print(f"    Ground Truth Utility:     {ground_truth_utilities[i - 1]:.4f}")
            print("-" * 30)

        chosen_id = int(input("Choose a route (route_id): ").strip())
        chosen_idx = indices[np.where(r_ids[indices] == chosen_id)[0][0]]
    else:
        best_local = int(np.argmax(ground_truth_utilities))
        chosen_idx = indices[best_local]
        chosen_id = int(r_ids[chosen_idx])

    return chosen_id, chosen_idx

def preference_elicitation_fixed(iterations, routes, routes_ids, estimators, num_choices,
                                 routes_df=None, rewards=(5, 3, 1),
                                 lower_is_better=None,
                                 export_weight_vector=None, random=True, seed=42,manual=True):
    """
    Loop i times in which algorithm provides k routes for user to select. Evaluates the routes and update the estimators success scores
    Parameters
    ----------
    iterations
    routes
    routes_ids
    estimators
    num_choices
    routes_df
    rewards
    export_weight_vector
    random
    seed
    lower_is_better
    manual

    Returns
    -------
    Finalised ids of top_k routes, routes parameters, the ranking from aggregated utility, utility score
    """

    # Deduplicate
    routes, routes_ids = remove_duplicate_routes(routes, routes_ids)
    routes_df = routes_df.loc[routes_ids]
    # Normalise
    routes_norm = normalise_routes(routes, lower_is_better)


    for i in range(iterations):
        aggregated_weights = calc_aggregated_weight_vector(estimators)

        #chosen_ids, chosen_norm, chosen_pos, route_utilities
        best_route_idx, other_route_idx = generate_choices(routes_norm, aggregated_weights, num_choices, random, seed + i)
        chosen_id, chosen_idx = route_choice(best_route_idx, other_route_idx,routes_ids,routes,routes_norm,ground_truth=export_weight_vector,predicted_w_vector = aggregated_weights,manual =manual,routes_df=routes_df)

        display_indices = [best_route_idx] + list(np.atleast_1d(other_route_idx))
        chosen_norm = routes_norm[display_indices]
        chosen_ids = routes_ids[display_indices]
        evaluation_one_borda(chosen_id, chosen_norm, chosen_ids, estimators,
                             rewards, i)
        best_est = best_estimator(estimators)
        print("\nBest estimator so far:")
        print(f"Score: {best_est['success']:.4f}")
        print(f"Weights: {np.round(best_est['weights'], 4)}")
        print(f"Iteration: {i}")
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

    return calc_aggregated_weight_vector(estimators)


def import_routes(file):
    df = pd.read_csv(file)

    # use route_id as index
    df = df.set_index("route_id")

    routes_matrix = df.to_numpy()  # features only
    route_id = df.index.to_numpy()  # route_id mapping

    return routes_matrix, route_id

def calc_aggregated_weight_vector(estimators):
    effective_weights = np.zeros_like(estimators[0]["weights"])
    total_fitness = 0

    for est in estimators:
        fitness = max(est["success"], 0)
        effective_weights += fitness * est["weights"]
        total_fitness += fitness

    if total_fitness > 0:
        effective_weights /= total_fitness

    print("\nEffective aggregated weight vector:")
    print(np.round(effective_weights, 4))
    return effective_weights

def normalise_routes(routes, lower_is_better=None):
    routes = np.asarray(routes, dtype=float)

    mins = routes.min(axis=0)
    maxs = routes.max(axis=0)

    ranges = maxs - mins
    ranges[ranges == 0] = 1.0

    normalised = (routes - mins) / ranges

    if lower_is_better is not None:
        for i, flag in enumerate(lower_is_better):
            if flag:
                normalised[:, i] = 1 - normalised[:, i]

    return normalised


def remove_duplicate_routes(routes, route_id):
    routes = np.asarray(routes)
    route_id = np.asarray(route_id)

    # unique rows, keep first index
    _, unique_idx = np.unique(routes, axis=0, return_index=True)
    unique_idx = np.sort(unique_idx)

    return routes[unique_idx], route_id[unique_idx]


def import_routes_df(file):
    df = pd.read_csv(file).set_index("route_id")
    return df

def best_estimator(estimators):
    best_est = max(estimators, key=lambda est: est["success"])
    return best_est

if __name__ == '__main__':
    set_estimators = generate_estimators(42, 4, 2500, True)
    weights_est = np.stack(
    [e["weights"] for e in set_estimators])  # shape (amount, w_vector_size)

    route_df = import_routes_df("routes_summary.csv")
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
