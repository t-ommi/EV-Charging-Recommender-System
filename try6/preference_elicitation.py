import numpy as np
import pandas as pd
from numpy.random import default_rng


def generate_estimators(seed, w_vector_size, amount, simplex=True, ranges=None):
    estimators = []
    rng = default_rng(seed)
    for _ in range(amount):
        raw = rng.random(w_vector_size)
        weights = np.empty(w_vector_size, dtype=float)

        if not simplex:
            for j in range(w_vector_size):
                low, high = ranges[j]
                weights[j] = ((high - low) * raw[j]) + low
        else:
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

def calc_utility_for_weight_vector(routes, weight_vector):
    routes = np.asarray(routes)
    weight_vector = np.asarray(weight_vector, dtype=float)
    return routes @ weight_vector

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

    for est in estimators:
        ranked_ids = predict(route_choices, route_choices_id, est, top_k=top_k)

        for rank, rid in enumerate(ranked_ids):
            if rid == route_chosen and rank < len(rewards):
                if iteration is None:
                    est["success"] += rewards[rank]
                else:
                    est["success"] = ((est["success"] * iteration) + rewards[
                        rank]) / (iteration + 1)
                break
    return estimators


def route_selection(routes, routes_ids, estimators, top_k=3, random=True, seed=42):
    """
    Select the top_k routes, based on the best estimators where high-performing estimators are weighted more heavily
    Parameters
    ----------
    routes
    routes_ids
    estimators
    top_k
    random
    seed

    Returns
    -------
    ids of top_k routes, routes parameters, the ranking from aggregated utility, utility score
    """
    routes = np.asarray(routes)
    routes_ids = np.asarray(routes_ids)
    total_utility = np.zeros(routes.shape[0], dtype=float)

    for est in estimators:
        fitness = max(est["success"], 0)  # + 1
        total_utility += (fitness * calc_all_route_utility(routes, est))


    ranked_all = np.argsort(total_utility)[::-1]

    if not random:
        ranked_pos = ranked_all[:top_k]
    else:
        rng = np.random.default_rng(seed)

        # always keep the best route
        best_pos = ranked_all[0]

        # remaining candidate positions
        remaining_pos = ranked_all[1:]

        n_random = min(top_k - 1, len(remaining_pos))

        if n_random > 0:
            random_pos = rng.choice(remaining_pos, size=n_random, replace=False)
            ranked_pos = np.concatenate(([best_pos], random_pos))
        else:
            ranked_pos = np.array([best_pos])

    selected_ids = routes_ids[ranked_pos]
    selected_routes = routes[ranked_pos]

    return selected_ids, selected_routes, ranked_pos, total_utility[ranked_pos]


def evaluation(iterations, routes_norm, routes_ids, estimators, top_k,
routes_original_df, rewards=(5, 3, 1), export_weight_vector=None, random = True, seed=42):
    """
    Loop i times in which algorithm provides k routes for user to select. Evaluates the routes and update the estimators success scores
    Parameters
    ----------
    iterations
    routes_norm
    routes_ids
    estimators
    top_k
    routes_original_df
    rewards
    export_weight_vector
    random
    seed

    Returns
    -------
    Finalised ids of top_k routes, routes parameters, the ranking from aggregated utility, utility score
    """
    for i in range(iterations):
        chosen_ids, chosen_norm, chosen_pos, route_utilities = route_selection(
        routes_norm, routes_ids, estimators, top_k, random, seed + i)

        print("\nIteration", i)
        print("Top choices (original values):")
        result_df = routes_original_df.loc[chosen_ids].copy()
        result_df["route_utility"] = route_utilities
        result_df["given_weight_utility"] = calc_utility_for_weight_vector(chosen_norm, export_weight_vector)
        print(result_df.to_string())


        route_chosen = int(input("Choose a route (route_id): ").strip())
        evaluation_one_borda(route_chosen, chosen_norm, chosen_ids, estimators,
                             rewards, i)

        #--------------------------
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

        # ---- EXPORT CSV HERE ----
        filename = f"iteration_{i}_routes.csv"

        # Compute aggregated utility for ALL routes, not only top_k
        all_total_utility = np.zeros(routes_norm.shape[0], dtype=float)
        for est in estimators:
            fitness = max(est["success"], 0)
            all_total_utility += fitness * calc_all_route_utility(routes_norm, est)

        export_df = routes_original_df.copy()
        export_df["aggregated_utility"] = all_total_utility

        # Optional: utility from a specific weight vector
        if export_weight_vector is not None:
            export_df["given_weight_utility"] = calc_utility_for_weight_vector(
                routes_norm, export_weight_vector
            )

        export_df.to_csv(filename, index=True)
        #--------------------------

    return route_selection(routes_norm, routes_ids, estimators, top_k, random, seed)


def import_routes(file):
    df = pd.read_csv(file)

    # use route_id as index
    df = df.set_index("route_id")

    routes_matrix = df.to_numpy()  # features only
    route_id = df.index.to_numpy()  # route_id mapping

    return routes_matrix, route_id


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


if __name__ == '__main__':
    set_estimators = generate_estimators(42, 4, 1000, True)
    weights_est = np.stack(
    [e["weights"] for e in set_estimators])  # shape (amount, w_vector_size)

    df = import_routes_df("routes_summary.csv")
    routes_list = df.to_numpy()  # dedup using the numpy helper, but keep ids
    route_ids = df.index.to_numpy()
    dedup_routes, dedup_route_ids = remove_duplicate_routes(routes_list,
                                                            route_ids)
    df_dedup = df.loc[
        dedup_route_ids]  # build a deduped DF for printing original values
    norm_routes = normalise_routes(dedup_routes, [True, True, True, True])

    top_routes = evaluation(5, norm_routes, dedup_route_ids, # IMPORTANT: use dedup ids consistently
    set_estimators, 5, routes_original_df=df_dedup, rewards=(8,4,0,-4,-8),export_weight_vector=np.array([0.7, 0.1, 0.2, 0.0]), random=True, seed =16)

    top_ids, _, _, utilities = top_routes
    results_df = df_dedup.loc[top_ids].copy()
    results_df["route_utility"] = utilities
    print(results_df)
