import numpy as np
import pandas as pd
from numpy.random import default_rng

def import_routes_df(file):
    """
    Load a CSV file of route data into a pandas DataFrame indexed by route ID.
    Returns the full DataFrame with all named columns intact, which is useful for human-readable display

    Parameters
    ----------
    file : str or path-like
        Path to the CSV file.

    Returns
    -------
    df: pd.DataFrame
        DataFrame indexed by ``route_id``, with all remaining CSV columns as named features.
    """

    df = pd.read_csv(file).set_index("route_id")
    return df

def routes_formatter(routes):
    rt_ids = []
    rt_matrices = []

    for r in routes:
        rt_ids.append(r["route_id"])
        rt_matrices.append(
        [r["total_distance"], r["total_stop_time"], r["total_cost"],
         r["num_stops"]])

    rt_matrices = np.array(rt_matrices)
    return rt_ids, rt_matrices

def normalise_routes(routes: dict):
    """
    Min-max normalise each feature column of the route matrix to ``[0, 1]``.

    Optionally inverts specified columns so that lower raw values map to higher
    normalised scores, appropriate for cost, travel time, or any attribute where
    smaller is preferred.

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
            Per-feature direction flag. Must have length ``n_features`` when provided.
            ``None`` applies no inversion (all features treated as higher-is-better).
    Returns
    -------
    normalised: np.ndarray of shape (n_routes, n_features)
        The normalised (and optionally inverted) route feature matrix.

    """
    routes_matrix = np.asarray(routes["routes_matrix"], dtype=float)
    lower_is_better = routes["lower_is_better"]

    mins = routes_matrix.min(axis=0)
    maxs = routes_matrix.max(axis=0)

    ranges = maxs - mins
    ranges[ranges == 0] = 1.0 # avoid division by zero for constant columns; they will normalise to 0.0

    normalised = (routes_matrix - mins) / ranges # scale each column to [0, 1]


    if lower_is_better is not None:
        for i, flag in enumerate(lower_is_better):
            if flag:
                normalised[:, i] = 1 - normalised[:, i] # invert so that the lowest raw value maps to 1.0

    return normalised

def remove_duplicate_routes(routes: dict):
    """
    Remove rows with identical feature vectors from the route matrix.

    Only the first occurrence of each unique row is retained. The surviving rows
    are returned sorted by their original index, with the corresponding route IDs
    filtered in the same order.

    Parameters
    ----------
    routes : dict
        Dictionary containing all route information
        - "routes_ids" : array, Route ID array
        - "routes_matrix" : array (n_routes, n_features), Raw route feature matrix
        - "routes_df" : pd.DataFrame, DataFrame indexed by route ID"

    Returns
    -------
    routes : np.ndarray of shape (n_unique, n_features)
        Deduplicated route feature matrix.
    route_id : np.ndarray of shape (n_unique,)
        Route IDs for the surviving (unique) rows.
    """
    routes_matrix = np.asarray(routes["routes_matrix"])
    route_ids = np.asarray(routes["routes_ids"])

    # np.unique returns the index of the first occurrence of each unique row
    _, unique_idx = np.unique(routes_matrix, axis=0, return_index=True)
    unique_idx = np.sort(unique_idx) # restore original row order, as np.unique sorts lexicographically

    return routes_matrix[unique_idx], route_ids[unique_idx]

def generate_choices(routes_matrix, aggregated_weights, route_selection_params:dict, seed=42):
    """
    Select the set of routes to present to the user for the current iteration.

    The route with the highest aggregated utility is always included as the first
    element of the choice set. The remaining routes are either sampled randomly
    from the rest of the pool or taken greedily as the next-best routes.

    Parameters
    ----------
    routes_matrix : array-like of shape (n_routes, n_features)
        Route feature matrix.
    aggregated_weights : np.ndarray of shape (n_features,)
        The ensemble's current aggregated weight vector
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
    seed : int
        RNG seed

    Returns
    -------
    best_idx : int
        Row index (in ``routes``) of the highest-utility route.
    other_idx : np.ndarray of shape (num_choices - 1, )
        Row indices of the remaining routes included in the choice set.
     """
    rng = default_rng(seed)
    routes_matrix = np.asarray(routes_matrix, dtype=float)

    num_routes = len(routes_matrix)
    num_choices = int(route_selection_params["num_choices"])
    if num_routes == 0:
        raise ValueError("routes_matrix must contain at least one route")
    if num_choices < 1:
        raise ValueError("route_selection_params['num_choices'] must be at least 1")
    if num_choices > num_routes:
        raise ValueError(
            "route_selection_params['num_choices'] cannot exceed the number of available routes"
        )

    total_utility = routes_matrix @ aggregated_weights

    best_idx = int(np.argmax(total_utility))
    remaining_idxs = np.delete(np.arange(len(routes_matrix)), best_idx)

    if route_selection_params["random"]:
        other_idx = rng.choice(remaining_idxs, size=route_selection_params["num_choices"] - 1,replace=False)
    else:
        sorted_remaining = remaining_idxs[np.argsort(total_utility[remaining_idxs])[::-1]]
        other_idx = sorted_remaining[:route_selection_params["num_choices"] - 1]

    return best_idx, other_idx

def route_choice(best_idx: int, other_idxs, routes: dict, norm_routes, ground_truth, predicted_w_vector, manual: bool):
    """
    Present a choice set to the user and return the selected route.

    Operates in two modes:
        * Manual (``manual=True``): displays each route's attributes and optionally its predicted and ground-truth utility to the terminal, so that user enters a valid route ID.
        * Automatic (``manual=False``): automatically selects the route with the highest ground-truth utility, simulating a consistent synthetic user.

    Parameters
    ----------
    best_idx : int
        Row index of the top-utility route according to the current aggregated weight vector.
    other_idxs
        Row indices of the remaining routes to include in the choice set.
    routes : dict
        Dictionary containing all route information
        - "routes_ids" : array, Route ID array
        - "routes_matrix" : array (n_routes, n_features), Raw route feature matrix
        - "routes_df" : pd.DataFrame, DataFrame indexed by route ID"
    norm_routes : array of shape (n_routes, n_features)
        Normalised route feature matrix, used for utility calculations.
    ground_truth : np.ndarray of shape (n_features,) or None
        Reference weight vector representing the true user preferences. In manual mode it is displayed alongside each route; in automatic mode it determines which route is selected.
    predicted_w_vector : np.ndarray of shape (n_features,) or None
        The aggregated estimator weight vector. When provided, the predicted utility score is displayed next to each route in manual mode.
    manual : bool
        ``True`` for interactive terminal input; ``False`` for automatic simulation using ``ground_truth``.

    Returns
    -------
    chosen_id : int
        The route ID that was selected (by the user or automatically).
    chosen_idx : int
        The row index of the chosen route within ``routes``.
    """

    routes_matrix = np.asarray(routes["routes_matrix"], dtype=float)
    r_ids = np.asarray(routes["routes_ids"], dtype=int)
    routes_df = routes["routes_df"]

    norm_routes = np.asarray(norm_routes, dtype=float)

    # build the full display order: best route first, then the remaining options
    indices = [best_idx] + list(np.atleast_1d(other_idxs))
    valid_ids = set(r_ids[indices].tolist())

    # pre-compute utilities for only the displayed subset, not the full route pool
    predicted_utilities = None
    ground_truth_utilities = None
    if predicted_w_vector is not None:
        predicted_utilities = norm_routes[indices] @ predicted_w_vector
    if ground_truth is not None:
        ground_truth_utilities = norm_routes[indices] @ ground_truth

    if manual:
        print("\nRoutes to choose from:\n")

        for i, idx in enumerate(indices, start=1):
            rid = r_ids[idx]
            print(f"[{i}] Route ID: {rid}")
            if routes_df is not None and rid in routes_df.index:
                # display named columns from the DataFrame for readability
                row = routes_df.loc[rid]
                for col, val in row.items():
                    print(f"    {col}: {val}")
            else:
                # fall back to raw numeric values if no DataFrame was provided
                print(f"    Values: {routes_matrix[idx]}")
            if predicted_utilities is not None:
                print(f"    Predicted Weight Utility: {predicted_utilities[i - 1]:.4f}")
            if ground_truth_utilities is not None:
                print(f"    Ground Truth Utility:     {ground_truth_utilities[i - 1]:.4f}")
            print("-" * 30)


        while True:
            raw_choice = input("Choose a route (route_id): ").strip()
            try:
                chosen_id = int(raw_choice)
            except ValueError:
                print("Please enter a valid integer route_id from the displayed options.")
                continue

            if chosen_id not in valid_ids:
                print("Please choose one of the displayed route IDs.")
                continue

            # resolve the entered route ID back to its position in indices
            chosen_idx = indices[np.where(r_ids[indices] == chosen_id)[0][0]]
            break

    else: # automatic mode: simulate a user who always picks the ground-truth optimal route
        if ground_truth_utilities is None:
            raise ValueError(
                "ground_truth must be provided when manual=False so an automatic choice can be simulated"
            )
        best_local = int(np.argmax(ground_truth_utilities))
        chosen_idx = indices[best_local]
        chosen_id = int(r_ids[chosen_idx])

    return chosen_id, chosen_idx

def best_route_from_weights(
    weight_vector,
    routes: dict,
    return_all_utilities: bool = False,
):
    """
    Return the best route for a weight vector, including both raw and
    normalised feature values.

    """
    weight_vector = np.asarray(weight_vector, dtype=float)
    routes_matrix = np.asarray(routes["routes_matrix"], dtype=float)
    route_ids = np.asarray(routes["routes_ids"])

    if routes_matrix.ndim != 2:
        raise ValueError("routes['routes_matrix'] must be a 2D array")
    if weight_vector.ndim != 1:
        raise ValueError("weight_vector must be a 1D array")
    if routes_matrix.shape[1] != weight_vector.shape[0]:
        raise ValueError(
            "weight_vector length must match number of route features"
        )
    if len(route_ids) != len(routes_matrix):
        raise ValueError("routes_ids length must match number of routes")

    norm_routes = normalise_routes(routes)
    utilities = norm_routes @ weight_vector

    best_idx = int(np.argmax(utilities))
    best_route_id = route_ids[best_idx]

    result = {
        "idx": best_idx,
        "route_id": best_route_id,
        "utility": float(utilities[best_idx]),
        "raw_features": routes_matrix[best_idx],
        "normalized_features": norm_routes[best_idx],
        "best_route_row": (
            routes["routes_df"].loc[best_route_id]
            if routes.get("routes_df") is not None
            and best_route_id in routes["routes_df"].index
            else None
        ),
    }

    if return_all_utilities:
        result["utilities"] = utilities

    return result
