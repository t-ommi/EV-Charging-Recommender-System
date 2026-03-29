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

def normalise_routes(routes, lower_is_better=None):
    """
    Min-max normalise each feature column of the route matrix to ``[0, 1]``.

    Optionally inverts specified columns so that lower raw values map to higher
    normalised scores, appropriate for cost, travel time, or any attribute where
    smaller is preferred.

    Parameters
    ----------
    routes : array-like of shape (n_routes, n_features)
        Raw route feature matrix.
    lower_is_better : list of bool or None, optional
        Per-feature direction flag. Must have length ``n_features`` when provided.
        ``None`` applies no inversion (all features treated as higher-is-better).

    Returns
    -------
    normalised: np.ndarray of shape (n_routes, n_features)
        The normalised (and optionally inverted) route feature matrix.

    """
    routes = np.asarray(routes, dtype=float)

    mins = routes.min(axis=0)
    maxs = routes.max(axis=0)

    ranges = maxs - mins
    ranges[ranges == 0] = 1.0 # avoid division by zero for constant columns; they will normalise to 0.0

    normalised = (routes - mins) / ranges # scale each column to [0, 1]


    if lower_is_better is not None:
        for i, flag in enumerate(lower_is_better):
            if flag:
                normalised[:, i] = 1 - normalised[:, i] # invert so that the lowest raw value maps to 1.0

    return normalised

def remove_duplicate_routes(routes, route_id):
    """
    Remove rows with identical feature vectors from the route matrix.

    Only the first occurrence of each unique row is retained. The surviving rows
    are returned sorted by their original index, with the corresponding route IDs
    filtered in the same order.

    Parameters
    ----------
    routes : array of shape (n_routes, n_features)
        Route feature matrix, which may contain duplicate rows.
    route_id : array of shape (n_routes,)
        Route ID array

    Returns
    -------
    routes : np.ndarray of shape (n_unique, n_features)
        Deduplicated route feature matrix.
    route_id : np.ndarray of shape (n_unique,)
        Route IDs for the surviving (unique) rows.
    """
    routes = np.asarray(routes)
    route_id = np.asarray(route_id)

    # np.unique returns the index of the first occurrence of each unique row
    _, unique_idx = np.unique(routes, axis=0, return_index=True)
    unique_idx = np.sort(unique_idx) # restore original row order, as np.unique sorts lexicographically

    return routes[unique_idx], route_id[unique_idx]

def generate_choices(routes, aggregated_weights, num_choices=3, random=True, seed=42):
    """
    Select the set of routes to present to the user for the current iteration.

    The route with the highest aggregated utility is always included as the first
    element of the choice set. The remaining routes are either sampled randomly
    from the rest of the pool or taken greedily as the next-best routes.

    Parameters
    ----------
    routes : array-like of shape (n_routes, n_features)
        Normalised route feature matrix.
    aggregated_weights : np.ndarray of shape (n_features,)
        The ensemble's current aggregated weight vector
    num_choices : int
        Total number of routes to include in the choice set.
    random : bool
        If True, the non-best routes are randomly sampled without
        replacement from the remaining pool.
        If False, the next-highest utility routes are chosen greedily.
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
    routes = np.asarray(routes, dtype=float)
    total_utility = routes @ aggregated_weights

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
    r_ids
        Full array of route IDs.
    routes : array of shape (n_routes, n_features)
        Raw (un-normalised) route feature matrix, used for display only.
    norm_routes : array of shape (n_routes, n_features)
        Normalised route feature matrix, used for utility calculations.
    ground_truth : np.ndarray of shape (n_features,) or None
        Reference weight vector representing the true user preferences. In manual mode it is displayed alongside each route; in automatic mode it determines which route is selected.
    predicted_w_vector : np.ndarray of shape (n_features,) or None
        The aggregated estimator weight vector. When provided, the predicted utility score is displayed next to each route in manual mode.
    manual : bool
        ``True`` for interactive terminal input; ``False`` for automatic simulation using ``ground_truth``.
    routes_df : pd.DataFrame or None
        DataFrame indexed by route ID. When provided, named column values are displayed instead of raw numeric arrays.

    Returns
    -------
    chosen_id : int
        The route ID that was selected (by the user or automatically).
    chosen_idx : int
        The row index of the chosen route within ``routes``.
    """

    routes = np.asarray(routes, dtype=float)
    r_ids = np.asarray(r_ids, dtype=int)
    norm_routes = np.asarray(norm_routes, dtype=float)

    # build the full display order: best route first, then the remaining options
    indices = [best_idx] + list(np.atleast_1d(other_idxs))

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
                print(f"    Values: {routes[idx]}")
            if predicted_utilities is not None:
                print(f"    Predicted Weight Utility: {predicted_utilities[i - 1]:.4f}")
            if ground_truth_utilities is not None:
                print(f"    Ground Truth Utility:     {ground_truth_utilities[i - 1]:.4f}")
            print("-" * 30)

        chosen_id = int(input("Choose a route (route_id): ").strip())
        # resolve the entered route ID back to its position in indices
        chosen_idx = indices[np.where(r_ids[indices] == chosen_id)[0][0]]
    else: # automatic mode: simulate a user who always picks the ground-truth optimal route
        best_local = int(np.argmax(ground_truth_utilities))
        chosen_idx = indices[best_local]
        chosen_id = int(r_ids[chosen_idx])

    return chosen_id, chosen_idx

