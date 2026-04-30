import numpy as np
import pandas as pd
from numpy.random import default_rng

from try8.experiment_execution.experiment_output_test import export
from try8.preferences.estimators import generate_estimators, \
    sample_weight_vector, aggregate_weight_vector
from try8.preferences.preference_elicitation_fixed import data_package
from try8.preferences.routes_handling import remove_duplicate_routes, \
    normalise_routes, generate_choices, route_choice

def calc_success(route_history, est, norm_routes):
    """
    Count how many past choices an estimator predicts exactly correctly.

    Parameters
    ----------
    route_history : list[tuple[int, list[int] | np.ndarray]]
        History of elicitation interactions. Each element is a tuple:
        ``(chosen_idx, choice_set_idx)``, where
        - ``chosen_idx`` is the global row index of the route that was selected.
        - ``choice_set_idx`` is the collection of global row indices that were
          presented in that interaction.
    est : dict
        Estimator dictionary containing at least:
        - ``"weights"`` : array-like of shape ``(n_features,)``
          Weight vector used to score routes.
    norm_routes : np.ndarray of shape ``(n_routes, n_features)``
        Normalised route feature matrix.

    Returns
    -------
    success : int
        Number of interactions for which the estimator's highest-utility route
        exactly matches the recorded chosen route.
    """
    w = np.asarray(est["weights"], dtype=float)
    success = 0

    # Replay each past interaction independently.
    for chosen_idx, choice_set_idx in route_history:
        choice_set_idx = np.asarray(choice_set_idx, dtype=int)
        # Extract only the routes that were shown in this interaction.
        options = norm_routes[choice_set_idx]
        # Compute the estimator's utility for each displayed option.
        utilities = options @ w
        local_best = int(np.argmax(utilities))
        # Map that local position back to the corresponding global route index.
        estimated_best_global = int(choice_set_idx[local_best])
        # Count a success only when the estimator's predicted best route exactly
        if estimated_best_global == int(chosen_idx):
            success += 1

    return success


def evaluation(estimators, route_history, norm_routes, fail_thresh):
    """
    Re-evaluate estimators against the full choice history and update their status.

    Parameters
    ----------
    estimators : list[dict]
        List of estimator dictionaries. Each estimator is expected to contain at
        least the following keys:

        - ``"weights"`` : array-like of shape ``(n_features,)``
          Weight vector for that estimator.
        - ``"success"`` : numeric
          Previous success score; overwritten in this function.
        - ``"fail"`` : int
          Running count of consecutive or repeated zero-success evaluations.

    route_history : list[tuple[int, list[int] | np.ndarray]]
        History of elicitation interactions. Each element is a tuple
        ``(chosen_idx, choice_set_idx)``, where ``chosen_idx`` is the global row
        index of the selected route and ``choice_set_idx`` contains the global
        row indices of the routes shown in that interaction.

    norm_routes : np.ndarray of shape ``(n_routes, n_features)``
        Normalised route feature matrix used when recomputing estimator success.

    fail_thresh : int
        Maximum allowed failure count for a zero-success estimator. Any estimator
        whose ``"fail"`` value becomes greater than this threshold is removed.

    Returns
    -------
    estimators : list[dict]
        Filtered estimator list after removing estimators whose failure count
        exceeded ``fail_thresh``.

    bags : list[list[float]]
        Per-feature bags of weight values. ``bags[j]`` contains sampled values
        for feature ``j``, with each successful estimator contributing its
        feature weight repeated ``success`` times.
    """
    failed_estimators = []
    bags = [[] for _ in range(norm_routes.shape[1])]
    # Re-score every estimator against the full observed history.
    for est in estimators:
        est["success"] = calc_success(route_history, est, norm_routes)
        # Successful estimators contribute their weights into the bags.
        if est["success"] > 0:
            w = np.asarray(est["weights"], dtype=float)
            reps = int(est["success"])
            for j in range(len(w)):
                bags[j].extend([float(w[j])] * reps)
        else: # Estimators with zero success are treated as failures for this round.
            est["fail"] += 1
            if est["fail"] > fail_thresh:
                failed_estimators.append(est) # Mark estimators for removal once they exceed the failure threshold.
    failed_ids = {id(e) for e in failed_estimators}
    estimators = [e for e in estimators if id(e) not in failed_ids]
    return estimators, bags


def generation(estimator_gen_params: dict, estimators, bags, route_history,
norm_routes, random_perc=0.4, seed=42, max_attempts:int = None):
    """
    Refill the estimator population by generating new candidate weight vectors.

    Parameters
    ----------
    estimator_gen_params : dict
        Estimator generation configuration. Expected keys include:

        - ``"num_est"`` : int
          Target number of estimators to maintain.
        - ``"w_vector_params"`` : dict
          Parameters passed to ``sample_weight_vector``, including the weight
          generation mode and vector size.

    estimators : list[dict]
        Current list of surviving estimators. New accepted candidates are added
        directly to this list.

    bags : list[list[float]]
        Per-feature sampling bags, typically returned by ``evaluation``.
        ``bags[j]`` contains candidate values for feature ``j``. These are used
        to construct new bag-based estimators.

    route_history : list[tuple[int, list[int] | np.ndarray]]
        History of elicitation interactions. Passed to ``calc_success`` so each
        generated candidate can be evaluated immediately.

    norm_routes : np.ndarray of shape ``(n_routes, n_features)``
        Normalised route feature matrix used to score generated candidates.

    random_perc : float, default=0.4
        Fraction of the missing population to aim to generate using fully random
        sampling before relying mainly on bag-based sampling.

    seed : int, default=42
        Random seed used to initialise the NumPy random number generator.

    max_attempts : int or None, default=None
        Maximum number of candidate-generation attempts. If ``None``, a default
        limit of ``max(100, num_missing * 50)`` is used.

    Returns
    -------
    estimators : list[dict]
        Updated estimator list, extended toward or up to the requested target
        population size.

    """
    rng = default_rng(seed)
    target_num_est = estimator_gen_params["num_est"]
    num_missing = max(target_num_est - len(estimators), 0)
    if num_missing == 0:
        return estimators

    # Number of accepted candidates we want to come from fully random sampling
    random_limit = int(num_missing * random_perc)
    generated = 0
    attempts = 0
    # Set a finite cap on generation attempts to avoid an infinite loop when no
    # viable candidates can be found.
    if max_attempts is None:
        max_attempts = max(100, num_missing * 50)

    # Store rejected candidates so they can be used as fallbacks if necessary.
    fallback_candidates = []

    # Keep generating until the estimator pool is full or the attempt budget is exhausted.
    while len(estimators) < target_num_est and attempts < max_attempts:
        attempts += 1
        # Use a fresh random vector while we are still within the random quota,
        # or whenever bag-based construction is impossible because at least one
        # feature bag is empty.
        use_random_vector = generated < random_limit or any(
            len(bag) == 0 for bag in bags
        )

        # Sample a completely new weight vector from the configured generation distribution.
        if use_random_vector:
            w = sample_weight_vector(
                rng,
                w_vector_params=estimator_gen_params["w_vector_params"],
            )
        else:
            # Construct a candidate by sampling one value per feature dimension from the corresponding learned bag.
            w = np.array([rng.choice(bag) for bag in bags], dtype=float)

            # If the model uses Dirichlet/simplex weights, re-normalise the
            # sampled vector so the components sum to 1.
            if estimator_gen_params["w_vector_params"]["weight_mode"] == "dirichlet":
                s = w.sum()
                w = (w / s) if s > 0 else (np.ones_like(w) / len(w))

        success_est = calc_success(route_history, {"weights": w}, norm_routes)
        candidate = {"weights": w, "success": success_est, "fail": 0}

        # deterministic acceptance: keep estimators with at least one success
        if success_est > 0:
            estimators.append(candidate)
            generated += 1
        else:
            fallback_candidates.append(candidate)

    # If the target population was not reached within the attempt budget, use the
    # best available fallback candidates to fill the remaining positions.
    if len(estimators) < target_num_est: #TODO -> this is different from paper
        needed = target_num_est - len(estimators)
        fallback_candidates.sort(key=lambda est: est["success"], reverse=True)
        estimators.extend(fallback_candidates[:needed])

    return estimators


def preference_elicitation_evolutionary(routes: dict, estimators_params: dict,
route_selection_params: dict, experiment_params: dict,
evolutionary_params: dict,seed: int=42):
    """
    Run iterative preference elicitation using an evolutionary estimator update scheme.

    This function repeatedly presents a small route choice set, records the
    selected route, re-evaluates the current estimator population against the
    full interaction history, and regenerates missing estimators using the
    evolutionary replacement strategy. After each round, the ensemble's
    aggregated weight vector is updated to reflect the current estimator scores.

    The overall workflow is:

    1. Remove duplicate routes.
    2. Normalise the route feature matrix.
    3. Generate an initial estimator population.
    4. For each elicitation round:
       - Compute the current aggregated weight vector.
       - Select a choice set of candidate routes.
       - Obtain a user choice (manual) or simulated choice (automatic).
       - Append the interaction to the route history.
       - Re-evaluate estimators on the full history.
       - Regenerate missing estimators using the evolutionary procedure.
    5. Return the final aggregated weight vector.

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
    evolutionary_params : dict
        - fail_thresh : int
        - random_perc : int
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

    # Create the initial estimator population.
    estimators = generate_estimators(seed=seed,
                                     estimator_params=estimators_params)
    route_history = []

    predicted_weights = aggregate_weight_vector(estimators=estimators,
                                                estimator_params=estimators_params)

    # Run the iterative elicitation loop.
    for i in range(route_selection_params["iterations"]):
        # Recompute the aggregated preference vector based on current estimator
        # scores before selecting the next choice set.

        # Choose the best route under the current aggregate plus additional
        # comparison routes for this interaction.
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

        # ----- Save results -----
        choice_set_idx = [best_route_idx] + list(other_route_idx)
        route_history.append((chosen_idx, choice_set_idx))
        # --------------------

        # Re-evaluate all estimators on the updated history and collect feature
        # bags from the successful ones.
        estimators, bags = evaluation(estimators=estimators,
                                      route_history=route_history,
                                      norm_routes=routes_norm,
                                      fail_thresh=evolutionary_params[
                                          "fail_thresh"])

        # Replenish the estimator population using the evolutionary generation
        # strategy, combining random and bag-based sampling.
        estimators = generation(estimator_gen_params=estimators_params,
                                estimators=estimators, bags=bags,
                                route_history=route_history,
                                norm_routes=routes_norm,
                                random_perc=evolutionary_params["random_perc"],
                                seed=seed + i)
        # print(aggregate_weight_vector(estimators=estimators,
        #                               estimator_params=estimators_params))

        predicted_weights = aggregate_weight_vector(estimators=estimators,
                                                    estimator_params=estimators_params)

        ### ------ Experiment Data Exporting ------ ###
        data = data_package(routes,routes_norm,experiment_params,predicted_weights,estimators, chosen_idx)
        export(experiment_params["export_file"], iteration=i+1,data=data)

        ### ------------------------------------------------ ###


    return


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


if __name__ == '__main__':
    # amenities = Amenities(food=False,toilet=False,shop=False)
    # result = route_finder(
    #     origin="14 Shaftesbury Ave, Southampton",
    #     destination="14 Sinclair Gardens, Bishopbriggs",
    #     range_left_km=350,
    #     vehicle_range_km=350,
    #     desired_soc=0.2,
    #     soc_buffer=(0.2,0.8),
    #     trip_leniency=1.4,
    #     max_stops=3,
    #     connection_types=[25,33,2,3],
    #     include_amenities=amenities,
    #     min_charging_speed=0,
    #     battery_capacity_kwh=65,
    #     vehicle_charging_speed_kw=50,
    #     per_leg_candidate_limit=200,
    # )

    # raw_routes = result.get("routes", [])
    # route_ids, route_matrices = routes_formatter(raw_routes)
    # print(route_ids, route_matrices)

    route_ids = [0, 16, 30, 83, 93, 105, 119, 140, 148, 160, 174, 195, 236, 247,
                 255, 269, 283, 296, 298, 306, 313, 320, 321, 348, 349, 354,
                 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366,
                 370, 371, 372, 373, 374, 375, 378, 379, 380, 381, 382, 383,
                 384, 385, 386, 387, 388, 389, 390, 391, 392, 395, 396, 397,
                 398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409,
                 410, 411]
    route_matrices = [[604.73735067, 1.73686482, 71.17582771],
                      [604.85573423, 1.73663336, 70.63756174],
                      [604.88273115, 1.7365156, 70.63277209],
                      [600.22289328, 2.89133689, 65.93905289],
                      [604.74646445, 1.73689867, 71.17436111],
                      [604.86334984, 1.73666164, 70.6387123],
                      [604.8900745, 1.73654288, 70.63388151],
                      [600.33931941, 2.8860903, 65.98017992],
                      [604.74646445, 1.73689867, 71.17436111],
                      [604.86334984, 1.73666164, 70.6387123],
                      [604.8900745, 1.73654288, 70.63388151],
                      [600.33931941, 2.8860903, 65.98017992],
                      [600.25354944, 7.98986178, 61.54982366],
                      [606.46964386, 1.70737411, 69.44744175],
                      [604.88070444, 1.73650807, 70.63246589],
                      [604.85376498, 1.73662604, 70.63726423],
                      [604.73569628, 1.73685867, 71.17921475],
                      [607.09271328, 2.78149184, 64.0719104],
                      [607.30126478, 2.776375, 63.99221053],
                      [607.94336459, 2.7736239, 63.94935931],
                      [607.69274652, 2.77257024, 63.93294752],
                      [607.44601321, 1.68356839, 68.47914434],
                      [607.50027902, 2.77157103, 63.91738388],
                      [585.1800761, 2.68386602, 86.25611901],
                      [585.1800761, 2.68386602, 86.25611901],
                      [587.54232772, 2.1607249, 87.88748543],
                      [588.67191546, 2.63013668, 85.41923077],
                      [588.67191546, 2.63013668, 85.41923077],
                      [588.66486384, 2.63010839, 85.41879008],
                      [589.64171082, 2.63366437, 85.47417804],
                      [589.64171082, 2.63366437, 85.47417804],
                      [589.64171082, 2.63366437, 85.47417804],
                      [589.64171082, 2.63366437, 85.47417804],
                      [589.64171082, 2.63366437, 85.47417804],
                      [589.64171082, 2.63366437, 85.47417804],
                      [589.64171082, 2.63366437, 85.47417804],
                      [589.64171082, 2.63366437, 85.47417804],
                      [600.66744302, 2.86337688, 66.12894266],
                      [604.87155669, 1.7373633, 71.18181846],
                      [604.985666, 1.73711596, 70.65719165],
                      [605.01189094, 1.73699534, 70.65228536],
                      [600.14494346, 4.09087329, 63.71944235],
                      [586.69995774, 4.95079218, 77.11353893],
                      [586.69995774, 4.95079218, 77.11353893],
                      [590.08837216, 4.46005668, 78.73597683],
                      [589.33434631, 4.45827001, 78.66330413],
                      [590.27177868, 4.897738, 76.28716712],
                      [590.27177868, 4.897738, 76.28716712],
                      [590.26460469, 4.89770868, 76.28671034],
                      [600.14494346, 4.09087329, 63.71944235],
                      [586.69995774, 4.95079218, 77.11353893],
                      [586.69995774, 4.95079218, 77.11353893],
                      [590.08837216, 4.46005668, 78.73597683],
                      [589.33434631, 4.45827001, 78.66330413],
                      [590.27177868, 4.897738, 76.28716712],
                      [590.27177868, 4.897738, 76.28716712],
                      [590.26460469, 4.89770868, 76.28671034],
                      [585.29062063, 3.80242376, 81.63849938],
                      [585.29062063, 3.80242376, 81.63849938],
                      [587.65287225, 3.27928263, 83.26986579],
                      [588.78245999, 3.74869441, 80.80161113],
                      [588.78245999, 3.74869441, 80.80161113],
                      [588.77540836, 3.74866612, 80.80117044],
                      [589.75225535, 3.7522221, 80.8565584],
                      [589.75225535, 3.7522221, 80.8565584],
                      [589.75225535, 3.7522221, 80.8565584],
                      [589.75225535, 3.7522221, 80.8565584],
                      [589.75225535, 3.7522221, 80.8565584],
                      [589.75225535, 3.7522221, 80.8565584],
                      [589.75225535, 3.7522221, 80.8565584],
                      [589.75225535, 3.7522221, 80.8565584],
                      [605.74807088, 7.89088979, 61.38425967],
                      [600.80537174, 2.85656744, 66.18012673],
                      [604.94204627, 1.73762511, 71.18895601],
                      [605.05523538, 1.73737436, 70.66770209],
                      [605.08129601, 1.73725313, 70.66277098]]

    df = pd.DataFrame(route_matrices, index=route_ids,
                      columns=["total_distance", "total_stop_time",
                               "total_cost"])
    df.index.name = "route_id"

    est_params = {"num_est": 1000,
                  "selection": (True, 100),
                      "w_vector_params": {"weight_mode": "uniform_signed",
                                          "w_vector_size": 3, "ranges": None, }}

    r_selection_params = {
        "iterations": 25,
        "num_choices": 5,
        "rewards": None,
        "random": True,
    }

    exp_params = {"ground_truth": np.array([0.7, 0.1, 0.2]),
        "manual": False, "export_file": None}

    route = {
        "routes_ids": route_ids,
        "routes_matrix": route_matrices,
        "routes_df": df,
        "lower_is_better": [True,True,True],
    }

    evolution_params = {
        "random_perc": 0.4,
        "fail_thresh": 5,
    }

    pred_weights = preference_elicitation_evolutionary(routes=route,estimators_params=est_params,route_selection_params=r_selection_params,experiment_params=exp_params,evolutionary_params=evolution_params,seed=42)
    print(pred_weights)
