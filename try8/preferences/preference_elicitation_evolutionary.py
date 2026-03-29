import numpy as np
import pandas as pd
from numpy.random import default_rng

from try8.preferences.estimators import generate_estimators, \
    sample_weight_vector
from try8.preferences.routes_handling import remove_duplicate_routes, \
    normalise_routes, generate_choices, route_choice


def predict_weights(estimators, w_size, weight_mode="uniform_signed"):
    weight = np.zeros(w_size, dtype=float)
    total_success = 0.0

    for est in estimators:
        s = float(est.get("success", 0))
        weight += s * est["weights"]
        total_success += s

    if total_success == 0:
        if not estimators:
            if weight_mode == "dirichlet":
                return np.ones(w_size, dtype=float) / w_size
            return np.zeros(w_size, dtype=float)

        fallback = np.mean(
            [np.asarray(est["weights"], dtype=float) for est in estimators],
            axis=0,
        )

        if weight_mode == "dirichlet":
            s = fallback.sum()
            return fallback / s if s > 0 else np.ones(w_size, dtype=float) / w_size

        return fallback

    return weight / total_success


def best_route(routes, routes_id, weight):
    routes = np.asarray(routes, dtype=float)
    routes_id = np.asarray(
    routes_id)  # holds corresponding route index from database

    utilities = routes @ weight
    best_idx = int(np.argmax(utilities))  # row index in routes

    return best_idx, routes_id[best_idx], float(utilities[best_idx])


def calc_success(route_history, est, norm_routes):
    """
    Count exact successes across the full history.
    route_history stores tuples of:
        (chosen_idx, choice_set_idx)
    where:
        chosen_idx     = global row index of the chosen route
        choice_set_idx = list of global row indices shown in that interaction
    """
    w = np.asarray(est["weights"], dtype=float)
    success = 0

    for chosen_idx, choice_set_idx in route_history:
        choice_set_idx = np.asarray(choice_set_idx, dtype=int)
        options = norm_routes[choice_set_idx]  # shape: (theta, n_features)
        utilities = options @ w
        local_best = int(np.argmax(utilities))
        estimated_best_global = int(choice_set_idx[local_best])

        if estimated_best_global == int(chosen_idx):
            success += 1

    return success


def evaluation(estimators, route_history, norm_routes, fail_thresh):
    failed_estimators = []
    bags = [[] for _ in range(norm_routes.shape[1])]
    for est in estimators:
        est["success"] = calc_success(route_history, est, norm_routes)
        if est["success"] > 0:
            w = np.asarray(est["weights"], dtype=float)
            reps = int(est["success"])
            for j in range(len(w)):
                bags[j].extend([float(w[j])] * reps)
        else:
            est["fail"] += 1
            if est["fail"] > fail_thresh:
                failed_estimators.append(est)
    failed_ids = {id(e) for e in failed_estimators}
    estimators = [e for e in estimators if id(e) not in failed_ids]
    return estimators, bags


def generation(num_est, estimators, bags, route_history, norm_routes,
random_perc=0.4, seed=42, weight_mode="uniform_signed", ranges=None):
    rng = default_rng(seed)
    num_missing = num_est - len(estimators)
    random_limit = int(num_missing * random_perc)
    generated = 0
    while len(estimators) < num_est:
        use_random_vector = generated < random_limit or any(
        len(bag) == 0 for bag in bags)

        if use_random_vector:
            w = sample_weight_vector(rng, w_vector_size=len(bags),
            weight_mode=weight_mode, ranges=ranges, )
        else:
            w = np.array([rng.choice(bag) for bag in bags], dtype=float)

            # When using simplex / Dirichlet-style weights, re-normalise mixtures
            # drawn from the bags so they remain on the simplex.
            if (weight_mode == "dirichlet"):
                s = w.sum()
                w = (w / s) if s > 0 else (np.ones_like(w) / len(w))
        success_est = calc_success(route_history, {"weights": w}, norm_routes)
        # deterministic acceptance: keep only estimators with at least one success
        if success_est > 0:
            estimators.append({"weights": w, "success": success_est, "fail": 0})
            generated += 1
    return estimators


def preference_elicitation_evolutionary(route_id, routes, seed=42,
w_vector_size=3, num_est=10, iterations=5, lower_is_better=None,
random_perc=0.4, fail_thresh=5, num_choices=5, random=True,
export_weight_vector=None, manual=True, route_df=None, weight_mode="uniform_signed",
ranges=None):
    # Deduplicate routes
    routes, route_id = remove_duplicate_routes(routes, route_id)
    # Normalise routes
    norm_routes = normalise_routes(routes, lower_is_better)

    estimators = generate_estimators(seed, w_vector_size, num_est,
    ranges=ranges, weight_mode=weight_mode)
    route_history = []
    bags = [[] for _ in range(w_vector_size)]

    for i in range(iterations):
        predicted_weight = predict_weights(estimators, w_vector_size,weight_mode=weight_mode)

        best_route_idx, other_route_idx = generate_choices(norm_routes,
                                                           predicted_weight,
                                                           num_choices, random,
                                                           seed + i)
        chosen_id, chosen_idx = route_choice(best_route_idx, other_route_idx,
                                             route_id, routes, norm_routes,
                                             export_weight_vector,
                                             predicted_weight, manual, route_df)

        # ----- Save results -----
        choice_set_idx = [best_route_idx] + list(other_route_idx)
        route_history.append((chosen_idx, choice_set_idx))
        # --------------------

        estimators, bags = evaluation(estimators, route_history, norm_routes, fail_thresh)
        estimators = generation(num_est, estimators, bags, route_history,
        norm_routes, random_perc, seed=seed + i, weight_mode=weight_mode,
        ranges=ranges)
        print(predict_weights(estimators, w_vector_size,weight_mode=weight_mode))
    return predict_weights(estimators, w_vector_size,weight_mode=weight_mode)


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
    pred_weights = preference_elicitation_evolutionary(route_id=route_ids,
                                                       routes=route_matrices,
                                                       seed=42, w_vector_size=3,
                                                       num_est=1000,
                                                       iterations=50,
                                                       lower_is_better=[True,
                                                                        True,
                                                                        True],
                                                       random_perc=0.4,
                                                       fail_thresh=5,
                                                       num_choices=5,
                                                       route_df=df,
                                                       export_weight_vector=np.array(
                                                       [0.7, 0.1, 0.2]),
                                                       manual=False,
                                                       weight_mode="uniform_signed",
                                                       ranges=None,
                                                       random=True)
    print(pred_weights)
