import numpy as np
import pandas as pd
from numpy.ma.core import argmax
from numpy.random import default_rng

from try6.route_generation import route_finder, Amenities


def generate_estimators(seed,w_vector_size, amount, simplex=True,ranges=None):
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

        estimators.append({"weights": weights, "success": 1, "fail": 0})
    return estimators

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

def predict_weights(estimators, w_size):
    weight = np.empty(w_size, dtype=float)
    total_success = 0.0

    for est in estimators:
        s = float(est.get("success", 0))
        weight += s * est["weights"]
        total_success += s


    if total_success == 0:
        # fallback: uniform weights rather than divide-by-zero
        return np.ones(w_size, dtype=float) / w_size

    return weight / total_success

def util_func(routes, weight):
  routes = np.asarray(routes, dtype=float)
  weight = np.asarray(weight, dtype=float)
  return routes @ weight

def best_route(routes, routes_id, weight):
    routes = np.asarray(routes, dtype=float)
    routes_id = np.asarray(routes_id) # holds corresponding route index from database

    utilities = util_func(routes, weight)
    best_idx = int(np.argmax(utilities)) #row index in routes

    return best_idx, routes_id[best_idx], float(utilities[best_idx])

def generate_choices(routes, predicted_weight, num_choices, seed):
    rng = default_rng(seed)
    routes = np.asarray(routes, dtype=float)

    utilities = util_func(routes, predicted_weight)

    best_idx = int(np.argmax(utilities))

    remaining_idx = np.delete(np.arange(len(routes)), best_idx)

    # randomly pick one from remaining
    random_idx = rng.choice(remaining_idx, size=num_choices-1, replace=False)

    return best_idx, random_idx

def splitter():
    pass

def route_choice(best_route_idx, random_route_idx, routes):
    pass



# def elicit_preferences(routes, seed = 42, w_vector_size = 3, amount = 10, simplex=True, iterations = 5, lower_is_better = None):
#     norm_routes, routes_id = normalise_routes(routes, lower_is_better)
#     estimators = generate_estimators(seed, w_vector_size, amount, simplex)
#     route_history = []
#     bags = np.empty(w_vector_size, dtype=object)
#
#     for i in range(iterations):
#       predicted_weight = predict_weights(estimators)
#       best_route_idx, random_route_idx = generate_choices(routes, predicted_weight, amount,seed)
#       route_choice = route_choice(best_route_idx, random_route_idx, routes)
#       route_history.append((route_choice,route_selection))
#       estimators, bags = evaluation(estimators, bags, route_history)
#
#     pass


def calc_all_route_utility(routes, estimator):
  routes = np.asarray(routes)
  return routes @ estimator["weights"]

if __name__ == '__main__':
  amenities = Amenities(food=False,toilet=False,shop=False)
  result = route_finder(
      origin="14 Shaftesbury Ave, Southampton",
      destination="14 Sinclair Gardens, Bishopbriggs",
      range_left_km=350,
      vehicle_range_km=350,
      desired_soc=0.2,
      soc_buffer=(0.2,0.8),
      trip_leniency=1.4,
      max_stops=3,
      connection_types=[25,33,2,3],
      include_amenities=amenities,
      min_charging_speed=0,
      battery_capacity_kwh=65,
      vehicle_charging_speed_kw=50,
      per_leg_candidate_limit=200,
  )

  routes = result.get("routes", [])
#
#   # set_estimators = generate_estimators(42, 4, 1000, True)
#   #
#   weight = [0.4,0.2,0.3,0.1]
#
#   df = import_routes_df("routes_summary.csv")
#   routes_list = df.to_numpy()  # dedup using the numpy helper, but keep ids
#   route_ids = df.index.to_numpy()
#   dedup_routes, dedup_route_ids = remove_duplicate_routes(routes_list,route_ids)
#   df_dedup = df.loc[dedup_route_ids] # build a deduped DF for printing original values
#   norm_routes = normalise_routes(dedup_routes,[True,True,True,True])
#   print(norm_routes)
#
#   print(generate_choices(norm_routes, dedup_route_ids, weight,3))
#
#   #
#   # top_routes = evaluation(
#   #     5,
#   #     norm_routes,
#   #     dedup_route_ids,  # IMPORTANT: use dedup ids consistently
#   #     set_estimators,
#   #     5,
#   #     routes_original_df=df_dedup,
#   #     rewards=(5, 3, 1)
#   # )
#   #
#   # top_ids, _, _, utilities = top_routes
#   # results_df = df_dedup.loc[top_ids].copy()
#   # results_df["route_utility"] = utilities
#   # print(results_df)
#
#
# ###OLD CODE###
# # def evaluation(route_chosen, routes, estimators):
# #     updated = []
# #     for weights,score in estimators:
# #         est_route = predict(routes, (weights,score))
# #         if est_route == route_chosen:
# #             score += 1
# #         updated.append((weights,score))
# #     return updated