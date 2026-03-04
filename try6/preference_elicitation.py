import numpy as np
import pandas as pd
from numpy.random import default_rng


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


        estimators.append({"weights": weights, "score": 0})
    return estimators

def calc_all_route_utility(routes, estimator):
    routes = np.asarray(routes)
    return routes @ estimator["weights"]

def predict(routes, routes_id, estimator, top_k=3):
    routes_utility = calc_all_route_utility(routes, estimator)
    ranked_pos = np.argsort(routes_utility)[::-1]

    # map positions → route_id
    ranked_ids = routes_id[ranked_pos]

    return ranked_ids[:top_k]

def evaluation_one(route_chosen, route_choices, route_choices_id, estimators, rewards=(5,3,1), iteration:int = None):
    top_k = len(rewards)

    for est in estimators:
        ranked_ids = predict(route_choices, route_choices_id, est, top_k=top_k)

        for rank, rid in enumerate(ranked_ids):
            if rid == route_chosen and rank < len(rewards):
                if iteration is None:
                  est["score"] += rewards[rank]
                else:
                  est["score"] = ((est["score"]*iteration)+rewards[rank])/(iteration+1)
                break
    return estimators


def route_selection(routes, routes_ids, estimators, top_k=3):
  routes = np.asarray(routes)
  total_utility = np.zeros(routes.shape[0], dtype=float)

  for est in estimators:
    fitness = max(est["score"], 0) + 1
    total_utility += (fitness * calc_all_route_utility(routes, est))

  ranked_pos = np.argsort(total_utility)[::-1][:top_k]

  selected_ids = routes_ids[ranked_pos]
  selected_routes = routes[ranked_pos]

  return selected_ids, selected_routes, ranked_pos, total_utility[ranked_pos]

# def route_selection(routes, routes_ids, estimators, top_k=3):
#   routes = np.asarray(routes)
#   scores = np.array([max(e["score"], 0)+1 for e in estimators], dtype=float)
#   probs = scores / scores.sum()
#   est = np.random.choice(estimators, p=probs)     # sample ONE estimator
#   total_utility = calc_all_route_utility(routes, est)
#   ranked_pos = np.argsort(total_utility)[::-1][:top_k]
#   return routes_ids[ranked_pos], routes[ranked_pos], ranked_pos, total_utility[ranked_pos]

def evaluation(iterations, routes_norm, routes_ids, estimators, top_k,
    routes_original_df, rewards=(5, 3, 1)):
  for i in range(iterations):
    chosen_ids, chosen_norm, chosen_pos, route_utilities = route_selection(
        routes_norm, routes_ids, estimators, top_k
    )

    print("\nIteration", i)
    print("Top choices (original values):")
    result_df = routes_original_df.loc[chosen_ids].copy()
    result_df["route_utility"] = route_utilities
    print(result_df.to_string())
    print(chosen_norm)


    route_chosen = int(input("Choose a route (route_id): ").strip())
    evaluation_one(route_chosen, chosen_norm, chosen_ids, estimators, rewards,i)

  return route_selection(routes_norm, routes_ids, estimators, top_k)

def import_routes(file):
    df = pd.read_csv(file)

    # use route_id as index
    df = df.set_index("route_id")

    routes_matrix = df.to_numpy()     # features only
    route_id = df.index.to_numpy()   # route_id mapping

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
  dedup_routes, dedup_route_ids = remove_duplicate_routes(routes_list,route_ids)
  df_dedup = df.loc[dedup_route_ids] # build a deduped DF for printing original values
  norm_routes = normalise_routes(dedup_routes,[True,True,True,True])
  print(norm_routes)

  top_routes = evaluation(
      5,
      norm_routes,
      dedup_route_ids,  # IMPORTANT: use dedup ids consistently
      set_estimators,
      5,
      routes_original_df=df_dedup,
      rewards=(5, 3, 1)
  )

  top_ids, _, _, utilities = top_routes
  results_df = df_dedup.loc[top_ids].copy()
  results_df["route_utility"] = utilities
  print(results_df)
