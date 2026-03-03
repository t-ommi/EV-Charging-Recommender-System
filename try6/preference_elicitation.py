import numpy as np
import pandas as pd
from numpy.random import default_rng


def generate_estimators(seed,w_vector_size, amount, simplex=True,ranges=None):
    estimators = []
    rng = default_rng(seed)
    for _ in range(amount):
        raw = rng.random(w_vector_size)
        print(raw)
        weights = np.empty(w_vector_size, dtype=float)

        if not simplex:
            for j in range(w_vector_size):
                low, high = ranges[j]
                weights[j] = ((high - low) * raw[j]) + low
        else:
            weights = rng.dirichlet(np.ones(w_vector_size))
            weights[-1] = 1.0 - weights[:-1].sum()
            print(sum(weights))

        estimators.append({"weights": weights, "score": 0})
    return estimators

def calc_all_route_utility(routes, estimator):
    routes = np.asarray(routes)
    return routes @ estimator["weights"]

def predict(routes, route_ids, estimator, top_k=3):
    routes_utility = calc_all_route_utility(routes, estimator)
    ranked_pos = np.argsort(routes_utility)[::-1]

    # map positions → route_id
    ranked_ids = route_ids[ranked_pos]

    return ranked_ids[:top_k]

def evaluation_one(route_chosen, route_choices, route_choices_id, estimators, rewards=(5,3,1)):
    top_k = len(rewards)

    for est in estimators:
        ranked_ids = predict(route_choices, route_choices_id, est, top_k=top_k)

        for rank, rid in enumerate(ranked_ids):
            if rid == route_chosen and rank < len(rewards):
                est["score"] += rewards[rank]
                #ALT: est["score"] = (est["score"]*N+rewards[rank])/N+1 where N is iteration
                break
    return estimators

def route_selection(routes, routes_ids, estimators, top_k=3):
    routes = np.asarray(routes)
    total_utility = np.zeros(routes.shape[0], dtype=float)

    for est in estimators:
        fitness = max(est["score"], 0) + 1
        total_utility += fitness * calc_all_route_utility(routes, est)

    ranked_pos = np.argsort(total_utility)[::-1][:top_k]

    selected_ids = routes_ids[ranked_pos]
    selected_routes = routes[ranked_pos]

    return selected_ids, selected_routes


def evaluation(iterations, routes, routes_ids, estimators,top_k, rewards=(5,3,1)):
    for i in iterations:
        route_choices_id, route_choices = route_selection(routes, routes_ids,estimators,top_k)

        route_chosen = input("Choose a route: ")
        evaluation_one(route_chosen, route_choices, route_choices_id, estimators, rewards)


    pass

def import_routes(file):
    df = pd.read_csv(file)

    # use route_id as index
    df = df.set_index("route_id")

    routes_matrix = df.to_numpy()     # features only
    route_ids = df.index.to_numpy()   # route_id mapping

    return routes_matrix, route_ids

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

if __name__ == '__main__':
    set_estimators = generate_estimators(42,4,4,True,[(34,65),(45,23),(1,10),(10,50)], )
    print(set_estimators)

    routes_list, route_ids = import_routes("routes_summary.csv")
    norm_routes = normalise_routes(routes_list)
    updated = evaluation_one(313, routes_list, route_ids, set_estimators)
    print(updated)


###OLD CODE###
# def evaluation(route_chosen, routes, estimators):
#     updated = []
#     for weights,score in estimators:
#         est_route = predict(routes, (weights,score))
#         if est_route == route_chosen:
#             score += 1
#         updated.append((weights,score))
#     return updated