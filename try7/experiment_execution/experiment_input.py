import pandas as pd
import ast
import numpy as np
from numpy.random import default_rng

from try7.preferences.preference_elicitation import generate_estimators, \
    preference_elicitation_fixed, import_routes_df
from try6.preference_elicitation_online_estimators import \
    preference_elicitation_evolutionary


def read_experiment_cases(file):
    df = pd.read_csv(file)

    # Convert rewards string → tuple
    df['rewards'] = df['rewards'].apply(lambda x: tuple(ast.literal_eval(x)))

    # Convert lower_is_better string → list of bools  ← FIX
    df['lower_is_better'] = df['lower_is_better'].apply(
        lambda x: ast.literal_eval(x) if pd.notna(x) and x != 'NULL' else None
    )

    # Convert ranges string → list of tuples (if present)  ← FIX
    df['ranges'] = df['ranges'].apply(
        lambda x: ast.literal_eval(x) if pd.notna(x) and x != 'NULL' else None
    )

    # Convert rows to dicts
    experiment_cases = df.to_dict(orient='records')

    return experiment_cases


if __name__ == '__main__':
    file = "experiment_parameters.csv"
    experiment_cases = read_experiment_cases(file)
    replication = 5  # TODO: create config file for all experiments to follow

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

    for case in experiment_cases:
        method = case['method']
        seed = case['seed']

        #Estimator Generation Parameters
        n_estimators = case['n_estimators']
        w_vector_size = case['w_vector_size']
        simplex = case['simplex']
        ranges = case['ranges']

        #Route Parameters
        routes_file = case['routes_file']
        lower_is_better = case['lower_is_better']

        #Route Selection Parameters
        iterations = case['iterations']
        top_k = case['top_k']
        reward = case['rewards']
        random = case['random']

        #Estimator Selection Parameters
        est_method = case['est_method']
        est_value = case['est_value']

        #Evolutionary Parameters
        random_perc = case['random_perc']
        fail_threshold = case['fail_threshold']

        for i in range(replication):
            print("This is run", i)
            rng = default_rng(seed+i)
            ground_truth = rng.dirichlet(np.ones(w_vector_size))
            estimators = generate_estimators(seed=seed,
                                             w_vector_size=w_vector_size,
                                             amount=n_estimators,
                                             simplex=simplex, ranges=ranges)

            route_df = import_routes_df(routes_file)
            routes_list = route_df.to_numpy()
            route_ids = route_df.index.to_numpy()

            if method == "fixed":
                preference_elicitation_fixed(iterations=iterations, routes=routes_list,
                                             routes_ids=route_ids,
                                             estimators=estimators,
                                             num_choices=top_k, routes_df=route_df,
                                             rewards=reward,
                                             lower_is_better=lower_is_better,
                                             export_weight_vector=ground_truth,
                                             random=random, seed=seed,
                                             manual=False, selection=(est_method,est_value))
            elif method == "evolutionary":
                preference_elicitation_evolutionary(route_id=None, routes=None,
                                                    seed=seed,
                                                    w_vector_size=w_vector_size,
                                                    num_est=n_estimators,
                                                    simplex=simplex,
                                                    random_perc=random_perc,
                                                    fail_thresh=fail_threshold,
                                                    num_choices=top_k)
            elif method == "improved_evolutionary":
                pass
            else:
                raise ValueError(
                "Method must be either 'fixed' or 'evolutionary' or 'improved_evolutionary'")
                # --TODO: will need to input the folder/directory to store data into