import pandas as pd
import ast
import numpy as np
from numpy.random import default_rng

from try8.preferences.preference_elicitation_fixed import generate_estimators, \
    preference_elicitation_fixed, import_routes_df
from try8.preferences.preference_elicitation_evolutionary import \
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

def run_experiment(experiment_cases, replication: int):



    for case in experiment_cases:
        method = case['method']
        seed = case['seed']
        case_id = case['id']

        #Estimator Parameters
        est_params = {
            "num_est": case['n_estimators'],
            "selection": (case['est_method'],case['est_value']),
            "w_vector_params" : {
                "weight_mode": case['weight_mode'],
                "w_vector_size": case['w_vector_size'],
                "ranges": case['ranges'],
            }
        }

        #Route Parameters
        route_df = import_routes_df(case['routes_file'])
        route_matrices = route_df.to_numpy()
        route_ids = route_df.index.to_numpy()

        route = {
            "routes_ids": route_ids,
            "routes_matrix": route_matrices,
            "routes_df": route_df,
            "lower_is_better": case['lower_is_better'],
        }

        #Route Selection Parameters
        r_selection_params = {
            "iterations": case['iterations'],
            "num_choices": case['num_choices'],
            "rewards": case['rewards'],
            "random": case['random'],
        }

        for i in range(replication):
            print("This is run", i)
            rng = default_rng(seed+i)
            ground_truth = rng.dirichlet(np.ones(est_params["w_vector_params"]["w_vector_size"]))

            exp_params = {"ground_truth": ground_truth,
                          "manual": False, "export_file": None}


            if method == "fixed":
                pred_weights = preference_elicitation_fixed(routes=route,
                                                          estimators_params=est_params,
                                                          route_selection_params=r_selection_params,
                                                          experiment_params=exp_params,
                                                          seed=42)
            elif method == "evolutionary":
                evolution_params = {
                    "random_perc": case['random_perc'],
                    "fail_thresh": case['fail_threshold'],
                }

                pred_weights = preference_elicitation_evolutionary(routes=route,
                                                                   estimators_params=est_params,
                                                                   route_selection_params=r_selection_params,
                                                                   experiment_params=exp_params,
                                                                   evolutionary_params=evolution_params,
                                                                   seed=42)
            elif method == "improved_evolutionary":
                pass
            else:
                raise ValueError(
                "Method must be either 'fixed' or 'evolutionary' or 'improved_evolutionary'")
                # --TODO: will need to input the folder/directory to store data into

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

    run_experiment(experiment_cases, replication)