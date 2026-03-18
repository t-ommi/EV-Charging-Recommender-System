import pandas as pd
import ast
import numpy as np
from numpy.random import default_rng

from part3project.try7.preference_elicitation import generate_estimators, preference_elicitation_fixed
from part3project.try7.preference_elicitation_online_estimators import preference_elicitation_evolutionary


def read_experiment_cases(file):
    df = pd.read_csv(file)

    # Convert rewards string → tuple
    df['rewards'] = df['rewards'].apply(lambda x: tuple(ast.literal_eval(x)))

    # Convert rows to dicts
    experiment_cases = df.to_dict(orient='records')

    return experiment_cases


if __name__ == '__main__':
    file = "experiment_parameters.csv"
    experiment_cases = read_experiment_cases(file)
    w_vector_size = len(experiment_cases[0]['rewards'])
    replication = 5 #TODO: create config file for all experiments to follow
    seed = 42

    rng = default_rng(seed) #TODO: dunno if config should contain the rng and apply same seed to all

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

    #raw_routes = result.get("routes", [])
    #route_ids, route_matrices = routes_formatter(raw_routes)
    #print(route_ids, route_matrices)

    for case in experiment_cases:
        top_k = case['top_k']
        reward = case['rewards']
        iterations = case['iterations']

        n_estimators = case['n_estimators'] #TODO: need to add columns in the experiment_parameter.csv
        simplex = case['simplex']
        ranges = case['ranges']
        method = case['method']
        random = case['random']
        routes = case['route_file']

        random_perc = case['random_perc']
        fail_threshold = case['fail_threshold']

        for i in range(replication):
            ground_truth = rng.dirichlet(np.ones(w_vector_size))
            estimators = generate_estimators(seed=seed,w_vector_size=w_vector_size,amount=n_estimators,simplex=simplex,ranges=ranges)

            if method == "fixed":
                preference_elicitation_fixed(iterations=iterations,routes_norm=None,routes_ids=None,estimators=estimators,top_k=top_k,routes_original_df=None,rewards=reward,export_weight_vector=ground_truth,random=random,seed=seed)
            elif method == "online_estimator":
                preference_elicitation_evolutionary(route_id=None,routes=None,seed=seed,w_vector_size=w_vector_size,num_est=n_estimators,simplex=simplex,random_perc=random_perc,fail_thresh=fail_threshold,num_choices=top_k)
                #--TODO: will need to input the folder/directory to store data into
                #TODO: will need to create routes for preference elicitation to use. DECIDE whether or not to stick to one route or change for each replication
                #-------TODO: evolutionary PE uses route generation to get routes, while fixed PE imports routes from csv file... SOLUTION?: Use a parameter that checks if it's a csv or a tuple (origin, dest)



