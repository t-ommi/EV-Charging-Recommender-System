# Small tolerances so routes that are "basically identical" aren't kept
EPS_DIST_KM = 1.0
EPS_TIME_H  = 0.05
EPS_STOPS   = 0  # keep as 0 (stops are discrete)

def dominates(a, b, eps_dist=EPS_DIST_KM, eps_time=EPS_TIME_H, eps_stops=EPS_STOPS):
    """
    Return True if route `a` epsilon-dominates route `b`.

    Minimisation on:
      - total_distance
      - total_stop_time
      - num_stops
    """
    da, ta, sa = a["total_distance"], a["total_stop_time"], a["num_stops"]
    db, tb, sb = b["total_distance"], b["total_stop_time"], b["num_stops"]

    # A must be no worse on all objectives (within tolerance)
    no_worse = (da <= db + eps_dist) and (ta <= tb + eps_time) and (sa <= sb + eps_stops)
    # A must be strictly better in at least one objective
    strictly_better = (da < db - eps_dist) or (ta < tb - eps_time) or (sa < sb - eps_stops)
    return no_worse and strictly_better


def try_add_pareto(pareto, cand, pareto_max=5000,
                   eps_dist=EPS_DIST_KM, eps_time=EPS_TIME_H, eps_stops=EPS_STOPS):
    """
    Attempt to insert `cand` into the Pareto frontier list `pareto`.

    - Removes routes dominated by `cand`
    - Rejects `cand` if it is dominated
    - Keeps frontier size bounded
    """

    #If any existing route in pareto dominates candidate -> discard
    for r in pareto:
        if dominates(r, cand, eps_dist, eps_time, eps_stops):
            return False

    #Remove routes that the candidate dominates
    kept = []
    for r in pareto:
        if not dominates(cand, r, eps_dist, eps_time, eps_stops):
            kept.append(r)
    kept.append(cand)
    pareto[:] = kept

    if len(pareto) > pareto_max:
        pareto.sort(key=lambda x: (x["num_stops"], x["total_stop_time"], x["total_distance"]))
        del pareto[pareto_max:]

    return True