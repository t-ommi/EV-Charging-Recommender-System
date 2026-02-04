EPS_DIST_KM = 1.0
EPS_TIME_H  = 0.05

def dominates(a, b,
              eps_dist=EPS_DIST_KM,
              eps_time=EPS_TIME_H):
    """Return True if route an epsilon-dominates route b."""
    da, ta = a["total_distance"], a["total_stop_time"]
    db, tb = b["total_distance"], b["total_stop_time"]

    no_worse = (da <= db + eps_dist) and (ta <= tb + eps_time)
    strictly_better = (da < db - eps_dist) or (ta < tb - eps_time)
    return no_worse and strictly_better


def try_add_pareto(pareto, cand,
                   eps_dist=EPS_DIST_KM,
                   eps_time=EPS_TIME_H,
                   pareto_max=5000):
    """
    Try to add candidate route to Pareto set.
    Mutates `pareto` list in-place.
    Returns True if kept, False if discarded.
    """

    # reject if dominated by any existing
    for r in pareto:
        if dominates(r, cand, eps_dist, eps_time):
            return False

    # otherwise remove routes dominated by candidate
    kept = []
    for r in pareto:
        if not dominates(cand, r, eps_dist, eps_time):
            kept.append(r)
    kept.append(cand)
    pareto[:] = kept

    # optional hard cap to prevent runaway
    if len(pareto) > pareto_max:
        pareto.sort(key=lambda x: (x["total_distance"], x["total_stop_time"]))
        del pareto[pareto_max:]

    return True