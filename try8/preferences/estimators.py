import numpy as np
from numpy.random import default_rng

_VALID_WEIGHT_MODES = {"dirichlet", "uniform_signed", "uniform_ranges"}

def sample_weight_vector(
    rng,
    w_vector_params
):
    """
    Sample a single weight vector according to the requested generation strategy.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator used to sample weights.
    w_vector_params : dict
        Config dictionary with the following keys:
        - "weight_mode" : {"dirichlet", "uniform_signed", "uniform_ranges"}
        - "w_vector_size" : int
        - "ranges" : list of (low, high) tuples, required when
          weight_mode == "uniform_ranges"

    Returns
    -------
    numpy.ndarray
        A 1D array of sampled weights of length ``w_vector_size``.

    Raises
    ------
    ValueError
        - ``weight_mode`` is invalid
        - ``ranges`` is missing when required
        - ``ranges`` does not match ``w_vector_size``.

    Notes
    -----
    - ``dirichlet`` returns non-negative weights that sum to 1.
    - ``uniform_signed`` returns values sampled independently of [-1, 1].
    - ``uniform_ranges`` samples each dimension independently of its
      corresponding user-provided range.
    """

    #Parameter Check
    if w_vector_params["weight_mode"] not in _VALID_WEIGHT_MODES:
        raise ValueError("``weight_mode`` must be one of {}".format(_VALID_WEIGHT_MODES))

    if w_vector_params["weight_mode"] == "dirichlet":
        return rng.dirichlet(np.ones(w_vector_params["w_vector_size"]))

    if w_vector_params["weight_mode"] == "uniform_signed":
        return rng.uniform(-1.0, 1.0, size=w_vector_params["w_vector_size"])

    # uniform_ranges
    if w_vector_params["ranges"] is None:
        raise ValueError("``ranges`` must be provided when weight_mode='uniform_ranges'")
    if len(w_vector_params["ranges"]) != w_vector_params["w_vector_size"]:
        raise ValueError("``ranges`` must have the same length as ``w_vector_size``")

    weights = np.empty(w_vector_params["w_vector_size"], dtype=float)
    raw = rng.random(w_vector_params["w_vector_size"])
    for j in range(w_vector_params["w_vector_size"]):
        low, high = w_vector_params["ranges"][j]
        weights[j] = ((high - low) * raw[j]) + low
    return weights



def generate_estimators(
    seed: int,
    estimator_params: dict
):
    """
    Generate a list of estimator dictionaries with randomly initialised weight vectors.

    Each estimator dictionary contains:
    - ``weights``: a NumPy array of sampled weights
    - ``success``: initialised to 0
    - ``fail``: initialised to 0

    Parameters
    ----------
    seed : int
        Seed used to initialise the random number generator.
    estimator_params : dict
        Configuration dictionary with the following required keys:
        - "num_est" : int
            Number of estimators to generate.
        - "w_vector_params" : dict
            Parameter dictionary passed to ``sample_weight_vector``.

    Returns
    -------
    list of dict
        A list of estimator dictionaries.
    """

    estimators = []
    rng = default_rng(seed)

    for _ in range(estimator_params["num_est"]):
        weights = sample_weight_vector(
            rng,
            estimator_params["w_vector_params"]
        )
        estimators.append({"weights": weights, "success": 0, "fail": 0})

    return estimators

def aggregate_weight_vector(estimators,estimator_params: dict):
    """
    Aggregate estimator weights using estimator["success"].

    Parameters
    ----------
    estimators : list[dict]
        Each estimator must contain:
        - "weights": np.ndarray
        - "success": numeric
    estimators_params : dict
        Configuration dictionary with the following required keys:
        - "num_est" : int
            Number of estimators to generate.
        - w_vector_params : dict
            Config dictionary with the following keys:
                - "weight_mode" : {"dirichlet", "uniform_signed", "uniform_ranges"}
                - "w_vector_size" : int
                - "ranges" : list of (low, high) tuples, required when weight_mode == "uniform_ranges"
        selection : tuple(bool, int) or None
            Optional selection strategy:
                - (True, k): use top-k estimators by success
                - (False, k): use all estimators within k% of the best success

    Returns
    -------
    np.ndarray
        Aggregated weight vector.
    """
    w_vector_params = estimator_params["w_vector_params"]
    selection = estimator_params["selection"]

    if not estimators:
        if w_vector_params["w_vector_size"] is None:
            raise ValueError("w_size must be provided when estimators is empty")
        if w_vector_params["weight_mode"] == "dirichlet":
            return np.ones(w_vector_params["w_vector_size"], dtype=float) / w_vector_params["w_vector_size"]
        return np.zeros(w_vector_params["w_vector_size"], dtype=float)

    pool = estimators

    if selection is not None:
        use_top_k, k = selection
        scores = np.array([est["success"] for est in estimators], dtype=float)

        if use_top_k:
            # top-k mode
            k = min(k, len(estimators))
            idx = np.argsort(scores)[::-1][:k]
            pool = [estimators[i] for i in idx]
        else:
            # within k% of best
            best_score = scores.max()
            threshold = best_score * (1 - k / 100.0)
            pool = [est for est in estimators if est["success"] >= threshold]

        if not pool: #Check if pool is empty, if so refill with all estimators
            pool = estimators

    effective_weight = np.zeros_like(pool[0]["weights"], dtype=float)
    total_score = 0.0

    for est in pool:
        score = max(float(est["success"]), 0.0)
        effective_weight += score * np.asarray(est["weights"], dtype=float)
        total_score += score

    if total_score == 0:
        fallback = np.mean(
            [np.asarray(est["weights"], dtype=float) for est in pool],
            axis=0,
        )
        if w_vector_params["weight_mode"] == "dirichlet":
            score = fallback.sum()
            return fallback / score if score > 0 else np.ones_like(fallback) / len(fallback)
        return fallback

    effective_weight = effective_weight / total_score

    if w_vector_params["weight_mode"] == "dirichlet":
        score = effective_weight.sum()
        return effective_weight / score if score > 0 else np.ones_like(effective_weight) / len(effective_weight)

    return effective_weight