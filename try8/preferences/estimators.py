import numpy as np
from numpy.random import default_rng

_VALID_WEIGHT_MODES = {"dirichlet", "uniform_signed", "uniform_ranges"}

def sample_weight_vector(
    rng,
    w_vector_size: int,
    weight_mode: str | None = None,
    ranges: list[tuple[float, float]] | tuple[tuple[float, float], ...] | None = None,
):
    """
    Sample a single weight vector according to the requested generation strategy.
    """

    #Parameter Check
    if weight_mode not in _VALID_WEIGHT_MODES:
        raise ValueError("``weight_mode`` must be one of {}".format(_VALID_WEIGHT_MODES))

    if weight_mode == "dirichlet":
        return rng.dirichlet(np.ones(w_vector_size))

    if weight_mode == "uniform_signed":
        return rng.uniform(-1.0, 1.0, size=w_vector_size)

    # uniform_ranges
    if ranges is None:
        raise ValueError("``ranges`` must be provided when weight_mode='uniform_ranges'")
    if len(ranges) != w_vector_size:
        raise ValueError("``ranges`` must have the same length as ``w_vector_size``")

    weights = np.empty(w_vector_size, dtype=float)
    raw = rng.random(w_vector_size)
    for j in range(w_vector_size):
        low, high = ranges[j]
        weights[j] = ((high - low) * raw[j]) + low
    return weights



def generate_estimators(
    seed: int,
    w_vector_size: int,
    amount: int,
    ranges: tuple | list | None = None,
    weight_mode: str | None = None,
):
    """
    Generate a list of estimator dictionaries with randomly initialised weight vectors.

    Each estimator is represented as a dictionary containing:
    - ``weights``: a NumPy array of floats
    - ``success``: initialised to 0
    - ``fail``: initialised to 0

    Parameters
    ----------
    seed : int
        Seed for the random number generator.
    w_vector_size : int
        The number of weights in each estimator (i.e. the dimensionality of the
        weight vector).
    amount : int
        The number of estimators to generate.
    ranges : list of tuples(float, float) or None
        A list of tuples ``(low, high)`` specifying the range for each weight
        dimension. Only required when ``weight_mode='uniform_ranges'``.
    weight_mode : str or None
        Explicit sampling strategy. Supported values:
        - ``"dirichlet"``
        - ``"uniform_signed"``
        - ``"uniform_ranges"``

    Returns
    -------
    list[dict]
        A list containing ``amount`` estimator dictionaries.
    """
    estimators = []
    rng = default_rng(seed)

    for _ in range(amount):
        weights = sample_weight_vector(
            rng,
            w_vector_size=w_vector_size,
            weight_mode=weight_mode,
            ranges=ranges,
        )
        estimators.append({"weights": weights, "success": 0, "fail": 0})

    return estimators

def aggregate_weight_vector(estimators, w_size, selection=None, weight_mode=None):
    """
    Aggregate estimator weights using estimator["success"].

    Parameters
    ----------
    estimators : list[dict]
        Each estimator must contain:
        - "weights": np.ndarray
        - "success": numeric
    w_size : int or None
        Required only when estimators may be empty.
    selection : tuple(bool, int) or None
        Optional selection strategy:
        - (True, k): use top-k estimators by success
        - (False, k): use all estimators within k% of the best success
    weight_mode : str or None
        Used only for fallback / renormalisation, e.g. "dirichlet".

    Returns
    -------
    np.ndarray
        Aggregated weight vector.
    """
    if not estimators:
        if w_size is None:
            raise ValueError("w_size must be provided when estimators is empty")
        if weight_mode == "dirichlet":
            return np.ones(w_size, dtype=float) / w_size
        return np.zeros(w_size, dtype=float)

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
        if weight_mode == "dirichlet":
            score = fallback.sum()
            return fallback / score if score > 0 else np.ones_like(fallback) / len(fallback)
        return fallback

    effective_weight = effective_weight / total_score

    if weight_mode == "dirichlet":
        score = effective_weight.sum()
        return effective_weight / score if score > 0 else np.ones_like(effective_weight) / len(effective_weight)

    return effective_weight