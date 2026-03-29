import numpy as np
from numpy.random import default_rng


def generate_estimators(seed: int, w_vector_size: int, amount: int, simplex: bool = True, ranges: tuple=None):
    """
    Generate a list of estimator dictionaries with randomly initialised weight vectors
    Each estimator is represented as a dictionary containing:
    - "weights": a NumPy array of floats
    - "success": initialised to 0
    - "fail": initialised to 0

    Parameters
    ----------
    seed: int
        Seed for the random number generator
    w_vector_size: int
        The number of weights in each estimator (i.e., the dimensionality of the weight vector).
    amount: int
        The number of estimators to generate
    simplex: bool
        If True, each weight vector is sampled from a Dirichlet distribution,
        ensuring that all weights are non-negative and sum to 1 (i.e., lie on a simplex).

        If False, each weight is sampled independently of a uniform distribution
        within the bounds specified in ``ranges``.
    ranges: list of tuples(float, float) or None
        A list of tuples (low, high) specifying the range for each weight dimension.
        Required if ``simplex=False``. The length of ``ranges`` must match ``w_vector_size``.

    Returns
    -------
    estimators: list of dictionaries
        A list containing ``amount`` estimator dictionaries.

    Raises
    -------
    ValueError
        If ``simplex=False`` and ``ranges`` is ``None``.
    ValueError
        If ``simplex=False`` and ``len(ranges) != w_vector_size``.
    """


    estimators = []
    rng = default_rng(seed)

    # Validate input arguments
    if not simplex:
        if ranges is None:
            raise ValueError("``ranges`` must be provided when ``simplex=False``")
        if len(ranges) != w_vector_size:
            raise ValueError("``ranges`` must have the same length as ``w_vector_size``")

    #Loop to create the requested number of estimators
    for _ in range(amount):
        # Initialise empty array for weights
        weights = np.empty(w_vector_size, dtype=float)

        if simplex: #If simplex is requested, ignore ranges and sample from Dirichlet distribution
            weights = rng.dirichlet(np.ones(w_vector_size))
        else: #If not using simplex, scale each random value into its specified range
            # Generate uniform random values in [0, 1] for each weight dimension
            raw = rng.random(w_vector_size)
            for j in range(w_vector_size):
                low, high = ranges[j]

                # Linearly map raw[j] from [0,1) → [low, high]
                weights[j] = ((high - low) * raw[j]) + low

        estimators.append({"weights": weights, "success": 0, "fail": 0})
    return estimators