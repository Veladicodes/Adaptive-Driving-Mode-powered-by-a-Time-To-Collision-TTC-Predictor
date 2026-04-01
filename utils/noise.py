"""
utils/noise.py
==============
Sensor noise utilities for the ACC simulation.

Real RADAR/LIDAR sensors are not perfect.  This module introduces
additive Gaussian noise to simulated sensor readings to make the
experiment more realistic and evaluate controller robustness.
"""

import numpy as np
from config.config import NOISE_STD_VELOCITY, NOISE_STD_DISTANCE


def add_gaussian_noise(
    value: float,
    std: float | None = None,
    seed: int | None = None,
) -> float:
    """
    Add zero-mean Gaussian (white) noise to a scalar sensor reading.

    Parameters
    ----------
    value : float
        The clean (ground-truth) sensor value.
    std : float, optional
        Standard deviation of the noise.  If ``None``, the default
        chosen depends on context — the caller should supply it
        explicitly when possible.  Falls back to ``NOISE_STD_DISTANCE``.
    seed : int, optional
        Fixed seed for reproducibility (unit tests).  Leave ``None``
        for stochastic behaviour.

    Returns
    -------
    float
        Noisy measurement.
    """
    if std is None:
        std = NOISE_STD_DISTANCE

    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=std)
    return float(value + noise)


def add_gaussian_noise_array(
    values: np.ndarray,
    std: float = NOISE_STD_DISTANCE,
    seed: int | None = None,
) -> np.ndarray:
    """
    Add zero-mean Gaussian noise to an entire array (vectorised form).

    Parameters
    ----------
    values : np.ndarray
        Array of clean sensor readings.
    std : float
        Noise standard deviation.
    seed : int, optional
        Fixed seed for reproducibility.

    Returns
    -------
    np.ndarray
        Noisy array of the same shape as ``values``.
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=std, size=values.shape)
    return values + noise
