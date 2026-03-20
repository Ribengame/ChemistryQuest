from __future__ import annotations

import numpy as np

MU_STAR_DEFAULT = 0.10


def compute_critical_temperature(
    theta_d: np.ndarray | float,
    lambda_ep: np.ndarray | float,
    mu_star: float = MU_STAR_DEFAULT,
) -> np.ndarray:
    """McMillan / Allen-Dynes baseline equation used as the screening metric."""

    theta_d_arr = np.asarray(theta_d, dtype=np.float64)
    lambda_arr = np.asarray(lambda_ep, dtype=np.float64)
    denominator = lambda_arr - mu_star * (1.0 + 0.62 * lambda_arr)
    safe = denominator > 1.0e-6

    tc = np.zeros_like(theta_d_arr, dtype=np.float64)
    exponent = np.zeros_like(theta_d_arr, dtype=np.float64)
    exponent[safe] = -1.04 * (1.0 + lambda_arr[safe]) / denominator[safe]
    tc[safe] = (theta_d_arr[safe] / 1.45) * np.exp(np.clip(exponent[safe], -80.0, 80.0))
    return np.clip(tc, 0.0, 5000.0)

