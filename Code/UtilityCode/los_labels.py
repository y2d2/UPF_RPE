"""Central ground-truth LOS/NLOS label rule for UWB range measurements.

This module is the single definition of the LOS label used across UPF_RPE,
NLOS_RPE and RPE_NLOS_NN. Paper convention: two-sided, factor 3, sigma 0.25 m.
"""
import numpy as np


def los_label(d_meas, d_true, sigma, factor=3.0, two_sided=True):
    """Label UWB range measurements as LOS (1.0) or NLOS (0.0).

    A measurement is LOS when its range error ``e = d_meas - d_true`` is
    strictly below ``factor * sigma``:

    * two-sided: LOS iff ``|e| < factor * sigma``
    * one-sided: LOS iff ``e < factor * sigma`` (only positive, i.e. too long,
      ranges are flagged as NLOS)

    The inequality is strict, so an error exactly equal to ``factor * sigma``
    is NLOS. NaN in ``d_meas`` or ``d_true`` gives NLOS (0.0), because every
    comparison with NaN is False.

    Args:
        d_meas: Measured ranges, array-like (any shape).
        d_true: True ranges, array-like, broadcastable with ``d_meas``.
        sigma: LOS range noise standard deviation (m).
        factor: Threshold multiplier on ``sigma``. Defaults to 3.0.
        two_sided: Use the absolute error if True, the signed error if False.

    Returns:
        np.ndarray: Float array of the broadcast shape, 1.0 = LOS, 0.0 = NLOS.
    """
    err = np.asarray(d_meas, dtype=float) - np.asarray(d_true, dtype=float)
    if two_sided:
        err = np.abs(err)
    with np.errstate(invalid="ignore"):
        return (err < factor * sigma).astype(float)
