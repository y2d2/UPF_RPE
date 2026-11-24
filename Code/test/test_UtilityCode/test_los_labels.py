"""Unit tests for Code.UtilityCode.los_labels.los_label."""
import numpy as np
import pytest

from Code.UtilityCode.los_labels import los_label


def _old_loop_label(d_meas, d_true, sigma, factor):
    """Copy of the pre-refactor Measurement.get_uwb_LOS loop logic.

    Args:
        d_meas: Measured ranges.
        d_true: True ranges.
        sigma: Range noise standard deviation.
        factor: Threshold multiplier.

    Returns:
        np.ndarray: Float array, 1 = LOS.
    """
    los_state = np.zeros(len(d_meas))
    for i in range(len(d_meas)):
        if np.abs(d_meas[i] - d_true[i]) < factor * sigma:
            los_state[i] = 1
    return los_state


def test_two_sided_vs_one_sided():
    """Negative errors beyond the threshold are NLOS only in two-sided mode."""
    d_true = np.array([5.0, 5.0, 5.0, 5.0, 5.0])
    d_meas = np.array([5.0, 5.5, 4.5, 6.0, 4.0])  # errors 0, .5, -.5, 1, -1
    two = los_label(d_meas, d_true, sigma=0.25, factor=3.0, two_sided=True)
    one = los_label(d_meas, d_true, sigma=0.25, factor=3.0, two_sided=False)
    np.testing.assert_array_equal(two, [1.0, 1.0, 1.0, 0.0, 0.0])
    np.testing.assert_array_equal(one, [1.0, 1.0, 1.0, 0.0, 1.0])
    assert two.dtype == np.float64 and one.dtype == np.float64


def test_strict_boundary_is_nlos():
    """An error exactly equal to factor*sigma is NLOS (strict inequality)."""
    # factor*sigma = 2 * 0.5 = 1.0, exactly representable.
    d_true = np.array([0.0, 0.0, 0.0])
    d_meas = np.array([1.0, -1.0, np.nextafter(1.0, 0.0)])
    np.testing.assert_array_equal(los_label(d_meas, d_true, 0.5, 2.0), [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(los_label(d_meas, d_true, 0.5, 2.0, two_sided=False), [0.0, 1.0, 1.0])


@pytest.mark.parametrize("two_sided", [True, False])
def test_nan_is_nlos(two_sided):
    """NaN in measured or true range yields NLOS (0.0) without warnings."""
    d_meas = np.array([np.nan, 1.0, 1.0])
    d_true = np.array([1.0, np.nan, 1.0])
    with np.errstate(all="raise"):
        out = los_label(d_meas, d_true, 0.25, 3.0, two_sided=two_sided)
    np.testing.assert_array_equal(out, [0.0, 0.0, 1.0])


def test_default_factor_is_three():
    """Default factor is 3 and default mode is two-sided."""
    out = los_label([0.74, 0.76, -0.76], [0.0, 0.0, 0.0], 0.25)
    np.testing.assert_array_equal(out, [1.0, 0.0, 0.0])


@pytest.mark.parametrize("factor", [2, 3.0])
def test_equivalence_with_old_loop(factor):
    """Vectorised rule matches the old per-element loop on random data."""
    rng = np.random.default_rng(1234)
    n = 5000
    d_true = rng.uniform(0.5, 20.0, n)
    d_meas = d_true + rng.normal(0.0, 0.25, n) + rng.exponential(0.5, n) * (rng.random(n) < 0.3)
    d_meas[rng.random(n) < 0.05] *= -1.0  # include large negative errors
    expected = _old_loop_label(d_meas, d_true, 0.25, factor)
    got = los_label(d_meas, d_true, 0.25, factor, two_sided=True)
    np.testing.assert_array_equal(got, expected)
    assert got.dtype == expected.dtype
    # also accepts plain lists
    np.testing.assert_array_equal(los_label(list(d_meas), list(d_true), 0.25, factor), expected)
