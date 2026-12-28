import numpy as np
import pytest

from sprotmetrics import foreground_background_coverage


def test_perfect_foreground_coverage():
    foreground = np.array([[1, 1], [0, 0]])
    cells = np.array([[1, 1], [0, 0]])

    result = foreground_background_coverage(foreground, cells)

    assert result["fraction_foreground_occupied_by_cells"] == pytest.approx(1.0)
    assert result["one_minus_fraction_background_occupied_by_cells"] == pytest.approx(1.0)


def test_partial_foreground_and_background_coverage():
    foreground = np.array([[1, 1], [0, 0]])
    cells = np.array([[1, 0], [1, 0]])

    result = foreground_background_coverage(foreground, cells)

    assert result["fraction_foreground_occupied_by_cells"] == pytest.approx(0.5)
    assert result["one_minus_fraction_background_occupied_by_cells"] == pytest.approx(0.5)


def test_empty_foreground():
    foreground = np.zeros((2, 2), dtype=int)
    cells = np.zeros((2, 2), dtype=int)

    result = foreground_background_coverage(foreground, cells)

    assert np.isnan(result["fraction_foreground_occupied_by_cells"])
    assert result["one_minus_fraction_background_occupied_by_cells"] == pytest.approx(1.0)


def test_empty_background():
    foreground = np.ones((2, 2), dtype=int)
    cells = np.ones((2, 2), dtype=int)

    result = foreground_background_coverage(foreground, cells)

    assert result["fraction_foreground_occupied_by_cells"] == pytest.approx(1.0)
    assert np.isnan(result["one_minus_fraction_background_occupied_by_cells"])


def test_shape_mismatch_raises():
    foreground = np.zeros((2, 2), dtype=int)
    cells = np.zeros((3, 2), dtype=int)

    with pytest.raises(ValueError, match="same shape"):
        foreground_background_coverage(foreground, cells)

