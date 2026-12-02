import pytest
from atsms.data import prepare_series


def test_prepare_series_drops_invalid_values():
    series = prepare_series([1, 2, 3, float("nan"), float("inf"), 4, 5, 6])
    assert len(series) == 6


def test_prepare_series_requires_six_valid_observations():
    with pytest.raises(ValueError):
        prepare_series([1, 2, 3, 4, 5])


def test_prepare_series_requires_variation():
    with pytest.raises(ValueError):
        prepare_series([2, 2, 2, 2, 2, 2])
