import pytest

from unyt import K, degC, degF, delta_degC, delta_degF, unyt_quantity
from unyt.exceptions import InvalidUnitOperation


def test_interval_to_offset_raises():
    with pytest.raises(InvalidUnitOperation):
        (3 * delta_degC).to(degC)
    with pytest.raises(InvalidUnitOperation):
        (3 * degC).to(delta_degC)
    with pytest.raises(InvalidUnitOperation):
        (3 * delta_degF).to(degF)
    with pytest.raises(InvalidUnitOperation):
        (3 * degF).to(delta_degF)


def test_kelvin_celsius_affine_stays():
    assert (0 * degC).to(K) == 273.15 * K
    assert (273.15 * K).to(degC) == 0 * degC


def test_interval_to_kelvin_stays():
    assert (3 * delta_degC).to(K) == 3 * K


@pytest.mark.parametrize("method", ["to", "convert_to_units"])
@pytest.mark.parametrize(
    "source, target", [("mdelta_degC", "degC"), ("degC", "mdelta_degC")]
)
def test_prefixed_interval_to_offset_raises(method, source, target):
    quantity = unyt_quantity(3000.0, source)
    original_units = quantity.units
    with pytest.raises(InvalidUnitOperation):
        getattr(quantity, method)(target)
    assert quantity.value == 3000.0
    assert quantity.units is original_units


def test_prefixed_interval_to_kelvin_stays():
    assert unyt_quantity(3000.0, "mdelta_degC").to(K) == 3 * K
