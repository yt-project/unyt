"""
Test unyt.testing module that contains utilities for writing tests.

"""

from importlib.metadata import version

import numpy as np
import pytest
from packaging.version import Version

from unyt import K, accepts, cm, degC, kg, m, meter, mm, percent, returns, second
from unyt.array import unyt_array, unyt_quantity
from unyt.dimensions import length, time
from unyt.testing import assert_allclose_units, assert_array_equal_units

NUMPY_VERSION = Version(version("numpy"))


def test_equality():
    a1 = unyt_array([1.0, 2.0, 3.0], "cm")
    a2 = unyt_array([1.0, 2.0, 3.0], "cm")
    assert_allclose_units(a1, a2)


def test_unequal_error():
    a1 = unyt_array([1.0, 2.0, 3.0], "cm")
    a2 = unyt_array([4.0, 5.0, 6.0], "cm")
    with pytest.raises(AssertionError) as exc_info:
        assert_allclose_units(a1, a2)
    msg = str(exc_info.value)
    assert "Not equal to tolerance rtol=1e-07, atol=0" in msg
    assert "Comparison units: cm" in msg
    assert "Mismatched elements: 3 / 3 (100%)" in msg
    assert "Max absolute difference" in msg
    assert "Max relative difference" in msg


def test_unequal_convertible_units():
    a1 = [1, 2] * m
    a2 = [100, 300] * cm
    with pytest.raises(AssertionError) as exc_info:
        assert_allclose_units(a1, a2, atol=10 * mm)
    msg = str(exc_info.value)
    assert "Not equal to tolerance rtol=1e-07, atol=0.01" in msg
    assert "Comparison units: m" in msg
    assert "Mismatched elements: 1 / 2 (50%)" in msg
    assert "0.33333333" in msg
    # Inputs must not be mutated in place
    assert a1.units == m
    assert a2.units == cm
    assert a2[1].value == 300


def test_unequal_dimensionless():
    with pytest.raises(AssertionError) as exc_info:
        assert_allclose_units([1, 2], [1, 3])
    msg = str(exc_info.value)
    assert "Not equal to tolerance rtol=1e-07, atol=0" in msg
    assert "Mismatched elements: 1 / 2 (50%)" in msg
    assert "Comparison units:" not in msg


def test_offset_temperature():
    assert_allclose_units([0.0, 100.0] * degC, [273.15, 373.15] * K)
    with pytest.raises(AssertionError) as exc_info:
        assert_allclose_units([0.0, 100.0] * degC, [273.15, 374.15] * K)
    msg = str(exc_info.value)
    assert f"Comparison units: {degC}" in msg
    assert "Mismatched elements: 1 / 2 (50%)" in msg


def test_conversion_error():
    a1 = unyt_array([1.0, 2.0, 3.0], "cm")
    a2 = unyt_array([1.0, 2.0, 3.0], "kg")
    with pytest.raises(
        AssertionError,
        match=(
            r"Units of actual \(cm\) and desired \(kg\) do not have equivalent "
            r"dimensions \(\(length\) vs \(mass\)\)\."
        ),
    ):
        assert_allclose_units(a1, a2)

    with pytest.raises(AssertionError, match="custom mismatch note"):
        assert_allclose_units(a1, a2, err_msg="custom mismatch note")

    with pytest.raises(
        AssertionError,
        match=r"Units of actual \(cm\) and desired \(dimensionless\)",
    ):
        assert_allclose_units(a1, [1.0, 2.0, 3.0])


def test_runtime_error():
    a1 = unyt_array([1.0, 2.0, 3.0], "cm")
    a2 = unyt_array([1.0, 2.0, 3.0], "cm")
    with pytest.raises(
        RuntimeError, match=r"Units of rtol \(cm\) are not dimensionless"
    ):
        assert_allclose_units(a1, a2, rtol=unyt_quantity(1e-7, "cm"))


def test_scaled_dimensionless_rtol():
    assert_allclose_units([100.0, 100.5] * m, [100.0, 100.0] * m, rtol=1 * percent)
    with pytest.raises(AssertionError, match="rtol=0.01"):
        assert_allclose_units([100.0, 102.0] * m, [100.0, 100.0] * m, rtol=1 * percent)


def test_atol_conversion_error():
    a1 = unyt_array([1.0, 2.0, 3.0], "cm")
    a2 = unyt_array([1.0, 2.0, 3.0], "cm")
    with pytest.raises(
        AssertionError,
        match=(
            r"Units of atol \(kg\) and actual \(cm\) do not have equivalent "
            r"dimensions \(\(mass\) vs \(length\)\)\."
        ),
    ):
        assert_allclose_units(a1, a2, atol=unyt_quantity(0.0, "kg"))

    with pytest.raises(AssertionError, match="custom atol note"):
        assert_allclose_units(
            a1, a2, atol=unyt_quantity(0.0, "kg"), err_msg="custom atol note"
        )


def test_assert_allclose_units_kwargs():
    a1 = [1.0, 2.0] * m
    a2 = [1.0, 3.0] * m
    with pytest.raises(AssertionError) as exc_info:
        assert_allclose_units(a1, a2, err_msg="Velocity mismatch", verbose=False)
    msg = str(exc_info.value)
    assert "Velocity mismatch" in msg
    assert "Comparison units: m" in msg
    assert "array(" not in msg

    # equal_nan defaults to True, matching numpy.testing.assert_allclose
    nan_arr = [1.0, np.nan] * m
    assert_allclose_units(nan_arr, nan_arr)
    with pytest.raises(AssertionError, match=r"Mismatched elements: 1 / 2 \(50%\)"):
        assert_allclose_units(nan_arr, nan_arr, equal_nan=False)

    # Shape mismatch raises AssertionError with shape details
    with pytest.raises(AssertionError, match=r"shapes \(2,\), \(3,\) mismatch"):
        assert_allclose_units([1.0, 2.0] * m, [1.0, 2.0, 3.0] * m)


@pytest.mark.skipif(
    NUMPY_VERSION < Version("2.0.0dev0"), reason="strict is new in numpy 2.0"
)
def test_assert_allclose_units_strict():
    assert_allclose_units([1, 2] * m, [1, 2] * m, strict=True)
    with pytest.raises(AssertionError, match=r"dtypes int\d+, float64 mismatch"):
        assert_allclose_units([1, 2] * m, [1.0, 2.0] * m, strict=True)
    with pytest.raises(AssertionError, match=r"shapes \(\), \(2,\) mismatch"):
        assert_allclose_units(1 * m, [1, 1] * m, strict=True)


def test_assert_array_equal_units():
    assert_array_equal_units([1, 2] * m, [1, 2] * m)
    assert_array_equal_units([1, 2], [1, 2])

    with pytest.raises(AssertionError, match=r"Mismatched elements: 1 / 2 \(50%\)"):
        assert_array_equal_units([1, 2] * m, [1, 3] * m)

    with pytest.raises(
        AssertionError, match=r"Arguments' units do not match \(got m and kg\)"
    ):
        assert_array_equal_units([1, 2] * m, [1, 3] * kg)

    with pytest.raises(AssertionError, match="unit check failed"):
        assert_array_equal_units(
            [1, 2] * m, [100, 200] * cm, err_msg="unit check failed"
        )


def test_accepts():
    @accepts(a=time, v=length / time)
    def foo(a, v):
        return a * v

    foo(a=2 * second, v=3 * meter / second)

    with pytest.raises(TypeError):
        foo(a=2 * meter, v=3 * meter / second)

    with pytest.raises(TypeError):
        foo(a=2 * second, v=3 * meter)


def test_accepts_partial():
    @accepts(a=time)
    def bar(a, v):
        return a * v

    bar(a=2 * second, v=3 * meter / second)
    bar(a=2 * second, v=3 * meter)

    with pytest.raises(TypeError):
        bar(a=2 * meter, v=3 * meter / second)

    @accepts(v=length / time)
    def baz(a, v):
        return a * v

    baz(a=2 * second, v=3 * meter / second)
    baz(a=2 * meter, v=3 * meter / second)

    with pytest.raises(TypeError):
        baz(a=2 * second, v=3 * meter)


def test_returns():
    @returns(length)
    def foo(a, v):
        return a * v

    # This usage is deprecated, but we still want to support it for now.
    with pytest.deprecated_call():

        @returns(r_unit=length)
        def bar(a, v):
            return a * v

    for func in [foo, bar]:
        func(a=2 * second, v=3 * meter / second)

        with pytest.raises(TypeError):
            func(a=2 * meter, v=3 * meter / second)

        with pytest.raises(TypeError):
            func(a=2 * second, v=3 * meter)

    # We don't support a mixture of the two usage styles.
    with pytest.raises(ValueError):

        @returns(length, r_unit=time)
        def _(a, v):  # pragma: no cover
            return a, v


def test_returns_multiple():
    @returns(time, length / time)
    def baz(a, v):
        return a, v

    baz(a=2 * second, v=3 * meter / second)

    with pytest.raises(TypeError):
        baz(a=2 * meter, v=3 * meter / second)

    with pytest.raises(TypeError):
        baz(a=2 * second, v=3 * meter)
