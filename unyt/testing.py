"""
Utilities for writing tests

"""

import warnings

from unyt.array import NULL_UNIT, unyt_array, unyt_quantity
from unyt.exceptions import UnitConversionError, UnitOperationError


def _units_identical(u1, u2):
    return (
        u1 == u2 and u1.base_value == u2.base_value and u1.base_offset == u2.base_offset
    )


def assert_allclose_units(actual, desired, rtol=1e-7, atol=0, **kwargs):
    """Raise an error if two objects are not equal up to desired tolerance

    This is a wrapper for :func:`numpy.testing.assert_allclose` that also
    verifies unit consistency

    Parameters
    ----------
    actual : array-like
        Array obtained (possibly with attached units)
    desired : array-like
        Array to compare with (possibly with attached units)
    rtol : float, optional
        Relative tolerance, defaults to 1e-7
    atol : float or quantity, optional
        Absolute tolerance. If units are attached, they must be consistent
        with the units of ``actual`` and ``desired``. If no units are attached,
        assumes the same units as ``desired``. Defaults to zero.

    Raises
    ------
    AssertionError
        If ``actual`` and ``desired`` are not equal up to specified precision
        or if their units (or the units of ``atol``) do not have equivalent
        dimensions.
    RuntimeError
        If units of ``rtol`` are not dimensionless.

    See Also
    --------
    :func:`unyt.array.allclose_units`

    Notes
    -----
    Also accepts additional keyword arguments accepted by
    :func:`numpy.testing.assert_allclose`, see the documentation of that
    function for details.

    Examples
    --------
    >>> import unyt as u
    >>> actual = [1e-5, 1e-3, 1e-1]*u.m
    >>> desired = actual.to("cm")
    >>> assert_allclose_units(actual, desired)
    """
    __tracebackhide__ = True
    from numpy.testing import assert_allclose

    err_msg = kwargs.pop("err_msg", "")

    # Create a copy to ensure this function does not alter input arrays
    act = unyt_array(actual)
    des = unyt_array(desired)

    if not _units_identical(des.units, act.units):
        try:
            des = des.in_units(act.units)
        except (UnitOperationError, UnitConversionError):
            msg = (
                f"Units of actual ({act.units}) and desired ({des.units}) do not "
                f"have equivalent dimensions "
                f"({act.units.dimensions} vs {des.units.dimensions})."
            )
            if err_msg:
                msg = f"{msg}\n{err_msg}"
            raise AssertionError(msg) from None

    rt = unyt_array(rtol)
    if not rt.units.is_dimensionless:
        raise RuntimeError(f"Units of rtol ({rt.units}) are not dimensionless")
    if not _units_identical(rt.units, NULL_UNIT):
        rt = rt.in_units(NULL_UNIT)

    if not isinstance(atol, unyt_array):
        at = unyt_quantity(atol, des.units)
    else:
        at = atol

    if not _units_identical(at.units, act.units):
        try:
            at = at.in_units(act.units)
        except (UnitOperationError, UnitConversionError):
            msg = (
                f"Units of atol ({at.units}) and actual ({act.units}) do not "
                f"have equivalent dimensions "
                f"({at.units.dimensions} vs {act.units.dimensions})."
            )
            if err_msg:
                msg = f"{msg}\n{err_msg}"
            raise AssertionError(msg) from None

    if act.units != NULL_UNIT:
        unit_msg = f"Comparison units: {act.units}"
        err_msg = f"{err_msg}\n{unit_msg}" if err_msg else unit_msg

    # Units have been validated, so strip units before calling numpy
    # to avoid spurious errors (e.g. offset temperature arithmetic or
    # incorrect units on relative differences).
    act_val = act.value
    des_val = des.value
    rt_val = rt.value.item() if rt.ndim == 0 else rt.value
    at_val = at.value.item() if at.ndim == 0 else at.value

    return assert_allclose(
        act_val, des_val, rtol=rt_val, atol=at_val, err_msg=err_msg, **kwargs
    )


def assert_array_equal_units(x, y, **kwargs):
    """A thin wrapper around :func:`numpy.testing.assert_array_equal` that also
    verifies unit consistency
    Arrays without units are considered dimensionless.

    Parameters
    ----------
    x : array_like
        The actual object to check.
    y : array_like
        The desired, expected object.

    See Also
    --------
    :func:`numpy.testing.assert_array_equal`

    Notes
    -----
    Also accepts additional keyword arguments accepted by
    :func:`numpy.testing.assert_array_equal`, see the documentation of that
    function for details.
    """
    __tracebackhide__ = True
    # see https://github.com/yt-project/unyt/issues/281
    from numpy.testing import assert_array_equal

    if (xu := getattr(x, "units", NULL_UNIT)) != (yu := getattr(y, "units", NULL_UNIT)):
        msg = f"Arguments' units do not match (got {xu} and {yu})"
        if err_msg := kwargs.get("err_msg"):
            msg = f"{msg}\n{err_msg}"
        raise AssertionError(msg)

    assert_array_equal(x, y, **kwargs)


def _process_warning(op, message, warning_class, args=(), kwargs=None):
    if kwargs is None:
        kwargs = {}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        op(*args, **kwargs)

        assert len(w) == 1
        assert issubclass(w[0].category, warning_class)
        assert str(w[0].message) == message
