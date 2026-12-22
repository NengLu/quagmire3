r"""Physical units at quagmire3's boundary: quantities in, model values inside, quantities out.

quagmire3 computes in underworld3's *model units*: the numbers stored in the mesh (its DM
coordinates) and in its variables. When the model has reference quantities
(``uw.get_default_model().set_reference_quantities(length=..., time=...)``), a model length
of 1 is the reference length, a model time of 1 the reference time, and every other
quantity is scaled by the matching combination of the two (``uw.non_dimensionalise``).
Without reference quantities, model units are SI base units (metres, seconds).

Every quagmire3 argument that has a dimension (heights, rates, erodibility, diffusivity,
time steps, breaching limits) takes either a plain number, read as model units as
before, or a quantity with units (``uw.quantity(1, "mm/yr")``, ``5e-6 * uw.units("1/yr")``,
an array times a unit, or an underworld3 ``UnitAwareArray`` such as ``mesh.X.coords``),
which is converted here. Results come back as model numbers; :func:`to_physical` turns them
into quantities.

Examples
--------
>>> model = uw.get_default_model()
>>> model.set_reference_quantities(length=uw.quantity(10, "km"), time=uw.quantity(1, "Myr"))
>>> to_model(uw.quantity(1, "mm/yr"))            # 1 mm/yr in units of 10 km / 1 Myr
0.1
>>> to_physical(0.1, "mm/yr")
<Quantity(1.0, 'millimeter / year')>
>>> erodibility_units(m=0.5, d=0.0)              # K of E = K P^d (PA)^m S^n
'meter ** -0.5 * year ** -0.5'
"""

import numpy as np

import underworld3 as uw

__all__ = ["to_model", "to_physical", "has_units", "model_scale", "erodibility_units"]


def _registry():
    return uw.units


def _as_pint(value):
    """``value`` as a pint Quantity, or ``None`` if it has no units."""
    if value is None or isinstance(value, (str, bool)):
        return None
    pint_qty = getattr(value, "_pint_qty", None)                 # underworld3 UWQuantity
    if pint_qty is not None:
        return pint_qty
    if type(value).__name__ == "UnitAwareArray":                 # mesh.X.coords, var.coords, ...
        units = getattr(value, "units", None)
        if units is None:
            return None
        return _registry().Quantity(np.asarray(value, dtype=float), str(units))
    if hasattr(value, "magnitude") and hasattr(value, "dimensionality") and hasattr(value, "to"):
        return value                                             # a pint Quantity
    return None


def _same_dimension(a, b):
    """Whether two quantities have the same dimension (robust to 1 vs 1.0 exponents)."""
    try:
        (a / b).to("dimensionless")
        return True
    except Exception:
        return False


def has_units(value):
    """Whether ``value`` carries physical units."""
    return _as_pint(value) is not None


def _reference_quantities_set():
    try:
        return bool(uw.get_default_model().get_reference_quantities())
    except Exception:
        return False


def _scale(dimensionality):
    """The model unit of a dimensionality, as a pint Quantity (SI base units without references)."""
    ureg = _registry()
    if not dict(dimensionality):
        return ureg.Quantity(1.0, "dimensionless")
    if _reference_quantities_set():
        return uw.get_default_model().get_scale_for_dimensionality(dimensionality)
    return None


def model_scale(units):
    """The size of one model unit of the dimension of ``units``, expressed in ``units``.

    >>> model_scale("km")       # with a 10 km reference length
    <Quantity(10.0, 'kilometer')>
    """
    ureg = _registry()
    target = ureg.Quantity(1.0, units)
    scale = _scale(target.dimensionality)
    if scale is None:
        return ureg.Quantity(1.0, target.to_base_units().units).to(units)
    return scale.to(units)


def to_model(value, expect=None):
    """``value`` in model units: plain numbers and arrays pass through, quantities are converted.

    Parameters
    ----------
    value : number, array, quantity, ``UnitAwareArray``, or anything else
        Anything without units (numbers, arrays, sympy expressions, MeshVariables)
        is returned unchanged.
    expect : str, optional
        Units whose dimension ``value`` must have (e.g. ``"m"``, ``"yr"``, ``"m/yr"``);
        a quantity of another dimension raises ``ValueError``.

    Returns
    -------
    float or numpy.ndarray
        For a quantity: its magnitude in model units (SI base units if the model has no
        reference quantities).
    """
    q = _as_pint(value)
    if q is None:
        return value
    if expect is not None:
        wanted = _registry().Quantity(1.0, expect)
        if not _same_dimension(q, wanted):
            raise ValueError(f"expected a quantity with the dimension of {expect!r} ({wanted.dimensionality}), "
                             f"got {q} ({q.dimensionality})")
    scale = _scale(q.dimensionality)
    if scale is None:
        magnitude = q.to_base_units().magnitude
    else:
        magnitude = (q / scale).to("dimensionless").magnitude
    if np.ndim(magnitude) == 0:
        return float(magnitude)
    return np.asarray(magnitude, dtype=float)


def to_physical(value, units):
    """Model values ``value`` (number or array) as a pint Quantity in ``units``."""
    return np.asarray(value, dtype=float) * model_scale(units) if np.ndim(value) else \
        float(value) * model_scale(units)


def erodibility_units(m, d=0.0, n=1.0):
    r"""Units of :math:`K` in :math:`E = K\,P^{d}\,(P A)^{m}\,S^{n}` (``ErosionDepositionPrecipitation``).

    :math:`E` is a rate (m/yr), :math:`P` a rainfall rate (m/yr), :math:`PA` a water flux
    (m³/yr) and :math:`S` a slope (dimensionless), so :math:`K` has units
    m^(1 - d - 3m) yr^(m + d - 1). With ``ErosionDeposition`` (discharge :math:`Q = PA`,
    no :math:`P^d`) use ``d=0``.
    """
    def exponent(value):
        value = round(float(value), 10)
        return str(int(value)) if value == int(value) else repr(value)

    length = exponent(1.0 - d - 3.0 * m)
    time = exponent(m + d - 1.0)
    return str(_registry().Quantity(1.0, f"meter ** ({length}) * year ** ({time})").units)
