"""Exact numeric parsing for the carbon high-line engine.

Two kinds of numbers flow through the engine:

* **Carbon densities** -- compared and returned exactly.  They are kept as
  :class:`fractions.Fraction` (or, on the fast path, as a fixed-point integer
  mantissa plus the number of decimal places, which is order-identical and
  exact for any finite-decimal value).
* **Forest-patch areas** -- used *only* as relative weights inside one
  management area.  Multiplying every area in an area by a positive constant
  therefore leaves the high line unchanged, which the engine guarantees for
  exact rational inputs and, for ordinary decimal inputs, bit-for-bit.

`decimal_parts` converts any finite-decimal value (int, float, str, Decimal,
or a Fraction whose denominator is ``2**a * 5**b``) into ``(mantissa, places)``
such that ``value == mantissa / 10**places`` exactly.  Values that are not
finite decimals (e.g. ``Fraction(1, 3)``) raise :class:`NotExactDecimal` and the
caller falls back to a general exact-rational path.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Tuple, Union

Number = Union[int, float, str, Decimal, Fraction]


class NotExactDecimal(ValueError):
    """Raised when a value is not representable as a finite decimal."""


def _parts_from_decimal_tuple(sign: int, digits: Tuple[int, ...], exponent: int) -> Tuple[int, int]:
    """Turn ``Decimal.as_tuple()`` fields into ``(mantissa, places)``."""
    mantissa = 0
    for digit in digits:
        mantissa = mantissa * 10 + digit
    if sign:
        mantissa = -mantissa
    if exponent >= 0:
        return mantissa * (10 ** exponent), 0
    return mantissa, -exponent


def _powers_of_two_five(denominator: int) -> Tuple[int, int]:
    """Factor ``denominator`` as ``2**a * 5**b``.

    Returns ``(a, b)`` or raises :class:`NotExactDecimal` if any other prime
    divides it.
    """
    a = 0
    b = 0
    n = denominator
    while n % 2 == 0:
        n //= 2
        a += 1
    while n % 5 == 0:
        n //= 5
        b += 1
    if n != 1:
        raise NotExactDecimal(f"denominator {denominator} is not 2**a*5**b")
    return a, b


def _fast_plain_parts(text: str) -> Tuple[int, int]:
    """Parse a plain decimal string like ``-123.45`` into ``(mantissa, places)``.

    Handles an optional sign, an optional single dot, and an optional empty
    integer or fractional part (``.5``, ``5.``).  Raises :class:`ValueError`
    for anything else (scientific notation, ``inf``/``nan``, underscores, ...)
    so the caller can fall back to the exact :class:`~decimal.Decimal` path.
    """
    if not text:
        raise ValueError("empty")
    neg = False
    if text[0] == "-":
        neg = True
        text = text[1:]
    elif text[0] == "+":
        text = text[1:]
    if not text:
        raise ValueError("sign only")
    dot = text.find(".")
    if dot == -1:
        if not text.isdigit():
            raise ValueError("not plain decimal")
        mantissa = int(text)
        places = 0
    else:
        if text.find(".", dot + 1) != -1:
            raise ValueError("multiple dots")
        int_part = text[:dot]
        frac_part = text[dot + 1 :]
        if int_part and not int_part.isdigit():
            raise ValueError("bad integer part")
        if frac_part and not frac_part.isdigit():
            raise ValueError("bad fractional part")
        if not int_part and not frac_part:
            raise ValueError("no digits")
        places = len(frac_part)
        mantissa = int((int_part or "0") + frac_part) if frac_part else int(int_part)
    return (-mantissa if neg else mantissa), places


def decimal_parts(value: Number) -> Tuple[int, int]:
    """Return ``(mantissa, places)`` with ``value == mantissa / 10**places``.

    Raises :class:`NotExactDecimal` if ``value`` has no finite decimal form.
    """
    if isinstance(value, bool):
        return int(value), 0
    if isinstance(value, int):
        return value, 0
    if isinstance(value, Fraction):
        num, den = value.numerator, value.denominator
        a, b = _powers_of_two_five(den)
        places = max(a, b)
        # den divides 10**places; scale the numerator accordingly.
        mantissa = num * (10 ** places // den)
        return mantissa, places
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise NotExactDecimal(f"non-finite value {value!r}")
        sign, digits, exponent = value.as_tuple()
        return _parts_from_decimal_tuple(sign, digits, exponent)  # type: ignore[arg-type]
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise NotExactDecimal(f"non-finite value {value!r}")
        # Use the shortest round-tripping decimal so that 0.1 means 1/10, not
        # the underlying binary expansion.  ``repr`` is exact and
        # order-preserving with respect to the float values.
        try:
            return _fast_plain_parts(repr(value))
        except ValueError:
            dec = Decimal(repr(value))
            sign, digits, exponent = dec.as_tuple()
            return _parts_from_decimal_tuple(sign, digits, exponent)  # type: ignore[arg-type]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise NotExactDecimal("empty numeric string")
        try:
            return _fast_plain_parts(text)
        except ValueError:
            pass
        try:
            dec = Decimal(text)
        except (InvalidOperation, ValueError) as exc:
            raise NotExactDecimal(f"cannot parse {value!r}") from exc
        if not dec.is_finite():
            raise NotExactDecimal(f"non-finite value {value!r}")
        sign, digits, exponent = dec.as_tuple()
        return _parts_from_decimal_tuple(sign, digits, exponent)  # type: ignore[arg-type]
    raise TypeError(f"unsupported numeric type: {type(value).__name__}")


def parts_to_fraction(mantissa: int, places: int) -> Fraction:
    """Inverse of :func:`decimal_parts`."""
    if places <= 0:
        return Fraction(mantissa * (10 ** (-places)), 1)
    return Fraction(mantissa, 10 ** places)


# Cache small powers of ten; field data almost always has 0-6 decimal places.
_POW10 = tuple(10 ** k for k in range(19))


def _pow10(places: int) -> int:
    if 0 <= places < 19:
        return _POW10[places]
    return 10 ** places


def parts_to_ratio(mantissa: int, places: int) -> Tuple[int, int]:
    """Reduce ``mantissa / 10**places`` to a lowest-terms ``(num, den)`` pair.

    Used for *area weights*, where a tight denominator keeps the per-area
    integer weight lattice small.
    """
    if places <= 0:
        return mantissa * _pow10(-places), 1
    den = _pow10(places)
    g = _gcd(mantissa, den)
    if g != 1:
        return mantissa // g, den // g
    return mantissa, den


def parts_to_raw_ratio(mantissa: int, places: int) -> Tuple[int, int]:
    """``(mantissa, 10**places)`` *without* reduction.

    Used for *carbon densities*: exact comparison is by cross-multiplication,
    so an unreduced ratio is equally correct and skips a gcd on the hot path.
    """
    if places <= 0:
        return mantissa * _pow10(-places), 1
    return mantissa, _pow10(places)


def to_ratio(value: Number, *, reduce: bool = True) -> Tuple[int, int]:
    """Convert a value to an exact ``(numerator, denominator)`` pair.

    This is the hot-path parser for bulk ingestion: it avoids constructing a
    :class:`~fractions.Fraction` object per value (the node stores the integer
    ratio directly anyway).  Float and string inputs are interpreted as finite
    decimals (``0.1`` -> ``(1, 10)``); genuine rationals are preserved exactly.

    ``reduce=False`` skips lowest-terms reduction, which is safe for values
    that are only ever compared by cross-multiplication (densities).
    """
    # Float is by far the most common field-data type; handle it first and
    # inline the plain-decimal parse to avoid an extra function dispatch.
    if isinstance(value, float):
        s = repr(value)
        dot = s.find(".")
        # Fast, common case: a plain decimal like '104.186' (no exponent).
        if dot >= 1:
            frac = s[dot + 1 :]
            if frac.isdigit():
                mantissa = int(s[:dot] + frac) if s[0] != "-" else -int(s[1:dot] + frac)
                places = len(frac)
                if reduce:
                    return parts_to_ratio(mantissa, places)
                if places == 0:
                    return mantissa, 1
                return mantissa, _pow10(places)
        if value != value or value == float("inf") or value == float("-inf"):
            raise NotExactDecimal(f"non-finite value {value!r}")
        try:
            mantissa, places = _fast_plain_parts(s)
        except ValueError:
            dec = Decimal(s)
            sign, digits, exponent = dec.as_tuple()
            mantissa, places = _parts_from_decimal_tuple(sign, digits, exponent)  # type: ignore[arg-type]
        return (parts_to_ratio if reduce else parts_to_raw_ratio)(mantissa, places)
    if isinstance(value, bool):
        return int(value), 1
    if isinstance(value, int):
        return value, 1
    if isinstance(value, Fraction):
        return value.numerator, value.denominator
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise NotExactDecimal("empty numeric string")
        try:
            mantissa, places = _fast_plain_parts(text)
            return (parts_to_ratio if reduce else parts_to_raw_ratio)(mantissa, places)
        except ValueError:
            pass
        frac = to_fraction(value)
        return frac.numerator, frac.denominator
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise NotExactDecimal(f"non-finite value {value!r}")
        sign, digits, exponent = value.as_tuple()
        mantissa, places = _parts_from_decimal_tuple(sign, digits, exponent)  # type: ignore[arg-type]
        return (parts_to_ratio if reduce else parts_to_raw_ratio)(mantissa, places)
    raise TypeError(f"unsupported numeric type: {type(value).__name__}")


def _gcd(a: int, b: int) -> int:
    from math import gcd

    return gcd(a, b)


def to_fraction(value: Number) -> Fraction:
    """Convert any supported number to an exact :class:`Fraction`.

    Finite decimals short-circuit through :func:`decimal_parts`; genuine
    rationals (e.g. ``Fraction(1, 3)``) are preserved exactly.
    """
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        return Fraction(int(value), 1)
    if isinstance(value, int):
        return Fraction(value, 1)
    try:
        mantissa, places = decimal_parts(value)
    except NotExactDecimal:
        if isinstance(value, str):
            text = value.strip()
            try:
                return Fraction(text)
            except (ValueError, ZeroDivisionError) as exc:
                raise ValueError(f"cannot parse {value!r}") from exc
        raise
    return parts_to_fraction(mantissa, places)
