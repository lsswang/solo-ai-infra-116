"""Normalisation of field-data records.

A field record describes one sampling plot ("样地"):

============================  ============================================
field                         meaning
============================  ============================================
``sample_id`` (样地编号)       stable plot identifier
``revision``  (复查更正轮次)   integer correction round; higher is newer
``area_id``   (所属管护区)     management area the plot belongs to
``carbon_density`` (实测碳密度) measured carbon density (t/ha)
``patch_area`` (有效林斑面积)   effective forest-patch area the plot stands for
============================  ============================================

The engine accepts records in several shapes so that it can be wired to real
exporters without an adapter:

* a :class:`~carbon_highline.records.SampleRecord`;
* a mapping with the canonical keys or any of the documented aliases;
* any object exposing the canonical attributes;
* a 5-tuple / 5-list in the canonical order above.

Normalisation is deliberately permissive about *types* but strict about
*keys*: percentages, units and rounding all happen upstream.  Any value that
can be parsed as an exact decimal is accepted for density and area.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Hashable, Iterable, Mapping, Tuple

# Canonical field order for tuple-shaped records.
CANONICAL_FIELDS = ("sample_id", "revision", "area_id", "carbon_density", "patch_area")

# Accepted aliases, lower-cased, for mapping-shaped records.
_ALIASES = {
    "sample_id": ("sample_id", "plot_id", "plot", "id", "样地编号", "样地"),
    "revision": ("revision", "rev", "round", "correction_round", "复查轮次", "轮次"),
    "area_id": (
        "area_id",
        "management_area",
        "management_area_id",
        "compartment",
        "管护区",
        "所属管护区",
    ),
    "carbon_density": (
        "carbon_density",
        "density",
        "carbon_density_t_per_ha",
        "碳密度",
        "实测碳密度",
    ),
    "patch_area": (
        "patch_area",
        "area",
        "effective_area",
        "effective_patch_area",
        "林斑面积",
        "有效林斑面积",
    ),
}


@dataclass(frozen=True)
class SampleRecord:
    """A single raw field record (not yet de-duplicated)."""

    sample_id: Hashable
    revision: int
    area_id: Hashable
    carbon_density: Any
    patch_area: Any

    def as_tuple(self) -> Tuple[Any, int, Hashable, Any, Any]:
        return (
            self.sample_id,
            self.revision,
            self.area_id,
            self.carbon_density,
            self.patch_area,
        )


def _parse_revision(value: Any) -> int:
    """Parse a correction round into an exact integer.

    Revisions are integral.  Numeric strings ("3"), ``Decimal``/``Fraction``
    integral values and floats with no fractional part are all accepted;
    anything with a non-zero fractional part is rejected.
    """
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, Fraction):
        if value.denominator != 1:
            raise ValueError(f"revision must be integral, got {value!r}")
        return value.numerator
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"revision must be finite, got {value!r}")
        if value != int(value):
            raise ValueError(f"revision must be integral, got {value!r}")
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text)
        except ValueError:
            as_float = float(text)
            if as_float != int(as_float):
                raise ValueError(f"revision must be integral, got {value!r}")
            return int(as_float)
    # Decimal and other integral types.
    try:
        as_int = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"revision must be integral, got {value!r}") from exc
    if value != as_int:
        raise ValueError(f"revision must be integral, got {value!r}")
    return as_int


def _lookup(mapping: Mapping[str, Any], field: str) -> Any:
    for alias in _ALIASES[field]:
        # Try the alias as-is, lower-cased and upper-cased to be forgiving.
        for key in (alias, alias.lower(), alias.upper()):
            if key in mapping:
                return mapping[key]
    raise KeyError(f"record is missing field {field!r} (aliases: {_ALIASES[field]})")


def _lookup_attr(obj: Any, field: str) -> Any:
    for alias in _ALIASES[field]:
        if hasattr(obj, alias):
            return getattr(obj, alias)
    raise KeyError(
        f"record object is missing attribute {field!r} (aliases: {_ALIASES[field]})"
    )


def normalize_record(record: Any) -> SampleRecord:
    """Coerce any supported record shape into a :class:`SampleRecord`."""
    if isinstance(record, SampleRecord):
        return record
    if isinstance(record, Mapping):
        return SampleRecord(
            sample_id=_lookup(record, "sample_id"),
            revision=_parse_revision(_lookup(record, "revision")),
            area_id=_lookup(record, "area_id"),
            carbon_density=_lookup(record, "carbon_density"),
            patch_area=_lookup(record, "patch_area"),
        )
    if isinstance(record, (tuple, list)):
        if len(record) != 5:
            raise ValueError(
                "positional records must have exactly 5 fields "
                f"{CANONICAL_FIELDS}, got {len(record)}"
            )
        return SampleRecord(
            sample_id=record[0],
            revision=_parse_revision(record[1]),
            area_id=record[2],
            carbon_density=record[3],
            patch_area=record[4],
        )
    return SampleRecord(
        sample_id=_lookup_attr(record, "sample_id"),
        revision=_parse_revision(_lookup_attr(record, "revision")),
        area_id=_lookup_attr(record, "area_id"),
        carbon_density=_lookup_attr(record, "carbon_density"),
        patch_area=_lookup_attr(record, "patch_area"),
    )


def normalize_records(records: Iterable[Any]) -> Iterable[SampleRecord]:
    for record in records:
        yield normalize_record(record)


def iter_records(records: Iterable[Any]) -> Iterable[SampleRecord]:
    """Public generator counterpart of :func:`normalize_records`."""
    return normalize_records(records)
