"""Forest carbon-sink unequal-weight high-line engine + certification console.

Public surface
--------------
Engine
    :class:`CarbonHighLineEngine` -- streaming, incremental, exact
    area-weighted 90th-percentile carbon density per management area.
    :func:`compute_high_lines` / :func:`weighted_high_line` -- convenience and
    exact reference helpers.
    :class:`AreaHighLine`, :class:`HighLineReport` -- result value objects.

Certification
    :class:`CertificationConsole` -- consumes high lines + snapshot ids and
    decides/commits certifications with its own fire-damage lock and balance
    budget; :class:`ApprovalApplication`, :class:`ApprovalDecision`,
    :class:`CertificationTicket`, :class:`Decision`.

Records
    :class:`SampleRecord` and :func:`normalize_record` for field-data wiring.

Quick start
-----------
>>> from carbon_highline import CarbonHighLineEngine, CertificationConsole
>>> engine = CarbonHighLineEngine()
>>> engine.ingest([
...     ("P1", 1, "A", 120, 5),
...     ("P2", 1, "A", 160, 95),
...     ("P3", 1, "A", 120, 5),
... ])
3
>>> engine.get("A").carbon_density
Fraction(160, 1)
"""

from __future__ import annotations

from .console import (
    DEFAULT_BALANCE_FLOOR,
    DEFAULT_THRESHOLD,
    ApplicationError,
    ApprovalApplication,
    ApprovalDecision,
    CertificationConsole,
    CertificationTicket,
    Decision,
)
from .engine import (
    AreaHighLine,
    CarbonHighLineEngine,
    HighLineReport,
    compute_high_lines,
    weighted_high_line,
)
from .io import (
    load_engine,
    read_records_csv,
    read_records_jsonl,
    records_to_jsonl,
)
from .numbers import NotExactDecimal, decimal_parts, to_fraction
from .records import SampleRecord, normalize_record, normalize_records

__version__ = "1.0.0"

__all__ = [
    # engine
    "CarbonHighLineEngine",
    "AreaHighLine",
    "HighLineReport",
    "compute_high_lines",
    "weighted_high_line",
    # console
    "CertificationConsole",
    "ApprovalApplication",
    "ApprovalDecision",
    "CertificationTicket",
    "Decision",
    "ApplicationError",
    "DEFAULT_THRESHOLD",
    "DEFAULT_BALANCE_FLOOR",
    # records / numbers
    "SampleRecord",
    "normalize_record",
    "normalize_records",
    "to_fraction",
    "decimal_parts",
    "NotExactDecimal",
    # io
    "read_records_jsonl",
    "read_records_csv",
    "records_to_jsonl",
    "load_engine",
    "__version__",
]
