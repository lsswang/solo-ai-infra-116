"""Field-data input/output adapters.

The engine consumes records in memory; these helpers turn common on-disk
formats into that stream:

* :func:`read_records_jsonl` -- one JSON object per line.
* :func:`read_records_csv` -- a CSV/TSV with a header row.
* :func:`records_to_jsonl` -- serialise a report/records back to JSON lines.

All readers are lazy generators, so a 150k-record file can be ingested without
materialising the whole list (the lowest-memory path).
"""

from __future__ import annotations

import csv
import io
import json
from fractions import Fraction
from typing import Any, Iterable, Iterator, Mapping, Optional, TextIO, Union

from .engine import AreaHighLine, CarbonHighLineEngine, HighLineReport

_FieldMap = Optional[Mapping[str, str]]


def read_records_jsonl(source: Union[str, TextIO, bytes, Iterable[str]]) -> Iterator[dict]:
    """Yield one dict per non-blank line of a JSON-lines stream."""
    if isinstance(source, bytes):
        source = source.decode("utf-8")
    if isinstance(source, str):
        if _looks_like_path(source):
            with open(source, "r", encoding="utf-8") as handle:
                yield from _iter_jsonl(handle)
            return
        yield from _iter_jsonl(io.StringIO(source))
        return
    if isinstance(source, Iterable):
        yield from _iter_jsonl(source)
        return
    raise TypeError(f"unsupported JSONL source: {type(source).__name__}")


def _looks_like_path(text: str) -> bool:
    """A string is a path if it has no JSON/CSV content markers and exists."""
    stripped = text.strip()
    if not stripped or "\n" in stripped or any(ch in stripped for ch in "{},"):
        return False
    import os

    return os.path.exists(stripped)


def _iter_jsonl(lines: Iterable[str]) -> Iterator[dict]:
    for line in lines:
        text = line.strip()
        if not text:
            continue
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise ValueError(f"JSONL record must be an object, got {type(obj).__name__}")
        yield obj


def read_records_csv(
    source: Union[str, TextIO, Iterable[str]],
    *,
    field_map: _FieldMap = None,
    delimiter: str = ",",
) -> Iterator[dict]:
    """Yield one dict per CSV row, honouring an optional ``field_map``.

    ``field_map`` maps *source column name* -> *canonical field name* so callers
    can wire their own exporter without renaming columns.
    """
    if isinstance(source, str):
        if _looks_like_path(source):
            with open(source, "r", encoding="utf-8", newline="") as handle:
                yield from _iter_csv(handle, field_map, delimiter)
            return
        yield from _iter_csv(io.StringIO(source), field_map, delimiter)
        return
    if isinstance(source, Iterable):
        yield from _iter_csv(source, field_map, delimiter)
        return
    raise TypeError(f"unsupported CSV source: {type(source).__name__}")


def _iter_csv(lines: Iterable[str], field_map: _FieldMap, delimiter: str) -> Iterator[dict]:
    reader = csv.DictReader(lines, delimiter=delimiter)
    for row in reader:
        if field_map:
            record = {field_map.get(key, key): value for key, value in row.items()}
        else:
            record = dict(row)
        yield record


def records_to_jsonl(report: Union[HighLineReport, Iterable[AreaHighLine]]) -> str:
    """Serialise a report (or area results) to JSON lines (exact strings)."""
    if isinstance(report, HighLineReport):
        rows: Iterable[AreaHighLine] = report.values()
    else:
        rows = report
    out = []
    for result in rows:
        out.append(
            json.dumps(
                {
                    "area_id": result.area_id,
                    "carbon_density": _frac_str(result.carbon_density),
                    "snapshot": result.snapshot,
                    "plot_count": result.plot_count,
                    "total_area": _frac_str(result.total_area),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    return "\n".join(out)


def _frac_str(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def load_engine(
    records: Iterable[Any],
    *,
    quantile: Any = Fraction(9, 10),
) -> CarbonHighLineEngine:
    """Build an engine from an iterable of records in one call."""
    engine = CarbonHighLineEngine(quantile)
    engine.ingest(records)
    return engine
