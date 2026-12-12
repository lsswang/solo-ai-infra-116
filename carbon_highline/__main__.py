"""Command-line interface for the carbon high-line engine + approval console.

Examples
--------
Compute per-area high lines from a JSON-lines file::

    python -m carbon_highline highline records.jsonl --out highline.jsonl

Evaluate certification for one area at an explicit snapshot::

    python -m carbon_highline decide records.jsonl --area A --threshold 145 \
        --balance 80000

Exit codes: 0 on success, 2 on bad input.
"""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from typing import List, Optional

from .console import ApprovalApplication, CertificationConsole
from .engine import CarbonHighLineEngine
from .io import read_records_csv, read_records_jsonl, records_to_jsonl


def _load(records_path: str, fmt: str) -> List[dict]:
    if fmt == "jsonl":
        return list(read_records_jsonl(records_path))
    return list(read_records_csv(records_path))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="carbon_highline",
        description="Area-weighted 90th-percentile carbon high line + certification",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    hl = sub.add_parser("highline", help="compute per-area 90th-percentile high lines")
    hl.add_argument("records", help="records file (JSONL or CSV)")
    hl.add_argument("--format", choices=["jsonl", "csv"], default="jsonl")
    hl.add_argument("--quantile", default="9/10", help="quantile as a fraction, e.g. 9/10")
    hl.add_argument("--out", help="write JSONL results here (default: stdout)")

    dec = sub.add_parser("decide", help="evaluate certification for one area")
    dec.add_argument("records")
    dec.add_argument("--format", choices=["jsonl", "csv"], default="jsonl")
    dec.add_argument("--area", required=True)
    dec.add_argument("--threshold", default="145")
    dec.add_argument("--balance-floor", default="50000")
    dec.add_argument("--balance", default=None, help="remaining annual balance (t)")
    dec.add_argument("--snapshot", type=int, default=None, help="current snapshot id")
    dec.add_argument("--locked", action="store_true", help="engage fire-damage lock")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        records = _load(args.records, args.format)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.command == "highline":
        engine = CarbonHighLineEngine(Fraction(args.quantile))
        engine.ingest(records)
        report = engine.compute()
        text = records_to_jsonl(report)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
        else:
            print(text)
        return 0

    # decide
    engine = CarbonHighLineEngine()
    engine.ingest(records)
    result = engine.get(args.area)
    if result is None:
        print(f"error: unknown area {args.area!r}", file=sys.stderr)
        return 2
    console = CertificationConsole(args.threshold, args.balance_floor)
    console.set_area_snapshot(args.area, args.snapshot if args.snapshot is not None else result.snapshot)
    decision = console.evaluate(
        ApprovalApplication(
            area_id=args.area,
            carbon_density=result.carbon_density,
            snapshot=args.snapshot if args.snapshot is not None else result.snapshot,
            fire_damage_locked=args.locked,
            remaining_balance=args.balance,
        )
    )
    print(
        json.dumps(
            {
                "area_id": decision.area_id,
                "decision": decision.decision.value,
                "label_zh": decision.label_zh,
                "carbon_density": str(decision.carbon_density),
                "threshold": str(decision.threshold),
                "snapshot": decision.snapshot,
                "approved": decision.approved,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
