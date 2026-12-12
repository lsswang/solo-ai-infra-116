"""Tests for IO adapters and the CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction

import pytest

from carbon_highline import (
    CarbonHighLineEngine,
    read_records_csv,
    read_records_jsonl,
    records_to_jsonl,
)


RECORDS = [
    {"sample_id": "P1", "revision": 1, "area_id": "M", "carbon_density": 130, "patch_area": 80},
    {"sample_id": "P2", "revision": 1, "area_id": "M", "carbon_density": 140, "patch_area": 20},
    {"sample_id": "P3", "revision": 1, "area_id": "N", "carbon_density": 160, "patch_area": 100},
]


def test_read_jsonl():
    text = "\n".join(json.dumps(r) for r in RECORDS)
    rows = list(read_records_jsonl(text))
    assert rows == RECORDS
    engine = CarbonHighLineEngine()
    engine.ingest(rows)
    assert engine.get("M").carbon_density == 140
    assert engine.get("N").carbon_density == 160


def test_read_csv_with_field_map():
    csv_text = (
        "plot,rev,compartment,dens,area\n"
        "P1,1,M,130,80\n"
        "P2,1,M,140,20\n"
        "P3,1,N,160,100\n"
    )
    field_map = {
        "plot": "sample_id",
        "rev": "revision",
        "compartment": "area_id",
        "dens": "carbon_density",
        "area": "patch_area",
    }
    rows = list(read_records_csv(csv_text, field_map=field_map))
    engine = CarbonHighLineEngine()
    engine.ingest(rows)
    assert engine.get("M").carbon_density == 140


def test_records_to_jsonl_roundtrip():
    engine = CarbonHighLineEngine()
    engine.ingest(RECORDS)
    text = records_to_jsonl(engine.compute())
    parsed = [json.loads(line) for line in text.splitlines()]
    by_area = {row["area_id"]: row for row in parsed}
    assert by_area["M"]["carbon_density"] == "140"
    assert by_area["N"]["total_area"] == "100"


def test_cli_highline_and_decide(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in RECORDS), encoding="utf-8")

    out = subprocess.run(
        [sys.executable, "-m", "carbon_highline", "highline", str(path)],
        capture_output=True,
        text=True,
        cwd="/workspace",
    )
    assert out.returncode == 0, out.stderr
    rows = [json.loads(line) for line in out.stdout.splitlines()]
    densities = {r["area_id"]: r["carbon_density"] for r in rows}
    assert densities == {"M": "140", "N": "160"}

    out = subprocess.run(
        [sys.executable, "-m", "carbon_highline", "decide", str(path), "--area", "N"],
        capture_output=True,
        text=True,
        cwd="/workspace",
    )
    assert out.returncode == 0, out.stderr
    decision = json.loads(out.stdout)
    assert decision["decision"] == "approved"
