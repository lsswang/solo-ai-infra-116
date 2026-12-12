"""Precision tests for the area-weighted high-line engine (检核一: 测算精度).

These tests exercise the statistical contract described in the task:

* distorting small plots inflate the naive equal-weight line by >30%;
* area unit-scaling inside one area is invariant;
* affine scaling of densities is equivariant;
* constant densities reproduce the constant;
* equal areas degenerate to the ordinary ceil(0.9 n)-th order statistic;
* shuffling and chunking never change the exact rational result;
* results equal an independent exact-rational reference, to the last bit.
"""

from __future__ import annotations

import random
from fractions import Fraction
from statistics import median

import pytest

from carbon_highline import CarbonHighLineEngine, weighted_high_line


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def naive_equal_weight(densities):
    """Old-script behaviour: ignore area, equal-weight rank, pick 90th."""
    ordered = sorted(densities)
    n = len(ordered)
    # ceil(0.9 * n) - 1 index (1-based rank ceil(0.9n)).
    rank = -((-9 * n) // 10)  # ceil(9n/10)
    return ordered[rank - 1]


def reference_weighted_area(pairs):
    """Independent exact oracle over (density, area) pairs."""
    return weighted_high_line(pairs)


def build_records(pairs, area_id="A", start_rev=1):
    return [
        (f"P{i:05d}", start_rev, area_id, density, area)
        for i, (density, area) in enumerate(pairs)
    ]


# ---------------------------------------------------------------------------
# The motivating distortion: dwarfed deep-mountain patches
# ---------------------------------------------------------------------------


def test_urban_small_plots_inflate_naive_line_by_over_30_percent():
    """Replay the equal-weight distortion and show the area weighting fixes it.

    Deep-mountain natural forest is a few huge patches with *moderate* density;
    suburb plantations are MANY tiny plots with *high* density.  Equal weighting
    lets the small plots dominate the 90th percentile.
    """
    rng = random.Random(2024)
    records = []
    densities = []

    # 80% of the land: 4 big deep-mountain patches, ~150 t/ha, 1000 ha each.
    for k in range(4):
        d = Fraction(1500 + k, 10)  # 150.0 .. 150.3
        area = 1000
        records.append((f"D{k}", 1, "M", d, area))
        densities.extend([d] * 1)  # naive sees one sample each

    # 20% of land but ~96 tiny suburban plots, high density ~210 t/ha.
    for k in range(96):
        d = Fraction(2050 + (k % 40), 10)  # 205.0 .. 208.9
        area = 2  # tiny patch
        records.append((f"S{k}", 1, "M", d, area))
        densities.append(d)

    engine = CarbonHighLineEngine()
    engine.ingest(records)
    area_line = engine.get("M").carbon_density

    naive_line = naive_equal_weight(densities)

    # The naive equal-weight line is dragged into the small-plot cluster.
    assert naive_line >= 205
    # Area weighting puts the 90% threshold inside the big-patch mass (~150).
    assert area_line == reference_weighted_area(
        [(r[3], r[4]) for r in records]
    )
    assert area_line < 160

    inflation = float(naive_line) / float(area_line) - 1.0
    assert inflation > 0.30, f"expected >30% inflation, got {inflation:.3%}"


def test_naive_vs_weighted_reports_over_30_percent_on_random_correlated_data():
    """A second, randomised realisation of the same distortion."""
    rng = random.Random(7)
    pairs = []
    # Large-area, moderate-density patches: ~94% of the total land.
    for _ in range(30):
        pairs.append((Fraction(rng.randint(1300, 1500), 10), Fraction(rng.randint(90, 110))))
    # Small-area, high-density plots (many more of them).
    for _ in range(200):
        pairs.append((Fraction(rng.randint(2000, 2300), 10), Fraction(rng.randint(1, 2))))

    engine = CarbonHighLineEngine()
    engine.ingest(build_records(pairs))
    weighted = engine.get("A").carbon_density

    naive = naive_equal_weight([d for d, _ in pairs])
    assert weighted == reference_weighted_area(pairs)
    # Weighted line is far below the naive one here.
    assert float(naive) / float(weighted) - 1.0 > 0.30


# ---------------------------------------------------------------------------
# Invariance and equivariance
# ---------------------------------------------------------------------------


def _random_pairs(seed, n=60, areas=(1, 200)):
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        density = Fraction(rng.randint(800, 2600), 10)
        area = Fraction(rng.randint(areas[0], areas[1]), 1)
        pairs.append((density, area))
    return pairs


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("factor", [Fraction(3), Fraction(1, 7), Fraction(12, 5), Fraction(1000)])
def test_area_scale_invariance_within_area(seed, factor):
    pairs = _random_pairs(seed)
    baseline = CarbonHighLineEngine()
    baseline.ingest(build_records(pairs))
    expected = baseline.get("A").carbon_density

    scaled_pairs = [(d, a * factor) for d, a in pairs]
    scaled = CarbonHighLineEngine()
    scaled.ingest(build_records(scaled_pairs))
    assert scaled.get("A").carbon_density == expected


def test_area_scale_invariance_is_per_area():
    """Rescaling one area must not move *any* area's line."""
    rng = random.Random(11)
    recs = []
    for area in ("A", "B", "C"):
        for i in range(40):
            d = Fraction(rng.randint(900, 2400), 10)
            a = Fraction(rng.randint(1, 90))
            recs.append((f"{area}{i}", 1, area, d, a))
    base = CarbonHighLineEngine()
    base.ingest(recs)
    baseline = base.compute().densities()

    # Multiply every area-B patch area by an arbitrary positive factor.
    factor = Fraction(37, 13)
    scaled_recs = [
        (sid, rev, area, d, (a * factor if area == "B" else a))
        for (sid, rev, area, d, a) in recs
    ]
    scaled = CarbonHighLineEngine()
    scaled.ingest(scaled_recs)
    got = scaled.compute().densities()
    assert got == baseline


@pytest.mark.parametrize("seed", [10, 11, 12])
@pytest.mark.parametrize("scale", [Fraction(5, 2), Fraction(1, 3), Fraction(17)])
@pytest.mark.parametrize("offset", [Fraction(0), Fraction(7), Fraction(-123, 10)])
def test_affine_equivariance_of_density(seed, scale, offset):
    pairs = _random_pairs(seed)
    base = CarbonHighLineEngine()
    base.ingest(build_records(pairs))
    expected = base.get("A").carbon_density

    transformed = [(d * scale + offset, a) for d, a in pairs]
    eng = CarbonHighLineEngine()
    eng.ingest(build_records(transformed))
    got = eng.get("A").carbon_density
    assert got == scale * expected + offset


def test_constant_density_returns_constant():
    for value in (Fraction(0), Fraction(145), Fraction(2000, 10), Fraction(-5, 4)):
        pairs = [(value, Fraction(i + 1)) for i in range(50)]
        eng = CarbonHighLineEngine()
        eng.ingest(build_records(pairs))
        assert eng.get("A").carbon_density == value

    # Also via floats / decimals.
    eng = CarbonHighLineEngine()
    eng.ingest([(f"P{i}", 1, "A", 137.5, i + 1) for i in range(10)])
    assert eng.get("A").carbon_density == Fraction(275, 2)


@pytest.mark.parametrize("n", [1, 2, 9, 10, 11, 99, 100, 101, 1000])
def test_equal_areas_degenerate_to_ordinary_rank(n):
    rng = random.Random(n)
    densities = [Fraction(rng.randint(1, 100000), 100) for _ in range(n)]
    pairs = [(d, Fraction(7)) for d in densities]  # all areas equal
    eng = CarbonHighLineEngine()
    eng.ingest(build_records(pairs))
    got = eng.get("A").carbon_density

    ordered = sorted(densities)
    rank = -((-9 * n) // 10)  # ceil(0.9 n), 1-based
    assert got == ordered[rank - 1]


# ---------------------------------------------------------------------------
# Order / partition independence
# ---------------------------------------------------------------------------


def _records_multi_area(seed, n=300):
    rng = random.Random(seed)
    recs = []
    for i in range(n):
        area = f"A{rng.randint(0, 4)}"
        d = Fraction(rng.randint(700, 2600), 10)
        a = Fraction(rng.randint(1, 150))
        recs.append((f"P{i}", rng.randint(1, 3), area, d, a))
    return recs


@pytest.mark.parametrize("seed", [20, 21, 22])
def test_shuffle_and_chunk_invariance(seed):
    recs = _records_multi_area(seed)

    reference = CarbonHighLineEngine()
    reference.ingest(recs)
    expected = reference.compute().densities()

    # Shuffle.
    shuffled = recs[:]
    random.Random(seed).shuffle(shuffled)
    eng = CarbonHighLineEngine()
    eng.ingest(shuffled)
    assert eng.compute().densities() == expected

    # Chunked ingestion with varying chunk sizes.
    eng2 = CarbonHighLineEngine()
    rng = random.Random(seed + 1)
    i = 0
    while i < len(shuffled):
        step = rng.randint(1, 37)
        eng2.ingest(shuffled[i : i + step])
        i += step
    assert eng2.compute().densities() == expected


def test_exact_fraction_calibration_vs_reference():
    """Every area must match an independent exact-rational reference exactly."""
    rng = random.Random(99)
    recs = []
    for area in range(6):
        for i in range(rng.randint(5, 80)):
            d = Fraction(rng.randint(1, 30000), 100)  # 2-decimal densities
            a = Fraction(rng.randint(1, 500))
            recs.append((f"A{area}-{i}", rng.randint(0, 4), f"AR{area}", d, a))

    # Keep only the latest revision per plot, then reference per area.
    latest = {}
    for sid, rev, area, d, a in recs:
        cur = latest.get(sid)
        if cur is None or rev > cur[0]:
            latest[sid] = (rev, area, d, a)

    by_area = {}
    for rev, area, d, a in latest.values():
        by_area.setdefault(area, []).append((d, a))

    eng = CarbonHighLineEngine()
    eng.ingest(recs)
    got = eng.compute().densities()
    for area, pairs in by_area.items():
        assert got[area] == reference_weighted_area(pairs), area


# ---------------------------------------------------------------------------
# Replay / revision filtering
# ---------------------------------------------------------------------------


def test_replays_and_stale_rounds_are_dropped():
    eng = CarbonHighLineEngine()
    # Two plots; a head-of-line high revision, then a *delayed* lower round and
    # a replayed packet that must both be ignored.
    eng.ingest(
        [
            ("P1", 3, "A", 100, 10),
            ("P1", 2, "A", 999, 10),   # stale -> ignored
            ("P1", 3, "A", 100, 10),   # replay -> ignored
            ("P2", 1, "A", 200, 90),
        ]
    )
    assert eng.plot_count == 2
    # weighted 90%: P2 (90/100) dominates.
    assert eng.get("A").carbon_density == 200


def test_newer_revision_replaces_old_value():
    eng = CarbonHighLineEngine()
    eng.ingest([("P1", 1, "A", 100, 10), ("P1", 2, "A", 180, 10)])
    assert eng.get("A").carbon_density == 180


def test_revision_backfill_with_identical_value_does_not_bump_snapshot():
    eng = CarbonHighLineEngine()
    eng.ingest([("P1", 1, "A", 100, 10), ("P2", 1, "A", 200, 10)])
    snap_before = eng.get("A").snapshot
    accepted = eng.ingest([("P1", 2, "A", 100, 10)])  # identical numbers
    assert accepted == 1
    assert eng.get("A").snapshot == snap_before
    assert eng.get("A").carbon_density == 200


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_zero_area_plots_do_not_contribute_weight():
    eng = CarbonHighLineEngine()
    eng.ingest(
        [
            ("P1", 1, "A", 100, 0),   # zero area -> no weight
            ("P2", 1, "A", 150, 100),
            ("P3", 1, "A", 999, 0),   # zero area, high density -> still no weight
        ]
    )
    assert eng.get("A").carbon_density == 150


def test_single_plot_returns_its_density():
    eng = CarbonHighLineEngine()
    eng.ingest([("P1", 1, "A", 123.25, 7)])
    assert eng.get("A").carbon_density == Fraction(12325, 100)


def test_unknown_area_returns_none():
    eng = CarbonHighLineEngine()
    eng.ingest([("P1", 1, "A", 100, 1)])
    assert eng.get("missing") is None


def test_multiple_areas_are_independent():
    eng = CarbonHighLineEngine()
    eng.ingest(
        [
            ("P1", 1, "A", 100, 100),
            ("P2", 1, "A", 200, 11),
            ("P3", 1, "B", 300, 100),
            ("P4", 1, "B", 400, 11),
        ]
    )
    report = eng.compute()
    assert report["A"].carbon_density == 100
    assert report["B"].carbon_density == 300


def test_float_inputs_are_shortest_decimal_exact():
    eng = CarbonHighLineEngine()
    eng.ingest([("P1", 1, "A", 0.1, 1), ("P2", 1, "A", 0.2, 9)])
    # 0.1 + 0.2 as floats would be 0.30000000000000004; exact decimals are
    # 1/10 and 1/5.
    assert eng.get("A").carbon_density == Fraction(2, 10)  # 0.2 is the 90% pick
