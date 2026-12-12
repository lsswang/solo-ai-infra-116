"""End-to-end acceptance test mirroring the three delivery gates.

This is the "does the whole thing hang together" test: it replays the full
narrative from the specification (dwarfed deep-mountain patches, a LiDAR
correction crossing the 145 t/ha line, console blockers, then a modest
performance smoke) using only the public API.
"""

from __future__ import annotations

import random
import time
from fractions import Fraction

import pytest

from carbon_highline import (
    ApprovalApplication,
    CarbonHighLineEngine,
    CertificationConsole,
    Decision,
)


def test_gate1_precision_narrative():
    """Gate 1: reproduce the equal-weight distortion and prove the properties."""
    # Deep mountain: 80% of land, 4 big patches at ~150 t/ha.
    # Suburb: 20% of land but 96 tiny high-density plots at ~210 t/ha.
    records = []
    for k in range(4):
        records.append((f"D{k}", 1, "M", Fraction(1500 + k, 10), 1000))
    for k in range(96):
        records.append((f"S{k}", 1, "M", Fraction(2050 + k % 40, 10), 2))

    engine = CarbonHighLineEngine()
    engine.ingest(records)
    weighted = engine.get("M").carbon_density

    # Naive equal-weight line would land in the small-plot cluster.
    densities = sorted(r[3] for r in records)
    naive = densities[-((-9 * len(densities)) // 10) - 1]
    assert naive >= 205
    assert weighted < 160
    assert float(naive) / float(weighted) - 1.0 > 0.30

    # Area scale invariance within the area.
    scaled = CarbonHighLineEngine()
    scaled.ingest([(sid, rev, area, d, a * Fraction(7, 3)) for sid, rev, area, d, a in records])
    assert scaled.get("M").carbon_density == weighted

    # Affine equivariance over the whole region.
    from carbon_highline import weighted_high_line

    pairs = [(r[3], r[4]) for r in records]
    affined = CarbonHighLineEngine()
    affined.ingest(
        [(sid, rev, area, d * 3 + 11, a) for sid, rev, area, d, a in records]
    )
    assert affined.get("M").carbon_density == 3 * weighted_high_line(pairs) + 11


def test_gate2_console_narrative():
    """Gate 2: correction crossing threshold, stale binding, locks, neighbour."""
    engine = CarbonHighLineEngine()
    engine.ingest(
        [
            ("M1", 1, "M", 130, 80),
            ("M2", 1, "M", 140, 20),
            ("N1", 1, "N", 160, 100),
        ]
    )
    console = CertificationConsole()
    console.sync(engine.compute())

    # M is below the line.
    m = engine.get("M")
    assert console.evaluate(ApprovalApplication("M", m.carbon_density, m.snapshot)).decision \
        is Decision.PENDING_BELOW_THRESHOLD

    # A stale binding keeps it pending even after we know it crossed.
    stale_snapshot = m.snapshot
    engine.correct(("M2", 2, "M", 175, 20))
    m2 = engine.get("M")
    console.set_area_snapshot("M", m2.snapshot)
    stale = console.evaluate(ApprovalApplication("M", m2.carbon_density, stale_snapshot))
    assert stale.decision is Decision.PENDING_STALE_SNAPSHOT

    # Fresh binding now approves.
    fresh = console.evaluate(ApprovalApplication("M", m2.carbon_density, m2.snapshot))
    assert fresh.decision is Decision.APPROVED

    # Neighbour N is unaffected and approves.
    n = engine.get("N")
    assert console.evaluate(ApprovalApplication("N", n.carbon_density, n.snapshot)).decision \
        is Decision.APPROVED

    # Fire-damage lock blocks M but not N.
    console.set_fire_damage_lock("M", True)
    assert console.evaluate(ApprovalApplication("M", m2.carbon_density, m2.snapshot)).decision \
        is Decision.PENDING_FIRE_DAMAGE
    assert console.evaluate(ApprovalApplication("N", n.carbon_density, n.snapshot)).decision \
        is Decision.APPROVED
    console.clear_fire_damage_lock("M")

    # Balance floor blocks M but not N.
    console.set_balance("M", 10_000)
    assert console.evaluate(ApprovalApplication("M", m2.carbon_density, m2.snapshot)).decision \
        is Decision.PENDING_INSUFFICIENT_BALANCE
    assert console.evaluate(ApprovalApplication("N", n.carbon_density, n.snapshot)).decision \
        is Decision.APPROVED

    # Commit N; the ticket is frozen against later corrections.
    n_ticket = console.commit(
        console.evaluate(ApprovalApplication("N", n.carbon_density, n.snapshot))
    )
    frozen = n_ticket.carbon_density
    engine.correct(("N1", 2, "N", 999, 100))
    assert console.get_ticket(n_ticket.ticket_id).carbon_density == frozen == 160


def test_gate3_performance_smoke():
    """Gate 3 (reduced scale): ingest + corrections stay well under budget.

    Full-scale timing lives in ``benchmarks/run_perf.py``; this smaller check
    guards the algorithmic complexity inside the normal test run without
    depending on host scheduling for a tight absolute bound.
    """
    rng = random.Random(7)
    n = 30_000
    records = []
    for i in range(n):
        records.append((f"P{i}", 1, f"A{i % 20}", rng.randint(80_000, 260_000) / 1000, rng.randint(1, 180)))

    engine = CarbonHighLineEngine()
    t0 = time.perf_counter()
    engine.ingest(records)
    engine.compute()
    elapsed = time.perf_counter() - t0
    # Linear-ish cost: 30k should be far under a second even on a busy host.
    assert elapsed < 5.0

    # A correction (typical, not tail) recomputes quickly.
    samples = []
    for j in range(50):
        i = rng.randrange(n)
        rec = (f"P{i}", 2 + j, f"A{i % 20}", rng.randint(80_000, 260_000) / 1000, rng.randint(1, 180))
        c0 = time.perf_counter()
        engine.correct(rec)
        samples.append(time.perf_counter() - c0)
    samples.sort()
    assert samples[len(samples) // 2] < 0.01  # median well under 10 ms
