"""Differential / fuzz tests: engine vs. an independent exact reference.

The reference model keeps, per plot, the latest revision and replays the whole
history from scratch after every operation -- the slow, obviously-correct
definition.  The engine must agree exactly, including when corrections move a
plot between management areas or change its area weight.
"""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from carbon_highline import CarbonHighLineEngine, weighted_high_line


class ReferenceModel:
    """Latest-revision model with an exact from-scratch percentile."""

    def __init__(self):
        self.latest = {}  # sid -> (rev, area, density, weight)

    def apply(self, sid, rev, area, density, weight):
        cur = self.latest.get(sid)
        if cur is not None and rev <= cur[0]:
            return
        self.latest[sid] = (rev, area, density, weight)

    def high_lines(self):
        by_area = {}
        for rev, area, density, weight in self.latest.values():
            by_area.setdefault(area, []).append((density, weight))
        return {
            area: weighted_high_line(pairs)
            for area, pairs in by_area.items()
        }


def _rand_density(rng):
    # Mix integral, 1-decimal, 2-decimal and genuine rationals.
    kind = rng.random()
    if kind < 0.25:
        return Fraction(rng.randint(0, 300))
    if kind < 0.6:
        return Fraction(rng.randint(0, 3000), 10)
    if kind < 0.85:
        return Fraction(rng.randint(0, 30000), 100)
    return Fraction(rng.randint(1, 30000), rng.choice([3, 7, 11, 13]))


def _rand_weight(rng):
    kind = rng.random()
    if kind < 0.6:
        return Fraction(rng.randint(0, 500))
    return Fraction(rng.randint(1, 5000), rng.choice([2, 4, 5, 8, 10, 25]))


@pytest.mark.parametrize("seed", list(range(12)))
def test_fuzz_against_reference(seed):
    rng = random.Random(seed)
    engine = CarbonHighLineEngine()
    model = ReferenceModel()
    areas = ["A", "B", "C", "D", "E"]
    n_plots = 40

    # Initial population.
    batch = []
    for i in range(n_plots):
        sid = f"P{i}"
        rev = 1
        area = rng.choice(areas)
        density = _rand_density(rng)
        weight = _rand_weight(rng)
        batch.append((sid, rev, area, density, weight))
        model.apply(sid, rev, area, density, weight)
    engine.ingest(batch)
    assert _densities(engine) == model.high_lines()

    # Random stream of corrections / replays / stale rounds.
    for step in range(400):
        i = rng.randrange(n_plots)
        sid = f"P{i}"
        op = rng.random()
        if op < 0.15:
            # Replay of whatever the model currently has (must be dropped).
            cur = model.latest.get(sid)
            if cur is None:
                continue
            _, area, density, weight = cur
            engine.ingest([(sid, cur[0], area, density, weight)])
            continue
        if op < 0.30:
            # Stale, lower round (must be dropped).
            cur = model.latest.get(sid)
            if cur is None or cur[0] <= 1:
                continue
            _, area, density, weight = cur
            engine.ingest([(sid, cur[0] - 1, area, density, weight)])
            continue
        # A genuine new revision; sometimes move area, sometimes change weight.
        cur_rev = model.latest.get(sid, (0,))[0]
        rev = cur_rev + rng.randint(1, 3)
        area = rng.choice(areas)
        density = _rand_density(rng)
        weight = _rand_weight(rng)
        model.apply(sid, rev, area, density, weight)
        if op < 0.75:
            engine.ingest([(sid, rev, area, density, weight)])  # bulk path
        else:
            engine.correct((sid, rev, area, density, weight))  # incremental path
        got = _densities(engine)
        expected = model.high_lines()
        assert got == expected, f"seed={seed} step={step}"


def _densities(engine):
    return engine.compute().densities()


def _reference_nonempty(state):
    by_area = {}
    for rev, area, density, weight in state.values():
        by_area.setdefault(area, []).append((density, weight))
    out = {}
    for area, pairs in by_area.items():
        result = weighted_high_line(pairs)
        if result is not None:  # omit areas that end up with zero total weight
            out[area] = result
    return out


@pytest.mark.parametrize("seed", [123, 456, 789])
def test_heavy_mixed_precision_area_moves(seed):
    """Stress the integer weight lattice: mixed denominators and area moves.

    Areas that lose every plot become empty and are omitted from the report
    (querying them returns ``None``), which is the documented semantics.
    """
    rng = random.Random(seed)
    engine = CarbonHighLineEngine()
    state = {}
    areas = ["A", "B", "C"]
    n = 20

    initial = []
    for i in range(n):
        sid = f"P{i}"
        area = rng.choice(areas)
        density = Fraction(rng.randint(1, 3000), rng.choice([1, 3, 7, 10, 100]))
        weight = Fraction(rng.randint(0, 500), rng.choice([1, 2, 3, 5, 7, 8, 11, 13]))
        initial.append((sid, 1, area, density, weight))
        state[sid] = (1, area, density, weight)
    engine.ingest(initial)
    assert engine.compute().densities() == _reference_nonempty(state)

    for _ in range(120):
        sid = f"P{rng.randrange(n)}"
        _, _, _, _ = state[sid]
        rev = state[sid][0] + rng.randint(1, 3)
        area = rng.choice(areas)
        density = Fraction(rng.randint(1, 3000), rng.choice([1, 3, 7, 9, 10, 100, 1000, 17]))
        weight = Fraction(rng.randint(0, 500), rng.choice([1, 2, 3, 5, 7, 8, 11, 13, 16, 25, 125]))
        state[sid] = (rev, area, density, weight)
        if rng.random() < 0.5:
            engine.correct((sid, rev, area, density, weight))
        else:
            engine.ingest([(sid, rev, area, density, weight)])
    assert engine.compute().densities() == _reference_nonempty(state)
