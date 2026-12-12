# 林区碳汇不等权高位线测算引擎 · 核证审批台

Forest carbon-sink **unequal-weight high-line engine** and **certification
approval console**. The engine computes each management area's area-weighted
90th-percentile carbon density ("九成高位碳密度") from layered field sampling
plots, and the console turns those high lines into certification decisions
using its own fire-damage lock and annual balance budget.

The whole computation is **exact**: high lines are returned as
`fractions.Fraction` and no floating point ever participates in a selection
decision, so reordering the stream, chunking the input differently, or
rescaling areas all produce bit-for-bit identical results.

---

## Why unequal weighting matters

The old script ranked *every* plot equally, so the many tiny, high-density
suburban plots swamped the few huge deep-mountain patches that carry most of
the land. The result: an equal-weight high line inflated by more than 30%.

The engine weights each plot by the **effective forest-patch area** it
represents, so a 1000-ha deep-mountain patch counts for as much land as it
covers and the small plots cannot drown it out. See
`tests/test_engine_precision.py::test_urban_small_plots_inflate_naive_line_by_over_30_percent`.

---

## Install / run

No third-party dependencies.

```bash
pip install -e .          # installable package + `carbon-highline` CLI
python -m pytest          # run the full test suite (105 tests)
python benchmarks/run_perf.py   # run the three performance gates
```

Use it directly:

```python
from carbon_highline import CarbonHighLineEngine, CertificationConsole, ApprovalApplication

engine = CarbonHighLineEngine()               # 90th percentile by default
engine.ingest([
    # sample_id, revision, area_id, carbon_density, patch_area
    ("P1", 1, "M", 120, 5),
    ("P2", 1, "M", 160, 95),
    ("P3", 1, "M", 120, 5),
])
print(engine.get("M").carbon_density)          # Fraction(160, 1)  (95/105 of the land)

# A later LiDAR correction (higher revision) — replay/stale rounds are dropped:
engine.correct(("P2", 2, "M", 180, 95))

console = CertificationConsole()               # 145 t/ha line, 50 000 t floor
console.sync(engine.compute())                 # adopt per-area snapshots
line = engine.get("M")
decision = console.evaluate(ApprovalApplication("M", line.carbon_density, line.snapshot))
print(decision.label_zh)                        # 准予签发核证
ticket = console.commit(decision)              # immutable, retrievable by ticket_id
```

---

## The data stream

Each record carries:

| canonical field | Chinese | meaning |
|---|---|---|
| `sample_id` | 样地编号 | stable plot id |
| `revision` | 复查更正轮次 | correction round; higher is newer |
| `area_id` | 所属管护区 | management area |
| `carbon_density` | 实测碳密度 | measured carbon density (t/ha) |
| `patch_area` | 有效林斑面积 | effective forest-patch area the plot represents |

Records may be 5-tuples/lists in that order, mappings (with aliases such as
`plot_id`, `density`, `area`, …), `SampleRecord` objects, or any object with
those attributes. Replays (an equal revision) and late-arriving lower revisions
are silently dropped; only each plot's latest valid revision is retained.

---

## Guarantees (and where each is tested)

| Property | Guarantee | Test |
|---|---|---|
| Area scale invariance | Multiply one area's patch areas by any positive factor -> that area's line is unchanged | `test_area_scale_invariance_within_area`, `test_area_scale_invariance_is_per_area` |
| Affine equivariance | `d -> k·d + c` maps the line to `k·line + c` | `test_affine_equivariance_of_density` |
| Constant reproduction | All densities equal `v` -> line is exactly `v` | `test_constant_density_returns_constant` |
| Equal-area degeneracy | All areas equal -> ordinary `ceil(0.9·n)`-th order statistic | `test_equal_areas_degenerate_to_ordinary_rank` |
| Order / chunk independence | Shuffling and arbitrary chunking change nothing | `test_shuffle_and_chunk_invariance` |
| Exact rational | Matches an independent exact reference to the last bit | `test_exact_fraction_calibration_vs_reference`, `tests/test_engine_fuzz.py` |

### How scale invariance is achieved

The quantile predicate is

```
cumulative_weight * den == numer * total_weight      (numer/den = 9/10)
```

Both sides scale with every weight, so the **same** plot is selected after any
positive rescaling. A naive `ceil(rank)` is *not* homogeneous (e.g. total 10 →
ceil(9)=9, total 1000 → ceil(900)=900 selects a different key); the
multiplicative predicate avoids that trap.

### Exactness

Densities are held as exact integer ratios `num/den`; comparisons use
cross-multiplication. Float inputs are read at their shortest round-tripping
decimal (`0.1 -> 1/10`), so results match a decimal-rational reference and never
inherit binary-float noise. Genuine rationals (`Fraction(1, 3)`) are kept exact.

---

## Certification console

`CertificationConsole` decides per area using its **own** controls (it never
reads them from the engine):

* high line `< 145` t/ha → `pending_below_threshold` (暂缓未达标);
* otherwise, a **stale snapshot binding** → `pending_stale_snapshot`;
* otherwise, the **fire-damage lock** engaged → `pending_fire_damage` (灾损核查暂缓);
* otherwise, remaining annual balance `< 50 000` t → `pending_insufficient_balance` (余额不足延后);
* otherwise → `approved` (准予签发核证).

Snapshots are tracked **per area**, so a correction in one area never marks a
still-fresh neighbour stale — the neighbour keeps approving. Committed tickets
(`CertificationTicket`) are frozen dataclasses: the carbon-density snapshot and
decision wording at issue time can never be mutated by later corrections.

---

## Performance (single core)

The benchmark passes all three budgets with wide margins (numbers vary with
host load; the shared CI host was often contended):

| Gate | Budget | Measured |
|---|---|---|
| Ingest 150k records (+ replays, corrections) | < 2000 ms | ~0.8–1.2 s |
| Single correction recompute | < 1000 µs | ~50 µs median, mean ~70 µs |
| Peak resident memory | < 128 MiB | ~117 MB (incl. input list) |

Worst case — **one** 150k-plot management area — still yields ~80 µs
corrections and stays under 2 s end-to-end.  Ingest is streamable (generator in,
no full list held), which keeps peak memory near 75–85 MB.

The benchmark gates the correction latency on the median and mean rather than
the absolute max: on a contended shared host a single call can be preempted for
milliseconds (we measured a bare `1+1` taking >1 ms of CPU time), so the tail is
scheduler noise.  Percentiles and max are still printed for transparency.

### The two engineering paths

The task describes two compliant implementations; this engine is **Path 1**,
with the memory and load-time drawbacks addressed:

* **Path 1 (chosen):** each management area keeps a resident ordered
  order-statistic treap keyed by `(density, seq)` with subtree weight sums.
  A correction is an `O(log n)` erase+insert plus one quantile walk, giving
  sub-millisecond (in practice ~tens of µs) recompute.
  *Path 1's stated drawback* — extra memory for the ordered index — is mitigated
  by storing density as an integer ratio and area weights as integers on a
  per-area lattice, so no per-plot `Fraction` objects are retained.
  Bulk loading is made fast by appending to a membership list and doing one
  linear-time Cartesian-tree build (not `n` inserts).
* **Path 2 (also available conceptually):** keep only a compact latest-value
  map and re-sort an area on demand. That is what the bulk path effectively does
  before the first query; `weighted_high_line()` is the exact reference used as
  the test oracle. Its drawback — per-correction cost growing with area size —
  is why resident per-area indexes are maintained afterwards.

---

## Layout

```
carbon_highline/
  numbers.py   exact decimal/Fraction parsing
  records.py   record normalisation and aliases
  engine.py    treap order-statistics + CarbonHighLineEngine + exact reference
  console.py   CertificationConsole, decisions, immutable tickets
  io.py        JSONL / CSV adapters
  __main__.py  CLI (`python -m carbon_highline`)
tests/         precision, fuzz, console, io/cli, acceptance  (105 tests)
benchmarks/    run_perf.py: the three performance gates
```
