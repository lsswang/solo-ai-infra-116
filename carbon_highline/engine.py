"""Area-weighted 90th-percentile carbon-density engine.

The engine consumes field sampling records, retains only each plot's latest
valid revision (replay packets and stale rounds are dropped), and computes for
each management area ("管护区") the **area-weighted** 90th-percentile carbon
density ("九成高位碳密度"):

.. math::

    \\operatorname{highline}(A) = \\min\\Big\\{ d : \\sum_{i: d_i \\le d} a_i
    \\;\\ge\\; \\tfrac{9}{10} \\sum_i a_i \\Big\\}

where ``a_i`` is plot ``i``'s effective forest-patch area inside management
area ``A``.  The answer is an exact :class:`fractions.Fraction`; no floating
point participates in any selection decision.

Guarantees
----------
* **Scale invariance within an area.**  The predicate
  ``(prefix) * 10 >= 9 * total`` is invariant under positive rescaling of every
  weight, so multiplying one area's patch areas by any positive constant
  cannot move that area's high line.
* **Affine equivariance.**  Scaling every density by ``k > 0`` and adding ``c``
  maps the high line to ``k*line + c`` (order statistics commute with strictly
  increasing affine maps).
* **Constant reproduction.**  If every retained density equals ``v`` the high
  line is exactly ``v``.
* **Equal-weight degeneracy.**  If every retained area is equal, the weighted
  percentile coincides with the ordinary ``ceil(0.9 n)``-th order statistic.
* **Order / partition independence.**  The result is independent of record
  order and of how the stream is chunked; identical inputs always yield the
  identical exact rational.

Performance strategy
--------------------
Two mutation paths share one per-area order-statistic treap:

* ``ingest`` / ``ingest_chunk`` -- bulk loading.  Mutations are appended to a
  membership list and the treap is rebuilt in linear time on the next query
  (Cartesian build after one sort).  This keeps 150k-record loads fast.
* ``add`` / ``correct`` -- single correction.  Erase + insert on an already
  built treap, ``O(log n)``, then one quantile walk.  This keeps a single rare
  recompute well under a millisecond even for one 150k-plot area.

Memory is kept lean by folding per-plot state into the node itself (no separate
state object), and by storing integral weights and subtree totals as plain
Python ints rather than ``Fraction`` (integral areas are the common case; a
non-integral area simply makes that area's aggregate a ``Fraction``).
"""

from __future__ import annotations

import gc
import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, Hashable, Iterable, List, Optional, Tuple, Union

from .numbers import to_fraction, to_ratio
from .records import SampleRecord, _parse_revision, normalize_record

_MASK64 = (1 << 64) - 1
_RecordLike = (dict, tuple, list, SampleRecord)
Weight = Union[int, Fraction]


@contextmanager
def _no_gc():
    """Temporarily suspend cyclic GC for a latency-sensitive operation.

    The engine's data structures are acyclic (trees are freed promptly by
    reference counting), so the cyclic collector has nothing to reclaim during
    bulk ingest / query -- it only re-scans hundreds of thousands of live nodes
    and wrecks latency.  We disable it for the duration of an operation and
    restore the caller's previous setting afterward, so results and external GC
    behaviour are unchanged.

    Note: kept for bulk paths.  The per-correction hot path inlines the same
    logic (see ``_correct``) to avoid generator-contextmanager overhead.
    """
    was_enabled = gc.isenabled()
    if was_enabled:
        gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


# ---------------------------------------------------------------------------
# Deterministic PRNG for treap priorities
# ---------------------------------------------------------------------------


class _Rng:
    """xorshift64* -- reproducible and independent of record content."""

    __slots__ = ("_state",)

    def __init__(self, seed: int = 0x9E3779B97F4A7C15) -> None:
        self._state = seed & _MASK64 or 0x9E3779B97F4A7C15

    def next_u64(self) -> int:
        x = self._state
        x ^= (x << 13) & _MASK64
        x ^= x >> 7
        x ^= (x << 17) & _MASK64
        self._state = x & _MASK64
        return self._state


# ---------------------------------------------------------------------------
# Treap node
# ---------------------------------------------------------------------------


class _Node:
    """One retained plot.

    Slots are deliberately minimal.  The carbon density is stored as an exact
    integer ratio ``num/den`` (``den > 0``) rather than as a
    :class:`fractions.Fraction` container, which removes one Python object per
    plot -- a large saving at 150k plots.  Ordering uses cross-multiplication
    and is still *exact*.  ``weight`` is the plot's effective patch area
    expressed in the owning group's integer lattice units (see
    :meth:`CarbonHighLineEngine._int_weight`), so it is a plain ``int``; the
    subtree ``total`` is likewise a plain ``int``.  Per-plot revision and area
    id live here too, so the engine needs no parallel state object.
    """

    __slots__ = (
        "seq",
        "rev",
        "area_id",
        "num",
        "den",
        "weight",
        "total",
        "priority",
        "left",
        "right",
        "dead",
    )

    def __init__(
        self,
        seq: int,
        rev: int,
        area_id: Hashable,
        num: int,
        den: int,
        weight: int,
        priority: int,
    ) -> None:
        self.seq = seq
        self.rev = rev
        self.area_id = area_id
        self.num = num
        self.den = den
        self.weight = weight
        self.total = weight
        self.priority = priority
        self.left: Optional["_Node"] = None
        self.right: Optional["_Node"] = None
        self.dead = False

    @property
    def density(self) -> Fraction:
        return Fraction(self.num, self.den)


def _total(node: Optional[_Node]) -> Weight:
    return node.total if node is not None else 0


def _update(node: _Node) -> None:
    node.total = node.weight + _total(node.left) + _total(node.right)


def _less(a: _Node, b: _Node) -> bool:
    # Exact comparison via cross-multiplication: a.num/a.den < b.num/b.den
    # iff a.num*b.den < b.num*a.den (both denominators positive).
    left = a.num * b.den
    right = b.num * a.den
    if left < right:
        return True
    if left > right:
        return False
    return a.seq < b.seq


def _merge(a: Optional[_Node], b: Optional[_Node]) -> Optional[_Node]:
    if a is None:
        return b
    if b is None:
        return a
    if a.priority > b.priority:
        a.right = _merge(a.right, b)
        _update(a)
        return a
    b.left = _merge(a, b.left)
    _update(b)
    return b


def _split(root: Optional[_Node], ref: _Node) -> Tuple[Optional[_Node], Optional[_Node]]:
    if root is None:
        return None, None
    if _less(root, ref):
        a, b = _split(root.right, ref)
        root.right = a
        _update(root)
        return root, b
    a, b = _split(root.left, ref)
    root.left = b
    _update(root)
    return a, root


def _insert(root: Optional[_Node], node: _Node) -> _Node:
    if root is None:
        return node
    if node.priority > root.priority:
        a, b = _split(root, node)
        node.left = a
        node.right = b
        _update(node)
        return node
    if _less(node, root):
        root.left = _insert(root.left, node)
    else:
        root.right = _insert(root.right, node)
    _update(root)
    return root


def _erase(root: Optional[_Node], ref: _Node) -> Optional[_Node]:
    if root is None:
        return None
    if root is ref:
        return _merge(root.left, root.right)
    if _less(ref, root):
        root.left = _erase(root.left, ref)
    else:
        root.right = _erase(root.right, ref)
    _update(root)
    return root


def _build(sorted_nodes: List[_Node]) -> Optional[_Node]:
    """Linear-time Cartesian-tree build; ``sorted_nodes`` must be key-sorted."""
    stack: List[_Node] = []
    for node in sorted_nodes:
        node.left = None
        node.right = None
        last = None
        while stack and stack[-1].priority < node.priority:
            last = stack.pop()
        node.left = last
        if stack:
            stack[-1].right = node
        stack.append(node)
    if not stack:
        return None
    root = stack[0]
    order: List[_Node] = []
    work = [root]
    while work:
        node = work.pop()
        order.append(node)
        if node.left is not None:
            work.append(node.left)
        if node.right is not None:
            work.append(node.right)
    for node in reversed(order):
        _update(node)
    return root


def _quantile(root: _Node, numer: int, denom: int) -> Optional[Fraction]:
    """Smallest density whose cumulative weight fraction is at least numer/denom.

    Uses the homogeneous predicate ``cumulative * denom >= numer * total``;
    because both sides scale with every weight, the result is invariant under
    positive rescaling of the whole area.  Works with int or Fraction weights.
    """
    total = root.total
    if total == 0:
        return None
    target = numer * total
    acc: Weight = 0
    node: Optional[_Node] = root
    while node is not None:
        left_total = _total(node.left)
        if (acc + left_total) * denom >= target:
            node = node.left
            continue
        acc += left_total
        if (acc + node.weight) * denom >= target:
            return Fraction(node.num, node.den)
        acc += node.weight
        node = node.right
    return Fraction(root.num, root.den)


def _node_hint(node: _Node) -> float:
    """Monotone float hint for a node's exact density (order-preserving)."""
    num = node.num
    den = node.den
    try:
        return num / den
    except OverflowError:
        return float("inf") if num > 0 else float("-inf")


def _hint_sorted(nodes: List[_Node]) -> None:
    """Sort nodes by the cheap monotone float hint (exact for distinct hints)."""
    nodes.sort(key=_node_hint)


def _fixup_hint_ties(nodes: List[_Node]) -> None:
    """Given a hint-sorted list, re-sort equal-hint runs by exact order.

    Distinct float hints already order exactly (IEEE rounding is monotone), so
    only maximal runs of equal hints need the expensive exact comparison.  This
    avoids putting a ``Fraction`` in every sort key.
    """
    i = 0
    n = len(nodes)
    while i < n:
        hint = _node_hint(nodes[i])
        j = i + 1
        while j < n and _node_hint(nodes[j]) == hint:
            j += 1
        if j - i > 1:
            run = nodes[i:j]
            run.sort(key=lambda node: (Fraction(node.num, node.den), node.seq))
            nodes[i:j] = run
        i = j


# ---------------------------------------------------------------------------
# Engine state objects
# ---------------------------------------------------------------------------


class _Group:
    """Retained plots of one management area plus its ordered index.

    ``scale`` is the integer weight lattice for this area: every node's
    ``weight`` equals its exact patch area times ``scale``.  It starts at 1 and
    only grows (to the lcm of encountered area denominators) when a non-integral
    area first appears, at which point existing weights are rescaled once.
    """

    __slots__ = ("area_id", "root", "count", "total", "version", "dirty", "members", "scale")

    def __init__(self, area_id: Hashable) -> None:
        self.area_id = area_id
        self.root: Optional[_Node] = None
        self.count = 0
        self.total: int = 0
        self.version = 0
        self.dirty = False
        self.members: Optional[List[_Node]] = None
        self.scale = 1


# ---------------------------------------------------------------------------
# Result value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AreaHighLine:
    """The 90th-percentile carbon-density high line for one management area.

    The object behaves like its underlying exact :class:`~fractions.Fraction`
    for arithmetic and comparisons, so callers may treat it directly as the
    high-line value while still reading ``snapshot`` / ``plot_count``.
    """

    area_id: Hashable
    carbon_density: Fraction
    snapshot: int
    plot_count: int
    total_area: Fraction

    # -- value views ------------------------------------------------------
    @property
    def density(self) -> Fraction:
        return self.carbon_density

    @property
    def value(self) -> Fraction:
        return self.carbon_density

    @property
    def high_line(self) -> Fraction:
        return self.carbon_density

    @property
    def density_float(self) -> float:
        return float(self.carbon_density)

    def as_float(self) -> float:
        return float(self.carbon_density)

    def __float__(self) -> float:
        return float(self.carbon_density)

    # -- numeric protocol -------------------------------------------------
    @staticmethod
    def _coerce(other: Any) -> Any:
        if isinstance(other, AreaHighLine):
            return other.carbon_density
        return other

    def __eq__(self, other: object) -> bool:
        if isinstance(other, AreaHighLine):
            return (
                self.area_id == other.area_id
                and self.carbon_density == other.carbon_density
                and self.snapshot == other.snapshot
            )
        if isinstance(other, (int, float, Fraction)):
            return self.carbon_density == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self.area_id, self.carbon_density, self.snapshot))

    def __lt__(self, other: Any) -> bool:
        return self.carbon_density < self._coerce(other)

    def __le__(self, other: Any) -> bool:
        return self.carbon_density <= self._coerce(other)

    def __gt__(self, other: Any) -> bool:
        return self.carbon_density > self._coerce(other)

    def __ge__(self, other: Any) -> bool:
        return self.carbon_density >= self._coerce(other)

    def __add__(self, other: Any) -> Fraction:
        return self.carbon_density + self._coerce(other)

    def __radd__(self, other: Any) -> Fraction:
        return self._coerce(other) + self.carbon_density

    def __sub__(self, other: Any) -> Fraction:
        return self.carbon_density - self._coerce(other)

    def __rsub__(self, other: Any) -> Fraction:
        return self._coerce(other) - self.carbon_density

    def __mul__(self, other: Any) -> Fraction:
        return self.carbon_density * self._coerce(other)

    def __rmul__(self, other: Any) -> Fraction:
        return self._coerce(other) * self.carbon_density

    def __truediv__(self, other: Any) -> Fraction:
        return self.carbon_density / self._coerce(other)


@dataclass(frozen=True)
class HighLineReport:
    """An immutable snapshot of every management area's high line."""

    areas: Dict[Hashable, AreaHighLine]
    snapshot: int
    quantile: Fraction = field(default=Fraction(9, 10))

    def __getitem__(self, area_id: Hashable) -> AreaHighLine:
        return self.areas[area_id]

    def get(self, area_id: Hashable, default: Any = None) -> Any:
        return self.areas.get(area_id, default)

    def __contains__(self, area_id: object) -> bool:
        return area_id in self.areas

    def __iter__(self):
        return iter(self.areas)

    def __len__(self) -> int:
        return len(self.areas)

    def for_area(self, area_id: Hashable) -> AreaHighLine:
        return self.areas[area_id]

    def items(self):
        return self.areas.items()

    def keys(self):
        return self.areas.keys()

    def values(self):
        return self.areas.values()

    def densities(self) -> Dict[Hashable, Fraction]:
        return {area: res.carbon_density for area, res in self.areas.items()}

    def as_dict(self) -> Dict[Hashable, float]:
        return {area: float(res.carbon_density) for area, res in self.areas.items()}

    # Region-wide convenience: each area carries unit weight, so the result is
    # invariant to per-area rescaling.  For certification, prefer per-area.
    @property
    def overall(self) -> Optional[Fraction]:
        pairs = [(res.carbon_density, 1) for res in self.areas.values()]
        return weighted_high_line(pairs, self.quantile)


# ---------------------------------------------------------------------------
# Input coercion
# ---------------------------------------------------------------------------


def _looks_like_single_record(obj: Any) -> bool:
    if isinstance(obj, (SampleRecord, dict)):
        return True
    if isinstance(obj, (tuple, list)):
        return len(obj) == 5 and not any(isinstance(x, _RecordLike) for x in obj)
    return hasattr(obj, "sample_id") or hasattr(obj, "plot_id")


def _iterate_input(records: Any) -> Iterable[Any]:
    if records is None:
        return
    if isinstance(records, (SampleRecord, dict)) or _looks_like_single_record(records):
        yield records
        return
    try:
        iterator = iter(records)
    except TypeError as exc:  # pragma: no cover - defensive
        raise TypeError(f"cannot iterate records from {type(records).__name__}") from exc
    for record in iterator:
        yield record


def _coerce_revision(value: Any) -> int:
    return _parse_revision(value)


def _density_ratio(value: Any) -> Tuple[int, int]:
    return to_ratio(value, reduce=False)


def _area_ratio(value: Any) -> Tuple[int, int]:
    num, den = to_ratio(value)
    if num < 0:
        raise ValueError(f"patch area must be non-negative, got {value!r}")
    return num, den


# ---------------------------------------------------------------------------
# Public engine
# ---------------------------------------------------------------------------


class CarbonHighLineEngine:
    """Streaming, incremental, exact area-weighted 90th-percentile engine."""

    __slots__ = ("_plots", "_groups", "_seq", "_clock", "_rng", "_quantile", "_numer", "_denom")

    def __init__(self, quantile: Union[int, float, Fraction, str] = Fraction(9, 10)) -> None:
        q = to_fraction(quantile)
        if not (0 <= q <= 1):
            raise ValueError(f"quantile must lie in [0, 1], got {quantile!r}")
        # sample_id -> current node
        self._plots: Dict[Hashable, _Node] = {}
        self._groups: Dict[Hashable, _Group] = {}
        self._seq = 0
        self._clock = 0
        self._rng = _Rng()
        self._quantile = q
        self._numer = q.numerator
        self._denom = q.denominator

    # -- ingestion --------------------------------------------------------
    def ingest(self, records: Any, *, reset: bool = False) -> int:
        """Bulk-ingest a record or an iterable of records.

        Returns the number of records accepted as a strictly newer revision.
        Replays (equal round) and stale (lower round) records are dropped.
        """
        if reset:
            self.reset()
        accepted = 0
        touched: set = set()
        with _no_gc():
            for raw in _iterate_input(records):
                if self._apply_any(raw, touched, bulk=True):
                    accepted += 1
            if touched:
                self._clock += 1
                for area_id in touched:
                    self._groups[area_id].version = self._clock
        return accepted

    def ingest_chunk(self, records: Any) -> int:
        return self.ingest(records)

    def extend(self, records: Iterable[Any]) -> int:
        return self.ingest(records)

    def load(self, records: Any) -> int:
        return self.ingest(records)

    def apply(self, records: Any) -> int:
        return self.ingest(records)

    def add(self, record: Any) -> bool:
        """Ingest one record through the incremental path."""
        touched: set = set()
        with _no_gc():
            ok = self._apply_any(record, touched, bulk=False)
            if touched:
                self._clock += 1
                for area_id in touched:
                    self._groups[area_id].version = self._clock
        return ok

    def correct(self, record: Any) -> Optional[AreaHighLine]:
        """Apply one correction and return the affected area's new high line.

        This is the low-latency path: the involved area treaps are built once
        if still pending, then a single erase + insert and one quantile walk
        decide the new value.
        """
        # Inline the GC suspension here rather than via a context manager: this
        # is the hot path and a generator-based CM adds measurable overhead.
        was_enabled = gc.isenabled()
        if was_enabled:
            gc.disable()
        try:
            return self._correct(record)
        finally:
            if was_enabled:
                gc.enable()

    def _correct(self, record: Any) -> Optional[AreaHighLine]:
        sample = normalize_record(record)
        node = self._plots.get(sample.sample_id)
        old_area = node.area_id if node is not None else None
        new_area = sample.area_id

        if old_area is not None:
            old_group = self._groups.get(old_area)
            if old_group is not None:
                self._ensure_built(old_group)
        new_group = self._groups.get(new_area)
        if new_group is not None:
            self._ensure_built(new_group)

        accepted = self._apply_record(sample, set(), bulk=False)
        if accepted:
            self._clock += 1
            for area in (old_area, new_area):
                if area is not None:
                    group = self._groups.get(area)
                    if group is not None:
                        group.version = self._clock

        target = self._groups.get(new_area)
        if target is None:
            return None
        return self._area_result(target)

    def update(self, record: Any) -> Optional[AreaHighLine]:
        return self.correct(record)

    # -- internal ingest --------------------------------------------------
    def _apply_any(self, raw: Any, touched: set, bulk: bool) -> bool:
        if isinstance(raw, SampleRecord):
            return self._apply_fields(
                raw.sample_id, raw.revision, raw.area_id,
                raw.carbon_density, raw.patch_area, touched, bulk,
            )
        if (
            isinstance(raw, (tuple, list))
            and len(raw) == 5
            and not isinstance(raw[0], _RecordLike)
        ):
            return self._apply_fields(
                raw[0], _coerce_revision(raw[1]), raw[2],
                raw[3], raw[4], touched, bulk,
            )
        sample = normalize_record(raw)
        return self._apply_fields(
            sample.sample_id, sample.revision, sample.area_id,
            sample.carbon_density, sample.patch_area, touched, bulk,
        )

    def _apply_record(self, sample: SampleRecord, touched: set, bulk: bool) -> bool:
        return self._apply_fields(
            sample.sample_id, sample.revision, sample.area_id,
            sample.carbon_density, sample.patch_area, touched, bulk,
        )

    def _apply_fields(
        self,
        sample_id: Hashable,
        revision: int,
        area_id: Hashable,
        carbon_density: Any,
        patch_area: Any,
        touched: set,
        bulk: bool,
    ) -> bool:
        node = self._plots.get(sample_id)
        if node is not None and revision <= node.rev:
            return False  # replay (equal round) or late lower round

        dnum, dden = _density_ratio(carbon_density)
        anum, aden = _area_ratio(patch_area)

        if node is not None:
            # Same numbers on a higher revision: keep the index untouched.
            group_same = self._groups[node.area_id]
            same_weight = (
                group_same.scale % aden == 0
                and node.weight == (anum * group_same.scale) // aden
            )
            if (
                node.area_id == area_id
                and node.num * dden == dnum * node.den
                and same_weight
            ):
                node.rev = revision
                return True
            old_group = self._groups[node.area_id]
            self._retire(old_group, node, bulk)
            touched.add(node.area_id)

        group = self._groups.get(area_id)
        if group is None:
            group = _Group(area_id)
            self._groups[area_id] = group

        weight = self._int_weight(group, anum, aden)
        if node is None:
            seq = self._seq
            self._seq += 1
            new_node = _Node(seq, revision, area_id, dnum, dden, weight, self._rng.next_u64())
            self._plots[sample_id] = new_node
        else:
            new_node = _Node(
                node.seq, revision, area_id, dnum, dden, weight, self._rng.next_u64()
            )
            self._plots[sample_id] = new_node

        self._attach(group, new_node, bulk)
        touched.add(area_id)
        return True

    # -- weight lattice ---------------------------------------------------
    @staticmethod
    def _int_weight(group: _Group, anum: int, aden: int) -> int:
        """Map an exact rational area ``anum/aden`` to an integer lattice weight.

        Grows the group's scale to the lcm of the denominators if needed, then
        rescales every existing weight once.  The rescale multiplies all weights
        by the same positive factor, so it cannot move the area's high line.
        """
        if group.scale % aden != 0:
            new_scale = group.scale * (aden // math.gcd(group.scale, aden))
            factor = new_scale // group.scale
            CarbonHighLineEngine._rescale_group(group, factor)
            group.scale = new_scale
        return (anum * group.scale) // aden

    @staticmethod
    def _rescale_group(group: _Group, factor: int) -> None:
        if factor == 1:
            return
        group.total *= factor
        if group.dirty:
            for node in group.members or ():
                if not node.dead:
                    node.weight *= factor
                    node.total *= factor
        else:
            stack = [group.root] if group.root is not None else []
            while stack:
                node = stack.pop()
                node.weight *= factor
                node.total *= factor
                if node.left is not None:
                    stack.append(node.left)
                if node.right is not None:
                    stack.append(node.right)

    # -- group mutation ---------------------------------------------------
    @staticmethod
    def _make_dirty(group: _Group) -> None:
        if group.dirty:
            return
        members: List[_Node] = []
        work = [group.root] if group.root is not None else []
        while work:
            node = work.pop()
            members.append(node)
            if node.left is not None:
                work.append(node.left)
            if node.right is not None:
                work.append(node.right)
        group.members = members
        group.root = None
        group.dirty = True

    def _attach(self, group: _Group, node: _Node, bulk: bool) -> None:
        if not bulk and not group.dirty:
            group.root = _insert(group.root, node)
        else:
            self._make_dirty(group)
            group.members.append(node)  # type: ignore[union-attr]
        group.count += 1
        group.total += node.weight

    def _retire(self, group: _Group, node: _Node, bulk: bool) -> None:
        if not bulk and not group.dirty:
            group.root = _erase(group.root, node)
        else:
            self._make_dirty(group)
            node.dead = True
            group.members.append(node)  # type: ignore[union-attr]
        group.count -= 1
        group.total -= node.weight

    # -- build / query ----------------------------------------------------
    def _ensure_built(self, group: _Group) -> None:
        if not group.dirty:
            return
        members = group.members or []
        live: List[_Node] = []
        total: Weight = 0
        for node in members:
            if not node.dead:
                live.append(node)
                total += node.weight
        _hint_sorted(live)
        _fixup_hint_ties(live)
        group.root = _build(live)
        group.total = total
        group.count = len(live)
        group.members = None
        group.dirty = False

    def _area_result(self, group: _Group) -> Optional[AreaHighLine]:
        self._ensure_built(group)
        if group.root is None or group.count == 0:
            return None
        density = _quantile(group.root, self._numer, self._denom)
        if density is None:
            return None
        return AreaHighLine(
            area_id=group.area_id,
            carbon_density=density,
            snapshot=group.version,
            plot_count=group.count,
            total_area=Fraction(group.total, group.scale),
        )

    def compute(self) -> HighLineReport:
        """Compute the current high-line report for every management area."""
        areas: Dict[Hashable, AreaHighLine] = {}
        with _no_gc():
            for area_id, group in self._groups.items():
                result = self._area_result(group)
                if result is not None:
                    areas[area_id] = result
        return HighLineReport(areas=areas, snapshot=self._clock, quantile=self._quantile)

    def report(self) -> HighLineReport:
        return self.compute()

    def high_lines(self) -> HighLineReport:
        return self.compute()

    def snapshot(self) -> HighLineReport:
        return self.compute()

    def get(self, area_id: Hashable) -> Optional[AreaHighLine]:
        group = self._groups.get(area_id)
        if group is None:
            return None
        with _no_gc():
            return self._area_result(group)

    def for_area(self, area_id: Hashable) -> Optional[AreaHighLine]:
        return self.get(area_id)

    def high_line(self, area_id: Hashable) -> Optional[Fraction]:
        result = self.get(area_id)
        return None if result is None else result.carbon_density

    def areas(self) -> List[Hashable]:
        return list(self._groups.keys())

    def __len__(self) -> int:
        return len(self._plots)

    # -- region-wide convenience -----------------------------------------
    def overall_high_line(self) -> Optional[Fraction]:
        """Region-wide high line with each management area weighted equally.

        Within an area plots carry their patch area; across areas each area
        carries unit total weight.  This is the cross-area weighting that
        leaves the result unchanged when one area's areas are uniformly
        rescaled.  For per-area certification use :meth:`compute` instead.
        """
        pairs: List[Tuple[Fraction, Weight]] = []
        for group in self._groups.values():
            self._ensure_built(group)
            if group.root is None or group.total == 0:
                continue
            # Normalise each area to unit weight; keep exact rationals.
            total = Fraction(group.total)
            stack = [group.root]
            while stack:
                node = stack.pop()
                pairs.append((Fraction(node.num, node.den), Fraction(node.weight) / total))
                if node.left is not None:
                    stack.append(node.left)
                if node.right is not None:
                    stack.append(node.right)
        return weighted_high_line(pairs, self._quantile)

    # -- lifecycle --------------------------------------------------------
    def reset(self) -> None:
        self._plots.clear()
        self._groups.clear()
        self._seq = 0
        self._clock = 0
        self._rng = _Rng()

    @property
    def snapshot_id(self) -> int:
        return self._clock

    @property
    def plot_count(self) -> int:
        return len(self._plots)


# ---------------------------------------------------------------------------
# Independent exact reference implementation
# ---------------------------------------------------------------------------


def weighted_high_line(
    pairs: Iterable[Tuple[Any, Any]],
    quantile: Union[int, float, Fraction, str] = Fraction(9, 10),
) -> Optional[Fraction]:
    """Exact reference high line over ``(density, weight)`` pairs.

    Independent of the treap: sorts and scans.  Used by tests as an oracle and
    handy for ad-hoc checks.  Returns ``None`` when there is no positive total
    weight.
    """
    q = to_fraction(quantile)
    numer, denom = q.numerator, q.denominator
    items = [(to_fraction(d), to_fraction(w)) for d, w in pairs]
    items = [(d, w) for d, w in items if w > 0]
    if not items:
        return None
    items.sort(key=lambda dw: dw[0])
    total = sum((w for _, w in items), Fraction(0))
    target = numer * total
    acc: Weight = 0
    for density, weight in items:
        acc += weight
        if acc * denom >= target:
            return density
    return items[-1][0]


def compute_high_lines(
    records: Any,
    quantile: Union[int, float, Fraction, str] = Fraction(9, 10),
) -> Dict[Hashable, Fraction]:
    """One-shot convenience: ingest records, return ``area -> high line``."""
    engine = CarbonHighLineEngine(quantile)
    engine.ingest(records)
    return engine.compute().densities()
