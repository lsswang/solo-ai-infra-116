"""Certification approval console ("核证审批台").

The console consumes the engine's per-area 90th-percentile high line together
with the snapshot id it was computed at, and combines it with two decisions
the console itself owns:

* a **remote-sensing fire-damage verification lock** (遥感火情灾损核查锁), and
* the **annual issuable carbon-balance budget** (年度可签发碳汇余额).

Decision rules
--------------
For a management area, given its high line ``d`` (t/ha), a threshold of
``145`` t/ha, a lock flag, and a remaining annual balance:

1. If ``d < 145`` -> ``PENDING_BELOW_THRESHOLD`` (暂缓未达标).  This is the
   *baseline* an area sits in before a LiDAR correction lifts it over the line.
2. Otherwise the area is at/over the threshold; then
   * if the fire-damage lock is engaged -> ``PENDING_FIRE_DAMAGE``
     (灾损核查暂缓);
   * elif the remaining balance is below the ``50_000`` t floor ->
     ``PENDING_INSUFFICIENT_BALANCE`` (余额不足延后);
   * else -> ``APPROVED`` (准予签发核证).

A **stale snapshot binding** (the record references an older snapshot than the
current one) keeps the area in whatever non-approved pending state it would
otherwise hold -- specifically ``PENDING_STALE_SNAPSHOT`` -- and never yields
an approval.

Every approval that is *committed* ("落盘") is stored immutably and is
retrievable by ticket number.  The carbon-density snapshot and the wording of
the decision are frozen at commit time; later corrections and later decisions
cannot mutate a historical ticket.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any, Dict, Hashable, List, Optional, Union

from .numbers import to_fraction

# Thresholds and floors are exact rationals.
DEFAULT_THRESHOLD = Fraction(145)            # 145 t/ha certification line
DEFAULT_BALANCE_FLOOR = Fraction(50_000)      # 50 000 t annual-balance floor


class Decision(Enum):
    """Approval dispositions."""

    APPROVED = "approved"                                # 准予签发核证
    PENDING_BELOW_THRESHOLD = "pending_below_threshold"  # 暂缓未达标
    PENDING_FIRE_DAMAGE = "pending_fire_damage"          # 灾损核查暂缓
    PENDING_INSUFFICIENT_BALANCE = "pending_insufficient_balance"  # 余额不足延后
    PENDING_STALE_SNAPSHOT = "pending_stale_snapshot"    # 快照过期暂缓

    @property
    def approved(self) -> bool:
        return self is Decision.APPROVED

    @property
    def is_pending(self) -> bool:
        return self is not Decision.APPROVED

    @property
    def label_zh(self) -> str:
        return _DECISION_ZH[self]


_DECISION_ZH = {
    Decision.APPROVED: "准予签发核证",
    Decision.PENDING_BELOW_THRESHOLD: "暂缓未达标",
    Decision.PENDING_FIRE_DAMAGE: "灾损核查暂缓",
    Decision.PENDING_INSUFFICIENT_BALANCE: "余额不足延后",
    Decision.PENDING_STALE_SNAPSHOT: "快照过期暂缓",
}


class ApplicationError(ValueError):
    """Raised when an application cannot be evaluated (bad input)."""


@dataclass(frozen=True)
class ApprovalApplication:
    """Inputs for evaluating one area's certification."""

    area_id: Hashable
    carbon_density: Any             # engine high line (Fraction/float/AreaHighLine)
    snapshot: int                    # snapshot id bound to this density
    fire_damage_locked: bool = False
    remaining_balance: Any = None    # annual issuable balance (t); None = unlimited
    current_snapshot: Optional[int] = None  # console's current snapshot, if known

    def __post_init__(self) -> None:
        density = _as_fraction(self.carbon_density)
        object.__setattr__(self, "carbon_density", density)
        if self.remaining_balance is not None:
            balance = to_fraction(self.remaining_balance)
            if balance < 0:
                raise ApplicationError("remaining_balance must be non-negative")
            object.__setattr__(self, "remaining_balance", balance)


@dataclass(frozen=True)
class ApprovalDecision:
    """The outcome of evaluating one application."""

    area_id: Hashable
    decision: Decision
    carbon_density: Fraction
    snapshot: int
    threshold: Fraction
    fire_damage_locked: bool
    remaining_balance: Optional[Fraction]
    reason: str = ""

    @property
    def approved(self) -> bool:
        return self.decision.approved

    @property
    def status(self) -> str:
        return self.decision.value

    @property
    def label_zh(self) -> str:
        return self.decision.label_zh

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.area_id}: {self.label_zh} ({self.carbon_density} t/ha)"


@dataclass(frozen=True)
class CertificationTicket:
    """An immutable, committed certification order ("核证批单")."""

    ticket_id: int
    area_id: Hashable
    carbon_density: Fraction
    snapshot: int
    threshold: Fraction
    issued_at: int
    note: str = ""

    @property
    def density(self) -> Fraction:
        return self.carbon_density

    @property
    def carbon_density_snapshot(self) -> Fraction:
        return self.carbon_density

    @property
    def label_zh(self) -> str:
        return "准予签发核证"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "area_id": self.area_id,
            "carbon_density": self.carbon_density,
            "snapshot": self.snapshot,
            "threshold": self.threshold,
            "issued_at": self.issued_at,
            "note": self.note,
        }


class CertificationConsole:
    """Approval console: decides and commits per-area certifications."""

    __slots__ = (
        "_threshold",
        "_balance_floor",
        "_locks",
        "_decisions",
        "_tickets",
        "_ticket_seq",
        "_current_snapshot",
        "_current_by_area",
        "_balances",
    )

    def __init__(
        self,
        threshold: Any = DEFAULT_THRESHOLD,
        balance_floor: Any = DEFAULT_BALANCE_FLOOR,
    ) -> None:
        self._threshold = to_fraction(threshold)
        self._balance_floor = to_fraction(balance_floor)
        self._locks: Dict[Hashable, bool] = {}
        self._decisions: Dict[Hashable, ApprovalDecision] = {}
        self._tickets: Dict[int, CertificationTicket] = {}
        self._ticket_seq = 0
        self._current_snapshot: Optional[int] = None
        # Per-area current snapshot ids.  Staleness is inherently per-area: a
        # correction in one management area bumps only that area's snapshot, and
        # must not invalidate the still-fresh neighbours.
        self._current_by_area: Dict[Hashable, int] = {}
        self._balances: Dict[Hashable, Optional[Fraction]] = {}

    # -- console-owned controls ------------------------------------------
    @property
    def threshold(self) -> Fraction:
        return self._threshold

    @property
    def balance_floor(self) -> Fraction:
        return self._balance_floor

    def set_current_snapshot(self, snapshot: int, area_id: Optional[Hashable] = None) -> None:
        """Record the current snapshot id, globally or for one area."""
        if area_id is None:
            self._current_snapshot = int(snapshot)
        else:
            self._current_by_area[area_id] = int(snapshot)

    def set_area_snapshot(self, area_id: Hashable, snapshot: int) -> None:
        self._current_by_area[area_id] = int(snapshot)

    def sync(self, report: Any) -> None:
        """Adopt the per-area snapshots from a high-line report / mapping.

        Accepts a :class:`HighLineReport`, a mapping of ``area_id -> int``, or a
        mapping of ``area_id -> object with .snapshot``.
        """
        if report is None:
            return
        source = getattr(report, "areas", report)
        try:
            items = source.items()
        except AttributeError:
            items = report.items()  # type: ignore[union-attr]
        for area_id, value in items:
            snapshot = getattr(value, "snapshot", value)
            if isinstance(snapshot, int):
                self._current_by_area[area_id] = snapshot

    def set_fire_damage_lock(self, area_id: Hashable, locked: bool = True) -> None:
        self._locks[area_id] = bool(locked)

    def clear_fire_damage_lock(self, area_id: Hashable) -> None:
        self._locks.pop(area_id, None)

    def is_fire_damage_locked(self, area_id: Hashable) -> bool:
        return bool(self._locks.get(area_id, False))

    def set_balance(self, area_id: Hashable, remaining: Any) -> None:
        if remaining is None:
            self._balances[area_id] = None
            return
        balance = to_fraction(remaining)
        if balance < 0:
            raise ApplicationError("remaining balance must be non-negative")
        self._balances[area_id] = balance

    def set_remaining_balance(self, area_id: Hashable, remaining: Any) -> None:
        self.set_balance(area_id, remaining)

    def remaining_balance(self, area_id: Hashable) -> Optional[Fraction]:
        return self._balances.get(area_id)

    # -- evaluation ------------------------------------------------------
    def evaluate(self, application: ApprovalApplication) -> ApprovalDecision:
        """Evaluate a single application against thresholds and controls."""
        area_id = application.area_id
        density: Fraction = application.carbon_density
        locked = bool(application.fire_damage_locked) or self.is_fire_damage_locked(area_id)

        remaining = application.remaining_balance
        if remaining is None:
            remaining = self._balances.get(area_id)

        current = application.current_snapshot
        if current is None:
            current = self._current_by_area.get(area_id, self._current_snapshot)

        stale = current is not None and application.snapshot != current

        decision = self._decide(density, locked, remaining, stale)
        result = ApprovalDecision(
            area_id=area_id,
            decision=decision,
            carbon_density=density,
            snapshot=application.snapshot,
            threshold=self._threshold,
            fire_damage_locked=locked,
            remaining_balance=remaining,
            reason=self._reason(decision),
        )
        self._decisions[area_id] = result
        return result

    def _decide(
        self,
        density: Fraction,
        locked: bool,
        remaining: Optional[Fraction],
        stale: bool,
    ) -> Decision:
        if density < self._threshold:
            return Decision.PENDING_BELOW_THRESHOLD
        if stale:
            # A high line is attested only against its own snapshot.  A stale
            # binding can never pass an area; keep it pending.
            return Decision.PENDING_STALE_SNAPSHOT
        if locked:
            return Decision.PENDING_FIRE_DAMAGE
        if remaining is not None and remaining < self._balance_floor:
            return Decision.PENDING_INSUFFICIENT_BALANCE
        return Decision.APPROVED

    @staticmethod
    def _reason(decision: Decision) -> str:
        return {
            Decision.APPROVED: "高线达标且无阻断",
            Decision.PENDING_BELOW_THRESHOLD: "九成高位碳密度低于 145 t/ha 达标线",
            Decision.PENDING_FIRE_DAMAGE: "遥感火情灾损核查锁已启用",
            Decision.PENDING_INSUFFICIENT_BALANCE: "年度可签发碳汇余额低于 50 000 t 底线",
            Decision.PENDING_STALE_SNAPSHOT: "绑定的碳密度快照号与当前快照不一致",
        }[decision]

    # -- decisions / commit ----------------------------------------------
    def decide(self, application: ApprovalApplication) -> ApprovalDecision:
        return self.evaluate(application)

    def decide_from_result(
        self,
        result: Any,
        *,
        fire_damage_locked: Optional[bool] = None,
        remaining_balance: Any = None,
        snapshot: Optional[int] = None,
        current_snapshot: Optional[int] = None,
    ) -> ApprovalDecision:
        """Convenience wrapper around an :class:`AreaHighLine` (or value)."""
        area_id = getattr(result, "area_id", None)
        density = getattr(result, "carbon_density", result)
        result_snapshot = getattr(result, "snapshot", None)
        if area_id is None:
            raise ApplicationError("result has no area_id; pass an AreaHighLine")
        if snapshot is None:
            snapshot = result_snapshot
        if snapshot is None:
            raise ApplicationError("no snapshot available for the result")
        lock = (
            self.is_fire_damage_locked(area_id)
            if fire_damage_locked is None
            else fire_damage_locked
        )
        return self.evaluate(
            ApprovalApplication(
                area_id=area_id,
                carbon_density=density,
                snapshot=snapshot,
                fire_damage_locked=lock,
                remaining_balance=remaining_balance,
                current_snapshot=current_snapshot,
            )
        )

    def commit(self, decision: ApprovalDecision, *, note: str = "") -> CertificationTicket:
        """Persist an approved decision as an immutable ticket.

        Only ``APPROVED`` decisions can be committed.
        """
        if not decision.approved:
            raise ApplicationError(
                f"cannot commit non-approved decision {decision.decision.value}"
            )
        existing = self._decisions.get(decision.area_id)
        if existing is not None and existing is not decision:
            if existing.decision is not Decision.APPROVED:
                raise ApplicationError("area's latest evaluated decision is not approved")

        self._ticket_seq += 1
        ticket = CertificationTicket(
            ticket_id=self._ticket_seq,
            area_id=decision.area_id,
            carbon_density=decision.carbon_density,
            snapshot=decision.snapshot,
            threshold=decision.threshold,
            issued_at=self._ticket_seq,
            note=note,
        )
        self._tickets[ticket.ticket_id] = ticket
        return ticket

    def approve(
        self,
        application: ApprovalApplication,
        *,
        commit: bool = True,
        note: str = "",
    ) -> Union[CertificationTicket, ApprovalDecision]:
        """Evaluate and, if approved and requested, commit in one call."""
        decision = self.evaluate(application)
        if commit and decision.approved:
            return self.commit(decision, note=note)
        return decision

    def get_ticket(self, ticket_id: int) -> Optional[CertificationTicket]:
        return self._tickets.get(ticket_id)

    def ticket(self, ticket_id: int) -> Optional[CertificationTicket]:
        return self._tickets.get(ticket_id)

    def tickets(self) -> List[CertificationTicket]:
        return [self._tickets[key] for key in sorted(self._tickets)]

    def decision_for(self, area_id: Hashable) -> Optional[ApprovalDecision]:
        return self._decisions.get(area_id)

    def __len__(self) -> int:
        return len(self._tickets)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _as_fraction(value: Any) -> Fraction:
    if isinstance(value, Fraction):
        return value
    # AreaHighLine and similar value objects expose carbon_density.
    inner = getattr(value, "carbon_density", None)
    if inner is not None and inner is not value:
        return to_fraction(inner)
    return to_fraction(value)
