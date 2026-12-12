"""Approval-console tests (检核二: 审批联控).

Covers the approval matrix:

* LiDAR correction pushing an area over 145 t/ha flips 暂缓未达标 -> 准予签发;
* a stale snapshot binding never approves;
* the fire-damage lock blocks an otherwise-approvable area;
* an exhausted annual balance blocks an otherwise-approvable area;
* a neighbouring, unlocked, well-funded area still approves;
* committed tickets are immutable and retrievable by number.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from carbon_highline import (
    ApprovalApplication,
    CarbonHighLineEngine,
    CertificationConsole,
    Decision,
)


def engine_with(area_density_pairs):
    """Build an engine whose each area has a single seeded high line."""
    eng = CarbonHighLineEngine()
    records = []
    for area, density in area_density_pairs.items():
        records.append((f"{area}-seed", 1, area, density, 100))
    eng.ingest(records)
    return eng


# ---------------------------------------------------------------------------
# Threshold crossing after a LiDAR correction
# ---------------------------------------------------------------------------


def test_lidar_correction_crosses_threshold_and_approves():
    eng = CarbonHighLineEngine()
    eng.ingest([("P1", 1, "M", 120, 100), ("P2", 1, "M", 130, 100)])
    before = eng.get("M")
    assert before.carbon_density < 145

    console = CertificationConsole()
    console.set_current_snapshot(before.snapshot)
    decision_before = console.evaluate(
        ApprovalApplication("M", before.carbon_density, before.snapshot)
    )
    assert decision_before.decision is Decision.PENDING_BELOW_THRESHOLD

    # LiDAR correction raises every plot well over the line.
    new_line = eng.correct(("P1", 2, "M", 180, 100))
    new_line2 = eng.correct(("P2", 2, "M", 190, 100))
    after = eng.get("M")
    assert after.carbon_density > 145

    console.set_current_snapshot(after.snapshot)
    decision_after = console.evaluate(
        ApprovalApplication("M", after.carbon_density, after.snapshot)
    )
    assert decision_after.decision is Decision.APPROVED


def test_stale_snapshot_stays_pending_even_when_over_threshold():
    eng = engine_with({"M": 200})
    line = eng.get("M")
    console = CertificationConsole()
    console.set_current_snapshot(line.snapshot + 5)  # engine has moved on

    decision = console.evaluate(
        ApprovalApplication("M", line.carbon_density, line.snapshot)  # old snapshot
    )
    assert decision.decision is Decision.PENDING_STALE_SNAPSHOT
    assert not decision.approved


def test_current_snapshot_matching_approves():
    eng = engine_with({"M": 200})
    line = eng.get("M")
    console = CertificationConsole()
    console.set_current_snapshot(line.snapshot)
    decision = console.evaluate(ApprovalApplication("M", line.carbon_density, line.snapshot))
    assert decision.decision is Decision.APPROVED


# ---------------------------------------------------------------------------
# Console-owned blockers
# ---------------------------------------------------------------------------


def test_fire_damage_lock_blocks_approval():
    eng = engine_with({"M": 200})
    line = eng.get("M")
    console = CertificationConsole()
    console.set_current_snapshot(line.snapshot)
    console.set_fire_damage_lock("M", True)

    decision = console.evaluate(ApprovalApplication("M", line.carbon_density, line.snapshot))
    assert decision.decision is Decision.PENDING_FIRE_DAMAGE
    assert not decision.approved

    console.clear_fire_damage_lock("M")
    decision2 = console.evaluate(ApprovalApplication("M", line.carbon_density, line.snapshot))
    assert decision2.decision is Decision.APPROVED


def test_balance_floor_blocks_approval():
    eng = engine_with({"M": 200})
    line = eng.get("M")
    console = CertificationConsole()
    console.set_current_snapshot(line.snapshot)
    console.set_balance("M", 49_999)  # below 50 000 floor

    decision = console.evaluate(ApprovalApplication("M", line.carbon_density, line.snapshot))
    assert decision.decision is Decision.PENDING_INSUFFICIENT_BALANCE

    # Exactly at the floor is sufficient (floor is a strict "below").
    console.set_balance("M", 50_000)
    decision2 = console.evaluate(ApprovalApplication("M", line.carbon_density, line.snapshot))
    assert decision2.decision is Decision.APPROVED


def test_below_threshold_takes_priority_over_lock():
    eng = engine_with({"M": 100})
    line = eng.get("M")
    console = CertificationConsole()
    console.set_current_snapshot(line.snapshot)
    console.set_fire_damage_lock("M", True)
    decision = console.evaluate(ApprovalApplication("M", line.carbon_density, line.snapshot))
    # Not yet over the line: the fundamental blocker is the threshold.
    assert decision.decision is Decision.PENDING_BELOW_THRESHOLD


# ---------------------------------------------------------------------------
# Neighbour independence
# ---------------------------------------------------------------------------


def test_neighbour_area_approves_while_locked_area_pends():
    eng = engine_with({"LOCKED": 160, "NEIGHBOUR": 165})
    console = CertificationConsole()
    # Per-area snapshots: both areas are "current" as far as the console knows.
    console.set_area_snapshot("LOCKED", eng.get("LOCKED").snapshot)
    console.set_area_snapshot("NEIGHBOUR", eng.get("NEIGHBOUR").snapshot)
    console.set_fire_damage_lock("LOCKED", True)

    locked_line = eng.get("LOCKED")
    neighbour_line = eng.get("NEIGHBOUR")

    d_locked = console.evaluate(
        ApprovalApplication("LOCKED", locked_line.carbon_density, locked_line.snapshot)
    )
    d_neighbour = console.evaluate(
        ApprovalApplication(
            "NEIGHBOUR", neighbour_line.carbon_density, neighbour_line.snapshot
        )
    )
    assert d_locked.decision is Decision.PENDING_FIRE_DAMAGE
    assert d_neighbour.decision is Decision.APPROVED


def test_correction_in_one_area_does_not_stale_neighbour():
    """A live correction bumps one area's snapshot, not the neighbour's."""
    eng = CarbonHighLineEngine()
    eng.ingest(
        [
            ("P1", 1, "A", 120, 100),
            ("P2", 1, "B", 170, 100),
        ]
    )
    report = eng.compute()
    a_line = report["A"]
    b_line = report["B"]

    console = CertificationConsole()
    console.sync(report)  # adopts both areas' snapshots

    # Correct area A (raises it over the line); area B is untouched.
    eng.correct(("P1", 2, "A", 180, 100))
    fresh = eng.compute()
    console.set_area_snapshot("A", fresh["A"].snapshot)  # A is now current
    # B's snapshot in the console is still its old (unchanged) one -> fresh.
    console.set_area_snapshot("B", fresh["B"].snapshot)

    d_b = console.evaluate(ApprovalApplication("B", b_line.carbon_density, b_line.snapshot))
    assert d_b.decision is Decision.APPROVED

    d_a = console.evaluate(
        ApprovalApplication("A", fresh["A"].carbon_density, fresh["A"].snapshot)
    )
    assert d_a.decision is Decision.APPROVED


def test_neighbour_with_low_balance_does_not_block_other():
    eng = engine_with({"POOR": 170, "RICH": 170})
    console = CertificationConsole()
    console.set_current_snapshot(eng.snapshot_id)
    console.set_balance("POOR", 1)

    poor = eng.get("POOR")
    rich = eng.get("RICH")
    d_poor = console.evaluate(ApprovalApplication("POOR", poor.carbon_density, poor.snapshot))
    d_rich = console.evaluate(ApprovalApplication("RICH", rich.carbon_density, rich.snapshot))
    assert d_poor.decision is Decision.PENDING_INSUFFICIENT_BALANCE
    assert d_rich.decision is Decision.APPROVED


# ---------------------------------------------------------------------------
# Commit & immutability
# ---------------------------------------------------------------------------


def test_commit_creates_ticket_and_is_retrievable():
    eng = engine_with({"M": 200})
    line = eng.get("M")
    console = CertificationConsole()
    console.set_current_snapshot(line.snapshot)

    ticket = console.approve(ApprovalApplication("M", line.carbon_density, line.snapshot))
    from carbon_highline import CertificationTicket

    assert isinstance(ticket, CertificationTicket)
    fetched = console.get_ticket(ticket.ticket_id)
    assert fetched == ticket
    assert fetched.carbon_density == line.carbon_density


def test_committed_ticket_is_immutable_under_later_corrections():
    eng = CarbonHighLineEngine()
    eng.ingest([("P1", 1, "M", 200, 100)])
    line = eng.get("M")
    console = CertificationConsole()
    console.set_current_snapshot(line.snapshot)
    ticket = console.approve(ApprovalApplication("M", line.carbon_density, line.snapshot))
    frozen_density = ticket.carbon_density
    frozen_snapshot = ticket.snapshot

    # A later correction changes the engine's live value.
    eng.correct(("P1", 2, "M", 999, 100))
    assert eng.get("M").carbon_density == 999

    # The historical ticket is untouched.
    again = console.get_ticket(ticket.ticket_id)
    assert again.carbon_density == frozen_density
    assert again.snapshot == frozen_snapshot
    assert again.carbon_density == 200


def test_ticket_is_frozen_dataclass():
    eng = engine_with({"M": 200})
    line = eng.get("M")
    console = CertificationConsole()
    console.set_current_snapshot(line.snapshot)
    ticket = console.approve(ApprovalApplication("M", line.carbon_density, line.snapshot))

    with pytest.raises(Exception):
        ticket.carbon_density = 1  # frozen

    with pytest.raises(Exception):
        ticket.snapshot = 999


def test_cannot_commit_pending_decision():
    from carbon_highline import ApplicationError

    eng = engine_with({"M": 100})
    line = eng.get("M")
    console = CertificationConsole()
    console.set_current_snapshot(line.snapshot)
    decision = console.evaluate(ApprovalApplication("M", line.carbon_density, line.snapshot))
    with pytest.raises(ApplicationError):
        console.commit(decision)


def test_ticket_numbers_are_unique_and_ordered():
    eng = engine_with({"A": 200, "B": 210, "C": 220})
    console = CertificationConsole()
    console.set_current_snapshot(eng.snapshot_id)
    tickets = []
    for area in ("A", "B", "C"):
        line = eng.get(area)
        tickets.append(console.approve(ApprovalApplication(area, line.carbon_density, line.snapshot)))
    ids = [t.ticket_id for t in tickets]
    assert ids == sorted(ids)
    assert len(set(ids)) == 3
    assert [t.area_id for t in console.tickets()] == ["A", "B", "C"]
