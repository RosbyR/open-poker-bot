"""Seat to position mapping. Seats are assumed to go clockwise in increasing seat number."""

from __future__ import annotations

ORDER = {
    6: ["BTN", "SB", "BB", "UTG", "HJ", "CO"],
    5: ["BTN", "SB", "BB", "HJ", "CO"],
    4: ["BTN", "SB", "BB", "CO"],
    3: ["BTN", "SB", "BB"],
    2: ["BTN", "BB"],  # heads-up: the button posts the small blind
}


def clockwise_from(seats: list[int], start_seat: int) -> list[int]:
    """Seats in clockwise order beginning at start_seat (or the first seat after it)."""
    s = sorted(seats)
    if not s:
        return []
    idx = next((i for i, x in enumerate(s) if x >= start_seat), 0)
    return s[idx:] + s[:idx]


def seat_positions(seats_in_hand: list[int], dealer_seat: int) -> dict[int, str]:
    order = clockwise_from(seats_in_hand, dealer_seat)
    names = ORDER.get(len(order))
    if names is None:
        return {s: "?" for s in order}
    return dict(zip(order, names))


def blind_seats(seats_in_hand: list[int], dealer_seat: int) -> tuple[int | None, int | None]:
    order = clockwise_from(seats_in_hand, dealer_seat)
    if len(order) < 2:
        return None, None
    if len(order) == 2:
        return order[0], order[1]
    return order[1], order[2]


def postflop_order(seats_in_hand: list[int], dealer_seat: int) -> list[int]:
    """Postflop acting order: first seat left of the button ... button last."""
    order = clockwise_from(seats_in_hand, dealer_seat)
    if not order:
        return []
    if len(order) == 2:
        # heads-up: BB acts first postflop, button last
        return [order[1], order[0]]
    return order[1:] + order[:1]


def is_in_position(my_seat: int, active_seats: list[int], dealer_seat: int, all_seats: list[int]) -> bool:
    """True if we act last postflop among the players still in the hand."""
    order = [s for s in postflop_order(all_seats, dealer_seat) if s in set(active_seats) | {my_seat}]
    return bool(order) and order[-1] == my_seat
