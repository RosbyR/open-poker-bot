"""Card parsing. A card is an int 0..51 = rank * 4 + suit.

Rank index 0..12 maps to 2..A, suit index 0..3 maps to h, d, c, s.
Wire format is two characters, rank then suit, e.g. "As", "Th".
"""

RANKS = "23456789TJQKA"
SUITS = "hdcs"
FULL_DECK = tuple(range(52))


def parse_card(s: str) -> int:
    s = s.strip()
    if s.startswith("10"):  # tolerate "10h"
        s = "T" + s[2:]
    return RANKS.index(s[0].upper()) * 4 + SUITS.index(s[1].lower())


def parse_cards(cards) -> list[int]:
    return [parse_card(c) for c in (cards or [])]


def card_str(c: int) -> str:
    return RANKS[c >> 2] + SUITS[c & 3]


def rank(c: int) -> int:
    return c >> 2


def suit(c: int) -> int:
    return c & 3
