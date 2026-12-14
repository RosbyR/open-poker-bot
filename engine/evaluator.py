"""Pure-Python hand evaluator for 5 to 7 cards.

`evaluate(cards)` returns an int; a higher value is a better hand. The value is
category << 20 followed by up to five 4-bit rank slots, so ties compare exactly.

Categories: 8 straight flush, 7 quads, 6 full house, 5 flush, 4 straight,
3 trips, 2 two pair, 1 pair, 0 high card.
"""

CATEGORY_NAMES = (
    "high card", "pair", "two pair", "trips", "straight",
    "flush", "full house", "quads", "straight flush",
)

_POP = [bin(i).count("1") for i in range(8192)]

_STRAIGHT_HIGH = [-1] * 8192
for _m in range(8192):
    for _hi in range(12, 3, -1):
        _need = 0b11111 << (_hi - 4)
        if _m & _need == _need:
            _STRAIGHT_HIGH[_m] = _hi
            break
    else:
        if _m & 0b1000000001111 == 0b1000000001111:  # wheel A-2-3-4-5
            _STRAIGHT_HIGH[_m] = 3


def _top(mask: int, n: int) -> list[int]:
    out = []
    r = 12
    while r >= 0 and len(out) < n:
        if (mask >> r) & 1:
            out.append(r)
        r -= 1
    return out


def _enc(cat: int, ranks: list[int]) -> int:
    v = cat
    for i in range(5):
        v = (v << 4) | (ranks[i] if i < len(ranks) else 0)
    return v


def evaluate(cards) -> int:
    counts = [0] * 13
    suits = [0, 0, 0, 0]
    for c in cards:
        r = c >> 2
        counts[r] += 1
        suits[c & 3] |= 1 << r
    mask = suits[0] | suits[1] | suits[2] | suits[3]

    # With at most 7 cards a flush excludes quads and full houses, so checking it first is safe.
    for sm in suits:
        if _POP[sm] >= 5:
            sh = _STRAIGHT_HIGH[sm]
            if sh >= 0:
                return _enc(8, [sh])
            return _enc(5, _top(sm, 5))

    quads = -1
    trips: list[int] = []
    pairs: list[int] = []
    for r in range(12, -1, -1):
        k = counts[r]
        if k == 4:
            quads = r
        elif k == 3:
            trips.append(r)
        elif k == 2:
            pairs.append(r)

    if quads >= 0:
        return _enc(7, [quads] + _top(mask & ~(1 << quads), 1))
    if trips and (len(trips) > 1 or pairs):
        p = trips[1] if len(trips) > 1 else -1
        if pairs and pairs[0] > p:
            p = pairs[0]
        return _enc(6, [trips[0], p])
    sh = _STRAIGHT_HIGH[mask]
    if sh >= 0:
        return _enc(4, [sh])
    if trips:
        t = trips[0]
        return _enc(3, [t] + _top(mask & ~(1 << t), 2))
    if len(pairs) >= 2:
        a, b = pairs[0], pairs[1]
        return _enc(2, [a, b] + _top(mask & ~(1 << a) & ~(1 << b), 1))
    if pairs:
        p = pairs[0]
        return _enc(1, [p] + _top(mask & ~(1 << p), 3))
    return _enc(0, _top(mask, 5))


def category(score: int) -> str:
    return CATEGORY_NAMES[score >> 20]
