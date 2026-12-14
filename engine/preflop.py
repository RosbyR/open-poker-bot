"""Preflop hand classes ("AKs", "AKo", "QQ"), range notation and a strength ranking.

Range notation (comma separated), the usual poker shorthand:
  QQ        one pair class            22+     22 and every higher pair
  AKs AKo   suited / offsuit          AK      both suited and offsuit
  ATs+      ATs, AJs, AQs, AKs        KTo+    KTo, KJo, KQo
  A2s-A5s   a dash range (same high card)
  77-TT     a pair dash range
"""

from .cards import RANKS

ALL_CLASSES: list[str] = []
for _i in range(12, -1, -1):
    for _j in range(12, -1, -1):
        if _i == _j:
            ALL_CLASSES.append(RANKS[_i] * 2)
        elif _i > _j:
            ALL_CLASSES.append(RANKS[_i] + RANKS[_j] + "s")
            ALL_CLASSES.append(RANKS[_i] + RANKS[_j] + "o")


def combos(cls: str) -> int:
    if len(cls) == 2:
        return 6
    return 4 if cls[2] == "s" else 12


def hand_class(c1: int, c2: int) -> str:
    r1, r2 = c1 >> 2, c2 >> 2
    if r1 == r2:
        return RANKS[r1] * 2
    hi, lo = (r1, r2) if r1 > r2 else (r2, r1)
    return RANKS[hi] + RANKS[lo] + ("s" if (c1 & 3) == (c2 & 3) else "o")


def _chen(cls: str) -> float:
    """Bill Chen's preflop score (unrounded). Used only to order hands for opponent ranges."""
    pts = {12: 10.0, 11: 8.0, 10: 7.0, 9: 6.0}
    hi, lo = RANKS.index(cls[0]), RANKS.index(cls[1])
    score = pts.get(hi, (hi + 2) / 2.0)
    if hi == lo:
        return max(score * 2, 5.0)
    if cls[2] == "s":
        score += 2
    gap = hi - lo - 1
    score -= {0: 0, 1: 1, 2: 2, 3: 4}.get(gap, 5)
    if gap <= 1 and hi < 10:  # both below a queen
        score += 1
    return score + hi * 0.01  # tie-break on the high card


RANKED_CLASSES = sorted(ALL_CLASSES, key=_chen, reverse=True)
_TOTAL_COMBOS = 1326


def top_percent(pct: float) -> frozenset:
    """The strongest classes making up roughly `pct` (0..1) of all 1326 combos."""
    target = max(0.0, min(1.0, pct)) * _TOTAL_COMBOS
    out, acc = [], 0
    for cls in RANKED_CLASSES:
        if acc >= target:
            break
        out.append(cls)
        acc += combos(cls)
    return frozenset(out)


def _expand_token(tok: str) -> set[str]:
    tok = tok.strip()
    if not tok:
        return set()
    if "-" in tok:
        a, b = (t.strip() for t in tok.split("-", 1))
        if len(a) == 2 and a[0] == a[1]:  # pair range 77-TT
            lo, hi = sorted((RANKS.index(a[0]), RANKS.index(b[0])))
            return {RANKS[r] * 2 for r in range(lo, hi + 1)}
        # A2s-A5s: same high card, kicker range, same suitedness
        if a[0] != b[0] or a[2:] != b[2:]:
            raise ValueError(f"bad range token {tok!r}")
        k1, k2 = sorted((RANKS.index(a[1]), RANKS.index(b[1])))
        suf = a[2:]
        return set().union(*(_expand_token(a[0] + RANKS[k] + suf) for k in range(k1, k2 + 1)))
    plus = tok.endswith("+")
    if plus:
        tok = tok[:-1]
    if len(tok) not in (2, 3):
        raise ValueError(f"bad range token {tok!r}")
    r1, r2 = tok[0].upper(), tok[1].upper()
    if r1 not in RANKS or r2 not in RANKS:
        raise ValueError(f"bad range token {tok!r}")
    if r1 == r2:
        if len(tok) == 3:
            raise ValueError(f"pairs take no suit letter: {tok!r}")
        start = RANKS.index(r1)
        return {RANKS[r] * 2 for r in (range(start, 13) if plus else [start])}
    hi, lo = max(RANKS.index(r1), RANKS.index(r2)), min(RANKS.index(r1), RANKS.index(r2))
    sufs = [tok[2].lower()] if len(tok) == 3 else ["s", "o"]
    if any(s not in "so" for s in sufs):
        raise ValueError(f"bad suit letter in {tok!r}")
    kickers = range(lo, hi) if plus else [lo]
    return {RANKS[hi] + RANKS[k] + s for k in kickers for s in sufs}


def parse_range(text: str) -> frozenset:
    out: set[str] = set()
    for tok in text.replace("\n", ",").split(","):
        out |= _expand_token(tok)
    return frozenset(out)


def range_percent(classes) -> float:
    return sum(combos(c) for c in classes) / _TOTAL_COMBOS
