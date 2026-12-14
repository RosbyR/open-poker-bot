"""Per-opponent tendencies, learned from every hand we see (keyed by bot name).

Tracked: VPIP, PFR, and how often they fold when facing a voluntary bet or raise. The fold rate feeds
the value model's fold equity, shrunk toward a size-based prior so few observations don't
dominate.
"""

from __future__ import annotations

from collections import defaultdict


def _faced_aggression(a: dict) -> bool:
    """Facing a voluntary bet or raise. Folding to the big blind is not folding to aggression
    (counting it made every tight bot look like it folds 70% to any bet)."""
    if "facing_aggr" in a:
        return bool(a["facing_aggr"])
    return bool(a.get("facing")) and a.get("street") != "preflop"  # older records: postflop only


class OpponentModel:
    PRIOR_STRENGTH = 8.0  # pseudo-observations of the size-based prior

    def __init__(self):
        self.stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    def observe_hand(self, hand: dict, my_seat: int | None) -> None:
        """hand['actions'] entries carry seat, name, action, street, facing (bool)."""
        seen_vpip: set[str] = set()
        seen_pfr: set[str] = set()
        names_in_hand = set()
        for a in hand.get("actions", []):
            name = a.get("name")
            if not name or a.get("seat") == my_seat:
                continue
            names_in_hand.add(name)
            st = self.stats[name]
            act = a.get("action")
            if a.get("street") == "preflop":
                if act in ("call", "raise", "all_in"):
                    seen_vpip.add(name)
                if act in ("raise", "all_in"):
                    seen_pfr.add(name)
            if _faced_aggression(a):
                st["faced"] += 1
                if act == "fold":
                    st["folded"] += 1
        for n in names_in_hand:
            st = self.stats[n]
            st["hands"] += 1
            st["vpip"] += n in seen_vpip
            st["pfr"] += n in seen_pfr

    def fold_prob(self, name: str | None, prior: float) -> float:
        st = self.stats.get(name or "", {})
        k = self.PRIOR_STRENGTH
        return (st.get("folded", 0.0) + k * prior) / (st.get("faced", 0.0) + k)

    def summary(self, name: str) -> dict:
        st = self.stats.get(name, {})
        h = max(st.get("hands", 0.0), 1.0)
        return {
            "hands": int(st.get("hands", 0)),
            "vpip": st.get("vpip", 0.0) / h,
            "pfr": st.get("pfr", 0.0) / h,
            "fold_to_aggr": self.fold_prob(name, 0.5),
        }

    def to_dict(self) -> dict:
        return {n: dict(v) for n, v in self.stats.items()}

    def load(self, d: dict) -> None:
        for n, v in (d or {}).items():
            self.stats[n].update({k: float(x) for k, x in v.items()})
