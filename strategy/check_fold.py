from .base import Decision, DecisionContext, Strategy, safe_fallback


class CheckFold(Strategy):
    """Baseline 0: check when free, otherwise fold. Used to prove the plumbing is safe live."""

    name = "check_fold"

    def decide(self, ctx: DecisionContext) -> Decision:
        return safe_fallback(ctx.valid_actions)
