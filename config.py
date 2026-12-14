"""Constants and environment. The API key is read from OPEN_POKER_API_KEY and never logged."""

import logging
import os

WS_URL = "wss://openpoker.ai/ws"
REST_BASE = "https://openpoker.ai"
DEFAULT_BUY_IN = 2000
DECISION_BUDGET_S = 5.0

# Prior weight pi for each expert in the coin-betting learner (normalised per context).
# "The range is a suggestion": it starts with 3x the trust of any other expert preflop.
EXPERT_PRIOR = {
    "range": 3.0,
    "pluribus": 3.0,  # imitation of Pluribus's published hands (DECISIONS.md section 12)
    "pot_odds": 1.0,
    "value": 1.0,
    "aggressor": 1.0,
    "cautious": 1.0,
    "push_fold": 1.0,
    "model_ev": 1.0,
}


def api_key() -> str:
    key = os.environ.get("OPEN_POKER_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPEN_POKER_API_KEY is not set (openpoker.ai -> your bot -> Self Host -> copy key)")
    return key


class RedactFilter(logging.Filter):
    """Belt and braces: scrub the key from any log line, should one ever contain it."""

    def __init__(self, secret: str):
        super().__init__()
        self.secret = secret

    def filter(self, record: logging.LogRecord) -> bool:
        if self.secret:
            msg = record.getMessage()
            if self.secret in msg:
                record.msg = msg.replace(self.secret, "***")
                record.args = ()
        return True
