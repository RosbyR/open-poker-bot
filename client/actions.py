"""Builds action payloads and remembers them, so a resend is byte-identical (idempotency)."""

from __future__ import annotations

import uuid
from collections import OrderedDict

from strategy.base import Decision


class ActionBook:
    CAP = 256  # the server caches 256 ids

    def __init__(self):
        self.sent: OrderedDict[str, dict] = OrderedDict()

    def build(self, decision: Decision, hand_id: str, turn_token: str) -> dict:
        payload = {
            "type": "action",
            "hand_id": hand_id,
            "action": decision.action,
            "client_action_id": str(uuid.uuid4()),
            "turn_token": turn_token,
        }
        if decision.action == "raise":
            payload["amount"] = int(decision.amount)
        self.sent[payload["client_action_id"]] = payload
        while len(self.sent) > self.CAP:
            self.sent.popitem(last=False)
        return payload

    def get(self, client_action_id: str) -> dict | None:
        return self.sent.get(client_action_id)
