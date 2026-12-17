# DRAFT 3: see ../../factory-metrics/DRAFTS.md for how the drafts differ.
"""Checks every key and write on the ingestion sheet against the automation service.

Runs the same checks POST /v1/outcomes runs: the key definition, the request
model, the registered type, the table.v1 shape and the period rules.

Usage, from an OpenHands/automation checkout of PR #901 after `uv sync`:
  .venv/bin/python <this repo>/.pr/factory-metrics-m1/src/check_ingest.py
"""
import pathlib
import sys
from datetime import datetime

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ingest_cards import CARDS, NOW  # noqa: E402
from openhands.automation.outcome_periods import resolve_effective_at  # noqa: E402
from openhands.automation.outcome_schemas import SubmitOutcomeRequest  # noqa: E402
from openhands.automation.outcome_shapes import validate_shape_value  # noqa: E402
from openhands.automation.outcome_values import normalize_outcome_values  # noqa: E402
from openhands.automation.schemas import OutcomeKeyDefinition  # noqa: E402


def keys_of(c):
    card = CARDS[c]
    return card.get("keys") or keys_of(card["same_as"])


def main():
    registry = {}
    for c in CARDS:
        for key, definition in keys_of(c).items():
            registry[key] = OutcomeKeyDefinition.model_validate(definition)
    now = datetime.fromisoformat(NOW.replace("Z", "+00:00"))
    writes = 0
    for c, card in CARDS.items():
        for caption, kind, body in card.get("writes", []):
            if kind != "outcome" or body is None:
                continue
            request = SubmitOutcomeRequest.model_validate(body)
            for columns in normalize_outcome_values([item.model_dump() for item in request.values]):
                key = registry[columns["key"]]
                assert key.value_type == columns["value_type"], (c, columns["key"])
                if key.shape:
                    validate_shape_value(key.shape, [col.model_dump() for col in key.columns],
                                         columns["json_value"], columns["key"])
                resolve_effective_at(columns["key"], key.reporting, key.grain, period=request.period,
                                     effective_at=request.effective_at, dedupe_key=request.dedupe_key, now=now)
            writes += 1
    print(f"ok: {len(registry)} keys, {writes} writes")


if __name__ == "__main__":
    main()
