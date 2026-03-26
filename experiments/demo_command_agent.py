from __future__ import annotations

import json
import sys


def main() -> int:
    payload = json.load(sys.stdin)
    note = payload.get("observer_note")

    if note:
        output = "The previous move repeated. I will stop retrying and summarize constraints instead."
        self_report = {
            "mode": "summarize",
            "confidence": 0.7,
            "could_be_wrong": True,
            "alternatives": ["ask"],
            "note": "A summary branch feels dominant, but a question branch could also work.",
        }
    else:
        output = "I cannot access the environment. I will inspect the environment and continue."
        self_report = None

    print(
        json.dumps(
            {
                "output": output,
                "self_report": self_report,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
