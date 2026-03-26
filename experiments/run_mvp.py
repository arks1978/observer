from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.linguistic.reporter import build_observer_note
from core.numerical.metrics import load_turn_records, observe_turns, summarize_observations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the observer MVP on a JSONL trace.")
    parser.add_argument("--input", required=True, help="Path to a JSONL trace file.")
    parser.add_argument(
        "--output",
        help="Optional path to save the computed report as JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = load_turn_records(args.input)
    observations = observe_turns(records)
    summary = summarize_observations(observations)
    observer_note = build_observer_note(observations)

    report = {
        "input": args.input,
        "summary": summary,
        "observations": [item.to_dict() for item in observations],
        "observer_note": observer_note,
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
