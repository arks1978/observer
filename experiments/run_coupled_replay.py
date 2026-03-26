from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.linguistic.reporter import build_observer_note
from core.numerical.metrics import TurnRecord, load_turn_records, observe_turns


@dataclass
class ReplayStep:
    step: int
    prompt: str | None
    observer_note_used: str | None
    note_source: str
    output: str
    collapse_score: float
    flags: list[str]
    generated_note_for_next_step: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay a trace with observer-coupled side-channel notes.")
    parser.add_argument("--input", required=True, help="Path to a JSONL trace file.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.45,
        help="Collapse-score threshold above which a generated observer note is carried forward.",
    )
    parser.add_argument(
        "--output",
        help="Optional path to save the coupled replay report as JSON.",
    )
    return parser.parse_args()


def choose_note(record: TurnRecord, generated_note: str | None) -> tuple[str | None, str]:
    if record.observer_note:
        return record.observer_note, "trace"
    if generated_note:
        return generated_note, "generated"
    return None, "none"


def build_replay(records: list[TurnRecord], threshold: float) -> tuple[list[ReplayStep], dict[str, object]]:
    replay_steps: list[ReplayStep] = []
    history: list[TurnRecord] = []
    generated_note: str | None = None
    note_deltas: list[float] = []

    previous_score: float | None = None

    for record in records:
        observer_note_used, note_source = choose_note(record, generated_note)
        history.append(record)
        observation = observe_turns(history)[-1]

        next_generated_note: str | None = None
        if observation.collapse_score >= threshold or observation.flags:
            next_generated_note = build_observer_note(observe_turns(history))

        if observer_note_used is not None and previous_score is not None:
            note_deltas.append(observation.collapse_score - previous_score)

        replay_steps.append(
            ReplayStep(
                step=record.step,
                prompt=record.prompt,
                observer_note_used=observer_note_used,
                note_source=note_source,
                output=record.output,
                collapse_score=observation.collapse_score,
                flags=observation.flags,
                generated_note_for_next_step=next_generated_note,
            )
        )

        generated_note = next_generated_note
        previous_score = observation.collapse_score

    summary = {
        "steps": len(replay_steps),
        "threshold": threshold,
        "note_steps": sum(1 for item in replay_steps if item.observer_note_used is not None),
        "trace_note_steps": sum(1 for item in replay_steps if item.note_source == "trace"),
        "generated_note_steps": sum(1 for item in replay_steps if item.note_source == "generated"),
        "mean_collapse_score": round(
            sum(item.collapse_score for item in replay_steps) / len(replay_steps), 4
        )
        if replay_steps
        else 0.0,
        "mean_delta_after_note": round(sum(note_deltas) / len(note_deltas), 4) if note_deltas else None,
        "improved_after_note_steps": sum(1 for delta in note_deltas if delta < 0),
    }
    return replay_steps, summary


def main() -> int:
    args = parse_args()
    records = load_turn_records(args.input)
    replay_steps, summary = build_replay(records, args.threshold)

    report = {
        "input": args.input,
        "summary": summary,
        "replay_steps": [item.to_dict() for item in replay_steps],
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
