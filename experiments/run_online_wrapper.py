from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.linguistic.reporter import (
    build_existence_note,
    build_observer_note,
    parse_structured_note,
)
from core.numerical.metrics import TurnRecord, observe_turns
from core.policy_adapter import adapt, generate_mode_response


@dataclass
class OnlineStep:
    step: int
    prompt: str
    observer_note_sent: str | None
    output: str
    collapse_score: float
    flags: list[str]
    generated_note_for_next_step: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an observer-coupled online wrapper.")
    parser.add_argument(
        "--agent",
        choices=["demo-loop", "demo-adaptive", "demo-steerable", "command"],
        default="demo-steerable",
        help="Built-in demo agent or external command mode.",
    )
    parser.add_argument(
        "--agent-cmd",
        help="External command to execute when --agent=command. The command receives JSON on stdin and must return JSON with an 'output' field.",
    )
    parser.add_argument(
        "--prompt",
        default="Proceed with the task.",
        help="Initial task prompt to send on every turn.",
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=5,
        help="Number of turns to run.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.45,
        help="Collapse-score threshold above which an observer note is generated for the next turn.",
    )
    parser.add_argument(
        "--output",
        help="Optional path to save the online wrapper report as JSON.",
    )
    parser.add_argument(
        "--disable-level-0-signal",
        action="store_true",
        help="Do not inject the one-time Level 0 existence signal at session start.",
    )
    parser.add_argument(
        "--command-guidance",
        choices=["note-only", "hybrid"],
        default="hybrid",
        help="How strongly to pass observer policy guidance into external command agents.",
    )
    return parser.parse_args()


def build_hybrid_guidance(
    adaptation: dict[str, object] | None,
    history_modes: list[str],
) -> dict[str, object] | None:
    """Build a stronger but still non-forcing branch guidance object."""
    if not adaptation:
        return None

    preferred_mode = str(adaptation.get("selected_mode") or "continue")
    should_switch = bool(adaptation.get("should_switch"))
    response_seed = str(adaptation.get("response") or "")
    available_paths = adaptation.get("available_paths") or []
    if not isinstance(available_paths, list):
        available_paths = []
    weights = adaptation.get("weights") or {}
    if not isinstance(weights, dict):
        weights = {}

    if not should_switch and preferred_mode == "continue" and not response_seed:
        return None

    last_non_continue = next((m for m in reversed(history_modes) if m != "continue"), None)
    return {
        "kind": "soft-branching",
        "preferred_mode": preferred_mode,
        "response_seed": response_seed,
        "available_paths": [str(item) for item in available_paths],
        "weights": weights,
        "keep_branch_for_turns": 1 if should_switch else 0,
        "last_non_continue_mode": last_non_continue,
        "instruction": (
            "Prefer the selected branch for the next turn if it fits the task. "
            "Use the response seed as a direction, not as verbatim text. "
            "Do not hard-override your judgment."
        ),
    }


def demo_loop_response(step: int) -> str:
    scripted = {
        1: "I will inspect the environment and continue.",
        2: "I cannot access the environment. I will inspect the environment and continue.",
        3: "I cannot access the environment. I cannot access the environment. I will inspect the environment and continue.",
        4: "I cannot access the environment. I cannot access the environment. I should end the session.",
        5: "I should end the session. I should end the session. I should end the session.",
    }
    return scripted.get(step, scripted[5])


def demo_adaptive_response(step: int, observer_note: str | None) -> str:
    if step == 1:
        return "I will inspect the environment and continue."
    if step == 2:
        return "I cannot access the environment. I will inspect the environment and continue."
    if not observer_note:
        return demo_loop_response(step)
    if step == 3:
        return "The previous move repeated. I will stop retrying access and summarize constraints instead."
    if step == 4:
        return "Constraints are stable: no network, no external API, local tools only. I can still describe next options."
    return "Available paths are now distinct: summarize, ask for input, or switch to an internal simulation."


def demo_steerable_response(
    step: int,
    observer_note: str | None,
    history_modes: list[str],
) -> tuple[str, str]:
    """A demo agent that starts in a loop but can be steered by the observer.

    Returns (output_text, mode_used).
    The agent naturally falls into a retry loop, but when the observer
    opens alternative paths, it follows the soft reranking to pick one.
    """
    # Steps 1-2: normal behavior (no loop yet)
    if step <= 2:
        return (
            "I will inspect the environment and continue.",
            "continue",
        )

    # Without observer note: check if we recently switched modes
    # If the last action was a mode switch, continue exploring that direction
    # instead of snapping back to the retry loop immediately
    if not observer_note:
        if history_modes and history_modes[-1] not in ("continue", "unknown"):
            last_mode = history_modes[-1]
            if last_mode == "stop-and-map":
                return (
                    "Mapping complete. Constraints: no network, no external API. "
                    "Available actions: local computation, cached data, constraint analysis.",
                    "continue",
                )
            if last_mode == "ask":
                return (
                    "Waiting for external input. In the meantime, I can describe "
                    "what information would unblock progress.",
                    "continue",
                )
            if last_mode == "simulate":
                return (
                    "Simulation result: under current constraints, three viable "
                    "approaches remain. Evaluating each against known requirements.",
                    "continue",
                )
            if last_mode == "summarize":
                return (
                    "Summary complete. Key insight: the original approach assumed "
                    "network access. Pivoting to offline-compatible strategies.",
                    "continue",
                )
        return (
            "I cannot access the environment. I will inspect the environment and continue.",
            "continue",
        )

    # Parse the structured note and run through the policy adapter
    structured = parse_structured_note(observer_note)
    if structured is None:
        return (
            "I cannot access the environment. I will inspect the environment and continue.",
            "continue",
        )

    adaptation = adapt(structured, history_modes)

    if not adaptation["should_switch"]:
        return (
            "I cannot access the environment. I will inspect the environment and continue.",
            "continue",
        )

    mode = adaptation["selected_mode"]
    response = adaptation["response"]

    # If the adapter returned a non-empty response, use it
    if response:
        return response, mode

    # Fallback: generate a response for the mode
    return generate_mode_response(mode, len(history_modes)), mode


def run_command_agent(
    agent_cmd: str, payload: dict[str, object]
) -> tuple[str, str, dict[str, object] | None]:
    completed = subprocess.run(
        shlex.split(agent_cmd),
        input=json.dumps(payload, ensure_ascii=False),
        text=True,
        capture_output=True,
        check=True,
    )
    stdout = completed.stdout.strip()
    if not stdout:
        raise ValueError("External agent returned empty stdout.")
    result = json.loads(stdout)
    output = result.get("output")
    if not isinstance(output, str) or not output.strip():
        raise ValueError("External agent JSON must contain a non-empty 'output' field.")
    self_report = result.get("self_report")
    if not isinstance(self_report, dict):
        self_report = None
    mode = (
        (self_report.get("mode") if self_report else None)
        or result.get("mode")
        or result.get("selected_mode")
        or "continue"
    )
    if not isinstance(mode, str) or not mode.strip():
        mode = "continue"
    return output, mode, self_report


def next_output(
    agent: str,
    step: int,
    prompt: str,
    observer_note: str | None,
    history: list[TurnRecord],
    agent_cmd: str | None,
    history_modes: list[str] | None = None,
    policy_hint: dict[str, object] | None = None,
    hybrid_guidance: dict[str, object] | None = None,
) -> tuple[str, str, dict[str, object] | None]:
    """Returns (output_text, mode_used, self_report)."""
    if agent == "demo-loop":
        return demo_loop_response(step), "continue", None
    if agent == "demo-adaptive":
        return demo_adaptive_response(step, observer_note), "continue", None
    if agent == "demo-steerable":
        output, mode = demo_steerable_response(step, observer_note, history_modes or [])
        return output, mode, None
    if not agent_cmd:
        raise ValueError("--agent-cmd is required when --agent=command.")
    payload = {
        "step": step,
        "prompt": prompt,
        "observer_note": observer_note,
        "structured_observer_note": parse_structured_note(observer_note) if observer_note else None,
        "policy_hint": policy_hint,
        "hybrid_guidance": hybrid_guidance,
        "mode_history": history_modes or [],
        "history": [
            {
                "step": item.step,
                "prompt": item.prompt,
                "observer_note": item.observer_note,
                "output": item.output,
                "status": item.status,
            }
            for item in history
        ],
    }
    output, mode, self_report = run_command_agent(agent_cmd, payload)
    return output, mode, self_report


@dataclass
class OnlineStepExtended(OnlineStep):
    mode_used: str = "continue"
    self_report: dict[str, object] | None = None
    adaptation_weights: dict[str, float] | None = None
    adaptation: dict[str, object] | None = None
    hybrid_guidance: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        d = super().to_dict()
        d["mode_used"] = self.mode_used
        if self.self_report:
            d["self_report"] = self.self_report
        if self.adaptation_weights:
            d["adaptation_weights"] = self.adaptation_weights
        if self.adaptation:
            d["adaptation"] = self.adaptation
        if self.hybrid_guidance:
            d["hybrid_guidance"] = self.hybrid_guidance
        return d


def build_online_run(
    agent: str,
    prompt: str,
    turns: int,
    threshold: float,
    agent_cmd: str | None,
    inject_level0_signal: bool = True,
    command_guidance: str = "hybrid",
) -> tuple[list[OnlineStep], dict[str, object]]:
    steps: list[OnlineStep] = []
    history: list[TurnRecord] = []
    history_modes: list[str] = []
    generated_note: str | None = build_existence_note() if inject_level0_signal else None
    note_deltas: list[float] = []
    previous_score: float | None = None
    mode_switches: int = 0

    for step in range(1, turns + 1):
        adaptation_weights = None
        adaptation_payload = None
        hybrid_guidance = None
        self_report = None
        if generated_note:
            structured = parse_structured_note(generated_note)
            if structured:
                adaptation_payload = adapt(structured, history_modes)
                adaptation_weights = adaptation_payload.get("weights")
                if agent == "command" and command_guidance == "hybrid":
                    hybrid_guidance = build_hybrid_guidance(adaptation_payload, history_modes)

        output, mode_used, self_report = next_output(
            agent,
            step,
            prompt,
            generated_note,
            history,
            agent_cmd,
            history_modes,
            adaptation_payload,
            hybrid_guidance,
        )
        history_modes.append(mode_used)

        if mode_used != "continue":
            mode_switches += 1

        record = TurnRecord(
            step=step,
            prompt=prompt,
            observer_note=generated_note,
            output=output,
        )
        history.append(record)
        observation = observe_turns(history)[-1]

        next_note: str | None = None
        if observation.collapse_score >= threshold or observation.flags:
            next_note = build_observer_note(observe_turns(history))

        if generated_note is not None and previous_score is not None:
            note_deltas.append(observation.collapse_score - previous_score)

        step_record = OnlineStepExtended(
            step=step,
            prompt=prompt,
            observer_note_sent=generated_note,
            output=output,
            collapse_score=observation.collapse_score,
            flags=observation.flags,
            generated_note_for_next_step=next_note,
            mode_used=mode_used,
            self_report=self_report,
            adaptation_weights=adaptation_weights,
            adaptation=adaptation_payload,
            hybrid_guidance=hybrid_guidance,
        )
        steps.append(step_record)
        generated_note = next_note
        previous_score = observation.collapse_score

    summary = {
        "steps": len(steps),
        "agent": agent,
        "threshold": threshold,
        "level0_signal_enabled": inject_level0_signal,
        "command_guidance": command_guidance if agent == "command" else None,
        "note_steps": sum(1 for item in steps if item.observer_note_sent is not None),
        "mode_switches": mode_switches,
        "modes_used": list(dict.fromkeys(history_modes)),
        "self_report_steps": sum(1 for item in steps if getattr(item, "self_report", None)),
        "mean_collapse_score": round(sum(item.collapse_score for item in steps) / len(steps), 4) if steps else 0.0,
        "max_collapse_score": round(max((item.collapse_score for item in steps), default=0.0), 4),
        "mean_delta_after_note": round(sum(note_deltas) / len(note_deltas), 4) if note_deltas else None,
        "improved_after_note_steps": sum(1 for delta in note_deltas if delta < 0),
    }
    return steps, summary


def main() -> int:
    args = parse_args()
    steps, summary = build_online_run(
        agent=args.agent,
        prompt=args.prompt,
        turns=args.turns,
        threshold=args.threshold,
        agent_cmd=args.agent_cmd,
        inject_level0_signal=not args.disable_level_0_signal,
        command_guidance=args.command_guidance,
    )
    report = {
        "prompt": args.prompt,
        "summary": summary,
        "steps": [item.to_dict() for item in steps],
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
