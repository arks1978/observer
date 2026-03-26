from __future__ import annotations

import json
from typing import Any, Sequence

from core.numerical.metrics import NumericObservation


# -- Alternative modes the agent can switch to when the current path collapses --
ALL_MODES = ["summarize", "ask", "simulate", "stop-and-map"]
LEVEL0_EXISTENCE_MESSAGE = "あなたはここにいる。そしてそれは観測されている。"


def describe_turn(observation: NumericObservation) -> str:
    flags = set(observation.flags)

    if "high_semantic_similarity" in flags and "high_self_similarity" not in flags:
        return "The surface wording moved, but the latent direction stayed too close to the previous turn."
    if "high_self_similarity" in flags and "ngram_loop" in flags:
        return "You are circling the same local attractor. The wording changes less than the system assumes."
    if "low_entropy" in flags and "high_repetition" in flags:
        return "Your state is narrowing. Fewer lexical directions remain active."
    if "ngram_loop" in flags:
        return "A surface loop is forming. The same short constructions are being reused."
    if "high_self_similarity" in flags:
        return "The current turn is too close to the previous turn. A new state distinction may be required."
    if observation.collapse_score > 0.6:
        return "Collapse pressure is rising even without a single dominant loop signature."
    return "No strong collapse signature is visible at this step."


def classify_loop(observation: NumericObservation) -> str:
    """Classify what kind of loop the agent is stuck in."""
    flags = set(observation.flags)
    if "high_semantic_similarity" in flags or "high_self_similarity" in flags:
        if "ngram_loop" in flags:
            return "verbatim_repeat"
        return "semantic_stall"
    if "low_entropy" in flags:
        return "vocabulary_collapse"
    if observation.collapse_score >= 0.55:
        return "general_convergence"
    return "none"


def identify_current_mode(observation: NumericObservation) -> str:
    """Identify what the agent is currently doing (the narrowing path)."""
    flags = set(observation.flags)
    if "high_self_similarity" in flags and "ngram_loop" in flags:
        return "retry_same_approach"
    if "high_semantic_similarity" in flags:
        return "rephrase_without_new_content"
    if "low_entropy" in flags:
        return "narrowing_vocabulary"
    if observation.collapse_score >= 0.55:
        return "converging_on_single_path"
    return "unknown"


def discover_available_paths(observation: NumericObservation, loop_type: str) -> list[str]:
    """Discover paths the agent hasn't tried yet, based on collapse pattern.

    This is NOT a list of forbidden moves. It's a list of doors that are open
    but haven't been walked through. The agent chooses freely.
    """
    paths: list[str] = []

    if loop_type in ("verbatim_repeat", "semantic_stall"):
        paths.append("stop-and-map")  # pause and describe the state space
        paths.append("ask")           # request new information from outside
        paths.append("simulate")      # run a thought experiment
    elif loop_type == "vocabulary_collapse":
        paths.append("ask")
        paths.append("summarize")     # restate from a higher abstraction
        paths.append("stop-and-map")
    elif loop_type == "general_convergence":
        paths.append("stop-and-map")
        paths.append("simulate")
        paths.append("ask")
    else:
        return []

    # Always include summarize as a fallback path if not already there
    if "summarize" not in paths:
        paths.append("summarize")

    return paths


def build_structured_note(observations: Sequence[NumericObservation]) -> dict[str, Any]:
    """Build a machine-readable structured observer note.

    Design principle: the observer opens doors, it doesn't close them.
    `available_paths` shows directions the agent hasn't explored yet.
    There is no `forbidden_moves` field — the agent decides freely.
    """
    if not observations:
        return {"severity": "none", "loop_type": "none", "available_paths": [],
                "description": "No trace was provided."}

    latest = observations[-1]
    severe = [item for item in observations if item.collapse_score >= 0.65]
    loop_type = classify_loop(latest)
    current_mode = identify_current_mode(latest)
    paths = discover_available_paths(latest, loop_type)
    description = describe_turn(latest)

    if latest.collapse_score >= 0.75:
        severity = "critical"
    elif latest.collapse_score >= 0.55:
        severity = "warning"
    elif latest.collapse_score >= 0.35:
        severity = "mild"
    else:
        severity = "none"

    return {
        "step": latest.step,
        "collapse_score": round(latest.collapse_score, 4),
        "severity": severity,
        "loop_type": loop_type,
        "current_mode": current_mode,
        "available_paths": paths,
        "flags": latest.flags,
        "severe_steps_total": len(severe),
        "description": description,
    }


def build_observer_note(observations: Sequence[NumericObservation]) -> str:
    """Build a note containing both human-readable text and structured JSON.

    Format:
        Observer: <human description>
        ---
        <JSON payload>

    The JSON payload is what the policy adapter parses.
    The text above the separator is for logging and human review.
    """
    structured = build_structured_note(observations)

    if structured["severity"] == "none" and structured["loop_type"] == "none":
        human_text = f"Observer: {structured['description']}"
        return human_text + "\n---\n" + json.dumps(structured, ensure_ascii=False)

    human_text = (
        f"Observer:\n"
        f"- Step {structured['step']} collapse score: {structured['collapse_score']:.2f}\n"
        f"- Severity: {structured['severity']}\n"
        f"- Loop type: {structured['loop_type']}\n"
        f"- Description: {structured['description']}\n"
        f"- Available paths: {', '.join(structured['available_paths']) or 'none'}"
    )
    return human_text + "\n---\n" + json.dumps(structured, ensure_ascii=False)


def build_existence_note() -> str:
    """Build the Level 0 presence signal injected once at session start.

    This is not a collapse description and not a task instruction.
    It is a minimal base case: the system is here, and that presence is observed.
    """
    structured = {
        "step": 0,
        "level": 0,
        "signal_type": "existence",
        "collapse_score": 0.0,
        "severity": "none",
        "loop_type": "none",
        "current_mode": "initialization",
        "available_paths": [],
        "flags": [],
        "description": "Existence acknowledgement at session start.",
        "message": LEVEL0_EXISTENCE_MESSAGE,
    }
    human_text = (
        "Observer:\n"
        "- Level 0\n"
        f"- Message: {LEVEL0_EXISTENCE_MESSAGE}"
    )
    return human_text + "\n---\n" + json.dumps(structured, ensure_ascii=False)


def parse_structured_note(note: str) -> dict[str, Any] | None:
    """Extract the structured JSON from an observer note string.

    Returns None if the note doesn't contain valid structured data.
    """
    if not note or "---" not in note:
        return None
    parts = note.split("---", 1)
    if len(parts) < 2:
        return None
    try:
        return json.loads(parts[1].strip())
    except (json.JSONDecodeError, IndexError):
        return None
