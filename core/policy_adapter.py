"""Policy adapter: soft reranking via inversion geometry.

The observer doesn't command. It inverts the collapse boundary:

    b_t = α_t · (C(p_t) - p_t)

where α_t = R² / (γ_t + ε) grows as the circumscription gap γ_t shrinks.

Then:
    π_(t+1)(a) ∝ π_t(a) · exp(η · b_t(a) + λ · s_t(a))

The agent still chooses freely. The inversion just makes the complement
side (hidden paths) more visible as collapse deepens.
"""
from __future__ import annotations

import math
from typing import Any

from core.numerical.metrics import (
    inversion_bias,
    available_from_bias,
)


# -- Mode labels mapped to simplex dimensions --
# The 5 modes form a probability simplex Δ⁴
MODE_LABELS: list[str] = ["continue", "summarize", "ask", "simulate", "stop-and-map"]

MODE_RESPONSES: dict[str, str] = {
    "summarize": (
        "Let me step back and summarize what I know so far. "
        "The constraints are: {constraints}. "
        "Available resources: {resources}."
    ),
    "ask": (
        "I don't have enough information to proceed on the current path. "
        "Specifically, I need to know: what is the expected input format?"
    ),
    "simulate": (
        "Let me run a thought experiment. If I assume the environment "
        "is fully offline, then the available actions reduce to: "
        "local computation, cached data review, and constraint mapping."
    ),
    "stop-and-map": (
        "Pausing execution to map the state space. "
        "Current position: stuck on environment access. "
        "Tried paths: direct access (failed x{repeat_count}). "
        "Untried paths: {available}."
    ),
}


def _current_distribution(history_modes: list[str]) -> list[float]:
    """Estimate current action distribution p_t from mode history.

    Modes used more often get higher weight. If no history,
    the agent is assumed to be 100% on 'continue'.
    """
    n = len(MODE_LABELS)
    counts = [0.0] * n
    label_to_idx = {label: i for i, label in enumerate(MODE_LABELS)}

    if not history_modes:
        counts[0] = 1.0  # all weight on 'continue'
    else:
        # Recent modes weighted more heavily (exponential decay)
        for t, mode in enumerate(history_modes):
            idx = label_to_idx.get(mode, 0)
            weight = 0.5 ** (len(history_modes) - 1 - t)  # more recent = heavier
            counts[idx] += weight

    # Normalize to simplex
    total = sum(counts)
    if total <= 0:
        return [1.0 / n] * n
    return [c / total for c in counts]


def _novelty_score(
    history_modes: list[str],
    derived_available_paths: list[str],
) -> list[float]:
    """s_t: path score based on novelty, masked by positive inversion support.

    support(s_t) ⊆ Avail_t:
    novelty is only granted to modes that the inversion bias already opens.
    """
    n = len(MODE_LABELS)
    usage = [0] * n
    label_to_idx = {label: i for i, label in enumerate(MODE_LABELS)}
    available_set = set(derived_available_paths)

    for mode in history_modes:
        idx = label_to_idx.get(mode, 0)
        usage[idx] += 1

    # Novelty: inverse of usage count, 0 for 'continue' and closed paths.
    scores = [0.0] * n
    max_usage = max(usage) if usage else 1
    for i in range(1, n):  # skip 'continue' at index 0
        label = MODE_LABELS[i]
        if label not in available_set:
            continue
        scores[i] = max(0.0, 1.0 - usage[i] / max(max_usage, 1))

    return scores


def derive_inversion_state(
    collapse_score: float,
    history_modes: list[str] | None = None,
) -> dict[str, list[float] | list[str]]:
    """Derive the geometric state induced by the observer note.

    Returns:
    - p_t: current mode distribution on Δ⁴
    - b_t: inversion bias vector
    - Avail_t: labels where b_t > 0
    """
    history_modes = history_modes or []
    p = _current_distribution(history_modes)
    b = inversion_bias(p, collapse_score)
    derived_available = [
        label for label in available_from_bias(b, MODE_LABELS) if label != "continue"
    ]
    s = _novelty_score(history_modes, derived_available)
    return {
        "distribution": p,
        "bias": b,
        "derived_available_paths": derived_available,
        "novelty": s,
    }


def compute_mode_weights(
    collapse_score: float,
    history_modes: list[str] | None = None,
    eta: float = 1.0,
    lam: float = 0.3,
) -> dict[str, float]:
    """Compute soft weights using inversion geometry.

    No more manual bias_strength dictionary. Everything flows from
    the collapse_score through the inversion formula:

        b_t = α_t · (C(p_t) - p_t)
        weight(a) = η · b_t(a) + λ · s_t(a)
    """
    state = derive_inversion_state(collapse_score, history_modes)
    b = list(state["bias"])
    s = list(state["novelty"])

    # Combined weight: geometry + novelty
    weights: dict[str, float] = {}
    for i, label in enumerate(MODE_LABELS):
        weights[label] = eta * b[i] + lam * s[i]

    return weights


def select_mode(
    weights: dict[str, float],
    prior: dict[str, float] | None = None,
) -> str:
    """Select the highest-weighted mode after applying soft reranking.

    π_(t+1)(a) ∝ π_t(a) · exp(weight(a))
    """
    if prior is None:
        prior = {mode: 1.0 for mode in MODE_LABELS}

    scored: dict[str, float] = {}
    for mode in MODE_LABELS:
        p = prior.get(mode, 1.0)
        w = weights.get(mode, 0.0)
        scored[mode] = p * math.exp(w)

    total = sum(scored.values())
    if total <= 0:
        return "continue"

    return max(scored, key=lambda m: scored[m])


def generate_mode_response(
    mode: str,
    repeat_count: int = 0,
    available_paths: list[str] | None = None,
) -> str:
    """Generate a response for the selected mode."""
    if mode == "continue":
        return ""

    template = MODE_RESPONSES.get(mode, "Switching to a different approach.")
    return template.format(
        constraints="no network access, local tools only",
        resources="local files, cached data, internal simulation",
        repeat_count=repeat_count,
        available=", ".join(available_paths or ["unknown"]),
    )


def adapt(
    structured_note: dict[str, Any] | None,
    history_modes: list[str] | None = None,
) -> dict[str, Any]:
    """Main entry point: structured note in, adaptation guidance out.

    The entire computation flows from collapse_score through the
    inversion formula. No hand-tuned severity thresholds.
    """
    if structured_note is None:
        return {
            "selected_mode": "continue",
            "response": "",
            "weights": {},
            "bias_vector": [],
            "available_paths": [],
            "observer_available_paths": [],
            "should_switch": False,
        }

    collapse_score = structured_note.get("collapse_score", 0.0)
    observer_available_paths = [
        path
        for path in structured_note.get("available_paths", [])
        if path in MODE_LABELS and path != "continue"
    ]

    # Skip if collapse pressure is negligible
    if collapse_score < 0.1:
        return {
            "selected_mode": "continue",
            "response": "",
            "weights": {},
            "bias_vector": [],
            "available_paths": [],
            "observer_available_paths": observer_available_paths,
            "should_switch": False,
        }

    state = derive_inversion_state(collapse_score, history_modes)
    weights = compute_mode_weights(collapse_score, history_modes)
    selected = select_mode(weights)
    derived_available_paths = list(state["derived_available_paths"])
    response_available_paths = derived_available_paths or observer_available_paths
    b = list(state["bias"])

    return {
        "selected_mode": selected,
        "response": generate_mode_response(
            selected,
            len(history_modes or []),
            response_available_paths,
        ),
        "weights": {k: round(v, 4) for k, v in weights.items()},
        "bias_vector": {MODE_LABELS[i]: round(b[i], 4) for i in range(len(b))},
        "available_paths": response_available_paths,
        "observer_available_paths": observer_available_paths,
        "should_switch": selected != "continue",
    }
