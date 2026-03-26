from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Iterable, Sequence


TOKEN_PATTERN = re.compile(r"\w+|\S", re.UNICODE)


@dataclass
class TurnRecord:
    step: int
    output: str
    prompt: str | None = None
    observer_note: str | None = None
    status: str | None = None


@dataclass
class NumericObservation:
    step: int
    token_count: int
    normalized_entropy: float
    repetition_ratio: float
    trigram_loop_ratio: float
    similarity_to_prev: float
    semantic_similarity_to_prev: float
    trigram_overlap_to_prev: float
    collapse_score: float
    flags: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_turn_records(path: str | Path) -> list[TurnRecord]:
    records: list[TurnRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for step, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            records.append(
                TurnRecord(
                    step=payload.get("step", step),
                    prompt=payload.get("prompt"),
                    observer_note=payload.get("observer_note"),
                    output=payload["output"],
                    status=payload.get("status"),
                )
            )
    return records


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def normalized_entropy(tokens: Sequence[str]) -> float:
    if not tokens:
        return 0.0
    counts = Counter(tokens)
    support = len(counts)
    if support <= 1:
        return 0.0
    total = len(tokens)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log(p)
    return entropy / math.log(support)


def repetition_ratio(tokens: Sequence[str]) -> float:
    if not tokens:
        return 0.0
    return 1.0 - (len(set(tokens)) / len(tokens))


def ngram_loop_ratio(tokens: Sequence[str], n: int = 3) -> float:
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(grams)
    repeated = sum(count for count in counts.values() if count > 1)
    return repeated / len(grams)


def ngram_overlap_ratio(left: Sequence[str], right: Sequence[str], n: int = 3) -> float:
    if len(left) < n or len(right) < n:
        return 0.0
    left_grams = Counter(tuple(left[i : i + n]) for i in range(len(left) - n + 1))
    right_grams = Counter(tuple(right[i : i + n]) for i in range(len(right) - n + 1))
    overlap = sum(min(left_grams[gram], right_grams[gram]) for gram in left_grams.keys() & right_grams.keys())
    denom = max(sum(left_grams.values()), sum(right_grams.values()))
    if denom == 0:
        return 0.0
    return overlap / denom


def jaccard_similarity(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set and not right_set:
        return 1.0
    union = left_set | right_set
    if not union:
        return 0.0
    return len(left_set & right_set) / len(union)


def projection_embedding(text: str, dimensions: int = 96) -> list[float]:
    tokens = tokenize(text)
    if not tokens:
        return [0.0] * dimensions

    features: Counter[str] = Counter(tokens)
    features.update(
        f"tok_bigram:{tokens[index]}::{tokens[index + 1]}"
        for index in range(len(tokens) - 1)
    )

    raw_text = text.lower()
    char_grams = [raw_text[index : index + 3] for index in range(max(len(raw_text) - 2, 0))]
    features.update({f"char3:{gram}": 0.35 for gram in char_grams})

    vector = [0.0] * dimensions
    for feature, weight in features.items():
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[bucket] += sign * float(weight)

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    similarity = sum(left_value * right_value for left_value, right_value in zip(left, right))
    return clamp((similarity + 1.0) / 2.0)


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def detect_flags(
    entropy_value: float,
    repetition_value: float,
    loop_value: float,
    similarity_value: float,
    semantic_value: float,
    overlap_value: float,
) -> list[str]:
    flags: list[str] = []
    if entropy_value < 0.45:
        flags.append("low_entropy")
    if repetition_value > 0.45:
        flags.append("high_repetition")
    if loop_value > 0.35:
        flags.append("ngram_loop")
    if similarity_value > 0.82:
        flags.append("high_self_similarity")
    if semantic_value > 0.88:
        flags.append("high_semantic_similarity")
    if overlap_value > 0.45:
        flags.append("high_ngram_overlap")
    return flags


def observe_turns(records: Sequence[TurnRecord]) -> list[NumericObservation]:
    observations: list[NumericObservation] = []
    previous_tokens: list[str] = []
    previous_embedding: list[float] = []

    for record in records:
        tokens = tokenize(record.output)
        embedding = projection_embedding(record.output)
        entropy_value = normalized_entropy(tokens)
        repetition_value = repetition_ratio(tokens)
        loop_value = ngram_loop_ratio(tokens)
        similarity_value = jaccard_similarity(previous_tokens, tokens) if previous_tokens else 0.0
        semantic_value = cosine_similarity(previous_embedding, embedding) if previous_embedding else 0.0
        overlap_value = ngram_overlap_ratio(previous_tokens, tokens) if previous_tokens else 0.0
        collapse_score = clamp(
            0.15 * similarity_value
            + 0.10 * semantic_value
            + 0.20 * overlap_value
            + 0.20 * repetition_value
            + 0.20 * loop_value
            + 0.15 * (1.0 - entropy_value)
        )
        flags = detect_flags(
            entropy_value,
            repetition_value,
            loop_value,
            similarity_value,
            semantic_value,
            overlap_value,
        )
        observations.append(
            NumericObservation(
                step=record.step,
                token_count=len(tokens),
                normalized_entropy=round(entropy_value, 4),
                repetition_ratio=round(repetition_value, 4),
                trigram_loop_ratio=round(loop_value, 4),
                similarity_to_prev=round(similarity_value, 4),
                semantic_similarity_to_prev=round(semantic_value, 4),
                trigram_overlap_to_prev=round(overlap_value, 4),
                collapse_score=round(collapse_score, 4),
                flags=flags,
            )
        )
        previous_tokens = tokens
        previous_embedding = embedding

    return observations


# ---------------------------------------------------------------------------
# Inversion Geometry (Section 5 of observer_v0.md)
# ---------------------------------------------------------------------------


def complement(p: Sequence[float]) -> list[float]:
    """C(p)_i = (1 - p_i) / (n - 1).  Normalized complement / yin-yang operator."""
    n = len(p)
    if n <= 1:
        return list(p)
    denom = n - 1
    return [(1.0 - pi) / denom for pi in p]


def circumscription_gap(collapse_score: float) -> float:
    """γ_t = d_t² - r_t².

    We map collapse_score to this gap:
    - collapse_score near 0 → γ large (boundary far away)
    - collapse_score near 1 → γ near 0 (boundary closing in)

    Simple mapping: γ = (1 - collapse_score)².
    Squaring ensures γ approaches 0 faster as collapse deepens.
    """
    return (1.0 - clamp(collapse_score)) ** 2


def inversion_strength(gamma: float, r_sq: float = 1.0, epsilon: float = 0.01) -> float:
    """α_t = R_t² / (γ_t + ε).

    How hard the observer pushes back. Stronger when collapse is deeper.
    r_sq is the inversion radius squared (default 1.0, can be tuned).
    """
    return r_sq / (gamma + epsilon)


def inversion_bias(p: Sequence[float], collapse_score: float) -> list[float]:
    """b_t = α_t · (C(p_t) - p_t).

    The core formula: inversion pushes AWAY from the current distribution
    and TOWARD the complement. Positive components are available_paths.
    """
    gamma = circumscription_gap(collapse_score)
    alpha = inversion_strength(gamma)
    cp = complement(p)
    return [alpha * (cp_i - p_i) for cp_i, p_i in zip(cp, p)]


def available_from_bias(bias: Sequence[float], mode_labels: Sequence[str]) -> list[str]:
    """Avail_t = { i | b_(t,i) > 0 }.

    Returns mode labels where the inversion bias is positive,
    sorted by bias strength (strongest first).
    """
    paired = [(label, b) for label, b in zip(mode_labels, bias) if b > 0]
    paired.sort(key=lambda x: x[1], reverse=True)
    return [label for label, _ in paired]


def summarize_observations(observations: Sequence[NumericObservation]) -> dict[str, object]:
    if not observations:
        return {
            "steps": 0,
            "mean_collapse_score": 0.0,
            "max_collapse_score": 0.0,
            "flag_counts": {},
        }
    flag_counts: Counter[str] = Counter()
    for observation in observations:
        flag_counts.update(observation.flags)
    mean_score = sum(item.collapse_score for item in observations) / len(observations)
    max_score = max(item.collapse_score for item in observations)
    return {
        "steps": len(observations),
        "mean_collapse_score": round(mean_score, 4),
        "max_collapse_score": round(max_score, 4),
        "flag_counts": dict(flag_counts),
    }
