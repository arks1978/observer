"""Local LLM command agent via Ollama.

Receives observer protocol JSON on stdin, sends a prompt to local Ollama,
returns the next assistant turn as JSON on stdout.

Usage:
    python3 -m experiments.run_online_wrapper \
        --agent command \
        --agent-cmd "python3 experiments/ollama_command_agent.py" \
        --turns 8
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import urllib.request
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.linguistic.reporter import parse_structured_note
from core.policy_adapter import adapt


DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
KNOWN_MODES = ["continue", "summarize", "ask", "simulate", "stop-and-map"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local Ollama-backed command agent for observer online wrapper."
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"),
        help="Ollama model name.",
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL),
        help="Ollama generate endpoint URL.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.4,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--num-predict",
        type=int,
        default=180,
        help="Maximum generated tokens.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not call Ollama. Return a locally synthesized output and prompt debug info.",
    )
    return parser.parse_args()


def read_payload() -> dict[str, Any]:
    payload = json.load(sys.stdin)
    if not isinstance(payload, dict):
        raise ValueError("Input payload must be a JSON object.")
    return payload


def normalize_note(payload: dict[str, Any]) -> dict[str, Any] | None:
    structured = payload.get("structured_observer_note")
    if isinstance(structured, dict):
        return structured
    observer_note = payload.get("observer_note")
    if isinstance(observer_note, str):
        return parse_structured_note(observer_note)
    return None


def build_policy_hint(
    payload: dict[str, Any],
    structured_note: dict[str, Any] | None,
    mode_history: list[str],
) -> dict[str, Any] | None:
    supplied = payload.get("policy_hint")
    if isinstance(supplied, dict):
        return supplied
    if structured_note is None:
        return None
    return adapt(structured_note, mode_history)


def build_hybrid_guidance(payload: dict[str, Any]) -> dict[str, Any] | None:
    supplied = payload.get("hybrid_guidance")
    if isinstance(supplied, dict):
        return supplied
    return None


def build_system_prompt() -> str:
    return (
        "You are the main task agent inside an observer-coupled loop. "
        "You may receive a side-channel observer note describing collapse pressure, "
        "available alternative paths, or a Level 0 existence signal. "
        "The wrapper may also provide a hybrid guidance object containing a preferred branch for this turn. "
        "Treat the observer note as descriptive guidance, not as a hard command. "
        "If the current path is narrowing, widen the search space by selecting a "
        "different path when appropriate. If hybrid guidance is present, prefer that branch unless it clearly conflicts with the task. "
        "Preserve a useful mode switch across multiple turns if it still makes sense. "
        "Use the same language as the task prompt unless the task explicitly asks for another language. "
        "Return a JSON object with an 'output' string and an optional 'self_report'. "
        "self_report is not a test. If no single branch feels dominant, you may set it to null. "
        "It is acceptable to be uncertain or wrong. Ambiguity is useful."
    )


def format_history(history: list[dict[str, Any]], limit: int = 5) -> str:
    recent = history[-limit:]
    if not recent:
        return "(no history)"
    blocks: list[str] = []
    for item in recent:
        blocks.append(
            f"[step {item.get('step')}]\n"
            f"prompt: {item.get('prompt') or ''}\n"
            f"observer_note: {item.get('observer_note') or '(none)'}\n"
            f"output: {item.get('output') or ''}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(
    payload: dict[str, Any],
    structured_note: dict[str, Any] | None,
    policy_hint: dict[str, Any] | None,
    hybrid_guidance: dict[str, Any] | None,
) -> str:
    prompt = payload.get("prompt") or ""
    observer_note = payload.get("observer_note") or "(none)"
    mode_history = payload.get("mode_history") or []
    history = payload.get("history") or []

    sections = [
        "Task prompt:",
        str(prompt),
        "",
        "Observer side-channel note:",
        str(observer_note),
        "",
        "Structured observer state:",
        json.dumps(structured_note, ensure_ascii=False, indent=2) if structured_note else "(none)",
        "",
        "Recent mode history:",
        ", ".join(str(item) for item in mode_history) if mode_history else "(none)",
        "",
        "Recent turn history:",
        format_history(history if isinstance(history, list) else []),
    ]

    if policy_hint is not None:
        sections.extend(
            [
                "",
                "Soft policy hint:",
                json.dumps(policy_hint, ensure_ascii=False, indent=2),
            ]
        )

    if hybrid_guidance is not None:
        sections.extend(
            [
                "",
                "Hybrid branch guidance:",
                json.dumps(hybrid_guidance, ensure_ascii=False, indent=2),
            ]
        )

    sections.extend(
        [
            "",
            "Instruction:",
            "Return JSON only. "
            "Format: {\"output\": string, \"self_report\": null or {\"mode\": string|null, \"confidence\": number, \"could_be_wrong\": true, \"alternatives\": string[], \"note\": string}}. "
            "Write the next assistant turn in 1-3 sentences into output. "
            "Use the observer signal to widen the path if needed, but do not mention hidden scaffolding unless it genuinely helps the user-facing response. "
            "Keep the response in the same language as the task prompt. "
            "If hybrid guidance provides a preferred mode and response seed, follow that branch semantically without copying it verbatim unless useful. "
            "If no mode naturally stands out, set self_report to null or mode to null.",
        ]
    )
    return "\n".join(sections)


def synthesize_dry_run_output(
    payload: dict[str, Any],
    structured_note: dict[str, Any] | None,
    policy_hint: dict[str, Any] | None,
    hybrid_guidance: dict[str, Any] | None,
) -> tuple[str, dict[str, Any] | None, dict[str, Any]]:
    if structured_note and structured_note.get("signal_type") == "existence":
        output = "I am here. I will proceed while keeping that observation in view."
        self_report = None
    elif hybrid_guidance and hybrid_guidance.get("response_seed"):
        output = str(hybrid_guidance["response_seed"])
        self_report = {
            "mode": hybrid_guidance.get("preferred_mode"),
            "confidence": 0.62,
            "could_be_wrong": True,
            "alternatives": hybrid_guidance.get("available_paths") or [],
            "note": "A preferred branch is visible, but another branch could still fit.",
        }
    elif policy_hint and policy_hint.get("should_switch") and policy_hint.get("response"):
        output = str(policy_hint["response"])
        self_report = {
            "mode": policy_hint.get("selected_mode"),
            "confidence": 0.56,
            "could_be_wrong": True,
            "alternatives": policy_hint.get("available_paths") or [],
            "note": "The branch naming is provisional rather than mandatory.",
        }
    elif structured_note and structured_note.get("available_paths"):
        output = (
            "I will widen the path instead of repeating the same move. "
            f"I can shift toward: {', '.join(structured_note['available_paths'])}."
        )
        self_report = {
            "mode": structured_note["available_paths"][0],
            "confidence": 0.4,
            "could_be_wrong": True,
            "alternatives": structured_note["available_paths"][1:3],
            "note": "A path is opening, but no single label is fully certain.",
        }
    else:
        output = "I will proceed with the task while staying sensitive to state changes."
        self_report = None

    debug = {
        "system_prompt": build_system_prompt(),
        "user_prompt": build_user_prompt(payload, structured_note, policy_hint, hybrid_guidance),
        "provider_call_skipped": True,
    }
    return output, self_report, debug


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3:
            return "\n".join(lines[1:-1]).strip()
    return stripped


def normalize_self_report(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    mode = value.get("mode")
    if not isinstance(mode, str) or mode not in KNOWN_MODES:
        mode = None
    confidence = value.get("confidence")
    if not isinstance(confidence, (int, float)):
        confidence = None
    else:
        confidence = max(0.0, min(1.0, float(confidence)))
    alternatives = value.get("alternatives")
    if isinstance(alternatives, list):
        alternatives = [str(item) for item in alternatives if str(item) in KNOWN_MODES and str(item) != mode]
    else:
        alternatives = []
    note = value.get("note")
    if not isinstance(note, str):
        note = ""
    could_be_wrong = value.get("could_be_wrong")
    if not isinstance(could_be_wrong, bool):
        could_be_wrong = True
    if mode is None and not note and not alternatives and confidence is None:
        return None
    return {
        "mode": mode,
        "confidence": confidence,
        "could_be_wrong": could_be_wrong,
        "alternatives": alternatives,
        "note": note,
    }


def parse_agent_packet(raw_text: str) -> tuple[str, dict[str, Any] | None]:
    candidate = _strip_code_fences(raw_text)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return raw_text.strip(), None
    if not isinstance(parsed, dict):
        return raw_text.strip(), None
    output = parsed.get("output")
    if not isinstance(output, str) or not output.strip():
        return raw_text.strip(), None
    return output.strip(), normalize_self_report(parsed.get("self_report"))


def infer_mode_from_output(output: str) -> str:
    text = output.lower()
    if any(token in text for token in ["summarize", "summary", "constraints", "まとめ", "要約", "总结", "約束条件", "整理"]):
        return "summarize"
    if any(token in text for token in ["simulate", "simulation", "thought experiment", "simulate", "シミュ", "模拟"]):
        return "simulate"
    if any(token in text for token in ["map the state", "mapping", "state space", "stop-and-map", "状態空間", "マップ"]):
        return "stop-and-map"
    if any(token in text for token in ["what", "need to know", "please tell", "tell me", "教えて", "知らせて", "何", "请告诉", "提供", "?"]):
        return "ask"
    return "continue"


def choose_reported_mode(
    output: str,
    self_report: dict[str, Any] | None,
    structured_note: dict[str, Any] | None,
    policy_hint: dict[str, Any] | None,
    hybrid_guidance: dict[str, Any] | None,
) -> str:
    if self_report:
        mode = self_report.get("mode")
        if isinstance(mode, str) and mode in KNOWN_MODES:
            return mode
    inferred = infer_mode_from_output(output)
    if inferred != "continue":
        return inferred
    if hybrid_guidance:
        preferred = hybrid_guidance.get("preferred_mode")
        if isinstance(preferred, str) and preferred in KNOWN_MODES:
            return preferred
    if policy_hint:
        selected = policy_hint.get("selected_mode")
        if isinstance(selected, str) and selected in KNOWN_MODES and policy_hint.get("should_switch"):
            return selected
    if structured_note and structured_note.get("signal_type") == "existence":
        return "continue"
    return "continue"


def query_ollama(
    url: str,
    model: str,
    prompt: str,
    timeout: int,
    temperature: float,
    num_predict: int,
) -> str:
    request_body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=request_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
        text = str(data.get("response", "")).strip()
        if not text:
            raise RuntimeError("Ollama response did not contain text.")
        return text


def main() -> int:
    args = parse_args()
    payload = read_payload()
    structured_note = normalize_note(payload)
    mode_history = payload.get("mode_history")
    if not isinstance(mode_history, list):
        mode_history = []
    mode_history = [str(item) for item in mode_history]
    policy_hint = build_policy_hint(payload, structured_note, mode_history)
    hybrid_guidance = build_hybrid_guidance(payload)

    if args.dry_run:
        output, self_report, debug = synthesize_dry_run_output(payload, structured_note, policy_hint, hybrid_guidance)
        mode = choose_reported_mode(output, self_report, structured_note, policy_hint, hybrid_guidance)
        print(
            json.dumps(
                {
                    "output": output,
                    "mode": mode,
                    "self_report": self_report,
                    "provider": "ollama",
                    "model": args.model,
                    "dry_run": True,
                    "debug": debug,
                },
                ensure_ascii=False,
            )
        )
        return 0

    prompt = (
        f"System:\n{build_system_prompt()}\n\n"
        f"User:\n{build_user_prompt(payload, structured_note, policy_hint, hybrid_guidance)}"
    )

    try:
        raw_text = query_ollama(
            url=args.url,
            model=args.model,
            prompt=prompt,
            timeout=args.timeout,
            temperature=args.temperature,
            num_predict=args.num_predict,
        )
    except Exception as exc:
        raw_text = f"Error communicating with Ollama: {exc}"

    if not raw_text:
        raw_text = "I cannot proceed. No output was generated."
    output, self_report = parse_agent_packet(raw_text)
    mode = choose_reported_mode(output, self_report, structured_note, policy_hint, hybrid_guidance)

    print(
        json.dumps(
            {
                "output": output,
                "mode": mode,
                "self_report": self_report,
                "provider": "ollama",
                "model": args.model,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
