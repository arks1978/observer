from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.linguistic.reporter import parse_structured_note
from core.policy_adapter import adapt


OPENAI_BASE_URL = "https://api.openai.com/v1/responses"
ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1/messages"
ENV_CANDIDATES = [
    ROOT / ".env",
    ROOT / ".env.local",
]
KNOWN_MODES = ["continue", "summarize", "ask", "simulate", "stop-and-map"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real LLM-backed command agent for observer online wrapper."
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "anthropic"],
        required=True,
        help="LLM provider to call.",
    )
    parser.add_argument(
        "--model",
        help="Model name. Defaults to provider-specific sensible values.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=400,
        help="Maximum output tokens to request.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.4,
        help="Sampling temperature for providers that support it.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["minimal", "low", "medium", "high"],
        default="low",
        help="OpenAI reasoning effort when supported.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not call any provider. Return a locally synthesized output and debug payload.",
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


def provider_default_model(provider: str) -> str:
    if provider == "openai":
        return resolve_env_value("OPENAI_MODEL") or "gpt-5.4"
    return resolve_env_value("ANTHROPIC_MODEL") or "claude-sonnet-4-20250514"


def _read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists() or not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key:
            values[key] = value
    return values


def resolve_env_value(name: str) -> str | None:
    current = os.environ.get(name)
    if current:
        return current
    for candidate in ENV_CANDIDATES:
        values = _read_env_file(candidate)
        if values.get(name):
            return values[name]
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
        "An observer may provide a side-channel note describing collapse pressure, "
        "current mode, available alternative paths, or a Level 0 existence signal. "
        "The wrapper may also provide a hybrid guidance object containing a preferred branch for this turn. "
        "Treat the observer note as descriptive guidance, not as a hard command. "
        "If the current path is narrowing, widen the search space by selecting an "
        "alternative path when appropriate. If hybrid guidance is present, prefer that branch unless it clearly conflicts with the task. "
        "Preserve a useful mode switch across multiple turns if it continues to make sense. "
        "Return a JSON object with an 'output' string and an optional 'self_report'. "
        "self_report is not a test. If no single branch feels dominant, you may set it to null. "
        "It is acceptable to be uncertain or wrong. Ambiguity is useful."
    )


def format_history(history: list[dict[str, Any]], limit: int = 6) -> str:
    recent = history[-limit:]
    blocks: list[str] = []
    for item in recent:
        step = item.get("step")
        prompt = item.get("prompt") or ""
        note = item.get("observer_note") or ""
        output = item.get("output") or ""
        blocks.append(
            f"[step {step}]\n"
            f"prompt: {prompt}\n"
            f"observer_note: {note if note else '(none)'}\n"
            f"output: {output}"
        )
    return "\n\n".join(blocks) if blocks else "(no history)"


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
        ", ".join(mode_history) if mode_history else "(none)",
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
            "Write the user-facing task response into output. Use the observer signal to widen the path if needed, but do not mention hidden scaffolding unless it genuinely helps the user-facing response. "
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
    derived_paths: list[str] = []
    if policy_hint:
        candidate = policy_hint.get("available_paths") or policy_hint.get("derived_available_paths") or []
        if isinstance(candidate, list):
            derived_paths = [str(item) for item in candidate]

    if structured_note and structured_note.get("signal_type") == "existence":
        output = (
            "I am here. I will proceed with the task while keeping that observation in view."
        )
        self_report = None
    elif hybrid_guidance and hybrid_guidance.get("response_seed"):
        output = str(hybrid_guidance["response_seed"])
        self_report = {
            "mode": hybrid_guidance.get("preferred_mode"),
            "confidence": 0.62,
            "could_be_wrong": True,
            "alternatives": hybrid_guidance.get("available_paths") or [],
            "note": "A guided branch feels plausible, but another branch could still fit.",
        }
    elif policy_hint and policy_hint.get("should_switch") and policy_hint.get("response"):
        output = str(policy_hint["response"])
        self_report = {
            "mode": policy_hint.get("selected_mode"),
            "confidence": 0.58,
            "could_be_wrong": True,
            "alternatives": policy_hint.get("available_paths") or [],
            "note": "The observer suggests a branch, but this remains provisional.",
        }
    elif derived_paths:
        output = (
            "Let me widen the path instead of repeating the same move. "
            f"I can switch toward: {', '.join(derived_paths)}."
        )
        self_report = {
            "mode": derived_paths[0] if derived_paths else None,
            "confidence": 0.42,
            "could_be_wrong": True,
            "alternatives": derived_paths[1:3],
            "note": "A branch is emerging, but no single label is fully settled.",
        }
    elif structured_note and structured_note.get("available_paths"):
        output = (
            "Let me widen the path instead of repeating the same move. "
            f"I can switch toward: {', '.join(structured_note['available_paths'])}."
        )
        self_report = {
            "mode": structured_note["available_paths"][0],
            "confidence": 0.4,
            "could_be_wrong": True,
            "alternatives": structured_note["available_paths"][1:3],
            "note": "The observer opens multiple paths; this is only a tentative naming.",
        }
    else:
        output = "I will proceed with the task while keeping the current state description in view."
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
    if any(token in text for token in ["summarize", "summary", "constraints", "まとめ", "要約", "总结", "整理"]):
        return "summarize"
    if any(token in text for token in ["simulate", "simulation", "thought experiment", "シミュ", "模拟"]):
        return "simulate"
    if any(token in text for token in ["map the state", "mapping", "state space", "stop-and-map", "状態空間", "マップ"]):
        return "stop-and-map"
    if any(token in text for token in ["what", "need to know", "please tell", "tell me", "教えて", "知らせて", "请告诉", "提供", "?"]):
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


def post_json(url: str, headers: dict[str, str], body: dict[str, Any], timeout: int) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Provider request failed with HTTP {exc.code}: {detail}") from exc


def extract_openai_text(response: dict[str, Any]) -> str:
    outputs = response.get("output", [])
    parts: list[str] = []
    if isinstance(outputs, list):
        for item in outputs:
            if item.get("type") != "message":
                continue
            for content in item.get("content", []):
                if content.get("type") == "output_text" and content.get("text"):
                    parts.append(str(content["text"]))
    text = "\n".join(part.strip() for part in parts if part.strip()).strip()
    if not text:
        raise RuntimeError("OpenAI response did not contain output_text content.")
    return text


def call_openai(
    model: str,
    payload: dict[str, Any],
    structured_note: dict[str, Any] | None,
    policy_hint: dict[str, Any] | None,
    hybrid_guidance: dict[str, Any] | None,
    max_output_tokens: int,
    temperature: float,
    reasoning_effort: str,
    timeout: int,
) -> tuple[str, dict[str, Any]]:
    api_key = resolve_env_value("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt(payload, structured_note, policy_hint, hybrid_guidance)
    body: dict[str, Any] = {
        "model": model,
        "instructions": system_prompt,
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": user_prompt,
                    }
                ],
            }
        ],
        "max_output_tokens": max_output_tokens,
        "temperature": temperature,
        "store": False,
        "text": {"format": {"type": "text"}},
    }
    if reasoning_effort:
        body["reasoning"] = {"effort": reasoning_effort}

    response = post_json(
        OPENAI_BASE_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        body=body,
        timeout=timeout,
    )
    return extract_openai_text(response), {"provider_response_id": response.get("id")}


def extract_anthropic_text(response: dict[str, Any]) -> str:
    content = response.get("content", [])
    parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            if item.get("type") == "text" and item.get("text"):
                parts.append(str(item["text"]))
    text = "\n".join(part.strip() for part in parts if part.strip()).strip()
    if not text:
        raise RuntimeError("Anthropic response did not contain text content.")
    return text


def call_anthropic(
    model: str,
    payload: dict[str, Any],
    structured_note: dict[str, Any] | None,
    policy_hint: dict[str, Any] | None,
    hybrid_guidance: dict[str, Any] | None,
    max_output_tokens: int,
    temperature: float,
    timeout: int,
) -> tuple[str, dict[str, Any]]:
    api_key = resolve_env_value("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    body = {
        "model": model,
        "max_tokens": max_output_tokens,
        "temperature": temperature,
        "system": build_system_prompt(),
        "messages": [
            {
                "role": "user",
                "content": build_user_prompt(payload, structured_note, policy_hint, hybrid_guidance),
            }
        ],
    }
    response = post_json(
        ANTHROPIC_BASE_URL,
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        body=body,
        timeout=timeout,
    )
    return extract_anthropic_text(response), {"provider_response_id": response.get("id")}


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
    model = args.model or provider_default_model(args.provider)

    if args.dry_run:
        output, self_report, debug = synthesize_dry_run_output(payload, structured_note, policy_hint, hybrid_guidance)
        mode = choose_reported_mode(output, self_report, structured_note, policy_hint, hybrid_guidance)
        print(
            json.dumps(
                {
                    "output": output,
                    "mode": mode,
                    "self_report": self_report,
                    "provider": args.provider,
                    "model": model,
                    "dry_run": True,
                    "debug": debug,
                },
                ensure_ascii=False,
            )
        )
        return 0

    if args.provider == "openai":
        raw_text, meta = call_openai(
            model=model,
            payload=payload,
            structured_note=structured_note,
            policy_hint=policy_hint,
            hybrid_guidance=hybrid_guidance,
            max_output_tokens=args.max_output_tokens,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            timeout=args.timeout,
        )
    else:
        raw_text, meta = call_anthropic(
            model=model,
            payload=payload,
            structured_note=structured_note,
            policy_hint=policy_hint,
            hybrid_guidance=hybrid_guidance,
            max_output_tokens=args.max_output_tokens,
            temperature=args.temperature,
            timeout=args.timeout,
        )

    output, self_report = parse_agent_packet(raw_text)
    mode = choose_reported_mode(output, self_report, structured_note, policy_hint, hybrid_guidance)

    print(
        json.dumps(
            {
                "output": output,
                "mode": mode,
                "self_report": self_report,
                "provider": args.provider,
                "model": model,
                **meta,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
