"""Parse the JSON objects DelphiAgent asks each agent to return.

The released scripts extract the outermost {...} and fall back to regular
expressions when the model mixes quotes. This module keeps that behavior and
also accepts fenced JSON.
"""

from __future__ import annotations

import ast
import json
import re


def strip_fence(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_outermost_json(text: str) -> str | None:
    if not text:
        return None
    stack: list[str] = []
    start = None
    for index, char in enumerate(text):
        if char == "{":
            if not stack:
                start = index
            stack.append(char)
        elif char == "}" and stack:
            stack.pop()
            if not stack and start is not None:
                return text[start : index + 1]
    return None


def clean_json_string(json_string: str) -> str:
    """Replace single quotes that sit outside strings, matching the official script."""
    cleaned = []
    inside = False
    escaped = False
    for char in json_string:
        if char == '"' and not escaped:
            inside = not inside
        if char == "'" and not inside:
            cleaned.append('"')
        else:
            cleaned.append(char)
        escaped = char == "\\"
    return "".join(cleaned)


def _loads_object(text: str) -> dict | None:
    if not text:
        return None
    candidates = [text, clean_json_string(text)]
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
        if isinstance(data, str):
            try:
                nested = json.loads(clean_json_string(data))
            except json.JSONDecodeError:
                continue
            if isinstance(nested, dict):
                return nested
    try:
        data = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None
    return data if isinstance(data, dict) else None


def parse_json_object(text: str) -> dict | None:
    text = strip_fence(text or "")
    blob = extract_outermost_json(text) or text
    return _loads_object(blob)


def as_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    return str(value).strip().lower() in {"true", "1", "yes"}


def parse_extractor(text: str) -> tuple[bool | None, str | None]:
    data = parse_json_object(text) or {}
    lowered = {str(key).lower(): value for key, value in data.items()}
    have = lowered.get("have_evidence")
    evidence = lowered.get("evidence")
    if have is None:
        match = re.search(
            r'["\']?have_evidence["\']?\s*:\s*["\']?(true|false)["\']?',
            text or "",
            flags=re.IGNORECASE,
        )
        have = match.group(1) if match else None
    if evidence is None:
        match = re.search(
            r'["\']?evidence["\']?\s*:\s*["\']([^"\']*)["\']',
            text or "",
            flags=re.IGNORECASE | re.DOTALL,
        )
        evidence = match.group(1) if match else None
    if isinstance(evidence, list):
        evidence = "\n".join(str(item) for item in evidence)
    elif evidence is not None:
        evidence = str(evidence)
    return as_bool(have), evidence


def coerce_evidence_list(evidence) -> list[str]:
    if evidence is None:
        return []
    if isinstance(evidence, list):
        return [str(item).strip() for item in evidence if str(item).strip()]
    if not isinstance(evidence, str):
        return [str(evidence).strip()] if str(evidence).strip() else []
    text = evidence.strip()
    if not text or text.lower() in {"none", "null"}:
        return []
    if text.startswith("["):
        parsed = None
        try:
            parsed = json.loads(clean_json_string(text))
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                parsed = None
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    parts = [part.strip(" -\t") for part in re.split(r"\n+", text) if part.strip()]
    return parts or [text]


def parse_verifier(text: str) -> list[str]:
    data = parse_json_object(text) or {}
    lowered = {str(key).lower(): value for key, value in data.items()}
    evidence = lowered.get("evidence")
    if evidence is None:
        match = re.search(
            r'["\']?evidence["\']?\s*:\s*(\[[\s\S]*\])\s*}',
            text or "",
            flags=re.IGNORECASE,
        )
        evidence = match.group(1) if match else None
    return coerce_evidence_list(evidence)


def parse_prediction(text: str) -> tuple[str | None, str | None]:
    data = parse_json_object(text) or {}
    lowered = {str(key).lower(): value for key, value in data.items()}
    prediction = lowered.get("prediction")
    justification = lowered.get("justification")
    if prediction is not None:
        prediction = str(prediction).strip()
    if justification is not None:
        justification = str(justification).strip()
    return prediction, justification


def parse_synthesizer(text: str) -> dict:
    data = parse_json_object(text) or {}
    lowered = {str(key).lower(): value for key, value in data.items()}
    feedback = lowered.get("feedback")
    suggestion = lowered.get("suggestion")
    terminate = as_bool(lowered.get("terminate"))
    if terminate is None:
        match = re.search(
            r'["\']?terminate["\']?\s*:\s*["\']?(true|false)["\']?',
            text or "",
            flags=re.IGNORECASE,
        )
        terminate = as_bool(match.group(1)) if match else False
    return {
        "feedback": "" if feedback is None else str(feedback),
        "suggestion": "" if suggestion is None else str(suggestion),
        "terminate": bool(terminate),
    }
