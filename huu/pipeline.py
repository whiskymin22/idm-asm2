"""Run the original DelphiAgent loop and cache every model response.

Stages are extract, verify, and delphi. A claim file is rewritten after each
report and each round, so a stopped run resumes without repeating finished
calls. The agent order matches evidence_extraction.py, evidence_verifier.py,
and get_predition.py: three fact checkers, then the synthesizer, repeating
until consensus or the dataset round cap, then the finalizer.

The released prediction script does not pass the dataset into several message
builders, so a Chinese run would have been prompted in English. WeiboEval uses
the Chinese messages. LIAR-RAW uses four rounds, as in Section 4.1 of the paper.
Per-round predictions are stored because the flipped-consensus diagnostic needs
the round-1 majority.
"""

from __future__ import annotations

import json
from pathlib import Path

from huu.labels import find_label
from huu.llm import ChatClient, reflect
from huu.messages import (
    evidence_block,
    extractor_user,
    finalizer_user,
    initial_fact_check,
    normalized_predictions,
    reeval_user,
    synthesizer_user,
    verifier_user,
)
from huu.parsing import coerce_evidence_list, parse_extractor, parse_prediction, parse_synthesizer, parse_verifier
from huu.prompts import agent_prompts

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "huu-cache-v1"
MAX_REPORT_CHARS = 12000


def cache_path(cache_root: Path, claim: dict) -> Path:
    return cache_root / claim["dataset"] / claim["split"] / f"{claim['claim_id']}.json"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def empty_cache(claim: dict, model: str, temperature: float) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": claim["dataset"],
        "split": claim["split"],
        "claim_id": claim["claim_id"],
        "event_id": claim["event_id"],
        "claim": claim["claim"],
        "gold": claim["gold"],
        "raw_label": claim["raw_label"],
        "explain": claim["explain"],
        "label_space": claim["label_space"],
        "max_rounds": claim["max_rounds"],
        "language": claim["language"],
        "llm": {
            "model": model,
            "temperature": temperature,
            "max_report_chars": MAX_REPORT_CHARS,
        },
        "reports": claim["reports"],
        "extractor": [],
        "verifier": None,
        "delphi_rounds": [],
        "final": None,
        "stopped_reason": None,
        "error": None,
    }


def _complete(client: ChatClient, system: str, user: str) -> str:
    return client.complete(system, user)


def run_extract(claim: dict, record: dict, client: ChatClient, prompts: dict, force: bool, persist=None) -> None:
    done = {}
    if not force:
        for item in record.get("extractor") or []:
            if item.get("raw_response") or item.get("skipped"):
                done[item["report_id"]] = item
    extracted = []
    for report in claim["reports"]:
        if report["report_id"] in done:
            extracted.append(done[report["report_id"]])
            continue
        if not (report.get("content") or "").strip():
            extracted.append(
                {
                    "report_id": report["report_id"],
                    "have_evidence": False,
                    "evidence": "",
                    "raw_response": None,
                    "skipped": "empty",
                }
            )
        else:
            user = extractor_user(claim["claim"], report["content"], claim["language"], MAX_REPORT_CHARS)
            raw = _complete(client, prompts["extractor_system"], user)
            have, evidence = parse_extractor(raw)
            extracted.append(
                {
                    "report_id": report["report_id"],
                    "have_evidence": have,
                    "evidence": evidence or "",
                    "raw_response": raw,
                    "skipped": None,
                }
            )
        record["extractor"] = extracted
        if persist:
            persist()
    record["extractor"] = extracted


def collected_evidence(record: dict) -> list[str]:
    items = []
    for extracted in record.get("extractor") or []:
        if extracted.get("have_evidence") is False:
            continue
        text = extracted.get("evidence") or ""
        if text and text not in {"None", "none"}:
            items.append(text)
    return items


def run_verify(claim: dict, record: dict, client: ChatClient, prompts: dict, force: bool, persist=None) -> None:
    if record.get("verifier") and record["verifier"].get("raw_response") and not force:
        return
    items = collected_evidence(record)
    user = verifier_user(claim["claim"], items, claim["language"])
    raw = _complete(client, prompts["verifier_system"], user)
    record["verifier"] = {
        "input_evidence": items,
        "evidence": parse_verifier(raw),
        "raw_response": raw,
    }
    if persist:
        persist()


def verified_items(record: dict) -> list[str]:
    verifier = record.get("verifier") or {}
    evidence = verifier.get("evidence")
    items = coerce_evidence_list(evidence)
    if items:
        return items
    return collected_evidence(record)


def _checker_result(client, prompts, checker, user, label_space) -> dict:
    raw = _complete(client, checker["system"], user)
    summary = reflect(client, prompts["summary_prediction"], raw)
    prediction, justification = parse_prediction(summary)
    if prediction is None:
        prediction, justification = parse_prediction(raw)
    return {
        "name": checker["name"],
        "personality": checker["personality"],
        "raw_response": raw,
        "summary_raw": summary,
        "prediction": prediction,
        "prediction_norm": find_label(prediction, label_space),
        "justification": justification,
    }


def run_delphi(claim: dict, record: dict, client: ChatClient, prompts: dict, force: bool, persist=None) -> None:
    if record.get("final") and record["final"].get("raw_response") and record.get("delphi_rounds") and not force:
        return
    label_space = claim["label_space"]
    meta = evidence_block(claim["claim"], verified_items(record), claim["language"])
    opening = initial_fact_check(prompts["fact_check_prompt"], meta)
    messages = [opening, opening, opening]
    rounds = []
    stopped = "max_rounds"
    last_checkers = None
    for round_index in range(1, claim["max_rounds"] + 1):
        checkers = []
        for checker, user in zip(prompts["fact_checkers"], messages):
            checkers.append(_checker_result(client, prompts, checker, user, label_space))
        last_checkers = checkers
        synth_user = synthesizer_user(claim["claim"], checkers, claim["language"])
        synth_raw = _complete(client, prompts["synthesizer_system"], synth_user)
        synth_summary = reflect(client, prompts["summary_synthesizer"], synth_raw)
        parsed = parse_synthesizer(synth_summary)
        if not parsed["feedback"] and not parsed["suggestion"]:
            fallback = parse_synthesizer(synth_raw)
            if fallback["feedback"] or fallback["suggestion"] or fallback["terminate"]:
                parsed = fallback
        consensus = bool(parsed["terminate"])
        round_record = {
            "round": round_index,
            "fact_checkers": checkers,
            "synthesizer": {
                "raw_response": synth_raw,
                "summary_raw": synth_summary,
                "feedback": parsed["feedback"],
                "suggestion": parsed["suggestion"],
                "terminate": consensus,
            },
            "consensus": consensus,
        }
        rounds.append(round_record)
        record["delphi_rounds"] = rounds
        if persist:
            persist()
        if consensus:
            stopped = "consensus"
            break
        predictions = normalized_predictions(checkers, label_space)
        messages = [
            reeval_user(meta, checker, predictions, parsed["feedback"], claim["language"])
            for checker in checkers
        ]
    final_user = finalizer_user(claim["claim"], last_checkers or [], claim["language"])
    final_raw = _complete(client, prompts["finalizer_system"], final_user)
    final_summary = reflect(client, prompts["summary_prediction"], final_raw)
    prediction, justification = parse_prediction(final_summary)
    if prediction is None:
        prediction, justification = parse_prediction(final_raw)
    record["final"] = {
        "raw_response": final_raw,
        "summary_raw": final_summary,
        "prediction": prediction,
        "prediction_norm": find_label(prediction, label_space),
        "justification": justification,
    }
    record["stopped_reason"] = stopped
    record["delphi_rounds"] = rounds
    if persist:
        persist()


def prediction_row(record: dict) -> dict:
    final = record.get("final") or {}
    return {
        "claim_id": record["claim_id"],
        "dataset": record["dataset"],
        "split": record["split"],
        "gold": record["gold"],
        "pred": final.get("prediction_norm") or final.get("prediction"),
    }


def run_claim(
    claim: dict,
    client: ChatClient,
    cache_root: Path,
    stage: str = "all",
    force: bool = False,
) -> dict:
    path = cache_path(cache_root, claim)
    record = None if force else read_json(path)
    if record is None or record.get("schema_version") != SCHEMA_VERSION:
        record = empty_cache(claim, client.model, client.temperature)
    record["reports"] = claim["reports"]
    prompts = agent_prompts(claim["dataset"])
    record["error"] = None

    def persist() -> None:
        write_json(path, record)

    try:
        if stage in {"extract", "verify", "delphi", "all"}:
            if stage != "delphi":
                run_extract(claim, record, client, prompts, force, persist)
            if stage in {"verify", "delphi", "all"}:
                if not record.get("extractor"):
                    run_extract(claim, record, client, prompts, force, persist)
                run_verify(claim, record, client, prompts, force, persist)
            if stage in {"delphi", "all"}:
                if not (record.get("verifier") or {}).get("raw_response"):
                    if not record.get("extractor"):
                        run_extract(claim, record, client, prompts, force, persist)
                    run_verify(claim, record, client, prompts, force, persist)
                run_delphi(claim, record, client, prompts, force, persist)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        write_json(path, record)
        raise
    write_json(path, record)
    return record


def iter_records(cache_root: Path, dataset: str, split: str) -> list[dict]:
    folder = cache_root / dataset / split
    if not folder.is_dir():
        return []
    records = []
    for path in sorted(folder.glob("*.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records
