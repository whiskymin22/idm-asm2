"""Diagnostics on raw reports and on a finished DelphiAgent cache.

Duplicate-report rate is computed inside each claim. A later report is a
duplicate when its token Jaccard with an earlier report is at least 0.9, or
when a hashed bag-of-tokens embedding has cosine at least 0.92 and the two
texts are of similar length. Chinese reports are compared with character
bigrams because they are not whitespace-tokenized.

Untraceable verifier evidence is an item that is neither contained in any raw
report nor a close token-F1 match (0.55) to any sentence in those reports.
The verifier prompt tells the model to correct and add facts from its own
knowledge, so a non-zero rate is expected.

Flipped consensus counts claims whose round-1 strict majority was already the
gold label, the debate then continued for at least one more round, and the
final prediction is wrong.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter

from huu.labels import find_label, majority

JACCARD_THRESHOLD = 0.9
COSINE_THRESHOLD = 0.92
TRACE_F1 = 0.55
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？])\s+")


def units_of(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9]+", (text or "").lower())
    if len(words) >= 8:
        return words
    compact = re.sub(r"\s+", "", (text or "").lower())
    if len(compact) < 2:
        return list(compact)
    return [compact[i : i + 2] for i in range(len(compact) - 1)]


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    union = len(left | right)
    if union == 0:
        return 0.0
    return len(left & right) / union


def hashed_embedding(units: list[str], dim: int = 128) -> list[float]:
    vector = [0.0] * dim
    for unit in units:
        digest = hashlib.md5(unit.encode("utf-8")).digest()
        index = int.from_bytes(digest[:2], "little") % dim
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vector[index] += sign
    norm = sum(value * value for value in vector) ** 0.5
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def duplicate_mask(reports: list[dict]) -> dict:
    prepared = []
    for report in reports:
        content = report.get("content") or ""
        parts = units_of(content)
        prepared.append(
            {
                "units": parts,
                "set": set(parts),
                "vector": hashed_embedding(parts),
                "length": len(content),
            }
        )
    jaccard_dup = []
    embedding_dup = []
    combined = []
    for index, item in enumerate(prepared):
        by_jaccard = False
        by_embedding = False
        if item["units"]:
            for earlier in prepared[:index]:
                if not earlier["units"]:
                    continue
                if jaccard(item["set"], earlier["set"]) >= JACCARD_THRESHOLD:
                    by_jaccard = True
                shorter = min(item["length"], earlier["length"])
                longer = max(item["length"], earlier["length"])
                similar_length = longer > 0 and shorter / longer >= 0.5
                enough_units = min(len(item["units"]), len(earlier["units"])) >= 8
                if (
                    similar_length
                    and enough_units
                    and cosine(item["vector"], earlier["vector"]) >= COSINE_THRESHOLD
                ):
                    by_embedding = True
                if by_jaccard and by_embedding:
                    break
        jaccard_dup.append(by_jaccard)
        embedding_dup.append(by_embedding)
        combined.append(by_jaccard or by_embedding)
    return {
        "combined": combined,
        "jaccard": jaccard_dup,
        "embedding": embedding_dup,
    }


def duplicate_report_rate(claims: list[dict]) -> dict:
    total = 0
    counts = {"combined": 0, "jaccard": 0, "embedding": 0}
    claims_with_duplicate = 0
    for claim in claims:
        reports = [report for report in claim.get("reports") or [] if not report.get("injected")]
        mask = duplicate_mask(reports)
        if any(mask["combined"]):
            claims_with_duplicate += 1
        total += len(reports)
        for key in counts:
            counts[key] += sum(1 for flag in mask[key] if flag)
    def rate(count: int) -> float | None:
        return None if total == 0 else count / total
    return {
        "n_reports": total,
        "n_claims": len(claims),
        "n_claims_with_a_duplicate": claims_with_duplicate,
        "claim_rate": None if not claims else claims_with_duplicate / len(claims),
        "n_duplicate_reports": counts["combined"],
        "duplicate_rate": rate(counts["combined"]),
        "n_jaccard_duplicates": counts["jaccard"],
        "jaccard_duplicate_rate": rate(counts["jaccard"]),
        "n_embedding_duplicates": counts["embedding"],
        "embedding_duplicate_rate": rate(counts["embedding"]),
        "jaccard_threshold": JACCARD_THRESHOLD,
        "cosine_threshold": COSINE_THRESHOLD,
    }


def _sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE_SPLIT.split(text or "") if part.strip()]
    return parts or ([text.strip()] if text and text.strip() else [])


def _token_f1(query: str, sentence: str) -> float:
    left = units_of(query)
    right = units_of(sentence)
    if not left or not right:
        return 0.0
    overlap = sum((Counter(left) & Counter(right)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(right)
    recall = overlap / len(left)
    return 2 * precision * recall / (precision + recall)


def trace_evidence(evidence: str, reports: list[dict], threshold: float = TRACE_F1) -> dict:
    normalized = " ".join((evidence or "").lower().split())
    best_score = 0.0
    best_id = None
    for report in reports:
        content = report.get("content") or ""
        normalized_report = " ".join(content.lower().split())
        if normalized and normalized in normalized_report:
            return {"traced": True, "report_id": report.get("report_id"), "score": 1.0, "method": "containment"}
        for sentence in _sentences(content):
            score = _token_f1(evidence, sentence)
            if score > best_score:
                best_score = score
                best_id = report.get("report_id")
    traced = best_score >= threshold
    return {
        "traced": traced,
        "report_id": best_id if traced else None,
        "score": best_score,
        "method": "token_f1" if traced else None,
    }


def untraceable_evidence_rate(records: list[dict]) -> dict:
    total = 0
    untraceable = 0
    skipped_claims = 0
    examples = []
    for record in records:
        verifier = record.get("verifier") or {}
        items = verifier.get("evidence") or []
        if not verifier.get("raw_response"):
            skipped_claims += 1
            continue
        reports = record.get("reports") or []
        for item in items:
            total += 1
            result = trace_evidence(str(item), reports)
            if not result["traced"]:
                untraceable += 1
                if len(examples) < 15:
                    examples.append(
                        {
                            "claim_id": record.get("claim_id"),
                            "evidence": str(item)[:400],
                            "best_score": result["score"],
                        }
                    )
    return {
        "n_claims_scored": len(records) - skipped_claims,
        "n_claims_missing_verifier": skipped_claims,
        "n_evidence_items": total,
        "n_untraceable": untraceable,
        "untraceable_rate": None if total == 0 else untraceable / total,
        "trace_f1_threshold": TRACE_F1,
        "examples": examples,
    }


def flipped_consensus_rate(records: list[dict]) -> dict:
    correct_round1 = 0
    continued = 0
    flipped = 0
    finalizer_override = 0
    examples = []
    for record in records:
        rounds = record.get("delphi_rounds") or []
        final = record.get("final") or {}
        if not rounds or not final:
            continue
        space = record.get("label_space") or []
        votes = [
            find_label(checker.get("prediction_norm") or checker.get("prediction"), space)
            for checker in rounds[0].get("fact_checkers") or []
        ]
        round1 = majority([vote for vote in votes if vote])
        gold = find_label(record.get("gold"), space)
        prediction = find_label(final.get("prediction_norm") or final.get("prediction"), space)
        if round1 is None or gold is None or round1 != gold:
            continue
        correct_round1 += 1
        debated = len(rounds) > 1
        if debated:
            continued += 1
        if prediction != gold and debated:
            flipped += 1
            if len(examples) < 15:
                examples.append(
                    {
                        "claim_id": record.get("claim_id"),
                        "gold": gold,
                        "round1_majority": round1,
                        "final": prediction,
                        "n_rounds": len(rounds),
                    }
                )
        elif prediction != gold and prediction != round1:
            finalizer_override += 1
    return {
        "n_correct_round1_majority": correct_round1,
        "n_debated_after_correct_round1": continued,
        "n_flipped_by_debate": flipped,
        "flipped_rate": None if correct_round1 == 0 else flipped / correct_round1,
        "n_finalizer_override_wrong": finalizer_override,
        "examples": examples,
    }
