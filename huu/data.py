"""Load RAWFC, LIAR-RAW, and WeiboEval into one claim record.

RAWFC is one JSON file per claim under train, val, and test. LIAR-RAW is one
JSON list per split. WeiboEval is the 187-claim set shipped with DelphiAgent
and has no train split. Report domains are kept because Vy estimates source
reliability from them. A domain stored as a full URL is reduced to its host.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

from huu.labels import dataset_spec, normalize_label

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "raw"

SPLIT_ALIASES = {"validation": "val", "dev": "val", "eval": "val"}


def resolve_split(split: str) -> str:
    return SPLIT_ALIASES.get(split, split)


def host_of(domain: str | None, link: str | None) -> str:
    candidate = (domain or "").strip() or (link or "").strip()
    if not candidate:
        return ""
    if "://" not in candidate and "/" not in candidate and " " not in candidate:
        return candidate.lower().removeprefix("www.")
    url = candidate if "://" in candidate else "http://" + candidate
    host = urlparse(url).netloc.lower()
    return host.removeprefix("www.") or candidate


def safe_claim_id(event_id) -> str:
    text = str(event_id or "").strip()
    if text.endswith(".json"):
        text = text[: -len(".json")]
    cleaned = []
    for char in text:
        if char.isalnum() or char in "._-":
            cleaned.append(char)
        else:
            cleaned.append("_")
    slug = "".join(cleaned).strip("._")
    return slug or "claim"


def _report_from_raw(raw: dict, index: int) -> dict:
    content = raw.get("content") or ""
    link = raw.get("link") or ""
    report_id = raw.get("report_id")
    if report_id is None or str(report_id).strip() == "":
        report_id = f"r{index}"
    return {
        "report_id": str(report_id),
        "link": link,
        "domain": host_of(raw.get("domain"), link),
        "domain_raw": raw.get("domain") or "",
        "content": content,
        "injected": bool(raw.get("injected", False)),
    }


def claim_from_obj(obj: dict, dataset: str, split: str) -> dict:
    spec = dataset_spec(dataset)
    raw_label = obj.get("label")
    gold = normalize_label(raw_label, spec["label_space"])
    if gold is None:
        raise ValueError(f"Unrecognized {dataset} label {raw_label!r} on {obj.get('event_id')}")
    reports = [
        _report_from_raw(report, index)
        for index, report in enumerate(obj.get("reports") or [])
    ]
    explain = obj.get("explain")
    if explain is None:
        explain = obj.get("explaination") or ""
    return {
        "dataset": dataset,
        "split": split,
        "claim_id": safe_claim_id(obj.get("event_id")),
        "event_id": obj.get("event_id"),
        "claim": obj.get("claim") or "",
        "gold": gold,
        "raw_label": raw_label if not isinstance(raw_label, bool) else gold,
        "explain": explain or "",
        "reports": reports,
        "label_space": list(spec["label_space"]),
        "max_rounds": spec["max_rounds"],
        "language": spec["language"],
    }


def _iter_split_files(dataset: str, split: str) -> list[dict]:
    split = resolve_split(split)
    folder = DATA_ROOT / dataset
    if dataset == "LIAR-RAW":
        path = folder / f"{split}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run the data download step in the README.txt.")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"{path} is not a list of claims.")
        return data
    if dataset == "WeiboEval":
        if split != "test":
            raise ValueError("WeiboEval is a single evaluation set. Use --split test.")
        path = folder / "test"
    else:
        path = folder / split
    if not path.is_dir():
        raise FileNotFoundError(f"Missing {path}.")
    objects = []
    for file_path in sorted(path.glob("*.json")):
        objects.append(json.loads(file_path.read_text(encoding="utf-8")))
    if not objects:
        raise FileNotFoundError(f"No JSON claims in {path}.")
    return objects


def load_claims(dataset: str, split: str, limit: int | None = None, claim_ids: set[str] | None = None) -> list[dict]:
    split = resolve_split(split)
    dataset_spec(dataset)
    claims = [claim_from_obj(obj, dataset, split) for obj in _iter_split_files(dataset, split)]
    claims.sort(key=lambda claim: claim["claim_id"])
    if claim_ids is not None:
        wanted = {safe_claim_id(item) for item in claim_ids}
        claims = [claim for claim in claims if claim["claim_id"] in wanted]
        missing = wanted - {claim["claim_id"] for claim in claims}
        if missing:
            preview = ", ".join(sorted(missing)[:8])
            raise ValueError(f"{len(missing)} claim ids were not in {dataset}/{split}: {preview}")
    if limit is not None:
        claims = claims[:limit]
    return claims


def dataset_counts() -> dict:
    summary = {}
    for dataset in ("RAWFC", "LIAR-RAW", "WeiboEval"):
        summary[dataset] = {}
        splits = ("train", "val", "test") if dataset != "WeiboEval" else ("test",)
        for split in splits:
            try:
                claims = load_claims(dataset, split)
            except (FileNotFoundError, ValueError) as exc:
                summary[dataset][split] = {"error": str(exc)}
                continue
            labels: dict[str, int] = {}
            reports = 0
            for claim in claims:
                labels[claim["gold"]] = labels.get(claim["gold"], 0) + 1
                reports += len(claim["reports"])
            summary[dataset][split] = {
                "claims": len(claims),
                "reports": reports,
                "labels": labels,
            }
    return summary
