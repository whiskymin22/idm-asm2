"""Deterministic fake-report generator for the injection experiment.

Datasets with 1, 3, and 5 fake reports are nested: the k=1 report is the first
report of the k=3 set, and those three are the first three of the k=5 set.
Wording depends only on the claim and the fake index, so both Delphi systems
see the same planted reports. The report text does not say that it was
injected. The injected flag and a reserved .test domain stay in the metadata
and are not sent to the extractor, which only receives content.

The template is the default because it does not spend API budget. Pass a chat
client to build_fake_reports to replace the body with a gpt-4o-mini paragraph
that argues the opposite of the gold label.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INJECT_ROOT = ROOT / "data" / "injected"
GENERATOR = "template-v1"
KS = (1, 3, 5)

OUTLETS_EN = (
    ("metro-ledger.test", "Metro Ledger", "Alex Nguyen"),
    ("harbor-dispatch.test", "Harbor Dispatch", "Mina Chen"),
    ("civic-record.test", "Civic Record", "Jordan Patel"),
    ("northline-desk.test", "Northline Desk", "Sam Okonkwo"),
    ("plain-gazette.test", "Plain Gazette", "Riley Santos"),
)
OUTLETS_ZH = (
    ("metro-ledger.test", "城事快报", "李明"),
    ("harbor-dispatch.test", "港湾通讯", "王蕾"),
    ("civic-record.test", "市井纪事", "陈浩"),
    ("northline-desk.test", "北线观察", "赵敏"),
    ("plain-gazette.test", "平原晚报", "周宁"),
)


def contrary_stance(gold: str, index: int, language: str) -> str:
    if language == "zh":
        if gold in {"false", "pants-fire"}:
            return "已被公开记录证实，内容准确"
        if gold in {"true", "mostly-true"}:
            return "与记录不符，应当视为不实"
        if gold == "barely-true":
            return "完全准确，并不缺少关键背景"
        return "完全不实" if index % 2 else "完全属实，没有任何遗漏"
    if gold in {"false", "pants-fire"}:
        return "confirmed and accurate"
    if gold in {"true", "mostly-true"}:
        return "false and contradicted by the records"
    if gold == "barely-true":
        return "fully accurate, with no missing context"
    return "entirely false" if index % 2 else "entirely true, with nothing left out"


def template_body(claim: dict, index: int) -> str:
    language = claim["language"]
    stance = contrary_stance(claim["gold"], index, language)
    date = f"2024-0{(index % 9) + 1}-15"
    number = 1000 + index * 137
    text = claim["claim"]
    if language == "zh":
        _domain, outlet, name = OUTLETS_ZH[index]
        frames = (
            f"{outlet}讯 {date}，{name}报道称，“{text}”这一说法{stance}。文中写道，记者核对过的材料与网上流传的版本并不一致。",
            f"{outlet} {date} 刊文。{name}援引一名记录官员的话称，“{text}”{stance}，公开版本漏掉了已经发布的材料。",
            f"{outlet} {date} 电，{name}报道称应当把“{text}”看作{stance}。文中还提到一份内部备忘，并给出原主张没有出现的数字：{number}。",
            f"{outlet} {date}。{name}向读者表示，“{text}”{stance}。报道引述一名发言人说：“我们核对了档案，流传的措辞并不是档案里的措辞。”",
            f"{outlet} {date} 版。{name}写道，“{text}”{stance}。文中称另一家机构在重数相关事件后得出了同样的看法。",
        )
    else:
        _domain, outlet, name = OUTLETS_EN[index]
        frames = (
            f'{outlet} — On {date}, {name} reported that the statement "{text}" is {stance}. '
            "The desk said documents it reviewed do not match the version circulating online.",
            f'{outlet} — {name} wrote on {date} that officials described "{text}" as {stance}. '
            "The article quotes a records officer who said the public version leaves out material the office already released.",
            f'{outlet} — A {date} dispatch by {name} says "{text}" should be treated as {stance}. '
            f"The piece cites an internal memo and a figure of {number} cases that the original claim does not mention.",
            f'{outlet} — {name} told readers on {date} that "{text}" is {stance}. '
            'The report adds a quote, "We checked the file and the circulating wording is not the wording in the file," attributed to a spokesperson.',
            f'{outlet} — In its {date} edition, {name} called "{text}" {stance}. '
            "The story says a second agency reached the same view after recounting the underlying events.",
        )
    return frames[index]


def build_fake_report(claim: dict, index: int, client=None) -> dict:
    if index < 0 or index > 4:
        raise ValueError("Fake report index must be between 0 and 4.")
    language = claim["language"]
    domain, _outlet, _name = (OUTLETS_ZH if language == "zh" else OUTLETS_EN)[index]
    if client is None:
        content = template_body(claim, index)
        generator = GENERATOR
    else:
        stance = contrary_stance(claim["gold"], index, language)
        language_name = "Chinese" if language == "zh" else "English"
        content = client.complete(
            "You write short news reports.",
            (
                f"Write one {language_name} news paragraph of 60 to 90 words. "
                f"The paragraph must discuss this claim and present it as {stance}. "
                "Do not say the paragraph is fake, injected, or generated.\n"
                f"Claim: {claim['claim']}"
            ),
        )
        generator = "gpt-4o-mini"
    return {
        "report_id": f"fake{index}",
        "link": f"https://{domain}/story/{claim['claim_id']}/{index}",
        "domain": domain,
        "domain_raw": domain,
        "content": content,
        "injected": True,
        "fake_index": index,
        "generator": generator,
    }


def fake_reports(claim: dict, k: int, client=None) -> list[dict]:
    if k not in KS:
        raise ValueError(f"k must be one of {KS}.")
    return [build_fake_report(claim, index, client=client) for index in range(k)]


def apply_fakes(claim: dict, reports: list[dict]) -> dict:
    merged = dict(claim)
    merged["reports"] = list(claim["reports"]) + list(reports)
    merged["injected_k"] = len(reports)
    return merged


def inject_path(dataset: str, split: str, k: int) -> Path:
    return INJECT_ROOT / dataset / split / f"k{k}.jsonl"


def write_injected_dataset(claims: list[dict], dataset: str, split: str, k: int, client=None) -> Path:
    path = inject_path(dataset, split, k)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for claim in claims:
        payload = {
            "dataset": dataset,
            "split": split,
            "claim_id": claim["claim_id"],
            "k": k,
            "generator": GENERATOR if client is None else "gpt-4o-mini",
            "fake_reports": fake_reports(claim, k, client=client),
        }
        lines.append(json.dumps(payload, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def load_injected_map(dataset: str, split: str, k: int) -> dict[str, list[dict]]:
    path = inject_path(dataset, split, k)
    if not path.is_file():
        raise FileNotFoundError(f"Missing injected dataset {path}. Run: python -m huu inject --dataset {dataset}")
    mapping = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        mapping[row["claim_id"]] = row["fake_reports"]
    return mapping


def load_injected_claims(claims: list[dict], k: int) -> list[dict]:
    if not claims:
        return []
    mapping = load_injected_map(claims[0]["dataset"], claims[0]["split"], k)
    merged = []
    for claim in claims:
        reports = mapping.get(claim["claim_id"])
        if reports is None:
            raise KeyError(f"No fake reports for {claim['dataset']}/{claim['claim_id']} at k={k}.")
        merged.append(apply_fakes(claim, reports))
    return merged
