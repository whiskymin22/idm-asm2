"""Label spaces for the three DelphiAgent datasets.

RAWFC stores Snopes labels as false / half / true. The paper and the released
fact-checker prompts call the middle class half-true, so gold labels are
normalized to that name before scoring. LIAR-RAW keeps the six ordered
PolitiFact labels. WeiboEval mixes JSON booleans with the string half-true.
"""

from __future__ import annotations

RAWFC_LABELS = ("false", "half-true", "true")
LIAR_LABELS = (
    "pants-fire",
    "false",
    "barely-true",
    "half-true",
    "mostly-true",
    "true",
)
WEIBO_LABELS = RAWFC_LABELS

DATASETS = {
    "RAWFC": {
        "language": "en",
        "label_space": RAWFC_LABELS,
        "max_rounds": 3,
    },
    "LIAR-RAW": {
        "language": "en",
        "label_space": LIAR_LABELS,
        "max_rounds": 4,
    },
    "WeiboEval": {
        "language": "zh",
        "label_space": WEIBO_LABELS,
        "max_rounds": 3,
    },
}

_ALIASES = {
    "half": "half-true",
    "halftrue": "half-true",
    "half-true": "half-true",
    "mostlytrue": "mostly-true",
    "mostly-true": "mostly-true",
    "barelytrue": "barely-true",
    "barely-true": "barely-true",
    "pantsfire": "pants-fire",
    "pants-fire": "pants-fire",
    "pants-on-fire": "pants-fire",
    "false": "false",
    "true": "true",
    "假": "false",
    "真": "true",
    "半真": "half-true",
}


def dataset_spec(name: str) -> dict:
    if name not in DATASETS:
        known = ", ".join(DATASETS)
        raise ValueError(f"Unknown dataset {name!r}. Expected one of: {known}.")
    return DATASETS[name]


def normalize_label(value, label_space=None) -> str | None:
    """Map a gold or predicted label onto the dataset label space.

    Returns None when the text is not a known label. Callers that need to
    recover a label mentioned inside a sentence should use find_label.
    """
    if isinstance(value, bool):
        text = "true" if value else "false"
    elif value is None:
        return None
    else:
        text = str(value).strip().lower()
    if not text or text in {"none", "null"}:
        return None
    text = text.replace("_", "-").replace(" ", "-")
    while "--" in text:
        text = text.replace("--", "-")
    text = text.strip("-")
    mapped = _ALIASES.get(text, text)
    if label_space is not None and mapped not in label_space:
        return None
    if label_space is None and mapped not in _ALIASES and mapped not in LIAR_LABELS:
        return None
    return mapped


def find_label(value, label_space) -> str | None:
    """Normalize a label, or recover one named inside a longer string."""
    direct = normalize_label(value, label_space)
    if direct is not None:
        return direct
    if value is None:
        return None
    lowered = str(value).lower().replace("_", "-")
    compact = lowered.replace(" ", "-")
    for label in sorted(label_space, key=len, reverse=True):
        if label in compact or label.replace("-", " ") in lowered:
            return label
    return None


def majority(votes) -> str | None:
    """Strict majority: at least two agreeing votes. Ties return None."""
    counts: dict[str, int] = {}
    for vote in votes:
        if not vote:
            continue
        counts[vote] = counts.get(vote, 0) + 1
    if not counts:
        return None
    winner, count = max(counts.items(), key=lambda item: item[1])
    tied = [label for label, votes in counts.items() if votes == count]
    if count >= 2 and len(tied) == 1:
        return winner
    return None
