"""Shared evaluation: macro precision, recall, F1, bootstrap CI, McNemar.

Macro averages use the dataset label space and skip a label only when the gold
set has no claims of that class. Bootstrap resamples claims with replacement.
McNemar compares two prediction files on the claims present in both, and
reports the exact two-sided binomial p-value plus the continuity-corrected
chi-square statistic.
"""

from __future__ import annotations

import math
import random
from math import comb

from huu.labels import find_label


def align(rows: list[dict], label_space) -> tuple[list[str], list[str], list[str]]:
    ids, golds, preds = [], [], []
    for row in rows:
        gold = find_label(row.get("gold"), label_space)
        pred = find_label(row.get("pred"), label_space)
        if gold is None:
            continue
        ids.append(str(row.get("claim_id")))
        golds.append(gold)
        preds.append(pred)
    return ids, golds, preds


def score(golds: list[str], preds: list[str], label_space) -> dict:
    labels = [label for label in label_space if any(gold == label for gold in golds)]
    per_label = {}
    precisions, recalls, f1s = [], [], []
    for label in labels:
        tp = sum(1 for gold, pred in zip(golds, preds) if gold == label and pred == label)
        fp = sum(1 for gold, pred in zip(golds, preds) if gold != label and pred == label)
        fn = sum(1 for gold, pred in zip(golds, preds) if gold == label and pred != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp + fn,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    size = len(labels) or 1
    correct = sum(1 for gold, pred in zip(golds, preds) if gold == pred)
    return {
        "n": len(golds),
        "accuracy": correct / len(golds) if golds else None,
        "macro_precision": sum(precisions) / size if labels else None,
        "macro_recall": sum(recalls) / size if labels else None,
        "macro_f1": sum(f1s) / size if labels else None,
        "labels_used": labels,
        "per_label": per_label,
    }


def _percentile(sorted_values: list[float], quantile: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot take a percentile of an empty sample.")
    position = (len(sorted_values) - 1) * quantile
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    weight = position - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


def bootstrap_macro_f1(
    golds: list[str],
    preds: list[str],
    label_space,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    if not golds:
        return {"macro_f1": None, "ci95": [None, None], "n_boot": n_boot, "seed": seed}
    point = score(golds, preds, label_space)["macro_f1"]
    rng = random.Random(seed)
    samples = []
    size = len(golds)
    for _ in range(n_boot):
        indexes = [rng.randrange(size) for _ in range(size)]
        sampled_gold = [golds[index] for index in indexes]
        sampled_pred = [preds[index] for index in indexes]
        samples.append(score(sampled_gold, sampled_pred, label_space)["macro_f1"])
    samples.sort()
    return {
        "macro_f1": point,
        "ci95": [_percentile(samples, 0.025), _percentile(samples, 0.975)],
        "n_boot": n_boot,
        "seed": seed,
    }


def mcnemar(golds: list[str], pred_a: list[str], pred_b: list[str]) -> dict:
    wrong_right = 0
    right_wrong = 0
    for gold, left, right in zip(golds, pred_a, pred_b):
        left_ok = left == gold
        right_ok = right == gold
        if (not left_ok) and right_ok:
            wrong_right += 1
        elif left_ok and (not right_ok):
            right_wrong += 1
    discordant = wrong_right + right_wrong
    if discordant == 0:
        statistic = 0.0
        chi_p = 1.0
        exact_p = 1.0
    else:
        difference = abs(wrong_right - right_wrong)
        statistic = ((difference - 1) ** 2) / discordant if difference else 0.0
        chi_p = math.erfc(math.sqrt(statistic / 2.0))
        smaller = min(wrong_right, right_wrong)
        threshold = comb(discordant, smaller)
        favorable = sum(comb(discordant, index) for index in range(discordant + 1) if comb(discordant, index) <= threshold)
        exact_p = favorable / (2**discordant)
    return {
        "n_paired": len(golds),
        "a_wrong_b_right": wrong_right,
        "a_right_b_wrong": right_wrong,
        "statistic_continuity": statistic,
        "p_chi2": chi_p,
        "p_exact": exact_p,
    }


def paired_rows(rows_a: list[dict], rows_b: list[dict], label_space) -> tuple[list[str], list[str], list[str]]:
    index_b = {str(row.get("claim_id")): row for row in rows_b}
    golds, pred_a, pred_b = [], [], []
    for row in rows_a:
        other = index_b.get(str(row.get("claim_id")))
        if other is None:
            continue
        gold = find_label(row.get("gold"), label_space)
        left = find_label(row.get("pred"), label_space)
        right = find_label(other.get("pred"), label_space)
        if gold is None:
            continue
        golds.append(gold)
        pred_a.append(left)
        pred_b.append(right)
    return golds, pred_a, pred_b
