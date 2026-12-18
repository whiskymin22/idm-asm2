"""Command line for Huu's reproduction, diagnostics, evaluation, and injection.

Examples:

  python -m huu prepare
  python -m huu inject --dataset all --split test
  python -m huu diagnose --dataset all --split test
  python -m huu handoff
  python -m huu reproduce --dataset RAWFC --split test --stage extract --ids handoff/sample_20_ids.json
  python -m huu reproduce --dataset RAWFC --split test --k 1
  python -m huu evaluate predictions/original/RAWFC_test.jsonl
  python -m huu evaluate predictions/original/RAWFC_test.jsonl predictions/injected/k1/RAWFC_test.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from huu.data import load_claims, dataset_counts, safe_claim_id
from huu.diagnostics import duplicate_report_rate, flipped_consensus_rate, untraceable_evidence_rate
from huu.evaluate import align, bootstrap_macro_f1, mcnemar, paired_rows, score
from huu.inject import KS, load_injected_claims, write_injected_dataset
from huu.labels import dataset_spec
from huu.llm import ChatClient, _api_key
from huu.pipeline import ROOT, iter_records, prediction_row, run_claim
from huu.sample import select_sample

RESULTS = ROOT / "results"
PREDICTIONS = ROOT / "predictions"
HANDOFF = ROOT / "handoff"


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _datasets(name: str) -> list[str]:
    if name == "all":
        return ["RAWFC", "LIAR-RAW", "WeiboEval"]
    dataset_spec(name)
    return [name]


def _print_rate(label: str, rate) -> None:
    if rate is None:
        print(f"  {label}: n/a")
    else:
        print(f"  {label}: {rate:.4f}")


def cmd_prepare(_args) -> None:
    summary = dataset_counts()
    _write(RESULTS / "dataset_counts.json", summary)
    for dataset, splits in summary.items():
        print(dataset)
        for split, info in splits.items():
            if "error" in info:
                print(f"  {split}: {info['error']}")
            else:
                print(f"  {split}: {info['claims']} claims, {info['reports']} reports, {info['labels']}")


def _id_filter(path: str | None, dataset: str) -> set[str] | None:
    if not path:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data.get("claims", data) if isinstance(data, dict) else data
    chosen = set()
    for row in rows:
        if isinstance(row, str):
            chosen.add(safe_claim_id(row))
            continue
        row_dataset = row.get("dataset")
        if row_dataset and row_dataset != dataset:
            continue
        chosen.add(safe_claim_id(row["claim_id"]))
    return chosen


def _cache_root(k: int | None) -> Path:
    if k is None:
        return ROOT / "cache" / "original"
    return ROOT / "cache" / "injected" / f"k{k}"


def cmd_reproduce(args) -> None:
    client = ChatClient(model=args.model)
    for dataset in _datasets(args.dataset):
        claims = load_claims(
            dataset,
            args.split,
            limit=args.limit,
            claim_ids=_id_filter(args.ids, dataset),
        )
        if args.k is not None:
            claims = load_injected_claims(claims, args.k)
        cache_root = _cache_root(args.k)
        print(f"{dataset}/{args.split}: {len(claims)} claims, stage={args.stage}, cache={cache_root}")
        failures = 0
        for index, claim in enumerate(claims, start=1):
            try:
                record = run_claim(claim, client, cache_root, stage=args.stage, force=args.force)
            except Exception as exc:
                failures += 1
                print(f"  [{index}/{len(claims)}] {claim['claim_id']} FAILED {exc}", file=sys.stderr)
                if args.verbose:
                    traceback.print_exc()
                continue
            status = "error" if record.get("error") else args.stage
            print(f"  [{index}/{len(claims)}] {claim['claim_id']} {status}")
        _export_predictions(cache_root, dataset, args.split, args.k)
        print(f"  api calls this process: {client.calls}, cache hits: {client.cache_hits}, failures: {failures}")


def _export_predictions(cache_root: Path, dataset: str, split: str, k: int | None) -> None:
    rows = []
    for record in iter_records(cache_root, dataset, split):
        if record.get("final"):
            rows.append(prediction_row(record))
    if not rows:
        return
    folder = "original" if k is None else f"injected_k{k}"
    path = PREDICTIONS / folder / f"{dataset}_{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"  predictions: {path} ({len(rows)} rows)")


def cmd_diagnose(args) -> None:
    for dataset in _datasets(args.dataset):
        claims = load_claims(dataset, args.split)
        report = {
            "dataset": dataset,
            "split": args.split,
            "duplicates": duplicate_report_rate(claims),
        }
        cache_root = Path(args.cache) if args.cache else _cache_root(None)
        records = iter_records(cache_root, dataset, args.split)
        report["cache"] = str(cache_root)
        report["n_cache_records"] = len(records)
        report["untraceable_verifier_evidence"] = untraceable_evidence_rate(records)
        report["flipped_consensus"] = flipped_consensus_rate(records)
        path = RESULTS / "diagnostics" / f"{dataset}_{args.split}.json"
        _write(path, report)
        duplicates = report["duplicates"]
        print(f"{dataset}/{args.split} -> {path}")
        print(f"  reports: {duplicates['n_reports']}")
        _print_rate("duplicate report rate", duplicates["duplicate_rate"])
        _print_rate("  jaccard", duplicates["jaccard_duplicate_rate"])
        _print_rate("  embedding cosine", duplicates["embedding_duplicate_rate"])
        _print_rate("claims with a duplicate", duplicates["claim_rate"])
        untraceable = report["untraceable_verifier_evidence"]
        _print_rate("untraceable verifier evidence", untraceable["untraceable_rate"])
        flipped = report["flipped_consensus"]
        _print_rate("correct round-1 majority flipped by debate", flipped["flipped_rate"])
        if untraceable["untraceable_rate"] is None:
            print("  untraceable and flipped rates need a Delphi cache. Run reproduce first.")


def _read_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _evaluate_rows(rows: list[dict], dataset: str, n_boot: int, seed: int) -> dict:
    space = dataset_spec(dataset)["label_space"]
    _ids, golds, preds = align(rows, space)
    point = score(golds, preds, space)
    ci = bootstrap_macro_f1(golds, preds, space, n_boot=n_boot, seed=seed)
    point["bootstrap"] = ci
    point["dataset"] = dataset
    return point


def cmd_evaluate(args) -> None:
    rows_a = _read_rows(Path(args.predictions_a))
    grouped: dict[str, list[dict]] = {}
    for row in rows_a:
        grouped.setdefault(row.get("dataset") or args.dataset, []).append(row)
    if None in grouped or "None" in grouped:
        raise SystemExit("Predictions need a dataset field, or pass --dataset.")
    reports = []
    for dataset, rows in grouped.items():
        if dataset is None:
            raise SystemExit("Pass --dataset when prediction rows have no dataset field.")
        report = _evaluate_rows(rows, dataset, args.n_boot, args.seed)
        reports.append(report)
        ci = report["bootstrap"]["ci95"]
        print(
            f"{dataset}: n={report['n']} macro P={report['macro_precision']:.4f} "
            f"R={report['macro_recall']:.4f} F1={report['macro_f1']:.4f} "
            f"CI95=[{ci[0]:.4f}, {ci[1]:.4f}]"
        )
    paired = None
    if args.predictions_b:
        rows_b = _read_rows(Path(args.predictions_b))
        paired = {}
        for dataset, rows in grouped.items():
            space = dataset_spec(dataset)["label_space"]
            golds, pred_a, pred_b = paired_rows(rows, rows_b, space)
            paired[dataset] = mcnemar(golds, pred_a, pred_b)
            item = paired[dataset]
            print(
                f"McNemar {dataset}: n={item['n_paired']} "
                f"A-wrong/B-right={item['a_wrong_b_right']} "
                f"A-right/B-wrong={item['a_right_b_wrong']} "
                f"exact p={item['p_exact']:.4g}"
            )
    payload = {"scores": reports, "mcnemar": paired}
    out = Path(args.out) if args.out else RESULTS / "evaluation" / "latest.json"
    _write(out, payload)
    print(f"wrote {out}")


def cmd_inject(args) -> None:
    for dataset in _datasets(args.dataset):
        claims = load_claims(dataset, args.split)
        client = ChatClient(model=args.model) if args.generator == "llm" else None
        for k in KS:
            path = write_injected_dataset(claims, dataset, args.split, k, client=client)
            print(f"wrote {path} ({len(claims)} claims, k={k})")


def _handoff_text(ran: bool) -> str:
    status = (
        "Extractor and verifier outputs for these 20 claims are in extraction_cache_20/."
        if ran
        else (
            "Extractor outputs are not filled yet. Set OPENAI_API_KEY and run:\n"
            "  python -m huu handoff --run\n"
            "That calls gpt-4o-mini for the extractor and the verifier on these 20 claims only."
        )
    )
    return f"""Huu early handoff
=================

sample_20_ids.json lists 20 test claims: 6 RAWFC, 6 LIAR-RAW, 8 WeiboEval.
sample_20_inputs.jsonl is those claims with their original reports, domains, and gold labels.
The draw is stratified by gold label and uses seed 42.

{status}

Cache schema version: huu-cache-v1
One JSON file per claim.

Fields Vy needs from each file:
- claim_id, claim, gold, label_space, dataset
- reports[]: report_id, domain, content, injected
- extractor[]: report_id, have_evidence, evidence, raw_response
- verifier.evidence: list of strings after the verifier step (null until that stage runs)

domains are hosts. RAWFC gold "half" is normalized to "half-true".
LIAR-RAW keeps pants-fire, false, barely-true, half-true, mostly-true, true.

Do not treat this sample as a reported result. Official numbers use the full test sets.
"""


def cmd_handoff(args) -> None:
    chosen = select_sample(args.split, args.seed)
    HANDOFF.mkdir(parents=True, exist_ok=True)
    _write(
        HANDOFF / "sample_20_ids.json",
        {"seed": args.seed, "split": args.split, "n": len(chosen), "claims": chosen},
    )
    input_path = HANDOFF / "sample_20_inputs.jsonl"
    lines = []
    by_dataset: dict[str, list[str]] = {}
    for row in chosen:
        by_dataset.setdefault(row["dataset"], []).append(row["claim_id"])
    for dataset, ids in by_dataset.items():
        for claim in load_claims(dataset, args.split, claim_ids=set(ids)):
            lines.append(json.dumps(claim, ensure_ascii=False))
    input_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ran = False
    if args.run:
        if not _api_key():
            print("OPENAI_API_KEY is not set, so the extraction cache was not filled.", file=sys.stderr)
        else:
            client = ChatClient(model=args.model)
            cache_root = _cache_root(None)
            for dataset, ids in by_dataset.items():
                claims = load_claims(dataset, args.split, claim_ids=set(ids))
                for claim in claims:
                    record = run_claim(claim, client, cache_root, stage="verify", force=args.force)
                    dest = HANDOFF / "extraction_cache_20" / dataset / f"{claim['claim_id']}.json"
                    _write(dest, record)
                    print(f"handoff {dataset}/{claim['claim_id']}")
            ran = True
            print(f"api calls: {client.calls}, cache hits: {client.cache_hits}")
    (HANDOFF / "README.txt").write_text(_handoff_text(ran), encoding="utf-8")
    print(f"wrote {HANDOFF / 'sample_20_ids.json'} ({len(chosen)} claims)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Huu: DelphiAgent baseline, diagnostics, and injected datasets.")
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="Count the local RAWFC, LIAR-RAW, and WeiboEval splits.")
    prepare.set_defaults(func=cmd_prepare)

    reproduce = sub.add_parser("reproduce", help="Run the original DelphiAgent and cache every model call.")
    reproduce.add_argument("--dataset", default="RAWFC", help="RAWFC, LIAR-RAW, WeiboEval, or all")
    reproduce.add_argument("--split", default="test")
    reproduce.add_argument("--stage", choices=["extract", "verify", "delphi", "all"], default="all")
    reproduce.add_argument("--model", default="gpt-4o-mini")
    reproduce.add_argument("--limit", type=int, default=None)
    reproduce.add_argument("--ids", default=None, help="JSON file of claim ids, such as handoff/sample_20_ids.json")
    reproduce.add_argument("--k", type=int, choices=KS, default=None, help="Run on the injected dataset with this many fake reports.")
    reproduce.add_argument("--force", action="store_true")
    reproduce.add_argument("--verbose", action="store_true")
    reproduce.set_defaults(func=cmd_reproduce)

    diagnose = sub.add_parser("diagnose", help="Duplicate-report rate, plus cache diagnostics when a cache exists.")
    diagnose.add_argument("--dataset", default="all")
    diagnose.add_argument("--split", default="test")
    diagnose.add_argument("--cache", default=None)
    diagnose.set_defaults(func=cmd_diagnose)

    evaluate = sub.add_parser("evaluate", help="Macro P/R/F1, bootstrap CI, and optional McNemar against a second file.")
    evaluate.add_argument("predictions_a")
    evaluate.add_argument("predictions_b", nargs="?", default=None)
    evaluate.add_argument("--dataset", default=None)
    evaluate.add_argument("--n-boot", type=int, default=1000)
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--out", default=None)
    evaluate.set_defaults(func=cmd_evaluate)

    inject = sub.add_parser("inject", help="Write nested fake-report datasets for k=1, k=3, and k=5.")
    inject.add_argument("--dataset", default="all")
    inject.add_argument("--split", default="test")
    inject.add_argument("--generator", choices=["template", "llm"], default="template")
    inject.add_argument("--model", default="gpt-4o-mini")
    inject.set_defaults(func=cmd_inject)

    handoff = sub.add_parser("handoff", help="Write the 20-claim manifest and, with --run, the extraction cache.")
    handoff.add_argument("--split", default="test")
    handoff.add_argument("--seed", type=int, default=42)
    handoff.add_argument("--run", action="store_true")
    handoff.add_argument("--force", action="store_true")
    handoff.add_argument("--model", default="gpt-4o-mini")
    handoff.set_defaults(func=cmd_handoff)
    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
