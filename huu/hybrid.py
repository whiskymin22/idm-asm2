"""Build separate test ZIPs with local sentence retrieval for content_filter gaps."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from huu.data import ROOT, _iter_split_files, safe_claim_id

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
METHOD = "local_sentence_similarity"
THRESHOLD = 0.40
TOP_K = 3


class MiniLM:
    """CPU-only, masked mean pooling and cosine similarity. No network calls."""

    def __init__(self, folder: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        self.session = ort.InferenceSession(
            str(folder / "onnx/model.onnx"), providers=["CPUExecutionProvider"]
        )

    def __call__(self, claim: str, sentences: list[str]) -> list[float]:
        import numpy as np

        batch = self.tokenizer.encode_batch([claim, *sentences])
        inputs = {
            name: np.asarray([getattr(t, field) for t in batch], dtype=np.int64)
            for name, field in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                ("token_type_ids", "type_ids"))
        }
        hidden = self.session.run(["last_hidden_state"], inputs)[0]
        mask = inputs["attention_mask"][:, :, None].astype(np.float32)
        vectors = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        return (vectors[1:] * vectors[0]).sum(axis=1, dtype=np.float64).tolist()


def sentence_spans(content: str, raw: dict) -> list[tuple[int, int]]:
    """Use only supplied boundaries, never source labels or annotated relevance."""
    if raw["content"] != content:
        raise ValueError("Raw report differs from the extraction snapshot")
    spans = []
    cursor = 0
    for token in raw["tokenized"]:
        text = token["sent"].strip()
        if not text:
            continue
        start = content.find(text, cursor)
        if start < 0 or content[cursor:start].strip():
            raise ValueError("Sentence boundary mismatch")
        cursor = start + len(text)
        spans.append((start, cursor))
    if not spans or content[cursor:].strip():
        raise ValueError("Incomplete sentence coverage")
    return spans


def retrieve(claim, content, raw, score):
    spans = sentence_spans(content, raw)
    texts = [content[a:b] for a, b in spans]
    scores = score(claim, texts)
    if len(scores) != len(texts) or not all(map(math.isfinite, scores)):
        raise ValueError("Invalid sentence scores")
    selected = []
    seen = set()
    for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
        if scores[i] < THRESHOLD or len(selected) == TOP_K:
            break
        if texts[i] not in seen:
            selected.append(i)
            seen.add(texts[i])
    selected.sort()
    return {
        "have_evidence": bool(selected),
        "evidence": "\n".join(texts[i] for i in selected),
        "raw_response": None,
        "skipped": None,
        "original_status": "content_filter",
        "fallback_used": True,
        "extraction_method": METHOD,
        "best_similarity": max(scores),
        "sentence_spans": [
            {"start": spans[i][0], "end": spans[i][1], "cosine": scores[i]}
            for i in selected
        ],
    }


def build_archive(source: Path, output: Path, raw_claims, score) -> dict:
    with ZipFile(source) as src:
        manifest = json.loads(src.read("manifest.json"))
        dataset = manifest["dataset"]
        targets = [(m["claim_id"], m["report_id"]) for m in manifest["missing"]
                   if m["reason"] == "content_filter"]
        pending = set(targets)
        if not pending or len(pending) != len(targets):
            raise ValueError("Expected a non-empty, unique set of content_filter gaps")
        wanted = {cid for cid, _ in targets}
        raw = {safe_claim_id(row["event_id"]): row["reports"] for row in raw_claims
               if safe_claim_id(row["event_id"]) in wanted}
        patched = {}
        audit = []
        for cid in sorted(wanted):
            name = f"{dataset}/test/{cid}.json"
            record = json.loads(src.read(name))
            if record["claim_id"] != cid or record["dataset"] != dataset:
                raise ValueError(f"Claim mismatch: {name}")
            reports = {r["report_id"]: (i, r) for i, r in enumerate(record["reports"])}
            for item in record["extractor"]:
                rid = item["report_id"]
                if (cid, rid) not in pending:
                    continue
                if item.get("skipped") != "content_filter" or item.get("evidence"):
                    raise ValueError(f"Manifest and extractor disagree: {cid}/{rid}")
                index, report = reports[rid]
                item.update(retrieve(record["claim"], report["content"], raw[cid][index], score))
                pending.remove((cid, rid))
                audit.append({"claim_id": cid, "report_id": rid, "have_evidence": item["have_evidence"],
                              "best_similarity": item["best_similarity"], "sentence_spans": item["sentence_spans"]})
            patched[name] = json.dumps(record, ensure_ascii=False).encode()
        if pending:
            raise ValueError(f"Missing extractor entries: {sorted(pending)}")

        hits = sum(row["have_evidence"] for row in audit)
        summary = {"dataset": dataset, "claims_affected": len(wanted), "processed": len(audit),
                   "with_evidence": hits, "no_match": len(audit) - hits,
                   "sentences": sum(len(row["sentence_spans"]) for row in audit)}
        manifest["original_missing"] = manifest["missing"]
        manifest["missing"] = [m for m in manifest["missing"] if m["reason"] != "content_filter"]
        manifest["hybrid"] = {
            **summary, "method": METHOD, "model": MODEL, "revision": REVISION,
            "min_cosine": THRESHOLD, "top_k": TOP_K, "max_tokens": 256,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "note": "Local retrieval only. Similarity does not establish stance or truth.",
        }
        patched["manifest.json"] = json.dumps(manifest, indent=2).encode()
        output.mkdir(parents=True, exist_ok=True)
        stem = source.stem + "_hybrid"
        with TemporaryDirectory(dir=output) as tmp:
            archive = Path(tmp) / f"{stem}.zip"
            with ZipFile(archive, "w", compression=ZIP_DEFLATED) as dst:
                for name in src.namelist():
                    dst.writestr(name, patched[name] if name in patched else src.read(name))
            archive.replace(output / archive.name)
        (output / f"{stem}_audit.json").write_text(
            json.dumps({**manifest["hybrid"], "reports": audit}, indent=2) + "\n", encoding="utf-8"
        )
        return summary


def main():
    cache = ROOT / "cache"
    model_dir = cache / "hf/hub" / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    score = MiniLM(model_dir)
    for dataset in ("RAWFC", "LIAR-RAW"):
        source = cache / "extract_test" / f"{dataset}_test_extraction.zip"
        print(build_archive(source, cache / "hybrid", _iter_split_files(dataset, "test"), score))


if __name__ == "__main__":
    main()
