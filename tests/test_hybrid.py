import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from huu.hybrid import THRESHOLD, build_archive, retrieve


def report(*sentences):
    return {"content": " \n".join(sentences), "tokenized": [{"sent": s} for s in sentences]}


class HybridTests(unittest.TestCase):
    def test_selects_distinct_top_three_in_source_order(self):
        raw = report("A.", "B.", "C.", "A.", "D.")
        content = raw["content"]
        result = retrieve("claim", content, raw, lambda c, s: [0.65, 0.5, 0.7, 0.65, 0.9])
        self.assertEqual(result["evidence"], "A.\nC.\nD.")
        self.assertTrue(result["have_evidence"])
        self.assertEqual([content[x["start"]:x["end"]] for x in result["sentence_spans"]],
                         result["evidence"].splitlines())

    def test_threshold_and_no_match(self):
        raw = report("One.")
        result = retrieve("claim", "One.", raw, lambda c, s: [THRESHOLD - 0.01])
        self.assertFalse(result["have_evidence"])
        self.assertEqual(result["evidence"], "")
        self.assertEqual(result["sentence_spans"], [])
        self.assertTrue(retrieve("claim", "One.", raw, lambda c, s: [THRESHOLD])["have_evidence"])

    def test_rejects_bad_boundaries_and_scores(self):
        raw = report("A.", "B.")
        with self.assertRaises(ValueError):
            retrieve("claim", "other", raw, lambda c, s: [1, 1])
        with self.assertRaises(ValueError):
            retrieve("claim", raw["content"], raw, lambda c, s: [1, float("nan")])
        raw["tokenized"].pop()
        with self.assertRaises(ValueError):
            retrieve("claim", raw["content"], raw, lambda c, s: [1])

    def test_archive_preserves_original_and_non_targets(self):
        raw = report("A.")
        others = [{"report_id": "r1", "evidence": "Keep.", "have_evidence": True},
                  {"report_id": "r2", "skipped": "timeout"}]
        record = {"dataset": "RAWFC", "claim_id": "1", "claim": "claim",
                  "reports": [{"report_id": "r0", "content": "A."}],
                  "extractor": [{"report_id": "r0", "skipped": "content_filter"}, *others]}
        missing = [{"claim_id": "1", "report_id": "r0", "reason": "content_filter"},
                   {"claim_id": "1", "report_id": "r2", "reason": "timeout"}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "test.zip"
            with ZipFile(source, "w") as z:
                z.writestr("manifest.json", json.dumps({"dataset": "RAWFC", "missing": missing}))
                z.writestr("RAWFC/test/1.json", json.dumps(record))
                z.writestr("RAWFC/test/2.json", b"{}")
            before = source.read_bytes()
            rows = [{"event_id": "1", "reports": [raw]}]
            build_archive(source, root, rows, lambda c, s: [0.7])
            self.assertEqual(source.read_bytes(), before)
            with ZipFile(root / "test_hybrid.zip") as out:
                manifest = json.loads(out.read("manifest.json"))
                self.assertEqual(manifest["original_missing"], missing)
                self.assertEqual(manifest["missing"], missing[1:])
                self.assertEqual(out.read("RAWFC/test/2.json"), b"{}")
                hit, *untouched = json.loads(out.read("RAWFC/test/1.json"))["extractor"]
                self.assertEqual(untouched, others)
                self.assertIsNone(hit["raw_response"])
                self.assertIsNone(hit["skipped"])
                self.assertEqual(hit["original_status"], "content_filter")
                self.assertEqual(hit["extraction_method"], "local_sentence_similarity")
                self.assertTrue(hit["fallback_used"])
            with self.assertRaises(ValueError):
                build_archive(source, root, rows, lambda c, s: [])
