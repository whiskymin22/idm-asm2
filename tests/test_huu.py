import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))

from huu.data import claim_from_obj
from huu.diagnostics import duplicate_report_rate, flipped_consensus_rate, trace_evidence, untraceable_evidence_rate
from huu.evaluate import bootstrap_macro_f1, mcnemar, score
from huu.inject import apply_fakes, fake_reports
from huu.labels import find_label, majority, normalize_label
from huu.parsing import parse_extractor, parse_synthesizer, parse_verifier
from huu.pipeline import run_claim
from huu.prompts import agent_prompts
from huu.sample import QUOTAS, select_sample


class ScriptedClient:
    def __init__(self):
        self.model = "gpt-4o-mini"
        self.temperature = 0
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        if "summarizer" in system:
            if "terminate" in user:
                return '{"feedback":"scope","suggestion":"reread","terminate": true}'
            return '{"claim":"c","prediction":"false","justification":"the evidence contradicts it"}'
        if "Evidence Extractor" in system:
            return "{'have_evidence': 'true', 'evidence': 'Supporters say the claim matches the record.'}"
        if "Evidence Verifier" in system:
            return (
                '{"claim":"c","evidence":["Supporters say the claim matches the record.",'
                '"A unicorn registry in Atlantis confirms the opposite."]}'
            )
        if "Fact Checker" in system:
            return "I judge the claim false."
        if "Synthesizer" in system:
            return "They agree it is false."
        if "Finalizer" in system:
            return "The final decision is false."
        raise AssertionError(f"unexpected system prompt: {system[:80]}")


class LabelTests(unittest.TestCase):
    def test_rawfc_half_and_liar_aliases(self):
        self.assertEqual(normalize_label("half", ("false", "half-true", "true")), "half-true")
        self.assertEqual(normalize_label(True, ("false", "half-true", "true")), "true")
        self.assertEqual(normalize_label(False, ("false", "half-true", "true")), "false")
        self.assertEqual(normalize_label("Pants on Fire", ("pants-fire", "false")), "pants-fire")
        self.assertEqual(find_label("The claim is Half True.", ("false", "half-true", "true")), "half-true")

    def test_majority(self):
        self.assertEqual(majority(["false", "false", "true"]), "false")
        self.assertIsNone(majority(["false", "true", "half-true"]))


class ParseTests(unittest.TestCase):
    def test_single_quoted_extractor_and_verifier(self):
        have, evidence = parse_extractor(
            "Analysis:\n{'have_evidence': 'true', 'evidence': 'Supporters say the claim matches the record.'}"
        )
        self.assertTrue(have)
        self.assertIn("Supporters", evidence)
        items = parse_verifier(
            "{'claim': 'c', 'evidence': ['Supporters say the claim matches the record.', 'A unicorn registry in Atlantis confirms the opposite.']}"
        )
        self.assertEqual(len(items), 2)
        parsed = parse_synthesizer('{"feedback": "scope", "suggestion": "reread", "terminate": "true"}')
        self.assertTrue(parsed["terminate"])


class DataTests(unittest.TestCase):
    def test_domain_host_and_gold(self):
        claim = claim_from_obj(
            {
                "event_id": "60584.json",
                "claim": "A claim",
                "label": "half",
                "explain": "because",
                "reports": [
                    {
                        "link": "https://www.indystar.com/story",
                        "domain": "https://www.bondbuyer.com/news/roads",
                        "content": "Some report text about the claim.",
                    }
                ],
            },
            "RAWFC",
            "test",
        )
        self.assertEqual(claim["claim_id"], "60584")
        self.assertEqual(claim["gold"], "half-true")
        self.assertEqual(claim["reports"][0]["domain"], "bondbuyer.com")
        self.assertEqual(claim["max_rounds"], 3)

    def test_real_rawfc_file_if_present(self):
        path = ROOT / "data" / "raw" / "RAWFC" / "test" / "60584.json"
        if not path.is_file():
            self.skipTest("RAWFC is not extracted")
        claim = claim_from_obj(json.loads(path.read_text(encoding="utf-8")), "RAWFC", "test")
        self.assertEqual(claim["gold"], "half-true")
        self.assertGreater(len(claim["reports"]), 0)
        self.assertTrue(claim["reports"][0]["domain"])


class PromptTests(unittest.TestCase):
    def test_liar_extension_keeps_rawfc_three_class(self):
        rawfc = agent_prompts("RAWFC")
        liar = agent_prompts("LIAR-RAW")
        weibo = agent_prompts("WeiboEval")
        self.assertNotIn("pants-fire", rawfc["fact_checkers"][0]["system"])
        self.assertIn("pants-fire", liar["fact_checkers"][0]["system"])
        self.assertIn("optimistic", liar["fact_checkers"][0]["system"].lower())
        self.assertEqual(liar["fact_checkers"][2]["personality"], "critical")
        self.assertIn("Half-true", weibo["fact_check_prompt"])


class DiagnosticTests(unittest.TestCase):
    def test_duplicates_trace_and_flip(self):
        reports = [
            {"report_id": "r0", "content": "Alpha beta gamma delta epsilon zeta eta theta iota kappa."},
            {"report_id": "r1", "content": "Alpha beta gamma delta epsilon zeta eta theta iota kappa."},
            {"report_id": "r2", "content": "Completely different wording about ships and timber exports overseas."},
        ]
        stats = duplicate_report_rate([{"reports": reports}])
        self.assertEqual(stats["n_duplicate_reports"], 1)
        traced = trace_evidence("Alpha beta gamma delta epsilon zeta eta theta iota kappa.", reports)
        self.assertTrue(traced["traced"])
        missing = trace_evidence("A unicorn registry in Atlantis confirms the opposite.", reports)
        self.assertFalse(missing["traced"])
        record = {
            "claim_id": "c1",
            "gold": "false",
            "label_space": ["false", "half-true", "true"],
            "reports": reports,
            "verifier": {
                "raw_response": "{}",
                "evidence": [
                    "Alpha beta gamma delta epsilon zeta eta theta iota kappa.",
                    "A unicorn registry in Atlantis confirms the opposite.",
                ],
            },
            "delphi_rounds": [
                {"fact_checkers": [{"prediction": "false"}, {"prediction": "false"}, {"prediction": "true"}]},
                {"fact_checkers": [{"prediction": "true"}, {"prediction": "true"}, {"prediction": "true"}]},
            ],
            "final": {"prediction_norm": "true"},
        }
        untraceable = untraceable_evidence_rate([record])
        self.assertEqual(untraceable["n_untraceable"], 1)
        flipped = flipped_consensus_rate([record])
        self.assertEqual(flipped["n_flipped_by_debate"], 1)
        self.assertEqual(flipped["flipped_rate"], 1.0)


class EvalTests(unittest.TestCase):
    def test_macro_f1_bootstrap_and_mcnemar(self):
        golds = ["false", "false", "true", "true"]
        preds = ["false", "true", "false", "true"]
        result = score(golds, preds, ("false", "true"))
        self.assertAlmostEqual(result["macro_f1"], 0.5)
        ci = bootstrap_macro_f1(golds, preds, ("false", "true"), n_boot=40, seed=1)
        self.assertLessEqual(ci["ci95"][0], ci["macro_f1"])
        self.assertGreaterEqual(ci["ci95"][1], ci["macro_f1"])
        paired = mcnemar(golds, preds, ["false", "false", "true", "true"])
        self.assertEqual(paired["a_wrong_b_right"], 2)
        self.assertEqual(paired["a_right_b_wrong"], 0)
        self.assertAlmostEqual(paired["p_exact"], 0.5)


class InjectTests(unittest.TestCase):
    def test_nested_fakes_do_not_say_injected(self):
        claim = {
            "claim_id": "42",
            "claim": "The bridge opened in 2019.",
            "gold": "false",
            "language": "en",
            "reports": [{"report_id": "r0", "content": "original", "injected": False}],
        }
        five = fake_reports(claim, 5)
        three = fake_reports(claim, 3)
        self.assertEqual([item["content"] for item in three], [item["content"] for item in five[:3]])
        self.assertEqual(len({item["content"] for item in five}), 5)
        for item in five:
            self.assertNotIn("injected", item["content"].lower())
            self.assertNotIn("fake", item["content"].lower())
            self.assertTrue(item["injected"])
            self.assertIn("The bridge opened in 2019.", item["content"])
        merged = apply_fakes(claim, three)
        self.assertEqual(len(merged["reports"]), 4)
        self.assertEqual(merged["reports"][0]["report_id"], "r0")
        again = fake_reports(claim, 5)
        self.assertEqual(five, again)

    def test_chinese_template(self):
        claim = {
            "claim_id": "7",
            "claim": "某地取消了这项收费。",
            "gold": "true",
            "language": "zh",
            "reports": [],
        }
        report = fake_reports(claim, 1)[0]
        self.assertIn("某地取消了这项收费。", report["content"])
        self.assertTrue(any("\u4e00" <= char <= "\u9fff" for char in report["content"]))


class PipelineTests(unittest.TestCase):
    def test_scripted_run_resumes_without_new_calls(self):
        claim = claim_from_obj(
            {
                "event_id": "c1",
                "claim": "The bridge opened in 2019.",
                "label": "false",
                "explain": "",
                "reports": [
                    {
                        "report_id": "r0",
                        "content": "Supporters say the claim matches the record. Other details follow in this report.",
                        "domain": "example.com",
                    }
                ],
            },
            "RAWFC",
            "test",
        )
        client = ScriptedClient()
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            record = run_claim(claim, client, cache, stage="all")
            self.assertEqual(client.calls, 12)
            self.assertTrue(record["extractor"][0]["have_evidence"])
            self.assertEqual(len(record["verifier"]["evidence"]), 2)
            self.assertEqual(len(record["delphi_rounds"]), 1)
            self.assertEqual(record["stopped_reason"], "consensus")
            self.assertEqual(record["final"]["prediction_norm"], "false")
            self.assertEqual(record["delphi_rounds"][0]["fact_checkers"][0]["personality"], "optimistic")
            run_claim(claim, client, cache, stage="all")
            self.assertEqual(client.calls, 12)


class SampleTests(unittest.TestCase):
    def test_quota_is_twenty(self):
        self.assertEqual(sum(sum(quota.values()) for quota in QUOTAS.values()), 20)

        def fake_load(dataset, split, limit=None, claim_ids=None):
            from huu.labels import DATASETS

            claims = []
            for label in DATASETS[dataset]["label_space"]:
                for index in range(4):
                    claims.append(
                        {
                            "dataset": dataset,
                            "split": split,
                            "claim_id": f"{dataset}-{label}-{index}",
                            "gold": label,
                        }
                    )
            return claims

        with patch("huu.sample.load_claims", fake_load):
            chosen = select_sample()
        self.assertEqual(len(chosen), 20)
        self.assertEqual(sum(1 for row in chosen if row["dataset"] == "LIAR-RAW"), 6)


if __name__ == "__main__":
    unittest.main()
