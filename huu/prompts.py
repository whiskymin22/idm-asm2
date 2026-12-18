"""Official DelphiAgent prompts, with the six-class extension the paper uses on LIAR-RAW.

The released repository only ships three-class fact-checker prompts (RAWFC and
the Chinese set used for WeiboEval). The paper's Table 3 leaves {Categories}
and {Definitions} as slots, and Section 4.1 sets LIAR-RAW to six labels and
four rounds. The personality paragraphs stay verbatim; only the label list and
definitions change for LIAR-RAW.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = ROOT / "third_party" / "DelphiAgent" / "prompt"

LIAR_LABEL_CLAUSE = (
    "3.Predict Overall Authenticity: Based on the evidence, predict the overall "
    "authenticity of the entire claim as one of pants-fire, false, barely-true, "
    "half-true, mostly-true, or true.\n"
    "4.Provide Justification: Provide clear justification for the prediction.\n\n"
    "Definitions:\n"
    "pants-fire: The claim is not only inaccurate but ridiculous.\n"
    "false: The claim is inaccurate and the evidence contradicts it.\n"
    "barely-true: The claim contains an element of truth but ignores critical facts "
    "that would give a different impression.\n"
    "half-true: The claim is partially accurate but leaves out important details or "
    "takes things out of context.\n"
    "mostly-true: The claim is accurate but needs clarification or additional information.\n"
    "true: The claim is accurate and nothing significant is missing."
)

SUMMARY_PREDICTION_EN = (
    "Return review into a JSON object only:\n"
    " {'claim': '<claim>', 'prediction': '<prediction>', 'justification': '<justification>'}."
)
SUMMARY_SYNTH_EN = (
    "Return the review as a JSON object:\n"
    " {'feedback': '<feedback>', 'suggestion': '<suggestion>', 'terminate': <true/false>}."
)
SUMMARY_PREDICTION_ZH = (
    "请仅以JSON对象的形式返回结果：\n"
    " {'claim': '<claim>', 'prediction': '<prediction>', 'justification': '<justification>'}。"
)
SUMMARY_SYNTH_ZH = (
    "请仅以JSON对象的形式返回结果:\n"
    " {'feedback': '<feedback>', 'suggestion': '<suggestion>', 'terminate': <true/false>}."
)

FACT_CHECK_EN = (
    "Please carefully analyze the provided evidence in relation to the claim and then "
    "determine the overall authenticity as true, half-true, or false.\n"
)
FACT_CHECK_LIAR = (
    "Please carefully analyze the provided evidence in relation to the claim and then "
    "determine the overall authenticity as pants-fire, false, barely-true, half-true, "
    "mostly-true, or true.\n"
)
FACT_CHECK_ZH = "请仔细分析所提供的与主张相关的证据，然后确定整体真实性为True、Half-true或False。\n"


def load_prompt(name: str) -> str:
    path = PROMPT_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Official prompt not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def _liar_fact_checker(base_name: str) -> str:
    text = load_prompt(base_name)
    marker = "3.Predict Overall Authenticity:"
    index = text.find(marker)
    if index < 0:
        raise ValueError(f"{base_name} has no label section to extend for LIAR-RAW.")
    return text[:index] + LIAR_LABEL_CLAUSE


def agent_prompts(dataset: str) -> dict:
    if dataset == "RAWFC":
        return {
            "language": "en",
            "extractor_system": load_prompt("Evidence_Extraction_en"),
            "verifier_system": load_prompt("Evidence_Verifier_en"),
            "fact_checkers": [
                {"name": "Fact Checker 1", "personality": "optimistic", "system": load_prompt("Fact_Checker_P_en")},
                {"name": "Fact Checker 2", "personality": "analytical", "system": load_prompt("Fact_Checker_M_en")},
                {"name": "Fact Checker 3", "personality": "critical", "system": load_prompt("Fact_Checker_N_en")},
            ],
            "synthesizer_system": load_prompt("Synthesizer_en"),
            "finalizer_system": load_prompt("Finalizer_en"),
            "fact_check_prompt": FACT_CHECK_EN,
            "summary_prediction": SUMMARY_PREDICTION_EN,
            "summary_synthesizer": SUMMARY_SYNTH_EN,
        }
    if dataset == "LIAR-RAW":
        return {
            "language": "en",
            "extractor_system": load_prompt("Evidence_Extraction_en"),
            "verifier_system": load_prompt("Evidence_Verifier_en"),
            "fact_checkers": [
                {"name": "Fact Checker 1", "personality": "optimistic", "system": _liar_fact_checker("Fact_Checker_P_en")},
                {"name": "Fact Checker 2", "personality": "analytical", "system": _liar_fact_checker("Fact_Checker_M_en")},
                {"name": "Fact Checker 3", "personality": "critical", "system": _liar_fact_checker("Fact_Checker_N_en")},
            ],
            "synthesizer_system": load_prompt("Synthesizer_en"),
            "finalizer_system": load_prompt("Finalizer_en"),
            "fact_check_prompt": FACT_CHECK_LIAR,
            "summary_prediction": SUMMARY_PREDICTION_EN,
            "summary_synthesizer": SUMMARY_SYNTH_EN,
        }
    if dataset == "WeiboEval":
        return {
            "language": "zh",
            "extractor_system": load_prompt("Evidence_Extraction_ch"),
            "verifier_system": load_prompt("Evidence_Verifier_ch"),
            "fact_checkers": [
                {"name": "事实核查员1", "personality": "optimistic", "system": load_prompt("Fact_Checker_P_ch")},
                {"name": "事实核查员2", "personality": "analytical", "system": load_prompt("Fact_Checker_M_ch")},
                {"name": "事实核查员3", "personality": "critical", "system": load_prompt("Fact_Checker_N_ch")},
            ],
            "synthesizer_system": load_prompt("Synthesizer_ch"),
            "finalizer_system": load_prompt("Finalizer_ch"),
            "fact_check_prompt": FACT_CHECK_ZH,
            "summary_prediction": SUMMARY_PREDICTION_ZH,
            "summary_synthesizer": SUMMARY_SYNTH_ZH,
        }
    raise ValueError(f"No prompts for dataset {dataset!r}.")
