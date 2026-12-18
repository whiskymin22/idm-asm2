"""User messages copied from the released DelphiAgent scripts.

Fact-checker re-evaluation shows each checker their own previous prediction
and the set of labels still in dispute, which is what get_predition.py builds
inside create_reeval_message. LIAR-RAW uses the six-class instruction. The
Chinese messages are used for WeiboEval; the released script named that
setting GuardEval but the prompts are the Chinese files in prompt/.
"""

from __future__ import annotations

from huu.labels import find_label


def truncate_report(content: str, max_chars: int) -> str:
    if max_chars <= 0 or len(content) <= max_chars:
        return content
    return content[:max_chars] + "\n[truncated]"


def extractor_user(claim: str, report: str, language: str, max_chars: int) -> str:
    report = truncate_report(report, max_chars)
    if language == "zh":
        return (
            "请识别并提取新闻报道中与主张相关的证据。\n\n"
            "主张:\n"
            f"{claim}\n\n"
            "新闻报道:\n"
            f"{report}\n\n"
            "让我们一步一步地分析这个问题。"
        )
    return (
        "Please identify and extract evidence from the report that is relevant to the claim.\n\n"
        "Claim:\n"
        f"{claim}\n\n"
        "News Report:\n"
        f"{report}\n\n"
        "Let's analyze this step by step."
    )


def verifier_user(claim: str, evidence_items: list[str], language: str) -> str:
    if language == "zh":
        header = "证据:\n"
        empty = "没有提供证据\n\n"
        prompt = "请分析并验证所提供的证据与给定主张相关的准确性和完整性。\n\n"
        claim_prefix = "主张:"
        tail = "让我们一步一步地分析这个问题。"
    else:
        header = "Evidence:\n"
        empty = "No evidence provided\n\n"
        prompt = (
            "Please analyze and verify the accuracy and completeness of the "
            "provided evidence in relation to the given claim.\n\n"
        )
        claim_prefix = "Claim:"
        tail = "Let's analyze this step by step."
    body = header
    for item in evidence_items:
        if item and item not in {"", "None"}:
            body += f"{item}\n"
    if body == header:
        body = header + empty
    return f"{prompt}{claim_prefix}{claim}\n\n{body}\n{tail}"


def evidence_block(claim: str, evidence_items: list[str], language: str) -> str:
    if language == "zh":
        header = "证据:\n"
        empty = "没有提供证据\n\n"
        claim_prefix = "主张:"
    else:
        header = "Evidence:\n"
        empty = "No evidence provided\n\n"
        claim_prefix = "Claim:"
    body = header
    for item in evidence_items:
        if item:
            body += f"{item}\n"
    if body == header:
        body = header + empty
    return f"{claim_prefix}{claim}\n\n{body}"


def initial_fact_check(instruction: str, meta: str) -> str:
    return f"{instruction}\n{meta}\n"


def synthesizer_user(claim: str, checkers: list[dict], language: str) -> str:
    if language == "zh":
        lines = [f"请汇总事实核查员的评估和预测。\n主张:{claim}"]
        for index, checker in enumerate(checkers, start=1):
            lines.append(
                f"事实核查员{index}的结果:\n\t预测:{checker.get('prediction')}\n\t理由:{checker.get('justification')}"
            )
        return "\n".join(lines) + "\n"
    lines = [f"Please aggregate the evaluations and predictions from Fact Checkers.\nClaim:{claim}"]
    for index, checker in enumerate(checkers, start=1):
        lines.append(
            f"Result of Fact Checker {index}:\n\tPrediction:{checker.get('prediction')}\n\tJustification:{checker.get('justification')}"
        )
    return "\n".join(lines) + "\n"


def _dispute_phrase(predictions: list[str], language: str) -> str:
    unique = []
    for prediction in predictions:
        if prediction and prediction not in unique:
            unique.append(prediction)
    if language == "zh":
        if len(unique) == 2:
            return f"并努力在'{unique[0]}'和'{unique[1]}'之间达成共识。"
        if len(unique) >= 3:
            quoted = ", ".join(f"'{item}'" for item in unique[:3])
            return f"并努力在{quoted}之间达成共识。"
        return ""
    if len(unique) == 2:
        return f"and work towards reaching a consensus between '{unique[0]}' and '{unique[1]}'."
    if len(unique) >= 3:
        return (
            "and work towards reaching a consensus among "
            f"'{unique[0]}', '{unique[1]}', and '{unique[2]}'."
        )
    return ""


def reeval_user(meta: str, checker: dict, all_predictions: list[str], feedback: str, language: str) -> str:
    dispute = _dispute_phrase(all_predictions, language)
    prediction = checker.get("prediction")
    justification = checker.get("justification")
    if language == "zh":
        return (
            "不同事实核查员的预测结果存在差异。"
            f"请反思这些差异{dispute}。\n"
            f"\n{meta}\n"
            f"之前的预测和理由:\n\t预测:{prediction}\n\t理由:{justification}\n\n"
            f"协调者反馈的内容中，多位事实核查员观点的关键分歧点在于：'{feedback}'.\n\n"
            "请根据这一反馈反思你之前的预测。"
            "如果你认为你的预测应该改变，请提供新的预测和理由。"
            "如果你的预测保持不变，请解释原因。"
        )
    return (
        "There are discrepancies in the prediction results from different Fact Checkers. "
        f"Please reflect on these differences {dispute}.\n"
        f"\n{meta}\n"
        f"Previous Prediction and Justification:\n\tPrediction:{prediction}\n\tJustification:{justification}\n\n"
        f"The Synthesizer has identified key areas where perspectives differ: '{feedback}'.\n\n"
        "Reflect on your previous prediction in light of this feedback. "
        "If you believe your prediction should change, provide the new prediction and justification. "
        "If your prediction remains the same, explain why."
    )


def finalizer_user(claim: str, checkers: list[dict], language: str) -> str:
    if language == "zh":
        lines = [f"请就该主张的真实性做出最终决定。\n\n主张:{claim}"]
        for index, checker in enumerate(checkers, start=1):
            lines.append(
                f"事实核查员{index}的结果:\n\t预测:{checker.get('prediction')}\n\t理由:{checker.get('justification')}"
            )
        return "\n".join(lines) + "\n\n"
    lines = [f"Please make the final decision on the authenticity of the claim\n\nClaim:{claim}"]
    for index, checker in enumerate(checkers, start=1):
        lines.append(
            f"Result of Fact Checker {index}:\n\tPrediction:{checker.get('prediction')}\n\tJustification:{checker.get('justification')}"
        )
    return "\n".join(lines) + "\n\n"


def normalized_predictions(checkers: list[dict], label_space) -> list[str]:
    found = []
    for checker in checkers:
        label = find_label(checker.get("prediction"), label_space)
        if label:
            found.append(label)
    return found
