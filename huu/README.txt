Huu — baseline, diagnostics, injected datasets
================================================

The standard library is enough. Set OPENAI_API_KEY before any live model run.
gpt-4o-mini is the default. Temperature defaults to 0 so reruns hit cache/llm/.

python -m huu prepare
python -m huu inject --dataset all --split test
python -m huu diagnose --dataset all --split test
python -m huu handoff
python -m huu handoff --run
python -m huu reproduce --dataset RAWFC --split test --stage all
python -m huu reproduce --dataset RAWFC --split test --k 1
python -m huu evaluate predictions/original/RAWFC_test.jsonl predictions/injected_k1/RAWFC_test.jsonl

Official prompts are read from third_party/DelphiAgent/prompt.
LIAR-RAW uses those personalities with the six PolitiFact labels and 4 rounds.
RAWFC uses 3 rounds. WeiboEval uses the Chinese prompts and 3 rounds.

Cache files live in cache/original/{dataset}/{split}/{claim_id}.json.
Prediction rows for the shared evaluation script are JSONL with claim_id, gold, pred, dataset.
