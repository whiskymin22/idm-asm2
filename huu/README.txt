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

Optional hybrid sensitivity run (separate from the GPT-only baseline)
------------------------------------------------------------------
Requires test extraction ZIPs in cache/extract_test/ and the corresponding
RAWFC and LIAR-RAW raw test splits in data/raw/. WeiboEval has no gaps.
Run from the repository root with uv and Python 3.13. Download the public
model once, then run offline. Neither step needs an OpenAI key.

export UV_CACHE_DIR="$PWD/cache/uv" HF_HOME="$PWD/cache/hf" HF_HUB_DISABLE_XET=1
uv run --no-project --python 3.13 --with huggingface-hub==0.36.0 --with onnxruntime==1.22.1 --with tokenizers==0.22.1 --with numpy==2.3.4 python -c 'from huggingface_hub import snapshot_download; from huu.hybrid import MODEL, REVISION; snapshot_download(MODEL, revision=REVISION, allow_patterns=["onnx/model.onnx","tokenizer.json"])'
uv run --offline --no-project --python 3.13 --with huggingface-hub==0.36.0 --with onnxruntime==1.22.1 --with tokenizers==0.22.1 --with numpy==2.3.4 python -m huu.hybrid

Only manifest gaps marked content_filter are processed. This cache status
does not distinguish refusals from filter stops. MiniLM ranks the raw
dataset's sentences by claim cosine, without gold labels. The fixed 0.40
cutoff is a retrieval heuristic, not a calibrated probability or verdict.
Up to three distinct matches are copied in source order. No match means
have_evidence=false and empty evidence. No model response is reconstructed.

cache/hybrid/ contains full replacement ZIPs and per-report audit JSON.
Offsets are zero-based Python character slices [start:end] of report content.
Keep the original ZIPs for the baseline. Unpack hybrid ZIPs separately for
ledger construction; use the same input variant for all systems compared.
