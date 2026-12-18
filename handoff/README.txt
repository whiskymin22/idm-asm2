Huu early handoff
=================

sample_20_ids.json lists 20 test claims: 6 RAWFC, 6 LIAR-RAW, 8 WeiboEval.
sample_20_inputs.jsonl is those claims with their original reports, domains, and gold labels.
The draw is stratified by gold label and uses seed 42.

Extractor and verifier outputs for these 20 claims are in extraction_cache_20/.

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
