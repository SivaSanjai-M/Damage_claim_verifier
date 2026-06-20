# Damage Claim Verification — Evaluation Report

## Overview

This report documents pipeline performance on `dataset/sample_claims.csv` and operational characteristics for the full test set.

## Core Metrics

| Metric | Score |
| :--- | :--- |
| Claim Status Accuracy | _run evaluation to fill_ |
| Evidence Standard Accuracy | _run evaluation to fill_ |
| Issue Type Accuracy | _run evaluation to fill_ |
| Object Part Partial Accuracy | _run evaluation to fill_ |
| Severity Spearman Correlation | _run evaluation to fill_ |

## Operational Analysis

### Model calls (approximate)

| Stage | Calls per claim | Sample (20 claims) | Test (44 claims) |
| :--- | :--- | :--- | :--- |
| Claim parsing (text) | 1 | 20 | 44 |
| Image analysis (vision) | N images | ~30 | ~80 |
| Final decision (text) | 1 | 20 | 44 |
| **Total API calls** | 2 + N | ~70 | ~168 |

### Token usage (approximate, claude-sonnet-4-6)

| Stage | Input tokens (est.) | Output tokens (est.) |
| :--- | :--- | :--- |
| Claim parser | ~800 | ~150 |
| Image analyzer (per image) | ~1,500 + image | ~250 |
| Decision maker | ~1,200 | ~200 |

**Sample set estimate:** ~120K input / ~12K output tokens  
**Test set estimate:** ~280K input / ~28K output tokens

### Images processed

- Sample evaluation: ~30 images (`dataset/images/sample/`)
- Full test run: ~80 images (`dataset/images/test/`)

### Cost estimate (test set)

Assumptions (Sonnet-class pricing, illustrative):

- Input: $3 / 1M tokens
- Output: $15 / 1M tokens

Estimated test-set cost: **~$1.30–$2.00** (dominated by vision input tokens).

### Latency and rate limits

- Sequential per-claim processing with exponential backoff (`MAX_RETRIES=3`, `RETRY_BACKOFF=2`).
- Typical runtime without throttling: ~3–8 minutes for 44 claims (network dependent).
- Anthropic TPM/RPM limits may require throttling at scale; batching is not used because each claim depends on prior image results.
- Mock mode (no API key) runs offline for development; production requires `ANTHROPIC_API_KEY`.

### Retry and caching strategy

- All Claude calls wrapped in `retry_with_backoff`.
- OpenCV blur/resolution checks run locally before vision calls to attach quality flags.
- No response caching in v1 (future: cache by image hash + claim hash).

## How to reproduce

```bash
# Generate predictions on sample inputs (first 4 columns only)
python code/main.py --input dataset/sample_claims.csv --output sample_output.csv

# Evaluate
python code/evaluation/main.py \
  --predicted sample_output.csv \
  --ground_truth dataset/sample_claims.csv

# Full test submission
python code/main.py --input dataset/claims.csv --output output.csv
```
