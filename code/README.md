# Damage Claim Verification System

A complete end-to-end multi-modal pipeline that verifies insurance claims for damaged items (cars, laptops, and packages) using conversation text analysis, image checks, history flags, and evidence validation.

## Directory Structure

```text
damage_claim_verifier/
├── code/
│   ├── main.py                    # Entry point: processes claims.csv → writes output.csv
│   ├── config.py                  # Model names, thresholds, paths
│   ├── claim_parser.py            # Extract issue_type + object_part from conversation
│   ├── image_analyzer.py          # Per-image VLM analysis + quality checks
│   ├── evidence_checker.py        # Check evidence_requirements.csv rules
│   ├── risk_analyzer.py           # User history + image quality risk flags
│   ├── decision_maker.py          # Final aggregation → claim_status
│   ├── utils.py                   # CSV I/O, image loading, retry logic, logging, API client
│   ├── requirements.txt           # Python dependencies
│   ├── .env.example               # API key template
│   ├── README.md                  # This file
│   └── evaluation/
│       ├── main.py                # Evaluation script
│       └── evaluation_report.md   # Performance report template
└── dataset/
    ├── claims.csv                 # Raw claims list
    ├── sample_claims.csv          # Evaluation ground truth
    ├── user_history.csv           # Historical user profiles
    ├── evidence_requirements.csv  # Compliance requirements database
    └── images/
        └── test/                  # Test image directory
```

## Features

1. **Multilingual Parsing**: Uses Claude text parsing to map user claim conversations to structured issue types and object parts.
2. **Hybrid Image Checks**: Combines local OpenCV checks (Laplacian variance blur check and resolution validation) with visual analysis from Claude's Vision API.
3. **Evidence Compliance**: Filters and cross-checks claims against the rules in `evidence_requirements.csv` using mapped issue families.
4. **Adverse Risk Profiling**: Detects repeat claimants, historical rejection ratios, image manipulation indicators, and user bypass attempts.
5. **Robust Architecture**:
   - Anthropic SDK integration with exponential backoff retry.
   - **Mock API Fallback Mode**: Runs entirely offline if `ANTHROPIC_API_KEY` is not set, generating rule-based mock responses for easy testing and development.
   - Detailed pipeline logging in `pipeline.log`.

## Setup

1. **Install Python Packages**:
   ```bash
   pip install -r code/requirements.txt
   ```

2. **Configure API Keys (Optional)**:
   Copy `code/.env.example` to `code/.env` and insert your `ANTHROPIC_API_KEY`.
   ```bash
   cp code/.env.example code/.env
   # Edit .env with your key. If left blank, the pipeline will run in Mock mode.
   ```

3. **Generate Sample Data**:
   Run the test data generator to synthesize datasets and mock images:
   ```bash
   python generate_test_data.py
   ```

## Execution

### Run Pipeline
To process the claims dataset and write to the 14-column `output.csv`:
```bash
python code/main.py --input dataset/claims.csv --output output.csv
```

### Run Evaluation
To compare the predicted `output.csv` with the ground truth dataset and print metrics:
```bash
python code/evaluation/main.py --predicted output.csv --ground_truth dataset/sample_claims.csv
```
