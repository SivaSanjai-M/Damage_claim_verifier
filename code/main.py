"""Entry point: reads claims.csv and writes output.csv with 14 prediction columns."""

import argparse
import logging
import sys

import pandas as pd

from config import (
    EVIDENCE_CSV,
    IMAGE_BASE_PATH,
    INPUT_CSV,
    OUTPUT_CSV,
    USER_HISTORY_CSV,
)
from claim_parser import parse_claim
from decision_maker import make_decision
from evidence_checker import check_evidence
from image_analyzer import analyze_image
from risk_analyzer import analyze_risk
from utils import get_image_id, load_csv, save_csv, setup_logging


def process_claim(row, user_history_df, evidence_df):
    """Process one claim row and return the 14-column output dict."""
    user_id = row["user_id"]
    image_paths_raw = row["image_paths"]
    user_claim = row["user_claim"]
    claim_object = row["claim_object"]

    image_paths = [p.strip() for p in str(image_paths_raw).split(";") if p.strip()]

    parsed = parse_claim(user_claim, claim_object)
    issue_type = parsed.get("issue_type", "unknown")
    object_part = parsed.get("object_part", "unknown")

    image_analyses = []
    valid_images = []
    for img_path in image_paths:
        full_path = IMAGE_BASE_PATH + img_path
        try:
            analysis = analyze_image(full_path, claim_object, issue_type, object_part)
            image_analyses.append(analysis)
            if analysis.get("object_visible") and analysis.get("valid", True):
                valid_images.append(get_image_id(img_path))
        except Exception as exc:
            logging.error("Image analysis failed for %s: %s", img_path, exc)
            image_analyses.append(
                {
                    "image_id": get_image_id(img_path),
                    "error": str(exc),
                    "quality_flags": ["damage_not_visible"],
                    "object_visible": False,
                    "claimed_part_visible": False,
                    "damage_visible": False,
                    "severity": "unknown",
                }
            )

    valid_image = len(valid_images) > 0

    evidence_result = check_evidence(
        claim_object, issue_type, image_analyses, evidence_df
    )
    risk_flags = analyze_risk(user_id, image_analyses, user_history_df)

    if parsed.get("text_instruction_present"):
        if "text_instruction_present" not in risk_flags:
            if "none" in risk_flags:
                risk_flags.remove("none")
            risk_flags.append("text_instruction_present")
    if not risk_flags:
        risk_flags = ["none"]

    decision = make_decision(
        parsed, image_analyses, evidence_result, risk_flags, user_claim, claim_object
    )

    supporting_ids = decision.get("supporting_image_ids", [])
    if not isinstance(supporting_ids, list):
        supporting_ids = [supporting_ids] if supporting_ids else []

    return {
        "user_id": user_id,
        "image_paths": image_paths_raw,
        "user_claim": user_claim,
        "claim_object": claim_object,
        "evidence_standard_met": evidence_result["evidence_standard_met"],
        "evidence_standard_met_reason": evidence_result["evidence_standard_met_reason"],
        "risk_flags": ";".join(risk_flags) if risk_flags != ["none"] else "none",
        "issue_type": decision.get("final_issue_type", issue_type),
        "object_part": decision.get("final_object_part", object_part),
        "claim_status": decision["claim_status"],
        "claim_status_justification": decision["claim_status_justification"],
        "supporting_image_ids": ";".join(supporting_ids) if supporting_ids else "none",
        "valid_image": valid_image,
        "severity": decision.get("final_severity", "unknown"),
    }


def main():
    setup_logging()
    logger = logging.getLogger("damage_claim_verifier.main")

    parser = argparse.ArgumentParser(
        description="Multi-modal damage claim verification pipeline"
    )
    parser.add_argument("--input", default=INPUT_CSV, help="Path to input claims CSV")
    parser.add_argument("--output", default=OUTPUT_CSV, help="Path to output CSV")
    args = parser.parse_args()

    logger.info("Starting pipeline. Input: %s, Output: %s", args.input, args.output)

    try:
        claims_df = load_csv(args.input)
        user_history_df = load_csv(USER_HISTORY_CSV)
        evidence_df = load_csv(EVIDENCE_CSV)
    except Exception as exc:
        logger.critical("Failed to load input CSV files: %s", exc)
        sys.exit(1)

    results = []
    for idx, row in claims_df.iterrows():
        user_id = row.get("user_id", f"unknown_idx_{idx}")
        logger.info("Processing claim %s/%s: %s", idx + 1, len(claims_df), user_id)
        try:
            results.append(process_claim(row, user_history_df, evidence_df))
        except Exception as exc:
            logger.error("Failed to process claim index %s: %s", idx, exc)
            results.append(
                {
                    "user_id": user_id,
                    "image_paths": row.get("image_paths", ""),
                    "user_claim": row.get("user_claim", ""),
                    "claim_object": row.get("claim_object", ""),
                    "evidence_standard_met": False,
                    "evidence_standard_met_reason": f"processing_error: {exc}",
                    "risk_flags": "none",
                    "issue_type": "unknown",
                    "object_part": "unknown",
                    "claim_status": "not_enough_information",
                    "claim_status_justification": "System error occurred during claim processing.",
                    "supporting_image_ids": "none",
                    "valid_image": False,
                    "severity": "unknown",
                }
            )

    columns_order = [
        "user_id",
        "image_paths",
        "user_claim",
        "claim_object",
        "evidence_standard_met",
        "evidence_standard_met_reason",
        "risk_flags",
        "issue_type",
        "object_part",
        "claim_status",
        "claim_status_justification",
        "supporting_image_ids",
        "valid_image",
        "severity",
    ]

    output_df = pd.DataFrame(results).reindex(columns=columns_order)

    try:
        save_csv(output_df, args.output)
        logger.info("Pipeline finished. Wrote %s rows to %s", len(results), args.output)
    except Exception as exc:
        logger.critical("Failed to save output CSV to %s: %s", args.output, exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
