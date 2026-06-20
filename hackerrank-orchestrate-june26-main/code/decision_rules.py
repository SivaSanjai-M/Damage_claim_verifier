"""Rule-based final decision when Claude API is unavailable."""

import logging

logger = logging.getLogger("damage_claim_verifier.decision_maker")


def rule_based_decision(
    parsed_claim: dict,
    image_analyses: list,
    evidence_result: dict,
    risk_flags: list,
) -> dict:
    """
    Deterministic adjudication from image analyses and evidence checks.
    Used as fallback when the Claude API is unavailable.
    """
    issue_type = parsed_claim.get("issue_type", "unknown")
    object_part = parsed_claim.get("object_part", "unknown")
    claimed_parts = set(str(object_part).lower().split(";"))

    supporting_ids = []
    contradicting = False
    best_severity = "unknown"
    severity_rank = {"none": 0, "low": 1, "medium": 2, "high": 3, "unknown": -1}

    for img in image_analyses:
        if img.get("error"):
            continue

        img_id = img.get("image_id", "unknown")
        flags = set(img.get("quality_flags", []))
        detected_issue = str(img.get("detected_issue_type", "unknown")).lower()
        detected_part = str(img.get("detected_object_part", "unknown")).lower()

        if flags & {"wrong_object", "wrong_object_part", "claim_mismatch"}:
            contradicting = True

        if not img.get("object_visible") or not img.get("claimed_part_visible"):
            continue

        if img.get("damage_visible") is False and detected_issue in ("none", "unknown"):
            contradicting = True
            continue

        if detected_part != "unknown" and claimed_parts != {"unknown"}:
            detected_parts = set(detected_part.split(";"))
            if not (detected_parts & claimed_parts) and "body" not in claimed_parts:
                if "wrong_angle" in flags or "wrong_object_part" in flags:
                    contradicting = True
                    continue

        if detected_issue not in ("unknown", "none") and issue_type not in ("unknown", "none"):
            if detected_issue != issue_type and detected_issue not in (issue_type,):
                # Allow related families
                related = {
                    ("dent", "scratch"),
                    ("crack", "glass_shatter", "broken_part"),
                    ("torn_packaging", "crushed_packaging"),
                    ("water_damage", "stain"),
                }
                related_ok = any(
                    issue_type in group and detected_issue in group for group in related
                )
                if not related_ok:
                    contradicting = True
                    continue

        if img.get("damage_visible") or detected_issue not in ("none", "unknown"):
            supporting_ids.append(img_id)
            sev = str(img.get("severity", "unknown")).lower()
            if severity_rank.get(sev, -1) > severity_rank.get(best_severity, -1):
                best_severity = sev

    if not evidence_result.get("evidence_standard_met"):
        justification = (
            f"Evidence standard not met: {evidence_result.get('evidence_standard_met_reason', 'insufficient images')}."
        )
        return {
            "claim_status": "not_enough_information",
            "claim_status_justification": justification,
            "supporting_image_ids": [],
            "final_issue_type": issue_type,
            "final_object_part": object_part,
            "final_severity": "unknown",
        }

    if contradicting and not supporting_ids:
        return {
            "claim_status": "contradicted",
            "claim_status_justification": (
                "Submitted images do not align with the claimed damage or show no visible damage "
                f"on the claimed part ({object_part})."
            ),
            "supporting_image_ids": [],
            "final_issue_type": issue_type,
            "final_object_part": object_part,
            "final_severity": "none",
        }

    if supporting_ids:
        ids_str = ", ".join(supporting_ids[:3])
        return {
            "claim_status": "supported",
            "claim_status_justification": (
                f"Image(s) {ids_str} show visible damage consistent with the claimed "
                f"{issue_type} on {object_part}."
            ),
            "supporting_image_ids": supporting_ids,
            "final_issue_type": issue_type,
            "final_object_part": object_part,
            "final_severity": best_severity if best_severity != "unknown" else "medium",
        }

    return {
        "claim_status": "not_enough_information",
        "claim_status_justification": (
            "Images do not provide enough clear evidence to verify or contradict the claim."
        ),
        "supporting_image_ids": [],
        "final_issue_type": issue_type,
        "final_object_part": object_part,
        "final_severity": "unknown",
    }
