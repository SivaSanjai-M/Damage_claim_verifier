import logging
import pandas as pd

logger = logging.getLogger("damage_claim_verifier.evidence_checker")

def check_evidence(claim_object: str, issue_type: str, 
                   image_analyses: list, evidence_df: pd.DataFrame) -> dict:
    """
    Checks if the submitted image analyses meet the evidence standards for the claim.
    """
    logger.info(f"Checking evidence for {claim_object} with issue {issue_type}")
    
    # Issue family mapping
    issue_family_mapping = {
        "dent": "dent or scratch",
        "scratch": "dent or scratch", 
        "crack": "crack, broken, or missing part",
        "glass_shatter": "crack, broken, or missing part",
        "broken_part": "crack, broken, or missing part",
        "missing_part": "crack, broken, or missing part",
        "torn_packaging": "crushed, torn, or seal damage",
        "crushed_packaging": "crushed, torn, or seal damage",
        "water_damage": "water, stain, or label damage",
        "stain": "water, stain, or label damage"
    }
    
    family = issue_family_mapping.get(issue_type.lower())
    
    # 1. Look up relevant requirements from evidence_df
    if not family:
        logger.warning(f"No issue family found for issue_type: {issue_type}")
        return {
            "evidence_standard_met": False,
            "evidence_standard_met_reason": f"Unknown or unmapped issue type: {issue_type}",
            "best_evidence_image_id": "none"
        }
        
    matching_rows = evidence_df[
        ((evidence_df["claim_object"].str.lower() == claim_object.lower()) | 
         (evidence_df["claim_object"].str.lower() == "all")) & 
        (evidence_df["applies_to"].str.lower() == family.lower())
    ]
    
    if matching_rows.empty:
        logger.warning(
            "No matching evidence requirements for object=%s family=%s",
            claim_object,
            family,
        )
        requirement_desc = "Standard visual inspection required."
    else:
        row0 = matching_rows.iloc[0]
        requirement_desc = row0.get(
            "minimum_image_evidence",
            row0.get("evidence_standard_description", "Standard verification required."),
        )
        
    # 2. Check image analyses
    # For each image analysis:
    # - claimed_part_visible is True
    # - object_visible is True
    # - No disqualifying quality flags (wrong_angle, damage_not_visible)
    disqualifiers = {"wrong_angle", "damage_not_visible"}
    
    best_evidence_image_id = "none"
    evidence_standard_met = False
    reasons = []
    
    for analysis in image_analyses:
        img_id = analysis.get("image_id", "unknown")
        
        # Check if there is an error in the image analysis
        if "error" in analysis:
            reasons.append(f"Image {img_id} failed: {analysis['error']}")
            continue
            
        object_vis = analysis.get("object_visible", False)
        part_vis = analysis.get("claimed_part_visible", False)
        q_flags = set(analysis.get("quality_flags", []))
        
        has_disqualifier = len(q_flags & disqualifiers) > 0
        
        if not object_vis:
            reasons.append(f"Image {img_id}: claimed object '{claim_object}' not visible.")
        elif not part_vis:
            reasons.append(f"Image {img_id}: claimed part not visible.")
        elif has_disqualifier:
            disq_found = list(q_flags & disqualifiers)
            reasons.append(f"Image {img_id}: has disqualifying flags: {', '.join(disq_found)}.")
        else:
            # Passes all checks!
            evidence_standard_met = True
            best_evidence_image_id = img_id
            break
            
    if evidence_standard_met:
        reason = f"Met standard: {requirement_desc} Verified in image {best_evidence_image_id}."
    else:
        # Construct summary of why standard was not met
        if reasons:
            reason = f"Failed to meet standard: {'; '.join(reasons)}"
        else:
            reason = "Failed to meet standard: No valid images provided."
            
    # Keep reason short as requested
    if len(reason) > 100:
        reason = reason[:97] + "..."
        
    logger.info(f"Evidence standard check result: met={evidence_standard_met}, reason='{reason}'")
    return {
        "evidence_standard_met": evidence_standard_met,
        "evidence_standard_met_reason": reason,
        "best_evidence_image_id": best_evidence_image_id
    }
