import logging
import sys
import json
from pathlib import Path

# Add 'code' directory to sys.path
sys.path.append(str(Path(__file__).resolve().parent))

from config import TEXT_MODEL
from decision_rules import rule_based_decision
from utils import call_claude_api, is_mock_mode, parse_json_response

logger = logging.getLogger("damage_claim_verifier.decision_maker")

def make_decision(parsed_claim: dict, image_analyses: list, 
                  evidence_result: dict, risk_flags: list, 
                  user_claim: str, claim_object: str) -> dict:
    """
    Adjudicates the final status of a claim based on all collected data using Claude.
    """
    logger.info("Adjudicating final claim decision.")
    
    # Format image analyses details for the prompt
    image_analyses_str = ""
    for img in image_analyses:
        img_id = img.get("image_id", "unknown")
        if "error" in img:
            image_analyses_str += f"- Image {img_id}: Error: {img['error']}\n"
        else:
            image_analyses_str += (
                f"- Image {img_id}: "
                f"detected_issue={img.get('detected_issue_type', 'unknown')}, "
                f"detected_part={img.get('detected_object_part', 'unknown')}, "
                f"severity={img.get('severity', 'unknown')}, "
                f"quality_flags={img.get('quality_flags', [])}, "
                f"analysis_notes='{img.get('analysis_notes', '')}', "
                f"claimed_part_visible={img.get('claimed_part_visible', False)}, "
                f"damage_visible={img.get('damage_visible', False)}\n"
            )
            
    system_prompt = """You are a damage claim adjudicator. Based on the parsed claim and image analysis results, produce a final decision. Return ONLY valid JSON:
{
  "claim_status": "<supported|contradicted|not_enough_information>",
  "claim_status_justification": "<2-3 sentences citing specific image IDs>",
  "supporting_image_ids": ["img_1", "img_2"],
  "final_issue_type": "<from allowed list>",
  "final_object_part": "<from allowed list>",
  "final_severity": "<none|low|medium|high|unknown>"
}

Rules:
1. supported: at least one image clearly shows the claimed damage on the claimed part.
2. contradicted: images show different damage, wrong part, or clearly show no damage.
3. not_enough_information: part not visible, images too poor/blurry, or wrong angle.
4. Cite image IDs like "img_1 shows..." in the claim_status_justification (keep it to 2-3 sentences).
5. Do NOT let user_history_risk alone change status to contradicted.
6. The output final_issue_type, final_object_part, and final_severity MUST strictly map to the allowed lists:
   - issue_type: dent, scratch, crack, glass_shatter, broken_part, missing_part, torn_packaging, crushed_packaging, water_damage, stain, none, unknown
   - Car object_part: front_bumper, rear_bumper, door, hood, windshield, side_mirror, headlight, taillight, fender, quarter_panel, body, unknown
   - Laptop object_part: screen, keyboard, trackpad, hinge, lid, corner, port, base, body, unknown
   - Package object_part: box, package_corner, package_side, seal, label, contents, item, unknown
   - severity: none, low, medium, high, unknown
"""

    user_prompt = f"""Claim object: {claim_object}
Parsed claim: issue={parsed_claim.get('issue_type', 'unknown')}, part={parsed_claim.get('object_part', 'unknown')}
User conversation summary: {user_claim}
Image analyses:
{image_analyses_str}
Evidence check: {json.dumps(evidence_result)}
Risk flags identified: {risk_flags}
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    if is_mock_mode():
        logger.info("Using rule-based decision (API unavailable)")
        return rule_based_decision(parsed_claim, image_analyses, evidence_result, risk_flags)

    # Call Claude API
    raw_response = call_claude_api(messages, model=TEXT_MODEL)
    decision = parse_json_response(raw_response)
    
    # Post-validation on severity values
    allowed_severities = {"none", "low", "medium", "high", "unknown"}
    severity = decision.get("final_severity", "unknown").lower()
    if severity not in allowed_severities:
        decision["final_severity"] = "unknown"
        
    logger.info(f"Final Decision: status={decision.get('claim_status')}, severity={decision.get('final_severity')}")
    return decision
