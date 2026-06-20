import os
import logging
import sys
from pathlib import Path

# Add 'code' directory to sys.path
sys.path.append(str(Path(__file__).resolve().parent))

from config import VLM_MODEL
from utils import (
    check_image_quality,
    load_image_as_base64,
    call_claude_api,
    parse_json_response,
    get_image_id
)

logger = logging.getLogger("damage_claim_verifier.image_analyzer")

def analyze_image(image_path: str, claim_object: str, 
                  claimed_issue: str, claimed_part: str) -> dict:
    """
    Analyzes a claim image using OpenCV quality checks and the Claude Vision API.
    """
    img_id = get_image_id(image_path)
    logger.info(f"Analyzing image: {image_path} (ID: {img_id})")
    
    # Handle missing images gracefully
    if not os.path.exists(image_path):
        logger.warning(f"Image not found at {image_path}. Returning fallback dict.")
        return {
            "image_id": img_id,
            "valid": False,
            "error": "file_not_found",
            "quality_flags": ["damage_not_visible"],
            "detected_issue_type": "unknown",
            "detected_object_part": "unknown",
            "severity": "unknown",
            "object_visible": False,
            "claimed_part_visible": False,
            "damage_visible": False,
            "analysis_notes": "Image file not found."
        }
        
    # Step 1: Quality check using OpenCV
    opencv_flags = []
    try:
        quality = check_image_quality(image_path)
        if quality.get("is_blurry"):
            opencv_flags.append("blurry_image")
            logger.info(f"Image {img_id} detected as blurry (score: {quality.get('blur_score'):.2f})")
        if quality.get("is_low_resolution"):
            # Not in strict VLM quality_flags list, but good to know/log
            logger.info(f"Image {img_id} has low resolution ({quality.get('width')}x{quality.get('height')})")
    except Exception as e:
        logger.error(f"OpenCV quality check failed for {image_path}: {e}")
        opencv_flags.append("damage_not_visible") # Fallback quality flag
        
    # Step 2: Claude Vision API call
    try:
        # Load and encode image
        base64_data, media_type = load_image_as_base64(image_path)
        
        system_prompt = f"""You are a visual damage assessor for insurance claims.
Analyze the submitted image and return ONLY valid JSON:
{{
  "detected_issue_type": "<from allowed issue_type list or unknown>",
  "detected_object_part": "<specific part visible or unknown>",
  "severity": "<none|low|medium|high|unknown>",
  "object_visible": <true|false>,
  "claimed_part_visible": <true|false>,
  "damage_visible": <true|false>,
  "quality_flags": ["<from: blurry_image|wrong_angle|low_light_or_glare|cropped_or_obstructed|damage_not_visible|possible_manipulation|non_original_image|text_instruction_present>"],
  "analysis_notes": "<brief description of what is visible>"
}}

Allowed issue_types: dent, scratch, crack, glass_shatter, broken_part, missing_part, torn_packaging, crushed_packaging, water_damage, stain, none, unknown.

The claimed object is: {claim_object}
The claimed issue is: {claimed_issue}
The claimed part is: {claimed_part}
Assess whether the image supports, contradicts, or cannot determine this claim.
"""
        
        # Include image ID in the prompt so the mock system can detect it
        user_prompt = f"[Image ID: {img_id}] Analyze the attached image for claimed {claimed_part} {claimed_issue}."
        
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": base64_data
                        }
                    },
                    {
                        "type": "text",
                        "text": user_prompt
                    }
                ]
            }
        ]
        
        # Call API
        raw_response = call_claude_api(messages, model=VLM_MODEL)
        vlm_result = parse_json_response(raw_response)
        
    except Exception as e:
        logger.error(f"Claude Vision API call failed for {image_path}: {e}")
        # Fallback dictionary if VLM fails
        vlm_result = {
            "detected_issue_type": "unknown",
            "detected_object_part": "unknown",
            "severity": "unknown",
            "object_visible": True,
            "claimed_part_visible": True,
            "damage_visible": True,
            "quality_flags": [],
            "analysis_notes": f"VLM analysis failed: {str(e)}"
        }

    # Step 3: Merge quality flags from OpenCV + VLM response
    vlm_flags = vlm_result.get("quality_flags", [])
    if not isinstance(vlm_flags, list):
        vlm_flags = [vlm_flags] if vlm_flags else []
        
    merged_flags = list(set(opencv_flags + vlm_flags))
    
    # Assemble and return full dict
    return {
        "image_id": img_id,
        "valid": True,
        "detected_issue_type": vlm_result.get("detected_issue_type", "unknown"),
        "detected_object_part": vlm_result.get("detected_object_part", "unknown"),
        "severity": vlm_result.get("severity", "unknown"),
        "object_visible": bool(vlm_result.get("object_visible", False)),
        "claimed_part_visible": bool(vlm_result.get("claimed_part_visible", False)),
        "damage_visible": bool(vlm_result.get("damage_visible", False)),
        "quality_flags": merged_flags,
        "analysis_notes": vlm_result.get("analysis_notes", "")
    }
