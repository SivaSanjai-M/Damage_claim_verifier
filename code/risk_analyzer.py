import logging
import pandas as pd

logger = logging.getLogger("damage_claim_verifier.risk_analyzer")

def analyze_risk(user_id: str, image_analyses: list, user_history_df: pd.DataFrame) -> list:
    """
    Analyzes historical claim behavior and image metadata to identify potential risk flags.
    """
    logger.info(f"Analyzing risk flags for user: {user_id}")
    risk_flags = []
    
    # 1. Look up user in user_history_df
    user_row = user_history_df[user_history_df["user_id"] == user_id]
    
    if not user_row.empty:
        row = user_row.iloc[0]
        history_flags = str(row.get("history_flags", "")).lower()
        
        try:
            rejected = int(row.get("rejected_claim", 0))
        except (ValueError, TypeError):
            rejected = 0
            
        try:
            accepted = int(row.get("accept_claim", 0))
        except (ValueError, TypeError):
            accepted = 0
            
        try:
            last_90_days = int(row.get("last_90_days_claim_count", 0))
        except (ValueError, TypeError):
            last_90_days = 0
            
        # Risk condition check
        is_history_risk = False
        if "user_history_risk" in history_flags:
            is_history_risk = True
        elif rejected > accepted:
            is_history_risk = True
        elif last_90_days >= 3 and rejected > 0:
            is_history_risk = True
            
        if is_history_risk:
            risk_flags.append("user_history_risk")
            logger.info(f"User {user_id} flagged with user_history_risk.")
    else:
        logger.info(f"User {user_id} not found in user history database.")
        
    # 2. Collect all quality_flags from all image_analyses
    has_manipulation = False
    for analysis in image_analyses:
        # Ignore errors in analyses
        if "error" in analysis:
            continue
            
        q_flags = analysis.get("quality_flags", [])
        for flag in q_flags:
            if flag != "none" and flag:
                risk_flags.append(flag)
                if flag == "possible_manipulation":
                    has_manipulation = True
                    
    # 3. Add manual review if possible manipulation detected
    if has_manipulation:
        risk_flags.append("manual_review_required")
        logger.warning(f"Possible manipulation detected for user {user_id}; flagging for manual review.")
        
    # 4. Combine all flags, deduplicate
    deduped_flags = sorted(list(set(risk_flags)))
    
    # 5. Return list of flag strings (or ["none"] if empty)
    if not deduped_flags:
        deduped_flags = ["none"]
        
    logger.info(f"Identified risk flags for {user_id}: {deduped_flags}")
    return deduped_flags
