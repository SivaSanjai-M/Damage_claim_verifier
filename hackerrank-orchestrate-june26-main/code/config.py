import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve repo root (parent of code/) so paths work regardless of cwd
REPO_ROOT = Path(__file__).resolve().parent.parent

# Load secrets from code/.env first, then repo-root .env
load_dotenv(REPO_ROOT / "code" / ".env")
load_dotenv(REPO_ROOT / ".env")

# API keys (Anthropic is used for all LLM/VLM calls)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# Model configurations
VLM_MODEL = "claude-sonnet-4-6"
TEXT_MODEL = "claude-sonnet-4-6"

# Quality checks
BLUR_THRESHOLD = 100.0
MIN_RESOLUTION = (100, 100)

# Retries
MAX_RETRIES = 3
RETRY_BACKOFF = 2

# Dataset paths (absolute, rooted at repo)
INPUT_CSV = str(REPO_ROOT / "dataset" / "claims.csv")
OUTPUT_CSV = str(REPO_ROOT / "output.csv")
USER_HISTORY_CSV = str(REPO_ROOT / "dataset" / "user_history.csv")
EVIDENCE_CSV = str(REPO_ROOT / "dataset" / "evidence_requirements.csv")
IMAGE_BASE_PATH = str(REPO_ROOT / "dataset") + os.sep
LOG_FILE = str(REPO_ROOT / "pipeline.log")
