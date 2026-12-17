"""Runtime settings, all overridable by environment variable."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODEL = os.getenv("PETITION_MODEL", "granite4:3b")
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
POLICY_FILE = Path(os.getenv("PETITION_POLICIES", ROOT / "data" / "policies.json"))
VAR_DIR = Path(os.getenv("PETITION_VAR_DIR", ROOT / "var"))

MAX_AUTO_REVISIONS = 2
WORD_LIMIT = 90  # a memo must be strictly under this
