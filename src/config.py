"""Central configuration: paths, models, limits. Import this first."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DB_PATH = DATA_DIR / "olist.sqlite"
OUTPUT_DIR.mkdir(exist_ok=True)

# Secrets: .env in the repo root (gitignored). GEMINI_API_KEY is aliased to
# GOOGLE_API_KEY because langchain-google-genai requires the latter name.
load_dotenv(BASE_DIR / ".env")
if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

GROQ_MODEL = "llama-3.3-70b-versatile"
GEMINI_MODEL = "gemini-2.5-flash"

MAX_RETRIES = 3        # corrective regenerations per question
SANDBOX_TIMEOUT = 45   # seconds per execution
