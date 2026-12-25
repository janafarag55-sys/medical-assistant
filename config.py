"""Settings used by the whole project. Secrets come from the .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_MODELS = [m.strip() for m in os.getenv(
    "GROQ_MODELS", "openai/gpt-oss-20b,openai/gpt-oss-120b").split(",") if m.strip()]
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "").strip()
NCBI_API_KEY = os.getenv("NCBI_API_KEY", "").strip()

CACHE_DIR = ROOT / ".cache"
WEIGHTS = ROOT / "weights" / "resnet18_pneumonia.pt"
RESULTS = ROOT / "results"
RANGES_CSV = ROOT / "data" / "reference_ranges.csv"
CASES_JSON = ROOT / "data" / "cases.json"
IMAGES_DIR = ROOT / "data" / "images"

MAX_RECHECKS = 1          # how many times the verifier may ask for a second look
UNCERTAIN_LOW, UNCERTAIN_HIGH = 0.35, 0.65   # CNN probabilities in this band = "uncertain"
GROQ_CALLS_PER_MINUTE = 10

DISCLAIMER = ("Educational prototype only. This is not a medical diagnosis. "
              "Use public or synthetic data, never real patient records.")
