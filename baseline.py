"""SINGLE-AGENT BASELINE: one multimodal prompt does everything. Used only for comparison."""
import time

from tools.common import start_log
from tools.image_model import png_bytes
from tools.lab_tools import load_ranges
from tools.llm import ask_gemini

PROMPT = """You are an educational medical assistant (synthetic data, not a diagnosis).
Look at the chest X-ray (if given), symptoms and lab values. JSON:
{{"assessment": "consistent with pneumonia" or "no clear signs of pneumonia" or "abstain",
  "lab_flags": {{"test name": "low" or "normal" or "high"}},
  "summary": "3 to 5 sentences",
  "citations": [{{"pmid": "...", "title": "..."}}]}}
Use "abstain" if information is missing or the sources disagree. Give up to 3 PubMed citations.
Image given: {image}
Symptoms: {symptoms}
Lab values: {labs}
Reference ranges:
{ranges}"""


def run_baseline(image=None, symptoms="", labs=None):
    calls, start = start_log(), time.time()
    prompt = PROMPT.format(image="yes" if image else "no", symptoms=symptoms or "not provided",
                           labs=labs or "not provided", ranges=load_ranges().to_csv(index=False))
    answer = ask_gemini(prompt, png_bytes(image) if image else None)
    return {"answer": answer, "calls": calls, "seconds": time.time() - start}
