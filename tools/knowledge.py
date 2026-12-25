"""TOOL 5: retrieve_knowledge. Finds short background notes in data/knowledge.json."""
import json
import time

import config
from tools.common import log_call


def retrieve_knowledge(words, limit=3):
    """words: symptoms and history found by the clinical agent. Best matches come first."""
    start = time.time()
    notes = json.loads((config.ROOT / "data" / "knowledge.json").read_text(encoding="utf-8"))
    scored = [(len(set(note["when"]) & set(words)), note) for note in notes]
    found = [note for score, note in sorted(scored, key=lambda x: -x[0]) if score][:limit]
    log_call("retrieve_knowledge", True, time.time() - start)
    return found
