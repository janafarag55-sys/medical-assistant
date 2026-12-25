"""TOOL 4: validation functions. Plain rules, so the final decision never depends on an LLM's mood."""
import re

from tools.lab_tools import INFLAMMATION


def lab_signal(rows):
    """+1 a marker is high, -1 all checked markers are normal, 0 unclear, None nothing usable.

    A low marker is "unclear": for example, a low WBC does not speak against an infection.
    This is a simple project rule, not a clinical conclusion.
    """
    flags = [r["flag"] for r in rows if r["test"] in INFLAMMATION and r["flag"] in ("low", "normal", "high")]
    if not flags:
        return None
    if "high" in flags:
        return 1
    return 0 if "low" in flags else -1


def check_evidence(image, clinical, labs):
    """Compare the three sources. Returns status ok / conflict / insufficient, with reasons.

    Each source becomes a signal: +1 supports pneumonia, -1 speaks against it,
    0 unclear, None missing.
    """
    signals = {
        "image": {"pneumonia": 1, "normal": -1, "uncertain": 0}.get((image or {}).get("label")),
        "symptoms": {"high": 1, "medium": 0, "low": -1}.get((clinical or {}).get("suspicion")),
        "labs": lab_signal((labs or {}).get("rows", [])),
    }
    result = {"signals": signals, "assessment": None}

    if signals["image"] is None:
        return result | {"status": "insufficient", "reasons": ["No usable image finding."]}
    if signals["symptoms"] is None and signals["labs"] is None:
        return result | {"status": "insufficient",
                         "reasons": ["Only the image is available. Symptoms or lab values are needed too."]}

    reasons = []
    if signals["image"] == 0:
        reasons.append("The image finding is uncertain.")
    for source in ("symptoms", "labs"):
        if signals["image"] and signals[source] == -signals["image"]:
            reasons.append(f"The image and the {source} point in opposite directions.")
    if reasons:
        return result | {"status": "conflict", "reasons": reasons}

    agree = sum(signals[s] == signals["image"] for s in ("symptoms", "labs"))
    return result | {
        "status": "ok",
        "assessment": "consistent with pneumonia" if signals["image"] == 1 else "no clear signs of pneumonia",
        "uncertainty": {2: "low to moderate", 1: "moderate", 0: "high"}[agree],
        "reasons": [f"{agree} of 2 other sources agree with the image."]}


def validate_citations(text, evidence):
    """Return the PMIDs mentioned in the text that we never retrieved (they may be invented).

    This checks that a citation exists. It cannot check that the article supports the sentence.
    """
    allowed = {a["pmid"] for a in evidence}
    return sorted(set(re.findall(r"PMID:?\s*(\d+)", text)) - allowed)
