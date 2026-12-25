"""CLINICAL AGENT: turns free text into a list of symptoms, then scores them with clear rules."""
import re

from tools.knowledge import retrieve_knowledge
from tools.llm import ask_json

# symptom -> (points, words that mean it)
SYMPTOMS = {
    "fever": (1, ["fever", "febrile", "high temperature"]),
    "cough": (1, ["cough", "coughing"]),
    "sputum": (1, ["sputum", "phlegm", "productive cough"]),
    "breathing difficulty": (2, ["shortness of breath", "short of breath", "breathless",
                                 "difficulty breathing", "trouble breathing", "fast breathing",
                                 "rapid breathing"]),
    "chest pain": (1, ["chest pain", "pain when breathing"]),
    "chills": (1, ["chills", "shivering"]),
}
RED_FLAGS = ["blue lips", "bluish lips", "confused", "confusion", "very drowsy", "cannot wake",
             "severe difficulty breathing", "struggling to breathe", "coughing blood",
             "coughing up blood", "seizure"]
RISKS = ["asthma", "lung disease", "diabetes", "sickle cell", "heart failure", "recent cold", "recent flu"]
NEGATION = re.compile(r"\b(no|not|without|denies|denied|never|nor)\b")


ALL_WORDS = sorted({w for _, words in SYMPTOMS.values() for w in words}, key=len, reverse=True)
# text that holds nothing except symptom names, "and", "or", "any"
ONLY_SYMPTOMS = re.compile(rf"\s*(?:(?:and|or|any|{'|'.join(ALL_WORDS)})\b\s*)+")


def phrases(text):
    """Split the text into (phrase, negated_from_before).

    A "no" normally ends at the comma: "no fever, cough for 3 days" means there IS a cough.
    It continues only through a plain list: "denies fever, cough or chest pain".
    """
    for sentence in re.split(r"[.;!?\n]|\bbut\b|\bhowever\b", text.lower()):
        negated = False
        for phrase in re.split(r",|\band (?=has\b|now\b)", sentence):
            negated = negated and bool(ONLY_SYMPTOMS.fullmatch(phrase))
            yield phrase, negated
            negated = negated or bool(NEGATION.search(phrase))


def mentioned(word, text):
    """True if the patient has it: the word appears and no "no / denies / without" applies to it."""
    return any(not negated and not NEGATION.search(phrase[:match.start()])
               for phrase, negated in phrases(text)
               for match in re.finditer(rf"\b{re.escape(word)}\b", phrase))


def by_rules(text):
    return [name for name, (_, words) in SYMPTOMS.items() if any(mentioned(w, text) for w in words)]


def suspicion(symptoms):
    points = sum(SYMPTOMS[s][0] for s in symptoms)
    return "high" if points >= 3 else "medium" if points == 2 else "low"


def clinical_agent(state):
    text = state["symptoms"]
    reply = ask_json(
        "Extract symptoms from a synthetic patient note. List only symptoms the patient HAS, not denied "
        f"ones. Choose symptoms from: {', '.join(SYMPTOMS)}. JSON: "
        '{"symptoms": [], "history": "relevant history or empty", "duration": "or empty"}', text)
    if reply and isinstance(reply.get("symptoms"), list):
        symptoms = [s for s in SYMPTOMS if s in [str(x).lower() for x in reply["symptoms"]]]
        source = "LLM"
    else:
        reply, symptoms, source = {}, by_rules(text), "keyword rules"
    result = {"symptoms": symptoms, "history": str(reply.get("history") or ""),
              "duration": str(reply.get("duration") or ""), "suspicion": suspicion(symptoms),
              "red_flags": [w for w in RED_FLAGS if mentioned(w, text)], "source": source,
              "knowledge": retrieve_knowledge(symptoms + [r for r in RISKS if mentioned(r, text)])}
    return {"clinical_result": result,
            "trace": [f"Clinical agent ({source}): {', '.join(symptoms) or 'no listed symptoms'}; "
                      f"suspicion {result['suspicion']}."]}
