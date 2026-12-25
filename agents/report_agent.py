"""REPORT AGENT: puts verified results together, or abstains."""
from tools.llm import ask_json
from tools.validation import validate_citations


def urgent_note(state):
    flags = list((state.get("clinical_result") or {}).get("red_flags", []))
    for row in (state.get("lab_result") or {}).get("rows", []):
        if row["test"] == "SpO2" and row["value"] is not None and row["value"] < 92:
            flags.append(f"SpO2 {row['value']:g}%")
    if flags:
        return (f"Warning signs in the input: {', '.join(flags)}. "
                "In real life this needs urgent medical care, whatever this tool says.")
    return ""


def _template(state):
    v = state["verification"]
    return (f"The findings are {v['assessment']}." if v["assessment"].startswith("consistent")
            else f"The inputs show {v['assessment']}.") + " " + " ".join(v["reasons"])


def report_agent(state):
    v, evidence = state["verification"], state.get("evidence") or []
    papers = "\n".join(f"PMID {a['pmid']}: {a['title']}. {a['abstract'][:500]}" for a in evidence)
    labs = [(r["test"], r["flag"]) for r in (state.get("lab_result") or {}).get("rows", [])]
    reply = ask_json(
        "Write a short educational summary (3 to 5 simple sentences). Use only the facts given. Do not "
        "diagnose or recommend treatment. Support general medical statements with the listed papers, written "
        'as (PMID 123). Never use any other PMID. Never put a PMID after the findings of this patient. JSON: {"summary": "..."}',
        f"Verified assessment: {v['assessment']}\nUncertainty: {v['uncertainty']}\n"
        f"Image: {state['image_result']['label']}. {state['image_result'].get('findings', '')}\n"
        f"Symptoms: {(state.get('clinical_result') or {}).get('symptoms', 'not provided')}\n"
        f"Lab flags: {labs or 'not provided'}\nPapers:\n{papers or 'none'}")
    summary, note = str((reply or {}).get("summary") or ""), ""
    invented = validate_citations(summary, evidence)
    if invented:
        note = f" Rejected the LLM text because it cited unknown PMIDs: {', '.join(invented)}."
        summary = ""
    return {"report": {"assessment": v["assessment"], "uncertainty": v["uncertainty"],
                       "summary": summary or _template(state), "urgent": urgent_note(state),
                       "evidence": evidence},
            "trace": [f"Report agent: {v['assessment']} (uncertainty: {v['uncertainty']}).{note}"]}


def abstain(state):
    v = state.get("verification") or {"reasons": ["No inputs were given."], "explanation": ""}
    return {"report": {"assessment": "abstain", "uncertainty": "too high to give an assessment",
                       "summary": "The system does not give an assessment. " + " ".join(v["reasons"]),
                       "urgent": urgent_note(state), "evidence": state.get("evidence") or []},
            "trace": ["Report agent: abstained."]}
