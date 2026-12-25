"""VERIFICATION AGENT: rules decide the status, the LLM explains it in words."""
import config
from tools.llm import ask_json
from tools.validation import check_evidence


def verification_agent(state):
    result = check_evidence(state.get("image_result"), state.get("clinical_result"),
                            state.get("lab_result"))
    reply = ask_json(
        "You review an educational assessment. The status below is final; do not change it. Explain in at "
        "most two sentences what the main uncertainty is. "
        'JSON: {"explanation": "..."}',
        f"Status: {result['status']}\nReasons: {result['reasons']}\nSignals: {result['signals']}")
    result["explanation"] = str((reply or {}).get("explanation") or " ".join(result["reasons"]))
    return {"verification": result,
            "trace": [f"Verification agent: {result['status']}. {' '.join(result['reasons'])}"]}


def route_after_verification(state):
    """The feedback loop: ok -> report, conflict -> second look, still not solved -> abstain."""
    status = state["verification"]["status"]
    if status == "ok":
        return "report"
    if status == "conflict" and state["recheck_count"] < config.MAX_RECHECKS:
        return "image_recheck"
    return "abstain"
