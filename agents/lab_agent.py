"""LABORATORY AGENT: flags values with Pandas. No LLM, because arithmetic must be exact."""
from tools.lab_tools import check_labs


def lab_agent(state):
    rows = check_labs(state["labs"], state.get("ranges"))
    abnormal = [f"{r['test']} {r['flag']}" for r in rows if r["flag"] in ("low", "high")]
    problems = [r["test"] for r in rows if r["flag"] in ("invalid", "no range")]
    message = f"Lab agent: {', '.join(abnormal) or 'no value outside its range'}."
    if problems:
        message += f" Could not check: {', '.join(problems)}."
    return {"lab_result": {"rows": rows}, "trace": [message]}
