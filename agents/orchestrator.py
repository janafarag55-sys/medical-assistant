"""ORCHESTRATOR: looks at the inputs, decides which agents run, writes a short plan."""
from tools.llm import ask_json


def available_agents(state):
    agents = []
    if state.get("image") is not None:
        agents.append("image")
    if (state.get("symptoms") or "").strip():
        agents.append("clinical")
    if state.get("labs"):
        agents.append("lab")
    return agents


def orchestrator(state):
    agents = available_agents(state)
    goal = "Check whether image, symptoms and labs agree about pneumonia."
    if agents:
        reply = ask_json(
            "You coordinate an educational chest X-ray assistant. Write the goal for the team in one "
            'sentence, naming what to pay attention to in this case. JSON: {"goal": "..."}',
            f"Available inputs: {', '.join(agents)}\nSymptoms: {state.get('symptoms') or 'none'}\n"
            f"Labs: {state.get('labs') or 'none'}")
        if reply and isinstance(reply.get("goal"), str):
            goal = reply["goal"]
    # The list of agents comes from the inputs, so the LLM can never skip one by mistake.
    return {"plan": {"agents": agents, "goal": goal}, "recheck_count": 0,
            "trace": [f"Orchestrator: will run {', '.join(agents) or 'nothing (no inputs)'}. {goal}"]}


def route_start(state):
    """Conditional routing: start only the agents that have something to work on."""
    return state["plan"]["agents"] or ["abstain"]
