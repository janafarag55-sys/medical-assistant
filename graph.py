"""Connects the agents with LangGraph.

START -> orchestrator -> image / clinical / lab (only those with input, in parallel)
      -> research -> verification -> report   (evidence agrees)
                        |        \\-> abstain  (evidence missing or still in conflict)
                        \\-> image_recheck -> research -> verification   (feedback loop)
"""
import time

from langgraph.graph import END, START, StateGraph

from agents.clinical_agent import clinical_agent
from agents.image_agent import image_agent, image_recheck
from agents.lab_agent import lab_agent
from agents.orchestrator import orchestrator, route_start
from agents.report_agent import abstain, report_agent
from agents.research_agent import research_agent
from agents.verification_agent import route_after_verification, verification_agent
from state import State
from tools.common import start_log


def build_graph():
    g = StateGraph(State)
    for name, agent in {
        "orchestrator": orchestrator, "image": image_agent, "clinical": clinical_agent,
        "lab": lab_agent, "research": research_agent, "verify": verification_agent,
        "image_recheck": image_recheck, "report_writer": report_agent, "abstain": abstain,
    }.items():
        g.add_node(name, agent)

    g.add_edge(START, "orchestrator")
    g.add_conditional_edges("orchestrator", route_start, ["image", "clinical", "lab", "abstain"])
    # The three agents run in the same step, so research runs once after all of them.
    for name in ("image", "clinical", "lab"):
        g.add_edge(name, "research")
    g.add_edge("research", "verify")
    g.add_conditional_edges("verify", route_after_verification, {
        "report": "report_writer", "image_recheck": "image_recheck", "abstain": "abstain"})
    g.add_edge("image_recheck", "research")
    g.add_edge("report_writer", END)
    g.add_edge("abstain", END)
    return g.compile()


GRAPH = build_graph()


def run_case(image=None, symptoms="", labs=None, ranges=None):
    """Run one case. Returns the final state plus 'calls' (the tool log) and 'seconds'."""
    calls, start = start_log(), time.time()
    state = dict(GRAPH.invoke({"image": image, "symptoms": symptoms, "labs": labs or {},
                               "ranges": ranges, "trace": []}))
    state.update(calls=calls, seconds=time.time() - start)
    return state
