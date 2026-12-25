"""The shared state: one dictionary that every agent reads from and writes to."""
from operator import add
from typing import Annotated, Any, TypedDict


class State(TypedDict, total=False):
    # inputs
    image: Any                 # PIL image or None
    symptoms: str
    labs: dict                 # {"WBC": 15.2}
    ranges: Any                # reference-range table
    # written by the agents
    plan: dict
    image_result: dict
    clinical_result: dict
    lab_result: dict
    query: str
    evidence: list
    verification: dict
    recheck_count: int
    report: dict
    # agents run in parallel, so their messages are added together, not overwritten
    trace: Annotated[list, add]
