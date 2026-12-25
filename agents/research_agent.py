"""RESEARCH AGENT: writes a PubMed query and collects articles."""
from tools.llm import ask_json
from tools.pubmed import search_pubmed

DEFAULT_QUERY = "community-acquired pneumonia children chest radiograph diagnosis"
CONFLICT_QUERY = "pneumonia children chest radiograph discordant clinical findings diagnostic accuracy"


def research_agent(state):
    targeted = state["recheck_count"] > 0
    fallback = CONFLICT_QUERY if targeted else DEFAULT_QUERY
    clinical = state.get("clinical_result") or {}
    situation = (f"Image: {(state.get('image_result') or {}).get('label', 'missing')}\n"
                 f"Symptoms: {', '.join(clinical.get('symptoms', [])) or 'missing'}")
    if targeted:
        situation += f"\nProblem to research: {' '.join(state['verification']['reasons'])}"
    reply = ask_json(
        "Write one PubMed search of 4 to 8 plain words about pneumonia in children that fits this "
        'situation. No quotes or field tags. JSON: {"query": "..."}', situation)
    query = str((reply or {}).get("query") or fallback)
    articles = search_pubmed(query)
    if not articles and query != fallback:
        query = fallback
        articles = search_pubmed(query)

    # keep earlier articles too, without duplicates
    evidence = {a["pmid"]: a for a in (state.get("evidence") or []) + articles}
    kind = "targeted search" if targeted else "search"
    return {"query": query, "evidence": list(evidence.values()),
            "trace": [f"Research agent: {kind} '{query}' found {len(articles)} articles."]}
