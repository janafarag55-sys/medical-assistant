"""TOOL 3: search_pubmed. Uses the free PubMed E-utilities (ESearch, then EFetch)."""
import re
import threading
import time
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher

import requests

import config
from tools.common import cache_get, cache_set, log_call, with_retry

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
_lock = threading.Lock()


def _get(endpoint, **params):
    params.update(db="pubmed", tool="student_medical_assistant")
    if config.NCBI_API_KEY:
        params["api_key"] = config.NCBI_API_KEY

    def call():
        with _lock:
            time.sleep(0.35)       # NCBI allows 3 requests per second without a key
            reply = requests.get(BASE + endpoint, params=params, timeout=20)
        reply.raise_for_status()
        return reply
    return with_retry(call)


def parse_articles(xml):
    articles = []
    for node in ET.fromstring(xml).findall(".//PubmedArticle"):
        def text(path):
            found = node.find(path)
            return "".join(found.itertext()).strip() if found is not None else ""
        pmid = text("./MedlineCitation/PMID")
        abstract = " ".join("".join(a.itertext()) for a in node.findall(".//Abstract/AbstractText"))
        articles.append({
            "pmid": pmid, "title": text(".//ArticleTitle"), "journal": text(".//Journal/Title"),
            "year": text(".//JournalIssue/PubDate/Year") or text(".//JournalIssue/PubDate/MedlineDate")[:4],
            "abstract": abstract[:900], "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"})
    return articles


def fetch_articles(pmids):
    return parse_articles(_get("efetch.fcgi", id=",".join(pmids), retmode="xml").content)


def search_pubmed(query, limit=4):
    """Returns a list of articles. An empty list means nothing found or no connection."""
    key = ["pubmed", query, limit]
    hit = cache_get(key)
    if hit:
        log_call("search_pubmed", True, hit["seconds"], cached=True)
        return hit["value"]
    start = time.time()
    try:
        found = _get("esearch.fcgi", term=query, retmax=limit, retmode="json", sort="relevance")
        pmids = found.json()["esearchresult"]["idlist"]
        articles = fetch_articles(pmids) if pmids else []
    except Exception as error:
        log_call("search_pubmed", False, time.time() - start, note=type(error).__name__)
        return []
    seconds = time.time() - start
    if articles:
        cache_set(key, {"value": articles, "seconds": seconds})
    log_call("search_pubmed", True, seconds)
    return articles


def same_title(first, second):
    """Compare titles without capitals and punctuation. Only very small differences are allowed."""
    a, b = (" ".join(re.findall(r"\w+", str(t).lower())) for t in (first, second))
    return bool(a) and SequenceMatcher(None, a, b).ratio() >= 0.95


def citation_is_real(pmid, title):
    """Does this PMID exist, and does its title match? None = could not check (no connection).

    This is NOT a check that the article supports the report. A person must read it for that.
    """
    pmid = str(pmid).strip()
    if not pmid.isdigit():
        return False
    key = ["citation", pmid]
    hit = cache_get(key)
    if hit is None:
        try:
            articles = fetch_articles([pmid])
        except requests.HTTPError as error:
            if error.response is None or error.response.status_code != 400:
                return None
            articles = []          # PubMed answers 400 for a PMID that does not exist
        except Exception:
            return None
        hit = {"title": articles[0]["title"] if articles else ""}
        cache_set(key, hit)
    return same_title(hit["title"], title)
