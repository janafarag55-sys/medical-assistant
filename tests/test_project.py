"""Tests that need no keys and no internet.   python -m pytest"""
import json

import pytest
from PIL import Image

import agents.image_agent as image_module
import config
import tools.pubmed as pubmed
from agents.clinical_agent import by_rules
from graph import run_case
from tools.lab_tools import check_labs, read_lab_pdf
from tools.validation import lab_signal, validate_citations

XRAY = Image.new("L", (64, 64), 90)
SICK, WELL = "Fever, cough and fast breathing.", "Routine check. No fever, no cough."
CASES = json.loads(config.CASES_JSON.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)

    def no_internet(*args, **kwargs):
        raise ConnectionError("offline test")
    monkeypatch.setattr(pubmed, "_get", no_internet)


def fake_cnn(monkeypatch, first, second=None):
    monkeypatch.setattr(image_module, "classify_image", lambda image, second_look=False: {
        "probability": second if second_look and second is not None else first,
        "spread": 0, "heatmap": None})


def test_agreement_gives_report(monkeypatch):
    fake_cnn(monkeypatch, 0.95)
    r = run_case(XRAY, SICK, {"CRP": 80})
    assert r["report"]["assessment"] == "consistent with pneumonia"
    assert r["recheck_count"] == 0


def test_conflict_rechecks_then_abstains(monkeypatch):
    fake_cnn(monkeypatch, 0.95)
    r = run_case(XRAY, WELL, {"CRP": 2})
    assert r["recheck_count"] == 1
    assert r["report"]["assessment"] == "abstain"


def test_second_look_can_solve_the_conflict(monkeypatch):
    fake_cnn(monkeypatch, 0.80, second=0.10)
    r = run_case(XRAY, WELL, {"CRP": 2})
    assert r["report"]["assessment"] == "no clear signs of pneumonia"


def test_missing_inputs_abstain(monkeypatch):
    fake_cnn(monkeypatch, 0.95)
    for inputs in [(None, SICK, {"CRP": 80}), (XRAY, "", {}), (None, "", {})]:
        assert run_case(*inputs)["report"]["assessment"] == "abstain"


def test_only_needed_agents_run(monkeypatch):
    fake_cnn(monkeypatch, 0.95)
    r = run_case(XRAY, SICK, {})
    assert "lab_result" not in r
    assert sum(t.startswith("Research") for t in r["trace"]) == 1


def test_colour_photo_is_rejected():
    assert run_case(Image.new("RGB", (64, 64), "red"), SICK)["image_result"]["label"] == "unusable"


def test_invented_citation_is_rejected(monkeypatch):
    import agents.report_agent as rep
    fake_cnn(monkeypatch, 0.95)
    monkeypatch.setattr(rep, "ask_json", lambda s, u: {"summary": "True (PMID 999)."})
    assert "999" not in run_case(XRAY, SICK, {})["report"]["summary"]
    assert validate_citations("(PMID 1) (PMID: 2)", [{"pmid": "1"}]) == ["2"]


def test_lab_flags_match_hand_written_answers():
    for case in CASES:
        assert {r["test"]: r["flag"] for r in check_labs(case["labs"])} == case["expected_flags"]
    assert check_labs({"WBC": "abc"})[0]["flag"] == "invalid"


def test_negated_symptoms():
    assert by_rules("No fever, no cough.") == []
    assert by_rules("Fever but no cough") == ["fever"]
    assert by_rules("No fever, cough for 3 days") == ["cough"]
    assert by_rules("No chest pain, has fever and cough") == ["fever", "cough"]
    assert by_rules("No fever and has cough") == ["cough"]
    assert by_rules("Denies fever, cough or chest pain") == []
    assert by_rules("Denies fever, cough, and chest pain.") == []


def test_low_markers_are_unclear_not_reassuring():
    assert lab_signal(check_labs({"WBC": 2})) == 0
    assert lab_signal(check_labs({"WBC": 2, "CRP": 80})) == 1
    assert lab_signal(check_labs({"WBC": 7, "CRP": 2})) == -1
    assert lab_signal(check_labs({"Hemoglobin": 9})) is None


def test_titles_must_match_closely():
    title = "Pneumonia in children: a review of diagnosis"
    assert pubmed.same_title(title, "Pneumonia in Children - A Review of Diagnosis.")
    assert not pubmed.same_title(title, "Pneumonia in adults: a review of treatment")
    assert not pubmed.same_title("", "")


def test_pdf_report():
    assert read_lab_pdf(config.ROOT / "data" / "sample_lab_report.pdf")["WBC"] == 16.4


def test_warning_signs():
    r = run_case(None, "Child has blue lips and fever.", {"SpO2": 85})
    assert "blue lips" in r["report"]["urgent"] and "85" in r["report"]["urgent"]


def test_pubmed_parser():
    xml = b"""<S><PubmedArticle><MedlineCitation><PMID>7</PMID><Article><Journal><JournalIssue>
    <PubDate><Year>2020</Year></PubDate></JournalIssue><Title>J</Title></Journal>
    <ArticleTitle>A <i>b</i></ArticleTitle><Abstract><AbstractText>Text</AbstractText></Abstract>
    </Article></MedlineCitation></PubmedArticle></S>"""
    a = pubmed.parse_articles(xml)[0]
    assert (a["pmid"], a["title"], a["year"]) == ("7", "A b", "2020")


def test_background_notes_match_the_symptoms(monkeypatch):
    fake_cnn(monkeypatch, 0.95)
    assert run_case(XRAY, SICK, {})["clinical_result"]["knowledge"]
    assert run_case(XRAY, WELL, {})["clinical_result"]["knowledge"] == []


def test_web_page(monkeypatch):
    from streamlit.testing.v1 import AppTest
    fake_cnn(monkeypatch, 0.95)
    page = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=120).run()
    page.button[0].click().run()
    assert not page.exception and "first" in page.warning[0].value       # empty form
    for number in range(1, len(CASES) + 1):
        page.selectbox[0].select(page.selectbox[0].options[number]).run()
        page.button[0].click().run()
        assert not page.exception
        assert page.tabs or not (config.IMAGES_DIR / CASES[number - 1]["image"]).exists()
    shown = " ".join(x.value for x in [*page.markdown, *page.caption, *page.info])
    assert "Groq key" not in shown and "Gemini key" not in shown
