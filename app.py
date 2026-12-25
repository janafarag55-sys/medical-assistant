"""The web page.   streamlit run app.py
Technical details (keys, tool calls, tokens): http://localhost:8501/?technical=1"""
import json

import pandas as pd
import streamlit as st
from PIL import Image

import config
from graph import run_case
from tools.image_model import model_ready
from tools.lab_tools import load_ranges, read_lab_pdf

OWN = "Enter my own case"
HEADLINES = {
    "consistent with pneumonia": "The information is consistent with pneumonia",
    "no clear signs of pneumonia": "No clear signs of pneumonia",
    "abstain": "No assessment can be given",
}
FLAGS = {"high": "▲ High", "low": "▼ Low", "normal": "Normal", "invalid": "Not readable", "no range": "No range"}


def example_name(case):
    text = case["symptoms"] or "X-ray only"
    return f"Example {case['id']}: {text if len(text) <= 70 else text[:67] + '...'}"


def lab_table(result):
    rows = (result.get("lab_result") or {}).get("rows", [])
    return pd.DataFrame([{
        "Test": r["test"], "Value": r["value"], "Unit": r["unit"],
        "Reference range": "" if r["low"] is None or pd.isna(r["low"]) else f"{r['low']:g} to {r['high']:g}",
        "Result": FLAGS[r["flag"]]} for r in rows])


def report_text(result):
    report, image = result["report"], result.get("image_result")
    clinical, labs = result.get("clinical_result"), lab_table(result)
    lines = ["CHEST X-RAY ASSISTANT: EDUCATIONAL REPORT", config.DISCLAIMER, "",
             f"Result: {HEADLINES[report['assessment']]}", f"Uncertainty: {report['uncertainty']}"]
    lines += [report["urgent"]] if report["urgent"] else []
    lines += ["", report["summary"], "",
              f"X-ray: {image['label'] + '. ' + image.get('findings', '') if image else 'not provided'}",
              f"Symptoms: {', '.join(clinical['symptoms']) or 'none of the listed symptoms' if clinical else 'not provided'}",
              "Lab results:" if len(labs) else "Lab results: not provided"]
    lines += [f"  {r['Test']}: {r['Value']} {r['Unit']} ({r['Result']}, range {r['Reference range']})"
              for _, r in labs.iterrows()]
    lines += ["", "Published evidence:"] + [f"  {a['title']} {a['url']}" for a in report["evidence"]]
    return "\n".join(lines)


def show_result(result):
    report, image = result["report"], result.get("image_result")
    clinical, labs = result.get("clinical_result"), lab_table(result)
    if report["urgent"]:
        st.error(report["urgent"], icon=":material/emergency:")
    with st.container(border=True):
        st.subheader(HEADLINES[report["assessment"]])
        st.markdown(f"**Uncertainty:** {report['uncertainty']}")
        st.write(report["summary"])
        explanation = (result.get("verification") or {}).get("explanation")
        if explanation and explanation not in report["summary"]:
            st.caption(f"Main uncertainty: {explanation}")

    tabs = st.tabs(["X-ray", "Symptoms and labs", "Published evidence", "How it was checked"])
    with tabs[0]:
        if not image:
            st.write("No X-ray was provided.")
        else:
            picture, words = st.columns([1, 1.4], gap="large")
            if image.get("heatmap") is not None:
                picture.image(image["heatmap"], width="stretch")
                picture.caption("Warm colours show areas that influenced the image model. "
                                "They do not mark the exact place of a disease.")
            words.markdown(f"**Finding:** {image['label']}")
            words.write(image.get("findings", ""))
            if image.get("probability") is not None:
                words.metric("Image model score for pneumonia", f"{image['probability']:.0%}")
                words.caption("This is the model's score, not the patient's chance of having pneumonia.")
    with tabs[1]:
        st.markdown("**Symptoms recognised:** " + (
            (", ".join(clinical["symptoms"]) or "none of the listed symptoms") if clinical else "not provided"))
        if clinical and clinical["history"]:
            st.markdown(f"**History:** {clinical['history']}")
        if len(labs):
            st.dataframe(labs, hide_index=True, width="stretch")
        else:
            st.write("No lab values were provided.")
        for note in (clinical or {}).get("knowledge", []):
            st.caption(f"{note['text']} [{note['source']}]({note['url']})")
    with tabs[2]:
        for a in report["evidence"]:
            title = a["title"].replace("[", "(").replace("]", ")")
            st.markdown(f"**[{title}]({a['url']})**  \n{a['journal']}, {a['year']}. PMID {a['pmid']}")
        st.caption("These articles are real, but the app does not check that they support the "
                   "summary. Read an article before relying on it."
                   if report["evidence"] else "No articles could be found this time.")
    with tabs[3]:
        for number, step in enumerate(result["trace"], 1):
            name, _, text = step.partition(": ")
            st.markdown(f"{number}. **{name}:** {text}")
    st.download_button("Download report", report_text(result), "report.txt", icon=":material/download:")


def show_technical(result):
    with st.expander("Technical details", expanded=True):
        st.write({"image model trained": model_ready(), "Groq key found": bool(config.GROQ_API_KEY),
                  "Gemini key found": bool(config.GEMINI_API_KEY)})
        if result:
            st.write(f"{result['seconds']:.1f} seconds, {sum(c['tokens'] for c in result['calls'])} tokens")
            st.dataframe(pd.DataFrame(result["calls"]), hide_index=True)


st.set_page_config(page_title="Chest X-ray Assistant", page_icon="🩺", layout="wide")
st.markdown("<style>.block-container{max-width:1080px;padding-top:2.5rem}</style>", unsafe_allow_html=True)
st.title("Chest X-ray Assistant")
st.write("Compares a child's chest X-ray, symptoms and lab results, and shows where they agree or disagree.")
st.info(config.DISCLAIMER, icon=":material/info:")

cases = {example_name(c): c for c in json.loads(config.CASES_JSON.read_text(encoding="utf-8"))}
choice = st.selectbox("Case", [OWN, *cases])
case = cases.get(choice, {"image": None, "symptoms": "", "labs": {}})
if choice != OWN:
    st.caption("Synthetic example. The X-ray and the patient details do not come from the same person.")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("X-ray and symptoms")
    upload = st.file_uploader("Chest X-ray image", type=["png", "jpg", "jpeg"], key=f"img-{choice}")
    image, image_id = None, None
    if upload:
        try:
            image = Image.open(upload)
            image.load()
            image_id = upload.file_id
        except Exception:
            image = None
            st.error("This image could not be opened. Please try a PNG or JPG file.")
    elif case["image"] and (config.IMAGES_DIR / case["image"]).exists():
        image, image_id = Image.open(config.IMAGES_DIR / case["image"]), case["image"]
    elif case["image"]:
        st.warning("The X-ray for this example is not available.")
    if image:
        st.image(image, width=260)
    symptoms = st.text_area("Symptoms and history", case["symptoms"], key=f"sym-{choice}", height=110,
                            placeholder="Example: 8-year-old with fever and cough for 3 days")
with right:
    st.subheader("Lab results")
    pdf = st.file_uploader("Fill in from a PDF report (optional)", type=["pdf"], key=f"pdf-{choice}")
    labs = dict(case["labs"])
    if pdf:
        try:
            found = read_lab_pdf(pdf)
        except Exception:
            found = {}
        labs.update(found)
        if found:
            st.success(f"{len(found)} values were read from the PDF. Please check them.")
        else:
            st.warning("No lab values could be read. Please type them in the table.")
    table = load_ranges()
    table.insert(1, "value", pd.Series([labs.get(t) for t in table["test"]], dtype="float"))
    table = st.data_editor(
        table, hide_index=True, width="stretch", disabled=["test", "unit"],
        key=f"labs-{choice}-{pdf.file_id if pdf else ''}",
        column_config={"test": "Test", "value": st.column_config.NumberColumn("Value", min_value=0),
                       "low": "From", "high": "To", "unit": "Unit"})
    st.caption("Click a cell to type a value. The ranges are examples for ages 6 to 12, "
               "so change them to match your laboratory.")

values = {r["test"]: r["value"] for _, r in table.iterrows() if pd.notna(r["value"])}
inputs = [choice, image_id, symptoms, table.to_json()]
if st.button("Analyze", type="primary"):
    if image is None and not symptoms.strip() and not values:
        st.session_state.pop("result", None)
        st.warning("Add an X-ray, symptoms or lab values first.")
    else:
        with st.spinner("Checking the X-ray, symptoms and lab results. This can take about a minute..."):
            try:
                st.session_state["result"] = run_case(image, symptoms, values, table.drop(columns="value"))
                st.session_state["inputs"] = inputs
            except Exception as error:
                print(f"Analysis failed: {error!r}")       # visible in the terminal only
                st.session_state.pop("result", None)
                st.error("The analysis could not be completed. Please try again.")

result = st.session_state.get("result")
if result and st.session_state["inputs"] != inputs:
    if st.session_state["inputs"][0] == choice:
        st.info("The information has changed. Press Analyze to update the result.")
    result = None
if result:
    show_result(result)
if st.query_params.get("technical") == "1":
    show_technical(result)
