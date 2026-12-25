"""IMAGE AGENT: our own CNN reads the X-ray and Gemini gives a second opinion."""
import config
from tools.image_model import classify_image, looks_like_xray, png_bytes
from tools.llm import ask_gemini

PROMPT = """You are helping with a student project on public chest X-ray images.
Describe this image for education only. JSON:
{"is_chest_xray": true or false, "label": "pneumonia" or "normal" or "uncertain",
 "findings": "one or two short sentences about what is visible"}"""
SECOND_PROMPT = PROMPT + """
This is a second, more careful reading. Check left and right lung fields separately for opacity,
then check image quality. Use "uncertain" if the picture does not clearly support either label."""


def _label(probability):
    if probability >= config.UNCERTAIN_HIGH:
        return "pneumonia"
    return "normal" if probability <= config.UNCERTAIN_LOW else "uncertain"


def _analyse(image, second_look):
    if not looks_like_xray(image):
        return {"label": "unusable", "findings": "This does not look like a grey X-ray image."}
    cnn = classify_image(image, second_look=second_look)
    gemini = ask_gemini(SECOND_PROMPT if second_look else PROMPT, png_bytes(image))
    if gemini and gemini.get("is_chest_xray") is False:
        return {"label": "unusable", "findings": "Gemini says this is not a chest X-ray."}
    opinion = (gemini or {}).get("label")
    if opinion not in ("pneumonia", "normal", "uncertain"):
        gemini, opinion = None, None

    result = {"heatmap": None, "probability": None, "gemini": opinion,
              "findings": str((gemini or {}).get("findings", ""))}
    if cnn:
        result.update(cnn, label=_label(cnn["probability"]))
        # two clear but opposite answers = we do not know
        if opinion and {opinion, result["label"]} == {"pneumonia", "normal"}:
            result["cnn_label"], result["label"] = result["label"], "uncertain"
            result["findings"] += " The CNN and Gemini disagree."
    elif gemini:
        result["label"] = opinion
    else:
        result.update(label="unavailable",
                      findings="The X-ray could not be analysed right now.")
    return result


def _describe(result):
    p = result.get("probability")
    return (f"{result['label']}"
            + (f", CNN pneumonia probability {p:.0%}" if p is not None else "")
            + (f", Gemini says {result['gemini']}" if result.get("gemini") else ""))


def image_agent(state):
    result = _analyse(state["image"], second_look=False)
    return {"image_result": result, "trace": [f"Image agent: {_describe(result)}."]}


def image_recheck(state):
    """Called only when the verifier is not satisfied."""
    result = _analyse(state["image"], second_look=True)
    return {"image_result": result, "recheck_count": state["recheck_count"] + 1,
            "trace": [f"Image agent (second look): {_describe(result)}."]}
