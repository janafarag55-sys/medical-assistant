"""Compare the multi-agent system with the single-agent baseline on the same cases.
Run from the project folder:   python -m eval.evaluate
If a daily free limit stops you, run it again tomorrow: finished calls come from the cache."""
import argparse
import json

from PIL import Image

import config
from baseline import run_baseline
from graph import run_case
from tools.image_model import model_ready
from tools.pubmed import citation_is_real


def load_cases():
    return json.loads(config.CASES_JSON.read_text(encoding="utf-8"))


def load_image(case):
    return Image.open(config.IMAGES_DIR / case["image"]).copy() if case["image"] else None


def cost(run):
    """Time without rate-limit pauses. For cached calls we add the time the real call took."""
    calls = run["calls"]
    return {"seconds": run["seconds"] - sum(c["waited"] for c in calls)
            + sum(c["seconds"] for c in calls if c["cached"]),
            "tokens": sum(c["tokens"] for c in calls), "calls": len(calls),
            "ok_calls": sum(c["ok"] for c in calls)}


def score_multi(case):
    run = run_case(load_image(case), case["symptoms"], case["labs"])
    rows = (run.get("lab_result") or {}).get("rows", [])
    return {"assessment": run["report"]["assessment"], "flags": {r["test"]: r["flag"] for r in rows},
            "citations": [(a["pmid"], a["title"]) for a in run["report"]["evidence"]],
            "llm_used": any(c["tool"].startswith("llm") and c["ok"] for c in run["calls"]), **cost(run)}


def score_single(case):
    run = run_baseline(load_image(case), case["symptoms"], case["labs"])
    answer = run["answer"]
    if answer is None:
        return None
    flags, cites = answer.get("lab_flags"), answer.get("citations")
    return {"assessment": answer.get("assessment"), "flags": flags if isinstance(flags, dict) else {},
            "citations": [(c.get("pmid", ""), c.get("title", ""))
                          for c in (cites if isinstance(cites, list) else []) if isinstance(c, dict)],
            **cost(run)}


def percent(values):
    values = list(values)
    return f"{sum(values)}/{len(values)} ({sum(values) / len(values):.0%})" if values else "n/a"


def summarise(pairs):
    checks = [citation_is_real(*c) for _, r in pairs for c in r["citations"]]
    n = len(pairs)
    return {
        "Cases run": str(n),
        "Correct result": percent(r["assessment"] == c["expected"] for c, r in pairs),
        "Lab flag accuracy": percent(str(r["flags"].get(t, "")).lower() == f
                                     for c, r in pairs for t, f in c["expected_flags"].items()),
        "Abstained on incomplete cases": percent(r["assessment"] == "abstain"
                                                 for c, r in pairs if c["group"] == "incomplete"),
        "Abstained on conflict cases": percent(r["assessment"] == "abstain"
                                               for c, r in pairs if c["group"] == "conflict"),
        "Abstained when it should answer": percent(r["assessment"] == "abstain"
                                                   for c, r in pairs if c["expected"] != "abstain"),
        "Citations that are real": percent(x for x in checks if x is not None),
        "Average seconds per case": f"{sum(r['seconds'] for _, r in pairs) / n:.1f}",
        "Average tokens per case": f"{sum(r['tokens'] for _, r in pairs) / n:.0f}",
        "Successful tool calls": f"{sum(r['ok_calls'] for _, r in pairs)}/{sum(r['calls'] for _, r in pairs)}",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="run only the first N cases")
    args = parser.parse_args()
    cases = load_cases()[:args.limit]

    if any(c["image"] and not (config.IMAGES_DIR / c["image"]).exists() for c in cases):
        raise SystemExit("Images are missing. Run first: python prepare_images.py")
    if not model_ready():
        raise SystemExit("The image model is missing. Run first: python train_image_model.py")

    multi, single, details = [], [], []
    for case in cases:
        a, b = score_multi(case), score_single(case)
        multi.append((case, a))
        if b:
            single.append((case, b))
        details.append({"id": case["id"], "group": case["group"], "expected": case["expected"],
                        "multi_agent": a, "single_agent": b})
        print(f"{case['id']} {case['group']:<11} expected: {case['expected']:<28} "
              f"multi: {a['assessment']:<28} single: {b['assessment'] if b else 'no answer'}")

    m = summarise(multi)
    s = summarise(single) if single else {k: "not run" for k in m}
    lines = ["# Evaluation results", "",
             f"{len(cases)} synthetic cases. X-rays come from the PneumoniaMNIST test split and are not "
             "from the same patients as the text and labs.", "",
             "| Metric | Multi-agent | Single agent |", "|---|---|---|"]
    lines += [f"| {k} | {m[k]} | {s[k]} |" for k in m]
    without = sum(not r["llm_used"] for _, r in multi)
    if without:
        lines += ["", f"**Note:** in {without} multi-agent cases no LLM answered, so rule-based fallbacks were used."]
    if len(single) < len(cases):
        lines += ["", f"**Note:** the single agent answered only {len(single)} of {len(cases)} cases, "
                      "so the columns are not directly comparable. Check the Gemini key and its limits."]
    metrics = config.RESULTS / "image_metrics.json"
    if metrics.exists():
        im = json.loads(metrics.read_text())
        lines += ["", f"Image classifier on {im['test_images']} test images: F1 (pneumonia) "
                      f"{im['f1_pneumonia']:.3f}, macro-F1 {im['f1_macro']:.3f}, accuracy {im['accuracy']:.3f}."]
    config.RESULTS.mkdir(exist_ok=True)
    (config.RESULTS / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (config.RESULTS / "evaluation_details.json").write_text(json.dumps(details, indent=1), encoding="utf-8")
    print("\n" + "\n".join(lines) + f"\n\nSaved in {config.RESULTS}")


if __name__ == "__main__":
    main()
