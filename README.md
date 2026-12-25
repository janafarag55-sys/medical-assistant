# Intelligent Medical Assistant (multi-agent)

An educational prototype that reads a chest X-ray, symptom text and lab values, checks whether they agree,
finds PubMed articles, and writes a short assessment. If the evidence is missing or stays in conflict, it abstains.

> **Educational only. This is not a medical diagnosis. Use public or synthetic data.**

## Architecture
```mermaid
flowchart TD
    A[Image + symptoms + labs] --> O[Orchestrator]
    O --> I[Image agent]
    O --> C[Clinical agent]
    O --> L[Lab agent]
    O -- no input --> X[Abstain]
    I --> R[Research agent]
    C --> R
    L --> R
    R --> V[Verification agent]
    V -- agree --> P[Report agent]
    V -- conflict --> S[Second image look]
    S --> R
    V -- insufficient or still in conflict --> X
```

| Agent | Tools and models |
|---|---|
| Orchestrator | Groq GPT-OSS; starts only the agents that have input |
| Image | `classify_image` (ResNet18 + Grad-CAM), Gemini second opinion |
| Clinical | Groq extracts symptoms; fixed rules score them; `retrieve_knowledge` finds background notes |
| Lab | `check_labs` (Pandas), `read_lab_pdf` |
| Research | `search_pubmed` (E-utilities) |
| Verification | `check_evidence` rules; Groq explains the uncertainty |
| Report | Groq summary; `validate_citations` rejects unknown PMIDs |

**Fallbacks:** retry, second Groq model, then simple local rules. Replies are cached in `.cache/`.

## Run it
See [START_HERE.md](START_HERE.md).

## Data
- **Images:** PneumoniaMNIST from [MedMNIST](https://medmnist.com/) (children's chest X-rays, public).
- **Patients:** 24 synthetic cases in `data/cases.json`: 7 pneumonia, 7 normal, 6 conflict, 4 incomplete.
- **The images and the patient texts are not from the same people.** The pairs are synthetic.

## Results
### Image classifier
Fine-tuned ResNet18, tested on the 624 images of the PneumoniaMNIST test split.

| F1 (pneumonia) | Macro-F1 | Accuracy |
|---|---|---|
| 0.942 | 0.914 | 0.923 |

### Multi-agent system compared with a single agent
Both systems ran on the same 24 synthetic cases. The single agent is one Gemini prompt that does everything.

| Metric | Multi-agent | Single agent |
|---|---|---|
| Correct result | 22/24 (92%) | 16/24 (67%) |
| Lab flag accuracy | 61/61 (100%) | 58/61 (95%) |
| Abstained on incomplete cases | 4/4 (100%) | 2/4 (50%) |
| Abstained on conflict cases | 6/6 (100%) | 0/6 (0%) |
| Abstained when it should answer | 2/14 (14%) | 0/14 (0%) |
| Citations with a real PMID and matching title | 124/124 (100%) | 0/32 (0%) |
| Average seconds per case | 29.5 | 3.3 |
| Average tokens per case | 4452 | 1530 |
| Successful tool calls | 257/257 | 24/24 |

### What the results show
- **Conflicts and missing data:** the multi-agent system abstained in all 10 of these cases. The single agent
  still gave an assessment in 8 of them.
- **Citations:** the multi-agent system takes its articles from a PubMed search. The single agent wrote them
  from memory, and none matched a PubMed record.
- **Too careful:** the multi-agent system abstained on 2 normal cases (S08 and S10) that the single agent
  answered correctly.
- **Cost:** it was about 9 times slower and used about 3 times more tokens.

## Limitations
- The CNN knows only "pneumonia" and "normal" in children's X-rays. It can be wrong on any other image.
- The lab ranges are simplified examples for ages 6 to 12, and the symptom scores were chosen for this
  project. Neither is clinically validated.
- 24 synthetic cases are too few to prove medical performance. The conflict and incomplete cases were written
  to test abstention, which is a feature the multi-agent system was designed for.
- Citation accuracy is high by design, because the articles come directly from PubMed.
- Citation checks confirm only that the PMID exists and its title matches. They do not check that the article
  supports the sentence, so a person must read the source.
- The lab rule is a simplification: high inflammation markers support pneumonia, all-normal markers speak
  against it, and low markers count as unclear. Real pneumonia can occur with normal markers.
- Free Gemini input may be used by Google to improve its products, so never enter real patient data.

## Data source
Yang et al., "MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification",
Scientific Data, 2023. https://medmnist.com/
