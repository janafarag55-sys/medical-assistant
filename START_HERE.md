# Start here (Windows + VS Code)

You need Python 3.11, 3.12 or 3.13 from https://www.python.org/downloads/ (tick **Add Python to PATH**).

## 1. Open the project
Right-click the zip, choose **Extract All**, then in VS Code choose **File > Open Folder** and pick
`medical-assistant` (the folder that contains `app.py`). Open **Terminal > New Terminal**.

## 2. Install (once)
```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
On Mac or Linux, write `.venv/bin/python` instead of `.venv\Scripts\python` everywhere.

## 3. Add your free keys
1. Copy the file `.env.example` and name the copy `.env`.
2. Get a key from https://console.groq.com/keys and paste it after `GROQ_API_KEY=`.
3. Get a key from https://aistudio.google.com/apikey and paste it after `GEMINI_API_KEY=`.
4. Save. Never upload `.env` or show it to anyone.

## 4. Get the real X-rays and train the image model (once)
```
.venv\Scripts\python prepare_images.py
.venv\Scripts\python train_image_model.py
```
If training is too slow on your computer, use `train_image_model.py --size 64 --epochs 3`
(the Grad-CAM heatmap will be much rougher).

## 5. Open the app
```
.venv\Scripts\python -m streamlit run app.py
```
Pick an example, press **Analyze**, then open the **How it was checked** tab. Try S01 (sources agree) and
S15 (the sources are meant to conflict).

Keys, tool calls, times and tokens are hidden from normal users. To see them, open
http://localhost:8501/?technical=1

## 6. Create your results
```
.venv\Scripts\python -m pytest
.venv\Scripts\python -m eval.evaluate
```
The second command writes `results/evaluation.md`. If the free daily limit stops the LLM, run it again the
next day: finished calls are saved. Copy your table into `README.md`.

## 7. Submit
Create an empty GitHub repository, then:
```
git init
git add .
git status
git commit -m "Multi-agent medical assistant"
git branch -M main
git remote add origin YOUR_REPOSITORY_LINK
git push -u origin main
```
Check that `.env` is **not** in the `git status` list. Submit the repository link.

## If something goes wrong
| Problem | Fix |
|---|---|
| `python` is not recognized | Reinstall Python with "Add Python to PATH", then reopen VS Code |
| `No module named ...` | Use `.venv\Scripts\python`, not `python` |
| A model name is not found | Free models change. Put a current name in `.env` |
| The technical view says a key is missing | Save `.env`, stop the app with Ctrl+C and start it again |

## Understand it before you present it
Read the files in this order: `state.py`, `graph.py`, `agents/`, `tools/validation.py`.

- **Why several agents?** Each has one job and its own tool, so it can be tested and replaced alone.
- **What is shared state?** One dictionary. Every agent reads it and adds its result.
- **Where is conditional routing?** `route_start` starts only agents that have input.
  `route_after_verification` chooses report, second look or abstain.
- **What is the feedback loop?** On a conflict, the image is read again and PubMed gets a targeted search.
  If the conflict stays, the system abstains.
- **Why do rules decide, not the LLM?** Rules give the same answer every time and can be tested.
- **What if an API fails?** Retry, then the second Groq model, then Ollama, then simple rules.
- **What does Grad-CAM show?** The areas that influenced the CNN, not the exact place of a disease.
