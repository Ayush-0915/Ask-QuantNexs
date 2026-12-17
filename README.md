<div align="center">

# Ask QuantNexs

### A RAG chatbot that answers only from your documents, shows its sources, and says "not in my docs" instead of making things up.

![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/vector%20store-FAISS-0467DF)
![LLM](https://img.shields.io/badge/LLM-Ollama%20%7C%20Groq%20API-111111)
![Tests](https://img.shields.io/badge/unit%20tests-8%20passing-2EA44F)
![Held-out](https://img.shields.io/badge/held--out%20score-9%2F12-F5A623)
![Refusals](https://img.shields.io/badge/refusals%20on%20held--out-4%2F4-2EA44F)

**Task 1 (Generative AI) for QuantNexs Technologies** &nbsp;|&nbsp; Author: Ayush

[Live app](https://ask-quantnexs-ayushh.streamlit.app/) &nbsp;|&nbsp; [Demo video](https://youtu.be/UolBXxoMu7o) &nbsp;|&nbsp; [One-page note](Ask-QuantNexs-note.pdf) &nbsp;|&nbsp; [Results](#-results) &nbsp;|&nbsp; [Run it](#-run-it)

<img src="screenshots/01_answer_with_source.png" alt="Ask QuantNexs answering a question with its source passage" width="900">

</div>

---

## Contents

[What it does](#-what-it-does) · [Requirements checklist](#-task-requirements-checklist) · [Architecture](#-architecture) · [Run it](#-run-it) · [Results](#-results) · [What I learned](#-what-i-learned) · [Limitations](#-known-limitations) · [Project structure](#-project-structure) · [Screenshots](#-screenshots)

## What it does

- **Answers from the documents only.** Five QuantNexs PDFs (13 pages, 61 chunks) are the whole knowledge base.
- **Shows its receipts.** Every answer carries numbered citations, and each one opens to the exact passage, file, page, chunk and similarity score.
- **Refuses politely.** Off-topic questions ("What is the capital of France?") and on-topic questions the documents do not answer ("How many employees does QuantNexs have?") get a refusal, not a guess.
- **Runs locally or online.** Uses **Gemma 2 9B via Ollama** locally with no API key, or automatically switches to the free **Groq API** (`openai/gpt-oss-20b`) when `GROQ_API_KEY` is configured (for Streamlit Community Cloud). Embeddings (`sentence-transformers`) and FAISS run locally on CPU.
- **Is measured honestly.** A 12-question held-out test, run once, with every failure explained.

## Task requirements checklist

| # | Requirement | Status | Where |
|---|---|---|---|
| 1 | Chunk documents, create embeddings, store in a vector store | Done | `src/text_splitter.py`, `src/embeddings.py`, `src/vector_store.py` (FAISS) |
| 2 | Answer with an LLM and show the source chunk used | Done | `src/rag_pipeline.py`, `src/llm.py`, source cards in `app.py` |
| 3 | Politely refuse questions not covered by the documents | Done | similarity gate + LLM "not found" check (see [Architecture](#-architecture)) |
| 4 | Test file of 10+ questions with expected answers, and a correct-count report | Done | `evaluation/test_questions.json` (12 questions), `python -m evaluation.evaluate`, [results](#-results) |
| 5 | Simple UI | Done | Streamlit app, `app.py` |

## Architecture

```mermaid
flowchart LR
  subgraph B["Build the index (once)"]
    direction LR
    A["5 PDFs"] --> C["Extract and clean"] --> D["Chunk<br/>300 chars, 60 overlap"] --> E["Embed<br/>multi-qa-MiniLM-L6"] --> F[("FAISS index")]
  end
  subgraph Q["Answer a question"]
    direction LR
    I["Question"] --> J["Clean query<br/>retrieve top 6"] --> K{"Best score<br/>at least 0.24?"}
    K -- "no" --> X1["Refuse politely<br/>(no LLM call)"]
    K -- "yes" --> L["LLM (Ollama or Groq)<br/>answer only from the chunks<br/>cite each fact as n"]
    L --> M{"Answer found<br/>in the chunks?"}
    M -- "no" --> X2["Refuse politely"]
    M -- "yes" --> S["Answer + cited<br/>source chunks"]
  end
  F -.-> J
```

**Two layers of refusal**

| Layer | Catches | Example |
|---|---|---|
| Similarity gate (score below 0.24) | Clearly unrelated questions, before the LLM is called | "What is the capital of France?" |
| LLM "not found" check | Related questions the documents do not answer | "How many employees does QuantNexs have?" |

The threshold was calibrated on 20 valid and 15 invalid questions (lowest valid score 0.27).

## Run it

The app runs from a single codebase (`src/llm.py`) and automatically picks the backend:
- **Hosted / Online mode (free Groq API):** when `GROQ_API_KEY` is set (via Streamlit Secrets or an environment variable), it uses **Groq** (`openai/gpt-oss-20b` by default) — no local GPU needed.
- **Local mode (Ollama, default):** when `GROQ_API_KEY` is not set, it uses **Ollama** (`gemma2:9b`) on your machine with no API key.

The active backend and model are shown in the app header and sidebar.

### Option A: Host online on Streamlit Community Cloud (Free Groq API)

1. **Get a free Groq API key** (no credit card required):
   - Go to [console.groq.com](https://console.groq.com) and sign in with Google, GitHub, or email.
   - Open **API Keys** ([console.groq.com/keys](https://console.groq.com/keys)) → **Create API Key** → copy the key (starts with `gsk_...`).
2. **Push this repository to GitHub** (the prebuilt FAISS index in `data/vectorstore/` is already included, so the app boots immediately).
3. **Deploy on Streamlit Community Cloud**:
   - Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
   - Select your GitHub repository and branch, and set **Main file path** to `app.py`.
   - Click **Advanced settings** → **Secrets** (or after deploying: **Manage app → ⋮ → Settings → Secrets**) and paste:
     ```toml
     GROQ_API_KEY = "gsk_your_copied_key_here"
     ```
   - Click **Save** and **Deploy**.

### Option B: Run locally with Python (Ollama or Groq)

Requirements: Python 3.11+, and either [Ollama](https://ollama.com) (about 8 GB GPU VRAM or sufficient RAM for CPU) or a free `GROQ_API_KEY`.

1. **Clone and install dependencies:**
   ```powershell
   git clone https://github.com/Ayush-0915/Ask-QuantNexs.git
   cd Ask-QuantNexs

   python -m venv venv
   venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Choose your LLM backend:**
   - **Local Ollama (no API key required):**
     ```powershell
     ollama pull gemma2:9b
     ```
   - **Or Groq API locally (skip Ollama):**
     Copy `.streamlit\secrets.toml.example` to `.streamlit\secrets.toml` and paste your `GROQ_API_KEY`, or set it in your terminal:
     ```powershell
     $env:GROQ_API_KEY="gsk_your_copied_key_here"   # macOS/Linux: export GROQ_API_KEY="gsk_..."
     ```

3. **(Optional) Rebuild the vector index from `data/documents`:**
   ```powershell
   python -c "from src.vector_store import build_and_save; build_and_save()"
   ```

4. **Start the app:**
   ```powershell
   streamlit run app.py
   ```
   Open **http://localhost:8501** in your browser.

### Option C: Run locally with Docker

Requirements: [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine with Docker Compose).

1. **Full local stack (`app` + `ollama` containers, no local Python/Ollama install needed):**
   ```powershell
   git clone https://github.com/Ayush-0915/Ask-QuantNexs.git
   cd Ask-QuantNexs

   # Builds the app, starts Ollama, pulls gemma2:9b (first run only), and serves on port 8501
   docker compose up --build
   ```
   - Open **http://localhost:8501**.
   - Models are persisted in the `ollama_data` Docker volume, and `./data` is mounted so uploaded PDFs and rebuilt indexes persist.
   - To enable NVIDIA GPU passthrough inside Docker, uncomment the `deploy:` block in `docker-compose.yml`.
   - Stop with `Ctrl+C` or `docker compose down`.

2. **App container only (connect to Ollama already running on your PC, or use Groq):**
   ```powershell
   docker build -t ask-quantnexs .

   # Use Ollama installed on your host machine:
   docker run --rm -p 8501:8501 -e OLLAMA_URL=http://host.docker.internal:11434 ask-quantnexs

   # Or use the free Groq API inside Docker:
   docker run --rm -p 8501:8501 -e GROQ_API_KEY=gsk_your_copied_key_here ask-quantnexs
   ```

You can also upload PDFs and rebuild the index from the app's sidebar ("Manage documents").

<details>
<summary><b>Troubleshooting</b></summary>

- *"Could not get a response from Ollama"*: start Ollama (open the app, or run `ollama serve`) and check that `ollama list` shows `gemma2:9b` — or set `GROQ_API_KEY` to use Groq instead.
- *"No vector index found"*: run the build command above, or click "Rebuild index" in the sidebar.
- *The first answer takes 5-10 s*: Ollama is loading the model into memory. Later answers take about 1-2 s.
- *Plain fonts in the UI*: the interface loads its fonts from Google Fonts and needs internet access. It still works without it.
- *Another model*: change `LLM_MODEL` / `GROQ_MODEL` in `config/settings.py`, or set `OLLAMA_MODEL` / `GROQ_MODEL` in environment variables or `.streamlit/secrets.toml`.

</details>

### Tests and evaluation

```powershell
python -m pytest tests -q                                           # 8 unit tests
python -m evaluation.evaluate                                       # held-out set (final score)
python -m evaluation.evaluate evaluation\test_questions_dev.json    # development set
python -m evaluation.guard_check                                    # 15 questions that must be refused
python -m evaluation.valid_check                                    # 6 product questions that must be answered
python -m evaluation.calibrate_threshold                            # similarity scores used to pick the 0.24 gate
```

The evaluator scores four things per question: **answer** (contains the expected facts), **retrieval** (the right passage was found), **citation** (the cited sources support the answer) and **refusal** (unanswerable questions are refused).

## Results

| Run | Score | Answer | Retrieval | Citation | Refusal |
|---|---|---|---|---|---|
| Development set, first run (baseline) | 9/12 | 5/8 | 5/8 | 5/8 | 4/4 |
| Development set, after fixes | 12/12 | 8/8 | 7/8 | 7/8 | 4/4 |
| **Held-out set, run once (final)** | **9/12 (75%)** | 5/8 | 6/8 | 6/8 | **4/4** |

Average response time on the held-out run: **1.6 s** (2.1 s for answered questions) on an RTX 4060.

**Why there are two sets.** The first 12 questions guided my fixes (9/12 to 12/12), so that score is optimistic. I then wrote 12 new questions from the documents and ran them once without tuning. The held-out 9/12 is the real number.

<details>
<summary><b>Every held-out question and its result</b></summary>

| # | Type | Question | Result | Note |
|---|---|---|---|---|
| 1 | direct | What is the CIN of QuantNexs? | Pass | |
| 2 | direct | What happens in Step 4 of the QuantNexs six-step approach? | Fail (strict check) | Answered "Test with real users and data", which is correct. The test demanded the word "Validate". By meaning, 10/12 |
| 3 | direct | How long does each technology learning path run? | Pass | |
| 4 | direct | Which product has the tagline Speak, Pay, Dispense? | Pass | |
| 5 | direct | What is the maximum file size for the resume? | Pass | |
| 6 | direct | In which languages does CareVoice AI analyse conversations? | Pass | |
| 7 | two-part | Name of the six-month option, and what happens after submitting? | Fail | Second part's passage was not retrieved |
| 8 | two-part | Which area covers IoT and edge devices, and which covers speech recognition? | Fail | Technology passage not retrieved, so speech recognition was credited to the wrong product |
| 9 | absent | Who are the founders of QuantNexs? | Pass (refused) | |
| 10 | absent | What is the price of the vending machine? | Pass (refused) | |
| 11 | off-topic | What is the boiling point of water? | Pass (refused) | |
| 12 | off-topic | Who is the Prime Minister of India? | Pass (refused) | |

</details>

**Other checks:** the guard test refuses 14 of 15 unanswerable questions (the miss is "What is artificial intelligence?", see [limitations](#-known-limitations)), and all 6 "What is X?" product questions are answered correctly.

## What I learned

| Problem found | How I found it | Fix | Effect |
|---|---|---|---|
| The company name in the question drowned out the real topic in the embeddings | Re-ran the same queries without the name: the right chunk jumped from outside the top 10 to rank 1 | Strip the company name from the search text, retrieve 6 chunks instead of 3 | Three misses fixed (dev 9/12 to 11/12) |
| A valid question (office phone) was refused after that fix | Evaluation run | Gate on the better of the original and cleaned query score, recalibrate the threshold on a larger set | Dev 12/12 |
| Similarity alone cannot separate look-alike questions | Calibration: off-topic scores reach 0.52, lowest valid score is 0.27 | Add the LLM "not found" check as a second layer | 14/15 on the guard test |
| Citation accuracy was inflated | Read the code: `[1, 2, 3]` style citations were ignored, so every chunk counted as cited | Parse grouped citations | Honest citation metric |
| 12/12 on the development set | The fixes were tuned on those questions | Wrote a fresh held-out set and ran it once | 9/12 (the real number) |
| An extra "does this answer the question?" LLM check | Tried it for the one look-alike failure | It added about 0.7 s per answer and did not fix the case, so it is off (`VERIFY_ANSWERS = False`) | Kept simple |

**Changes from the original plan:** embedding model `multi-qa-MiniLM-L6-cos-v1` instead of `all-MiniLM-L6-v2` (built for question-to-passage search), chunk size 300 / overlap 60 instead of 800 / 150 (the pages are short), and top-6 retrieval instead of top-3.

## Known limitations

- **Two-part questions** can retrieve the passage for only one part (held-out #7 and #8). Splitting such questions into sub-queries is the next improvement.
- **Look-alike general questions** that reuse words from the documents, such as "What is artificial intelligence?", can get an answer, because the documents list "AI and Machine Learning" as a capability area.
- **No conversation memory.** Each question is answered on its own.
- **Text PDFs only.** Scanned PDFs would need OCR.
- **Small test sets.** With 12 questions, one question is 8 percentage points.
- **Course and learning-path titles** are not in the knowledge base because the website shows only counts.

**Next steps**

- [ ] Split multi-part questions into sub-queries and merge the results
- [ ] Hybrid search (keyword + embeddings) with a cross-encoder reranker
- [ ] A 50+ question test set, run several times (the LLM is not fully deterministic)
- [ ] An entailment check of each answer against its cited chunk, in place of similarity-based refusal
- [ ] Conversation memory and OCR for scanned PDFs

## Knowledge base

Five PDFs in `data/documents/`, compiled from the public text of www.quantnexustechnologies.com: company overview, products, technology, courses and internships, and collaboration and contact. Anything the website does not state (founders, employee count, stipend amounts, prices, application deadline) is not in the knowledge base, so the bot correctly refuses those questions.

## Project structure

```
app.py                      Streamlit UI
.streamlit/config.toml      UI theme
config/settings.py          all settings (chunk size, model, threshold...)
src/document_loader.py      PDF reading and cleaning
src/text_splitter.py        chunking
src/embeddings.py           sentence-transformers embeddings
src/vector_store.py         FAISS index build / save / load / search
src/retriever.py            query cleaning, top-k retrieval, similarity gate
src/prompt_templates.py     grounded prompt, refusal message
src/llm.py                  Ollama (local) or Groq API (online) call
src/rag_pipeline.py         ties it all together
src/verifier.py             optional answer check (off by default)
.streamlit/secrets.toml.example  template for GROQ_API_KEY on Streamlit Cloud
Dockerfile                  container image for the Streamlit app
docker-compose.yml          local multi-container setup (app + Ollama + model pull)
.dockerignore               excludes venv, caches, and secrets from Docker builds
evaluation/                 test sets, evaluator, calibration and guard scripts
tests/                      unit tests for the helper functions
data/documents/             the 5 knowledge-base PDFs
data/vectorstore/           saved FAISS index (rebuilt by the setup step)
reports/                    saved evaluation reports (JSON)
screenshots/                UI screenshots
"Screen Recording/"         raw unedited local screen-recording clips of the running app
```

## Screenshots

| | |
|---|---|
| <img src="screenshots/04_home.png" alt="Home screen"> | <img src="screenshots/01_answer_with_source.png" alt="Answer with source"> |
| **Home:** suggested questions and knowledge-base stats | **Answer:** citation badge and the exact source passage |
| <img src="screenshots/02_refusal_off_topic.png" alt="Off-topic refusal"> | <img src="screenshots/03_refusal_not_in_docs.png" alt="Not in documents refusal"> |
| **Refusal:** off-topic question, stopped before the LLM | **Refusal:** related question the documents do not answer |

## Demo and write-up

- Live hosted app: https://ask-quantnexs-ayushh.streamlit.app/
- Demo video (3-5 min): [Watch on YouTube](https://youtu.be/UolBXxoMu7o)
- Raw demo footage: [`Screen Recording/`](Screen%20Recording/) — unedited local screen recordings of the app answering from multiple PDFs, showing source receipts, and refusing both off-topic and absent-fact questions
- One-page note (what worked, what didn't, what I would improve): [Ask-QuantNexs-note.pdf](Ask-QuantNexs-note.pdf)
