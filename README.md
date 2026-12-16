# Ask QuantNexs - a RAG chatbot

**Task 1 (Generative AI), QuantNexs Technologies**
Author: Ayush

**Links:** [Demo video](ADD-VIDEO-LINK) | [One-page note](ADD-NOTE-LINK-OR-FILE)

Ask QuantNexs is a Retrieval-Augmented Generation (RAG) chatbot. It answers questions using only a set of QuantNexs documents, shows the exact passages it used, and politely refuses questions the documents do not cover.

![Answer with source](screenshots/01_answer_with_source.png)

**In short:** 5 documents, 61 chunks, FAISS vector search, Gemma 2 9B running locally through Ollama, a Streamlit UI, and a 12-question evaluation. Final held-out score: **9/12 (75%)**, with all 4 unanswerable questions refused correctly.

## Tech stack

| Part | Tool |
|---|---|
| PDF reading | pypdf |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | sentence-transformers, `multi-qa-MiniLM-L6-cos-v1` (384 dimensions, runs on CPU) |
| Vector store | FAISS (`IndexFlatIP` on normalised vectors, so inner product equals cosine similarity) |
| LLM | Gemma 2 9B through Ollama, temperature 0.1, runs fully locally (no API key) |
| UI | Streamlit |

## Task requirements and where they are met

| # | Requirement | How it is met |
|---|---|---|
| 1 | Split documents into chunks, create embeddings, store in a vector store | `src/text_splitter.py`, `src/embeddings.py`, `src/vector_store.py` (FAISS, saved to `data/vectorstore/`) |
| 2 | Answer with an LLM and show the source chunk used | `src/rag_pipeline.py` + `src/llm.py` (Gemma 2 9B via Ollama). The UI shows each cited chunk with file, page, chunk number and similarity |
| 3 | Politely refuse questions not covered by the documents | Two layers: a similarity gate and an LLM "not found" check (see below) |
| 4 | Test file of at least 10 questions, with a correct-count report | `evaluation/test_questions.json` (12 questions), `python -m evaluation.evaluate`, results below |
| 5 | Simple UI | Streamlit app, `app.py` |

## Knowledge base

Five PDFs in `data/documents/`, compiled from the public text of www.quantnexustechnologies.com: company overview, products, technology, courses and internships, and collaboration and contact. Together they are 13 pages, split into 61 chunks.

Anything the website does not state (founders, employee count, stipend amounts, prices, application deadline, individual course titles) is not in the knowledge base, so the bot correctly refuses those questions.

## How it works

```
PDFs -> extract and clean -> chunk (300 chars, 60 overlap) -> embed (multi-qa-MiniLM-L6-cos-v1)
     -> FAISS index (cosine similarity)

Question -> retrieve top-6 chunks -> similarity gate -> LLM answers from the chunks only,
            citing [n] -> answer + the cited source chunks shown in the UI
```

**Refusal logic**
1. **Similarity gate.** If the best-matching chunk scores below 0.24, the bot refuses without calling the LLM. The threshold was calibrated on 20 valid and 15 invalid questions (lowest valid score 0.27).
2. **LLM check.** The prompt tells Gemma to reply `NOT_FOUND` when the retrieved text does not directly state the answer. This catches on-topic questions that are not in the documents, such as "How many employees does QuantNexs have?".

## Example questions

| Question | What happens |
|---|---|
| What is the office phone number of QuantNexs? | Answers `04448287298` and shows the source chunk |
| What does CareVoice AI do? | Answers from the products document |
| What internship tracks can I choose from? | Lists the eight tracks |
| How many employees does QuantNexs have? | Refuses: related passages exist but do not contain the answer |
| What is the capital of France? | Refuses: nothing in the documents is similar enough |

## Setup

Requirements: Python 3.11, [Ollama](https://ollama.com), roughly 8 GB of GPU memory or enough RAM for a 9B model.

```powershell
git clone https://github.com/<your-username>/Ask-QuantNexs.git
cd Ask-QuantNexs

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

ollama pull gemma2:9b

# build the vector index from data/documents
python -c "from src.vector_store import build_and_save; build_and_save()"

# run the app
streamlit run app.py
```

The app can also add PDFs and rebuild the index from the sidebar ("Manage documents").

**Troubleshooting**
- *"Could not connect to Ollama"*: start Ollama (open the app, or run `ollama serve`) and check `ollama list` shows `gemma2:9b`.
- *"No vector index found"*: run the build command above, or use "Rebuild index" in the sidebar.
- *First answer is slow (5-10 s)*: Ollama is loading the model into memory. Later answers take about 1-2 s.
- *UI fonts look plain*: the interface loads its fonts from Google Fonts, so it needs internet access. It still works without it.
- To use another model, change `LLM_MODEL` in `config/settings.py` (for example `llama3.1:8b`, after `ollama pull`).

## Tests

```powershell
python -m pytest tests -q
```

Six unit tests cover the helper logic: parsing of citations like `[1, 2]`, removal of the company name from the search text, and detection of "not found" answers. The model-dependent behaviour is covered by the evaluation below.

## Evaluation

```powershell
python -m evaluation.evaluate                                      # held-out set (final score)
python -m evaluation.evaluate evaluation\test_questions_dev.json   # development set
```

The evaluator checks four things per question: the answer contains the expected facts, the right passage was retrieved, the cited sources support the answer, and unsupported questions are refused.

### Results

| Run | Score | Answer | Retrieval | Citation | Refusal |
|---|---|---|---|---|---|
| Development set, first run (baseline) | 9/12 | 5/8 | 5/8 | 5/8 | 4/4 |
| Development set, after fixes | 12/12 | 8/8 | 7/8 | 7/8 | 4/4 |
| **Held-out set, run once (final)** | **9/12 (75%)** | 5/8 | 6/8 | 6/8 | 4/4 |

Average response time on the held-out run was 1.6 s (2.1 s for answered questions) on an RTX 4060.

**How the testing was done.** The first 12 questions (`test_questions_dev.json`) scored 9/12. I fixed the causes (removing the company name from the search text, retrieving 6 chunks, a better similarity gate) and reached 12/12, but those fixes were guided by that same set, so 12/12 overstates real performance. I then wrote 12 new questions from the documents and ran them once without further tuning. That 9/12 is the honest score.

**Held-out failures**
- **#2** ("What happens in Step 4...?"): the bot answered "Test with real users and data", which is correct. The test required the word "Validate", so it counts as a failure by the strict check. By meaning the score is 10/12.
- **#7** and **#8**: two-part questions. A single search found the passage for one part but not the other, so the answer was incomplete (#7) or credited a feature to the wrong product (#8).

### Other checks

- `python -m evaluation.guard_check`: 14 of 15 unanswerable questions refused (5 on-topic but absent, 10 off-topic). The one miss is "What is artificial intelligence?": the documents list "AI and Machine Learning" as a capability area, and the model treated that as an answer.
- `python -m evaluation.valid_check`: 6 of 6 "What is X?" product questions answered correctly.
- `python -m evaluation.calibrate_threshold`: prints similarity scores per question to choose the threshold.

## Changes from the original plan

| Planned | Used | Why |
|---|---|---|
| all-MiniLM-L6-v2 | multi-qa-MiniLM-L6-cos-v1 | Built for question-to-passage search; better scores on short documents |
| Chunk 800 / overlap 150 | 300 / 60 | The pages are short; large chunks mixed unrelated topics |
| Top-3 retrieval | Top-6 | Relevant chunks often ranked 4th-6th |
| Search with the question as typed | Company name removed from the search text | "QuantNexs" appears in nearly every chunk, so it drowned out the real topic |
| Single refusal rule | Similarity gate + LLM check | Similarity alone cannot separate every off-topic question |

An extra answer-verification step (a second LLM call) was tried and removed: it added about 0.7 s per answer and did not fix the one case it was built for. It remains in the code behind `VERIFY_ANSWERS = False` in `config/settings.py`.

## Known limitations

- **Two-part questions** can retrieve only one part's passage (held-out #7 and #8). Splitting such questions into sub-queries would be the next improvement.
- **Look-alike general questions** that reuse words from the documents (for example "What is artificial intelligence?") can get an answer, because the similarity score cannot tell them apart from valid questions.
- **No conversation memory.** Each question is answered on its own.
- **Text PDFs only.** Scanned PDFs would need OCR.
- **Small test sets.** 12 questions give a rough picture; one question is 8 percentage points.
- **Course and learning-path titles** are not in the knowledge base because the website only shows counts.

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
src/llm.py                  Ollama call
src/rag_pipeline.py         ties it all together
src/verifier.py             optional answer check (off by default)
evaluation/                 test sets, evaluator, calibration and guard scripts
tests/                      unit tests for the helper functions
data/documents/             the 5 knowledge-base PDFs
data/vectorstore/           saved FAISS index (rebuilt by the setup step)
reports/                    saved evaluation reports (JSON)
screenshots/                UI screenshots
```

## Screenshots

| | |
|---|---|
| ![Answer](screenshots/01_answer_with_source.png) | ![Off-topic refusal](screenshots/02_refusal_off_topic.png) |
| ![Not in documents](screenshots/03_refusal_not_in_docs.png) | ![Home](screenshots/04_home.png) |
