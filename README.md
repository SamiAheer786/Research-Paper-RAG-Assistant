# Research Paper RAG Assistant

A retrieval-augmented assistant that answers questions about academic writing, peer review and journal submission, comparing keyword (TF-IDF) retrieval against semantic (FAISS) retrieval.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white) ![FAISS](https://img.shields.io/badge/FAISS-semantic_search-blue) ![LangChain](https://img.shields.io/badge/LangChain-1C3C3C) ![License](https://img.shields.io/badge/license-MIT-green)

## What it does
- Chunks the 15 source text files (800-character overlapping chunks; 28 chunks).
- Embeds them with `sentence-transformers` (`all-MiniLM-L6-v2`) and indexes with **FAISS**; builds a **TF-IDF** index for comparison.
- Generates answers grounded in the retrieved text, using an LLM when an API key is set and a local knowledge-base summary when it is not.
- Streamlit chat UI with chat history and the evidence used for each answer.

## Findings
- Semantic retrieval connected reworded questions (for example "checklist" to "submission requirements") that keyword search missed.
- Out-of-scope questions are correctly reported as not covered by the knowledge base.
- Limitation: the corpus is small, so coverage is narrow. See `REPORT.md`.

## Run it
```bash
pip install -r requirements.txt
python src/data_processor.py
streamlit run src/app.py
```
Optional: create a `.env` file with `OPENAI_API_KEY=...` to get LLM-written answers; without it the app falls back to a local knowledge-base summary.

## Structure
```
data/raw/       source texts
src/            data_processor.py, retriever.py, generator.py, app.py, evaluate.py
evaluations/    eval_results.json
REPORT.md       project report
```
