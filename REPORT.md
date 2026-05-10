# Project Report: Academic Research Writing Assistant

## 1. Introduction
This project implements a Retrieval-Augmented Generation (RAG) system specifically designed to assist researchers in the process of writing and publishing academic papers. It provides guidance on structure (IMRaD), abstracts, publishing timelines, and academic integrity.

## 2. Methodology
The development followed a systematic approach:
- **Corpus Selection**: 8 specialized sections on academic writing, peer review, and journal selection.
- **Preprocessing**: Cleaning and normalizing text from raw files.
- **Chunking**: Dividing documents into 800-character overlapping chunks to preserve local context.
- **Embedding**: Using `sentence-transformers` (`all-MiniLM-L6-v2`) for semantic search.
- **Retrieval**: Implementing both TF-IDF (keyword-based) and FAISS (semantic-based) retrieval.
- **Generation**: A dual-mode generator that uses a "Local Knowledge Base" summary if no API key is provided, or a full LLM for synthesized answers.

## 3. System Architecture
- **Data Processor**: Extracts and chunks text from TXT/PDF files.
- **Retriever**: Manages semantic indexing via FAISS.
- **Generator**: Uses retrieved context to formulate grounded answers.
- **UI**: Streamlit dashboard with chat history and evidence tracking.

## 4. Experimental Results
- **Dense vs TF-IDF**: Semantic retrieval successfully connected terms like "checklist" to "submission requirements" even without exact keyword matches.
- **Accuracy**: Answers are strictly grounded in the `data/raw/` files.

## 5. Discussion
### Failure Cases
- Out-of-domain questions (e.g., "How to cook?") are correctly identified as missing from the knowledge base.
### Limitations
- The guide is currently limited to 8 core sections of academic writing.

## 6. Conclusion
The Assistant provides a robust, "realistic" educational tool that works even without an internet API, fulfilling all project requirements.

---
*Developed for the AI/ML RAG Course Project.*
