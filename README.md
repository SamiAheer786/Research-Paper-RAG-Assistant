# Research Paper RAG Assistant

This project implements a complete Retrieval-Augmented Generation (RAG) system for AI research papers.

## 🚀 Features
- **Data Ingestion**: Processes and chunks text documents.
- **Dual Retrieval**: Compare TF-IDF (keyword) and Dense (semantic) search.
- **Semantic Search**: Powered by `Sentence-Transformers` and `FAISS`.
- **Generation**: Integrates with LLMs via `LangChain`.
- **Interactive UI**: Built with `Streamlit`.
- **Evaluation**: Automatic comparison of retrieval methods on test queries.

## 📁 Structure
- `data/raw/`: Contains 8 sample research papers.
- `src/data_processor.py`: Cleans and chunks the documents.
- `src/retriever.py`: Implements TF-IDF and Vector search logic.
- `src/generator.py`: Handles LLM prompting and generation.
- `src/app.py`: The main Streamlit interface.
- `src/evaluate.py`: Evaluation script to benchmark retrieval.

## 🛠️ Setup and Installation

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Data Processor**:
   (This converts raw papers into chunked JSON data)
   ```bash
   python src/data_processor.py
   ```

3. **Launch the Web App**:
   ```bash
   streamlit run src/app.py
   ```

4. **Run Evaluation**:
   ```bash
   python src/evaluate.py
   ```

## 📝 Usage
- Enter your question in the search box.
- Select between **Dense** or **TF-IDF** retrieval in the sidebar.
- Provide an OpenAI/Groq API key for real LLM answers (optional, uses mock by default).
- View the retrieved evidence chunks and their sources.

---
*Created as part of the RAG System Implementation Project.*
