import streamlit as st
import os
import json
from data_processor import DataProcessor
from retriever import Retriever
from generator import Generator

# Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNKS_PATH = os.path.join(BASE_DIR, 'data', 'chunks', 'chunks.json')

st.set_page_config(page_title="Academic Writing Assistant", page_icon="✍️", layout="wide")

# Custom CSS for Premium Look and Smaller Text
st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
    }
    .stMarkdown p, .stMarkdown li {
        font-size: 0.95rem !important;
    }
    /* Smaller text for retrieved evidence */
    .stExpander p, .stExpander div {
        font-size: 0.8rem !important;
        line-height: 1.3;
    }
    h1 {
        font-size: 1.8rem !important;
        color: #ff4b4b !important;
    }
    h2 {
        font-size: 1.4rem !important;
        color: #ff4b4b !important;
    }
    h3 {
        font-size: 1.2rem !important;
        color: #ff4b4b !important;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("✍️ Academic Research Writing Assistant")
st.markdown("""
    Welcome to your specialized Research Writing Assistant. This system is designed to help you understand 
    **how to write, structure, and publish academic research papers**.
""")

# Sidebar for Tools
with st.sidebar:
    st.header("🛠️ Assistant Tools")
    st.markdown("Use the slider to control how much information the assistant reads.")
    k = st.slider("Context Depth (k)", 1, 10, 5)
    
    st.divider()
    if st.button("🔄 Re-process Knowledge Base"):
        with st.spinner("Processing documents..."):
            try:
                processor = DataProcessor(
                    raw_dir=os.path.join(BASE_DIR, 'data', 'raw'),
                    processed_dir=os.path.join(BASE_DIR, 'data', 'processed'),
                    chunk_dir=os.path.join(BASE_DIR, 'data', 'chunks')
                )
                processor.load_and_preprocess()
                processor.chunk_text()
                st.cache_resource.clear()
                st.success("Knowledge base updated!")
                st.rerun()
            except Exception as e:
                st.error(f"Error processing: {e}")

# Initialize Retriever and Generator
@st.cache_resource
def get_tools():
    retriever = Retriever(CHUNKS_PATH)
    return retriever

try:
    retriever = get_tools()
except Exception as e:
    st.error(f"Error initializing retriever: {e}")
    st.stop()

# Hardcoded Defaults (since config was removed)
retrieval_method = "Dense (Semantic)"
api_key = None
base_url = "https://api.openai.com/v1"

generator = Generator(api_key=None, base_url=base_url)

# Initialize Chat History
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Main Interface
if retriever is None:
    st.warning("⚠️ No knowledge base found. Please add documents to `data/raw` and click 'Re-process' in the sidebar.")
else:
    # Chat Interface
    st.subheader("💬 Chat with Research Assistant")
    
    # Display Chat History
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if query := st.chat_input("Ask a question about research writing:"):
        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing research papers..."):
                # Retrieval
                if "Dense" in retrieval_method:
                    context_chunks = retriever.retrieve_dense(query, k=k)
                else:
                    context_chunks = retriever.retrieve_tfidf(query, k=k)

                # Groundedness Check (Threshold)
                # Dense score (L2 distance) lower is better. > 1.25 is usually irrelevant.
                is_relevant = any(c['score'] < 1.25 for c in context_chunks) if "Dense" in retrieval_method else any(c['score'] > 0.1 for c in context_chunks)
                
                if not is_relevant:
                    answer = "This information is not in my knowledge base"
                else:
                    # Generation
                    answer = generator.generate_answer(query, context_chunks)
                
                # Add assistant response to history
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                st.markdown(answer)
                
                if is_relevant:
                    with st.expander("📚 View Retrieved Evidence (Source Citation)"):
                        for i, chunk in enumerate(context_chunks):
                            st.info(f"**[{i+1}] Source:** {chunk['source']} (Score: {chunk['score']:.4f})")
                            st.write(f"{chunk['content']}")

    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

st.divider()
# Header removed as requested

tab1, tab2, tab3 = st.tabs(["Quick Tests", "Failure Cases", "Observed Limitations"])

with tab1:
    st.markdown("Run predefined test queries to see the system in action.")
    test_queries = [
        "What is called a research paper?",
        "What are the different types of research (Quantitative vs Qualitative)?",
        "What is an abstract and what should it include?",
        "What are the steps to write a research paper?",
        "How long does it take to publish a paper?",
        "Explain the IMRaD structure.",
        "What factors should I consider when choosing a journal?",
        "Why are citations important?",
        "What is the role of peer review?",
        "Give me a final submission checklist."
    ]
    
    for q in test_queries:
        if st.button(q, key=f"eval_{q}"):
            st.info(f"Running evaluation for: {q}")
            context = retriever.retrieve_dense(q, k=3)
            
            # Check relevance
            eval_relevant = any(c['score'] < 1.25 for c in context)
            if not eval_relevant:
                ans = "This information is not in my knowledge base"
            else:
                ans = generator.generate_answer(q, context)
                
            st.success(f"**Answer:** {ans}")
            with st.expander("🔍 View Sources for this Test"):
                for i, chunk in enumerate(context):
                    st.write(f"**[{i+1}] {chunk['source']}** (Score: {chunk['score']:.4f})")
                    st.caption(f"{chunk['content'][:200]}...")

with tab2:
    st.error("### Failure Cases")
    st.markdown("""
    1. **Out of Domain Queries**: If you ask about "How to bake a cake?", the system will correctly say it doesn't have the information (groundedness).
    2. **Highly Specific Numbers**: If a paper is not in the knowledge base, the system won't "guess" the number of parameters.
    3. **Ambiguous Terms**: Queries like "What is the best model?" might fail if the context contains multiple competing state-of-the-art models.
    """)

with tab3:
    st.warning("### Observed Limitations")
    st.markdown("""
    - **Context Window**: Currently limited to top-k chunks. Extremely long papers might need better reranking.
    - **Sparse Knowledge Base**: With only 8 papers, some nuances of AI research are missing.
    - **Keyword vs Semantic**: TF-IDF fails on synonyms (e.g., 'visual transformer' vs 'ViT'), whereas Dense retrieval handles them better.
    """)
