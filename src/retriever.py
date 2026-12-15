import os
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
import faiss
from typing import List, Dict

class Retriever:
    def __init__(self, chunks_path: str):
        with open(chunks_path, 'r', encoding='utf-8') as f:
            self.chunks = json.load(f)
        self.texts = [c['content'] for c in self.chunks]
        
        # TF-IDF Setup
        self.tfidf_vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.texts)
        
        # Dense Embedding Setup (Sentence Transformers)
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.chunk_embeddings = self.model.encode(self.texts)
        
        # FAISS Index
        self.index = faiss.IndexFlatL2(self.chunk_embeddings.shape[1])
        self.index.add(np.array(self.chunk_embeddings).astype('float32'))

    def retrieve_tfidf(self, query: str, k: int = 3) -> List[Dict]:
        query_vec = self.tfidf_vectorizer.transform([query])
        scores = (self.tfidf_matrix * query_vec.T).toarray().flatten()
        top_indices = scores.argsort()[-k:][::-1]
        results = []
        for idx in top_indices:
            results.append({
                "content": self.chunks[idx]['content'],
                "source": self.chunks[idx]['source'],
                "score": float(scores[idx]),
                "method": "TF-IDF"
            })
        return results

    def retrieve_dense(self, query: str, k: int = 3) -> List[Dict]:
        query_embedding = self.model.encode([query])
        distances, indices = self.index.search(np.array(query_embedding).astype('float32'), k)
        
        results = []
        for i in range(k):
            idx = indices[0][i]
            results.append({
                "content": self.chunks[idx]['content'],
                "source": self.chunks[idx]['source'],
                "score": float(distances[0][i]), # FAISS returns distance, lower is better
                "method": "Dense"
            })
        return results

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    retriever = Retriever(os.path.join(BASE_DIR, 'data', 'chunks', 'chunks.json'))
    
    query = "What is the Transformer architecture?"
    print(f"\nQuery: {query}")
    print("\n--- TF-IDF Results ---")
    for r in retriever.retrieve_tfidf(query):
        print(f"[{r['source']}] Score: {r['score']:.4f}\n{r['content'][:100]}...")
        
    print("\n--- Dense Results ---")
    for r in retriever.retrieve_dense(query):
        print(f"[{r['source']}] Score: {r['score']:.4f}\n{r['content'][:100]}...")
