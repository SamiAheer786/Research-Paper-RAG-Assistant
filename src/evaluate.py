import os
import json
from retriever import Retriever
from generator import Generator

def run_evaluation():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    CHUNKS_PATH = os.path.join(BASE_DIR, 'data', 'chunks', 'chunks.json')
    
    retriever = Retriever(CHUNKS_PATH)
    generator = Generator() # Uses mock if no key
    
    test_queries = [
        "What is the Transformer architecture?",
        "Explain BERT pre-training.",
        "How many parameters does GPT-3 have?",
        "What is the core idea of CLIP?",
        "How does ViT process images?",
        "What is the diffusion process?",
        "What does LoRA stand for?",
        "Define RAG (Retrieval-Augmented Generation)."
    ]
    
    results = []
    print("Starting Evaluation...")
    for q in test_queries:
        print(f"Query: {q}")
        # Use Dense for evaluation as it's usually better
        context = retriever.retrieve_dense(q, k=2)
        answer = generator.generate_answer(q, context)
        
        results.append({
            "query": q,
            "retrieved_context": [c['content'] for c in context],
            "sources": [c['source'] for c in context],
            "answer": answer
        })
        
    eval_path = os.path.join(BASE_DIR, 'evaluations', 'eval_results.json')
    with open(eval_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)
    print(f"Evaluation complete. Results saved to {eval_path}")

if __name__ == "__main__":
    run_evaluation()
