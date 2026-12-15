import os
import re
import json
from typing import List
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

class DataProcessor:
    def __init__(self, raw_dir: str, processed_dir: str, chunk_dir: str):
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.chunk_dir = chunk_dir
        
        for d in [processed_dir, chunk_dir]:
            if not os.path.exists(d):
                os.makedirs(d)

    def clean_text(self, text: str) -> str:
        # Remove extra whitespaces and normalize line breaks
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        if PdfReader is None:
            return "Error: pypdf not installed. Please run 'pip install pypdf'."
        
        try:
            reader = PdfReader(pdf_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            return f"Error reading PDF {pdf_path}: {e}"

    def load_and_preprocess(self):
        # Handle both .txt and .pdf files
        files = [f for f in os.listdir(self.raw_dir) if f.endswith(('.txt', '.pdf'))]
        for file in files:
            file_path = os.path.join(self.raw_dir, file)
            if file.endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
            elif file.endswith('.pdf'):
                content = self.extract_text_from_pdf(file_path)
            
            cleaned = self.clean_text(content)
            
            # Save as .txt in processed directory
            processed_filename = file.replace('.pdf', '.txt')
            with open(os.path.join(self.processed_dir, processed_filename), 'w', encoding='utf-8') as f:
                f.write(cleaned)
        print(f"Preprocessed {len(files)} files.")

    def chunk_text(self, chunk_size: int = 800, chunk_overlap: int = 100):
        files = [f for f in os.listdir(self.processed_dir) if f.endswith('.txt')]
        all_chunks = []
        for file in files:
            with open(os.path.join(self.processed_dir, file), 'r', encoding='utf-8') as f:
                text = f.read()
            
            # Better chunking: split by sentences or at least avoid cutting words
            words = text.split()
            current_chunk = []
            current_length = 0
            
            for word in words:
                current_chunk.append(word)
                current_length += len(word) + 1 # +1 for space
                
                if current_length >= chunk_size:
                    all_chunks.append({
                        "source": file,
                        "content": " ".join(current_chunk)
                    })
                    # Overlap: keep some words for the next chunk
                    overlap_size = chunk_overlap // 5 # approx words
                    current_chunk = current_chunk[-overlap_size:]
                    current_length = sum(len(w) + 1 for w in current_chunk)
            
            if current_chunk:
                all_chunks.append({
                    "source": file,
                    "content": " ".join(current_chunk)
                })
            
        with open(os.path.join(self.chunk_dir, 'chunks.json'), 'w', encoding='utf-8') as f:
            json.dump(all_chunks, f, indent=4)
        print(f"Created {len(all_chunks)} chunks.")
        return all_chunks

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processor = DataProcessor(
        raw_dir=os.path.join(BASE_DIR, 'data', 'raw'),
        processed_dir=os.path.join(BASE_DIR, 'data', 'processed'),
        chunk_dir=os.path.join(BASE_DIR, 'data', 'chunks')
    )
    processor.load_and_preprocess()
    processor.chunk_text()
