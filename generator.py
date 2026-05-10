import os
import re
from typing import List, Dict
from langchain_community.chat_models import ChatOpenAI
try:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnablePassthrough
    from langchain_core.output_parsers import StrOutputParser
except ImportError:
    from langchain.prompts import ChatPromptTemplate
    from langchain.schema.runnable import RunnablePassthrough
    from langchain.schema.output_parser import StrOutputParser

class Generator:
    def __init__(self, api_key: str = None, base_url: str = None):
        # Defaulting to a mock or OpenAI-compatible endpoint
        # For a truly open source local setup, one could use Ollama or llama-cpp-python
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "mock_key")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        
        self.prompt = ChatPromptTemplate.from_template("""
        You are an expert AI Research Assistant. Your goal is to provide accurate, detailed, and helpful answers based ONLY on the provided context.
        
        Rules:
        1. If the answer is not in the context, say "I'm sorry, but I don't have enough information in my knowledge base to answer that."
        2. Do not hallucinate or add information not present in the context.
        3. Be concise but thorough.
        4. Do NOT suggest additional questions unless explicitly asked.
        
        Context:
        {context}
        
        Question: {question}
        
        Answer:""")
        
        # If no key, we might need a fallback or just error out. 
        # For this demo, if "mock_key" is used, we'll simulate an answer.
        if self.api_key == "mock_key":
            self.model = None
        else:
            self.model = ChatOpenAI(
                openai_api_key=self.api_key,
                base_url=self.base_url,
                model_name="gpt-3.5-turbo" # Or any open source model if using LiteLLM/Groq/etc.
            )

    def generate_answer(self, question: str, context_chunks: List[Dict]) -> str:
        context_text = "\n\n".join([c['content'] for c in context_chunks])
        
        if self.model is None:
            # Smart Mock: Try to find sentences that match query keywords
            keywords = [w.lower() for w in question.split() if len(w) > 3]
            summary = []
            
            for chunk in context_chunks:
                content = chunk['content']
                clean_content = re.sub(r'#+\s+', '', content)
                sentences = clean_content.split(". ")
                
                # Find sentences with keywords
                relevant_sentences = []
                for sent in sentences:
                    if any(kw in sent.lower() for kw in keywords):
                        relevant_sentences.append(sent.strip())
                
                if relevant_sentences:
                    summary.append(". ".join(relevant_sentences[:2]) + ".")
            
            # Fallback if no keywords matched
            if not summary:
                for chunk in context_chunks[:2]:
                    content = chunk['content']
                    clean_content = re.sub(r'#+\s+', '', content)
                    summary.append(". ".join(clean_content.split(". ")[:1]) + ".")
            
            return f"**[Knowledge Base Assistant]**\n\n" + " ".join(summary[:2])
            
        chain = (
            {"context": lambda x: context_text, "question": RunnablePassthrough()}
            | self.prompt
            | self.model
            | StrOutputParser()
        )
        
        return chain.invoke(question)

if __name__ == "__main__":
    generator = Generator()
    mock_context = [{"content": "The Transformer architecture uses self-attention.", "source": "paper_1.txt"}]
    print(generator.generate_answer("What does the Transformer use?", mock_context))
